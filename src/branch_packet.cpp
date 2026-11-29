// Import the actual rank and open searches at its live combat decisions.
#include "combat_snapshot.h"
#include "rollout/policy_packet.h"
#include "combat_teacher.h"
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#ifdef STS_VERIFY_MODEL
#include "sim/search/Action.h"
#endif

namespace {
using Word = unsigned long long;
constexpr int maxWords = 8192;
struct Played {
    unsigned executed;
    int prefix, moved;
};
static_assert(sizeof(Played) == 12);

void check(CUresult result, const char *operation) {
    if (result == CUDA_SUCCESS)
        return;
    const char *detail = nullptr;
    cuGetErrorString(result, &detail);
    throw std::runtime_error(std::string(operation) + ": " + (detail ? detail : "CUDA error"));
}
void require(bool condition, const char *error) {
    if (!condition)
        throw std::runtime_error(error);
}
struct Module {
    CUmodule handle{};
    explicit Module(const char *file) { check(cuModuleLoad(&handle, file), file); }
    Module(const Module &) = delete;
    ~Module() { cuModuleUnload(handle); }
    int workerBlocks(const char *name, int threads) const {
        CUfunction fn;
        CUdevice device;
        int sms, active;
        check(cuModuleGetFunction(&fn, handle, name), name);
        check(cuCtxGetDevice(&device), "current GPU");
        check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "SM count");
        check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, 0), "worker occupancy");
        require(active > 0, "worker block cannot reside on the GPU");
        return sms * std::min(active, 2);
    }
    template <class... T>
    void runOn(CUstream stream, const char *name, int blocks, int threads, T... values) const {
        CUfunction fn;
        check(cuModuleGetFunction(&fn, handle, name), name);
        void *args[] = {static_cast<void *>(&values)...};
        check(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr), name);
    }
    template <class... T> void run(const char *name, int blocks, int threads, T... values) const {
        runOn(nullptr, name, blocks, threads, values...);
    }
};
struct RuleStream {
    CUstream stream{};
    CUevent restored{};
    RuleStream() {
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create rules stream");
        check(cuEventCreate(&restored, CU_EVENT_DISABLE_TIMING), "create restoration event");
        check(cuEventRecord(restored, nullptr), "record restored roots");
        check(cuStreamWaitEvent(stream, restored, 0), "make restored roots visible to rules");
    }
    ~RuleStream() {
        cuEventDestroy(restored);
        cuStreamDestroy(stream);
    }
};
struct Arena {
    std::vector<CUdeviceptr> pointers;
    CUdeviceptr allocate(std::size_t bytes, bool clear = true) {
        CUdeviceptr ptr{};
        check(cuMemAlloc(&ptr, bytes), "device allocation");
        pointers.push_back(ptr);
        if (clear)
            check(cuMemsetD8Async(ptr, 0, bytes, nullptr), "device clear");
        return ptr;
    }
    template <class T> CUdeviceptr upload(const std::vector<T> &values) {
        const auto bytes = values.size() * sizeof(T);
        auto ptr = allocate(bytes, false);
        check(cuMemcpyHtoD(ptr, values.data(), bytes), "packet upload");
        return ptr;
    }
    ~Arena() {
        for (auto ptr : pointers)
            cuMemFree(ptr);
    }
};
template <class T> std::vector<T> readback(CUdeviceptr ptr, std::size_t count) {
    std::vector<T> result(count);
    check(cuMemcpyDtoH(result.data(), ptr, count * sizeof(T)), "packet receipt");
    return result;
}
using Roots = sts::train::CombatSnapshot;
#include "student_search.inc"
#ifdef STS_VERIFY_MODEL
#include "../tests/current_gpu_boundary.h"
#endif
void scorePublished(sts::train::CombatTeacher &model, CUdeviceptr published, int rows, int slots) {
    auto options = at::TensorOptions().device(at::Device(at::kCUDA, 0));
    auto leafValues = at::full({slots}, NAN, options.dtype(at::kFloat));
    double maxError = 0;
    static_assert(offsetof(sts::train::ExitRow, leaf) == sizeof(int));
    for (int start = 0; start < rows; start += 128) {
        const int n = std::min(128, rows - start);
        auto *batch = reinterpret_cast<sts::train::ExitRow *>(published) + start;
        auto score = model.scoreExits(batch, n);
        auto ids =
            at::from_blob(batch, {n, std::int64_t(sizeof(*batch) / sizeof(int))}, options.dtype(at::kInt))
                .select(1, 1)
                .to(at::kLong);
        leafValues.index_copy_(0, ids, score);
#ifdef STS_VERIFY_MODEL
        auto full = model.scoreExits(batch, n, true);
        maxError = std::max(maxError, (score - full).abs().max().item<double>());
        require(at::isfinite(full).all().item<bool>() && maxError < 0.0001,
                "cached teacher differs from full sequence");
#endif
    }
    require(leafValues.isfinite().sum().item<int>() == rows, "exit leaf value missing or duplicate");
    std::cout << "teacher_exit_values=" << rows << " value_sum=" << leafValues.nansum().item<double>()
              << " prefix_rows=" << model.roots.present.size(0)
              << " prefix_width=" << model.roots.present.size(1)
              << " student_kv_banks=" << model.roots.student.size();
#ifdef STS_VERIFY_MODEL
    std::cout << " cached_full_max_abs=" << maxError;
#endif
    std::cout << '\n';
}
void restoreExits(Arena &mem, const Module &module, const Roots &packet, int stateBytes, int leafBase,
                  CUdeviceptr output) {
    const int n = int(packet.anchorGames.size());
    if (!n)
        return;
    std::vector<Word> words(std::size_t(n) * Roots::maxWords);
    std::vector<int> lengths;
    std::vector<sts::train::RunInventory> inventory;
    for (int i = 0; i < n; ++i) {
        const auto &state = packet.rooms.at(packet.anchorGames[i]).battleWords;
        lengths.push_back(int(state.size()));
        std::copy(state.begin(), state.end(), words.begin() + std::size_t(i) * Roots::maxWords);
        inventory.push_back(packet.anchorContexts[i].inventory);
    }
    const auto saved = mem.upload(words), sizes = mem.upload(lengths), items = mem.upload(inventory);
    const auto states = mem.allocate(std::size_t(n) * stateBytes, false),
               made = mem.allocate(n * sizeof(int));
    module.run("rollout_restore_exits", (n + 7) / 8, 8, states, made, saved, sizes, items, output,
               int(packet.games.size()), leafBase, n);
    module.run("rollout_destroy_battles", (n + 7) / 8, 8, states, made, n);
#ifdef STS_VERIFY_MODEL
    auto actual = readback<sts::train::ExitRow>(output, n);
    for (int i = 0; i < n; ++i) {
        const auto &wanted = packet.anchors[i];
        require(actual[i].owner == wanted.owner && actual[i].leaf == wanted.leaf &&
                    std::memcmp(&actual[i], &wanted, sizeof(wanted)) == 0,
                "GPU boundary resources differ from saved room");
    }
#endif
}
void execute(const sts::train::Checkpoint &cp, const Roots &packet, const Module &live,
             const char *handoffFile, const char *advancedFile, int horizon) {
    Arena mem;
    c10::InferenceMode inference;
    auto contexts = packet.contexts;
    contexts.insert(contexts.end(), packet.anchorContexts.begin(), packet.anchorContexts.end());
    const int count = int(packet.lengths.size());
    auto abi = mem.allocate(5 * sizeof(int));
    live.run("rollout_successor_layout", 1, 1, abi);
    auto layout = readback<int>(abi, 5);
    require(layout[0] > 0 && layout[1] == sizeof(Played) && layout[2] > 0 &&
                layout[3] == sizeof(sts::train::RunInventory) && layout[4] == sizeof(sts::train::ExitRow),
            "incompatible battle kernels");
    if (!count) {
        require(!advancedFile, "no live combat decision to save");
        if (!packet.anchors.empty()) {
            sts::train::CombatTeacher model(cp, contexts, at::Device(at::kCUDA, 0));
            const auto exits = mem.allocate(packet.anchors.size() * sizeof(sts::train::ExitRow));
            restoreExits(mem, live, packet, layout[2], 0, exits);
            scorePublished(model, exits, int(packet.anchors.size()), int(packet.anchors.size()));
        }
        std::cout << "rank=" << cp.rank << " round=" << cp.round << " battles=0 upper=" << packet.upper()
                  << " exits=" << packet.anchors.size()
                  << " search_roots=0 branch_buttons=0 first_transitions=0 search_buttons=0 search_transitions=0\n";
        return;
    }
    const int budget = *std::max_element(packet.budgets.begin(), packet.budgets.end());
    const auto samples = std::size_t(count) * horizon;
    const auto maxIndex = std::size_t(std::numeric_limits<int>::max());
    require(samples <= maxIndex / sts::train::studentButtons &&
                samples * budget <= maxIndex - packet.anchors.size(), "combat window exceeds device indices");
    std::vector<int> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    const auto states = mem.allocate(std::size_t(count) * layout[2], false);
    const auto made = mem.allocate(count * sizeof(int));
    const auto words = mem.upload(packet.words), lengths = mem.upload(packet.lengths);
    const auto lanes = mem.upload(packet.lanes);
    const auto prefix = mem.upload(packet.prefixes), budgets = mem.upload(packet.budgets);
    using sts::train::RealReceipt;
    const auto receipts = mem.allocate(count * sizeof(RealReceipt));
    const auto boundaryWords = mem.allocate(std::size_t(count) * Roots::maxWords * sizeof(Word), false);
    const auto headers = mem.allocate(count * 5 * sizeof(int));
    auto ints = [&](std::size_t n) { return reinterpret_cast<int *>(mem.allocate(n * sizeof(int))); };
    auto floats = [&](std::size_t n) { return reinterpret_cast<float *>(mem.allocate(n * sizeof(float))); };
    auto epochs = [&](int n) { return reinterpret_cast<Word *>(mem.allocate(n * sizeof(Word))); };
    const auto traceColumns = samples * sts::train::studentButtons;
    using sts::train::CombatStep;
    const sts::train::CombatWindow window{count, horizon, int(packet.anchors.size()), ints(count),
        ints(count), ints(1), epochs(1), epochs(1), ints(count), ints(count),
        reinterpret_cast<CombatStep *>(mem.allocate(samples * sizeof(CombatStep))),
        floats(traceColumns), floats(traceColumns), ints(traceColumns)};
    const sts::train::RealWork real{
        reinterpret_cast<Word *>(mem.allocate(sizeof(Word))),
        reinterpret_cast<int *>(mem.allocate(count * sizeof(int), false)),
        reinterpret_cast<RealReceipt *>(receipts), reinterpret_cast<Word *>(boundaryWords),
        reinterpret_cast<int *>(headers), window};
    const auto order = mem.allocate(std::size_t(count) * layout[0]);
    const auto worlds = mem.allocate(count * sizeof(int));
    const auto leaves = std::size_t(count) * budget;
    const auto storage = mem.allocate(leaves * layout[2], false);
    const auto leases = mem.allocate(leaves * sizeof(int));
    const auto played = mem.allocate(leaves * sizeof(Played));
    constexpr int shards = 16;
    const auto remaining = mem.upload(std::vector<int>{count});
    const auto heads = mem.allocate(shards * sizeof(Word));
    const auto next = mem.allocate(leaves * sizeof(int), false);
    const int capacity = int(leaves + packet.anchors.size());
    const std::size_t columns = std::size_t(count) * sts::train::studentButtons;
    const sts::train::ScoreWork scores{epochs(shards), epochs(1), ints(capacity), ints(count),
                                       ints(count), ints(columns), ints(columns), ints(count),
                                       floats(leaves), floats(columns),epochs(1),epochs(1),ints(count),
                                       ints(leaves),floats(columns)};
    const auto inventory = mem.upload(packet.inventories);
    const auto exits = mem.allocate(std::size_t(capacity) * sizeof(sts::train::ExitRow));
    const auto exitCount = mem.upload(std::vector<int>{int(packet.anchors.size())});
    restoreExits(mem, live, packet, layout[2], int(leaves), exits);

    live.run("rollout_restore_battles", (count + 7) / 8, 8, states, made, words, lengths, count);
    sts::train::CombatTeacher model(cp, contexts, at::Device(at::kCUDA, 0));
    const auto search=runStudentSearch(mem, live, model, packet, count, budget, shards, lanes, states, prefix,
                   budgets, order, worlds, storage, leases, played, remaining, heads, next,
                   inventory, exits, exitCount, real, scores);
    const int resolved = readback<int>(exitCount, 1)[0];
    const int anchors = int(packet.anchors.size());
    require(anchors + search.scoredExits == resolved, "published exit did not reach its teacher");
    if (anchors)
        scorePublished(model, exits, anchors, capacity);
    const auto rootReady = readback<int>(reinterpret_cast<CUdeviceptr>(scores.published), count);
    const auto received = readback<int>(reinterpret_cast<CUdeviceptr>(scores.received), count);
    const auto visits = readback<int>(reinterpret_cast<CUdeviceptr>(scores.visits), columns);
    require(readback<int>(remaining, 1)[0] == 0, "unfinished branch work");
    const auto counts = readback<int>(worlds, count);
    const auto published = readback<int>(leases, leaves);
    const auto outputs = readback<Played>(played, leaves);
    int searched = 0, readyEarly = 0, crossStep = 0, actions = 0, moves = 0, concurrent = 0;
    long long transitions = 0, allocations = 0;
    const auto positions = readback<int>(reinterpret_cast<CUdeviceptr>(window.position), count);
    for (int g : indices) {
        require(positions[g] > 0 && positions[g] <= horizon, "invalid decision count");
        for (int t = 0; t < positions[g]; ++t) {
            const auto &step = search.steps[t * count + g];
            const auto &action = step.action;
            require(action.started && action.nextOrdinal == packet.lanes[g].ordinal + t + 1 &&
                        std::isfinite(action.value) && std::isfinite(action.logp) &&
                        (action.moved == 0 || action.moved == 1) &&
                        (step.leaves == 0 || step.leaves == packet.budgets[g]) &&
                        step.buttons == step.leaves + step.draws + step.forced &&
                        (step.outcome == int(sts::Outcome::UNDECIDED) || t + 1 == positions[g]),
                    "invalid archived combat decision");
            ++actions;
            moves += action.moved;
            concurrent += action.otherWork > 0;
            searched += step.leaves > 0;
            transitions += step.firstMoves;
            allocations += step.leaves;
            readyEarly += step.published > 1;
            crossStep += step.whileFirstOpen;
        }
    }
    Word digest = 14695981039346656037ull;
    for (int i : indices) {
        const bool hasSearch = counts[i] > 0;
        const int wanted = hasSearch ? packet.budgets[i] : 0;
        require(received[i] <= wanted && (rootReady[i] > 0) == (wanted > 0 && received[i] == wanted),
                "search root readiness differs from its own budget");
        auto firstVisit = visits.begin() + i * sts::train::studentButtons;
        require(std::accumulate(firstVisit, firstVisit + sts::train::studentButtons, 0) ==
                    (rootReady[i] ? wanted : 0), "public visits do not cover completed root");
        for (int j = 0; j < budget; ++j) {
            const bool assigned = hasSearch && j < packet.budgets[i];
            require(published[i * budget + j] == int(assigned), "unexpected search page ownership");
            if (!assigned)
                continue;
            const auto out = outputs[i * budget + j];
            require(out.moved == 0 || out.moved == 1, "invalid transition flag");
            for (auto value : {out.executed, unsigned(out.prefix), unsigned(out.moved)})
                digest = (digest ^ value) * 1099511628211ull;
        }
    }
    require(search.buttons == allocations + search.draws + search.forced &&
                allocations == resolved - int(packet.anchors.size()) + search.cutoffs + search.losses,
            "search decisions or outcomes do not account for every allocated leaf");
    require(search.scoredCuts == search.cutoffs && search.policies == actions,
            "leaf value count disagrees with search outcomes");
    std::cout << "online_teacher_exits=" << search.scoredExits
              << " valued_losses=" << search.losses << " valued_cutoffs=" << search.scoredCuts
              << " teacher_real_policies=" << search.policies
              << " ready_search_roots=" << searched << " ready_with_other_work=" << readyEarly;
#ifdef STS_VERIFY_MODEL
    std::cout << " online_cached_full_max_abs=" << search.maxExitError << " live_cached_full_max_abs=" << search.maxPolicyError;
#endif
    std::cout << '\n';
    const auto actual = readback<RealReceipt>(receipts, count);
    const auto cursors = readback<sts::rollout::Decision>(lanes, count);
    std::vector<int> advanced;
    for (int g = 0; g < count; ++g) {
        const auto &r = actual[g];
        require(r.started && r.nextOrdinal == packet.lanes[g].ordinal + positions[g] &&
                    r.nextOrdinal == cursors[g].ordinal && (r.moved == 0 || r.moved == 1) &&
                    std::isfinite(r.value) && std::isfinite(r.logp),
                "missing teacher policy or real action");
        advanced.push_back(g);
    }
    if (advancedFile) {
        require(!advanced.empty(), "no advanced game boundary to save");
        Roots saved;
        saved.rank = packet.rank;
        saved.round = packet.round;
        saved.slots = packet.slots;
        const auto prefixes = readback<int>(prefix, count);
        auto header = readback<int>(headers, count * 5);
        for (int g : advanced) {
            const auto &source = packet.rooms.at(packet.games[g]);
            auto wordsAt = boundaryWords + std::size_t(g) * Roots::maxWords * sizeof(Word);
            if (!header[5 * g]) {
                auto which = mem.upload(std::vector<int>{g});
                auto outHeader = headers + 5 * g * sizeof(int);
                live.run("live_export_battles", 1, 1, states, which, wordsAt, outHeader, 1);
                auto result = readback<int>(outHeader, 5);
                std::copy(result.begin(), result.end(), header.begin() + 5 * g);
            }
            require(header[5*g] > 0 && header[5*g] <= Roots::maxWords && header[5*g+4],
                    "unrepresentable real game boundary");
            saved.captureDevice(source.slot, source.room, prefixes[g], source.budget, cursors[g], source.cursor,
                                readback<Word>(wordsAt, header[5*g]));
        }
        std::ofstream file(advancedFile, std::ios::binary);
        saved.write(file);
        file.close();
        require(bool(file), "could not write advanced game boundaries");
    }
    std::cout << "real_actions=" << actions << " real_transitions=" << moves
              << " advanced_with_other_work=" << concurrent
              << " steps_completed_before_all_first=" << crossStep << '\n';
#ifdef STS_VERIFY_MODEL
    if (horizon > 1) {
        const auto history = readback<float>(reinterpret_cast<CUdeviceptr>(window.behavior), traceColumns);
        const auto means = readback<float>(reinterpret_cast<CUdeviceptr>(window.means), traceColumns);
        const auto visits = readback<int>(reinterpret_cast<CUdeviceptr>(window.visits), traceColumns);
        for (int g : indices) {
            auto cursor = packet.lanes[g];
            for (int t = 0; t < positions[g]; ++t, ++cursor.ordinal) {
                const int row = t * count + g;
                const auto &step = search.steps[row];
                const auto start = row * sts::train::studentButtons;
                const auto *p = history.data() + start;
                double total = 0;
                int covered = 0;
                for (int i = 0; i < sts::train::studentButtons; ++i) {
                    total += std::exp(double(p[i]));
                    const auto n = visits[start + i];
                    require(n >= 0 && std::isfinite(means[start + i]) && (n || means[start + i] == 0),
                            "invalid stored search mean");
                    covered += n;
                }
                require(std::abs(total - 1.) < 1e-5 && covered == step.leaves, "invalid stored combat policy");
                const auto ticket = sts::rollout::ticket(cursor, sts::rollout::Draw::RealAction);
                const auto threshold = double(ticket >> 11) * 0x1.0p-53 * total;
                int id = 0;
                double sum = std::exp(double(p[id]));
                while (sum <= threshold && id + 1 < sts::train::studentButtons)
                    sum += std::exp(double(p[++id]));
                require(step.action.button == id && step.action.logp == p[id], "stale combat decision");
            }
        }
        std::cout << "verified_window_policies=" << actions << '\n';
    }
    if (handoffFile && horizon == 1) {
        const auto logp = readback<float>(reinterpret_cast<CUdeviceptr>(scores.behavior), columns);
        int multiWhileSearching = 0;
        for (int g = 0; g < count; ++g) {
            const auto *p = logp.data() + g * sts::train::studentButtons;
            const auto &receipt = actual[g];
            if (packet.games[g] == 8)
                require(!counts[g] && !rootReady[g] &&
                            std::count_if(p,p+sts::train::studentButtons,[](float lp){return std::isfinite(lp);})>1,
                        "Runic Dome must take a multi-choice policy action with zero search visits");
            double total = 0;
            for (int i=0; i<sts::train::studentButtons; ++i) total += std::exp(double(p[i]));
            require(std::abs(total - 1.) < 1e-5, "saved behavior distribution is not normalized");
            const auto random = sts::rollout::ticket(packet.lanes[g],sts::rollout::Draw::RealAction);
            const auto threshold = double(random >> 11) * 0x1.0p-53 * total;
            int selected = 0;
            double sum = std::exp(double(p[0]));
            while (sum <= threshold && selected+1 < sts::train::studentButtons)
                sum += std::exp(double(p[++selected]));
            require(receipt.button == selected && receipt.logp == p[selected],
                    "device action or saved behavior log-prob differs from original ticket");
            multiWhileSearching += counts[g] && receipt.otherWork>0;
        }
        require(multiWhileSearching>0, "multi-choice teacher waited for the entire packet");
        std::cout << "independent_ticket_checks=" << count << " searched_actions_with_other_work="
                  << multiWhileSearching << '\n';
        require(searched == 3 && search.losses > 0 && search.cutoffs==2 &&
                    std::count_if(rootReady.begin(), rootReady.end(), [](int n) { return n > 1; }) >= 1,
                "fixture did not publish a scored root while another game had outstanding work");
        const auto means = readback<float>(reinterpret_cast<CUdeviceptr>(scores.means), columns);
        const auto values = readback<float>(reinterpret_cast<CUdeviceptr>(scores.values), leaves);
        const auto ids = readback<int>(reinterpret_cast<CUdeviceptr>(scores.publicOrder), columns);
        for (int g = 0; g < count; ++g) {
            if (!counts[g]) continue;
            const int offset = g * sts::train::studentButtons;
            int choices = std::count_if(visits.begin() + offset, visits.begin() + offset + sts::train::studentButtons,
                                        [](int n) { return n > 0; });
            for (int a = 0; a < choices; ++a) {
                double sum = 0;
                int n = 0;
                for (int leaf = a; leaf < packet.budgets[g]; leaf += choices) {
                    sum += values[g * budget + leaf];
                    ++n;
                }
                const int column = offset + ids[offset + a];
                require(visits.at(column) == n && means.at(column) == float(sum / n),
                        "public action mean disagrees with the ordered CPU sum");
            }
        }
        require(search.draws > 0 && search.forced > 0 && search.transitions > transitions,
                "fixture did not exercise student choices and forced successors");
        const auto forced=std::find(packet.games.begin(),packet.games.end(),5)-packet.games.begin();
        require(actions == count && moves >= 1 && concurrent >= 1 && forced<count && actual[forced].otherWork>0 &&
                    readback<int>(headers, count*5)[forced*5+3] == int(sts::Outcome::PLAYER_VICTORY),
                "forced real game waited for the multi-choice search or failed to win");
        const auto original=mem.allocate(layout[2], false), fresh=mem.allocate(sizeof(int));
        live.run("rollout_restore_battles",1,1,original,fresh,words,lengths,1);
        checkCurrentHandoff(live, original, packet, handoffFile);
        live.run("rollout_destroy_battles",1,1,original,fresh,1);
    }
#endif
    live.run("rollout_destroy_battles", (leaves + 7) / 8, 8, storage, leases, int(leaves));
    live.run("rollout_destroy_battles", (count + 7) / 8, 8, states, made, count);
    check(cuCtxSynchronize(), "retire battle packet");
    std::cout << "rank=" << cp.rank << " round=" << cp.round << " battles=" << count
              << " search_roots=" << searched << " upper=" << packet.upper()
              << " exits=" << packet.anchors.size() << " branch_buttons=" << allocations
              << " first_transitions=" << transitions << " search_buttons=" << search.buttons
              << " search_transitions=" << search.transitions << " student_draws=" << search.draws
              << " forced=" << search.forced << " depth_cuts=" << search.cutoffs
              << " search_losses=" << search.losses << " last_first_action_digest=" << std::hex << digest
              << " last_leaf_digest=" << search.digest
              << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        const char *handoffFile = nullptr;
        const char *advancedFile = nullptr;
        require(argc >= 4 && (argc - 4) % 2 == 0,
                "expected model.pt current-state.stsbat live.cubin [--combat-steps N] [--save-advanced FILE]");
        // The native sampler owns successive combat decisions until this run's
        // horizon or a room boundary. A one-decision export uses the same path.
        int horizon = 768;
        for (int i = 4; i < argc; i += 2) {
            const std::string flag(argv[i]);
            if (flag == "--save-advanced")
                advancedFile = argv[i + 1];
            else if (flag == "--combat-steps") {
                std::size_t end;
                horizon = std::stoi(argv[i + 1], &end);
                require(end == std::strlen(argv[i + 1]) && horizon > 0, "invalid combat step limit");
            }
#ifdef STS_VERIFY_MODEL
            else if (flag == "--save-test-boundary")
                handoffFile = argv[i + 1];
#endif
            else throw std::runtime_error("unknown option: " + flag);
        }
        require(!handoffFile || horizon == 1, "single-step handoff fixture requires one combat step");
        std::ifstream snapshot(argv[2], std::ios::binary);
        require(bool(snapshot), "cannot open current-state snapshot");
        auto packet = Roots::read(snapshot);
        const auto checkpoint = sts::train::Checkpoint::readModel(argv[1]);
        require(checkpoint.rank == packet.rank && checkpoint.round == packet.round,
                "model and snapshot rank or round differ");
        const int cap =
            packet.budgets.empty() ? 0 : *std::max_element(packet.budgets.begin(), packet.budgets.end());
        for (std::size_t i = 0; i < packet.anchors.size(); ++i) {
            packet.anchors[i].owner = int(packet.games.size() + i);
            packet.anchors[i].leaf = int(packet.games.size()) * cap + int(i);
        }
        check(cuInit(0), "CUDA init");
        CUdevice device;
        CUcontext context;
        check(cuDeviceGet(&device, 0), "GPU");
        check(cuDevicePrimaryCtxRetain(&context, device), "GPU context");
        check(cuCtxSetCurrent(context), "select context");
        check(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 65536), "rule stack");
        check(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 512ull << 20), "device heap");
        {
            Module live(argv[3]);
            execute(checkpoint, packet, live, handoffFile, advancedFile, horizon);
        }
        check(cuDevicePrimaryCtxRelease(device), "release context");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
