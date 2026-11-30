// Import the actual rank and open searches at its live combat decisions.
#include "combat_snapshot.h"
#include "rollout/policy_packet.h"
#include "combat_teacher.h"
#include "training/battle_entrance.h"
#include "exit_memo_storage.h"
#include "run_boundary.h"
#include "rollout_driver.h"
#include "student_graph.h"
#include "packed_student.h"
#include "rollout_file.h"
#include "checkpoint_digest.h"
#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>
#ifdef STS_VERIFY_MODEL
#include "sim/search/Action.h"
#endif

namespace {
const auto started = std::chrono::steady_clock::now();
using Word = unsigned long long;
constexpr int maxWords = 8192;

using namespace sts::train::driver;
using Roots = sts::train::CombatSnapshot;
int leafStride(const sts::train::Checkpoint &checkpoint, const Roots &packet) {
    int stride = std::max(checkpoint.normalBudget, checkpoint.bossBudget);
    for (int budget : packet.budgets)
        stride = std::max(stride, budget);
    require(stride > 0, "empty search budget");
    return stride;
}
#include "resident_rooms.inc"
#include "student_search.inc"
#ifdef STS_VERIFY_MODEL
#include "../tests/current_gpu_boundary.h"
#endif
void scorePublished(sts::train::CombatTeacher &model, CUdeviceptr published, int rows, int slots,
                    const Module &live, sts::train::RoomFlow flow, int first) {
#ifdef STS_VERIFY_MODEL
    auto options = at::TensorOptions().device(at::Device(at::kCUDA, 0));
    auto leafValues = at::full({slots}, NAN, options.dtype(at::kFloat));
    double maxError = 0;
#endif
    static_assert(offsetof(sts::train::ExitRow, leaf) == sizeof(int));
    for (int start = 0; start < rows; start += 128) {
        const int n = std::min(128, rows - start);
        auto *batch = reinterpret_cast<sts::train::ExitRow *>(published) + start;
        auto score = model.scoreExits(batch, n);
        live.run("rollout_release_saved_anchors", (n + 31) / 32, 32, flow, first + start,
                 reinterpret_cast<CUdeviceptr>(score.data_ptr()), n);
#ifdef STS_VERIFY_MODEL
        auto ids =
            at::from_blob(batch, {n, std::int64_t(sizeof(*batch) / sizeof(int))}, options.dtype(at::kInt))
                .select(1, 1)
                .to(at::kLong);
        leafValues.index_copy_(0, ids, score);
        auto full = model.scoreExits(batch, n, true);
        maxError = std::max(maxError, (score - full).abs().max().item<double>());
        require(at::isfinite(full).all().item<bool>() && maxError < 0.0001,
                "cached teacher differs from full sequence");
#endif
    }
#ifdef STS_VERIFY_MODEL
    require(leafValues.isfinite().sum().item<int>() == rows, "exit leaf value missing or duplicate");
#endif
    std::cout << "teacher_exit_values=" << rows << " prefix_rows=" << model.roots.present.size(0)
              << " prefix_width=" << model.roots.present.size(1)
              << " student_kv_banks=" << model.roots.student.size();
#ifdef STS_VERIFY_MODEL
    std::cout << " cached_full_max_abs=" << maxError;
#endif
    std::cout << '\n';
}
void restoreExits(Arena &mem, const Module &module, const Roots &packet, CUdeviceptr states, CUdeviceptr made,
                  int leafBase, CUdeviceptr output, sts::train::RoomFlow flow, CUdeviceptr data, CUdeviceptr origins) {
    auto slots = packet.anchorGames;
    slots.insert(slots.end(), packet.lossGames.begin(), packet.lossGames.end());
    const int n = int(slots.size());
    if (!n)
        return;
    std::vector<Word> words(std::size_t(n) * Roots::maxWords);
    std::vector<int> lengths;
    std::vector<sts::rollout::Decision> cursors;
    std::vector<sts::train::RunInventory> inventory;
    for (int i = 0; i < n; ++i) {
        const auto &state = packet.rooms.at(slots[i]).battleWords;
        lengths.push_back(int(state.size()));
        cursors.push_back(packet.rooms.at(slots[i]).lane);
        std::copy(state.begin(), state.end(), words.begin() + std::size_t(i) * Roots::maxWords);
        if (i < int(packet.anchorContexts.size()))
            inventory.push_back(packet.anchorContexts[i].inventory);
    }
    const auto saved = mem.upload(words), sizes = mem.upload(lengths);
    const auto items = inventory.empty() ? CUdeviceptr{} : mem.upload(inventory);
    module.run("rollout_restore_exits", (n + 7) / 8, 8, states, made, saved, sizes, items, output,
               int(packet.games.size()), leafBase, n, flow, mem.upload(cursors), data, origins);
#ifdef STS_VERIFY_MODEL
    if (packet.anchors.empty())
        return;
    auto actual = readback<sts::train::ExitRow>(output, packet.anchors.size());
    for (int i = 0; i < int(actual.size()); ++i) {
        const auto &wanted = packet.anchors[i];
        require(actual[i].owner == wanted.owner && actual[i].leaf == wanted.leaf &&
                    std::memcmp(&actual[i], &wanted, sizeof(wanted)) == 0,
                "GPU boundary resources differ from saved room");
    }
#endif
}
void execute(const sts::train::Checkpoint &cp, const Roots &packet, const Module &live,
             const Module &roomModule, const char *handoffFile, const char *advancedFile,
             const char *trajectoryFile, int horizon, const RolloutTune &tune) {
    Arena mem;
    c10::InferenceMode inference;
    auto contexts = packet.contexts;
    contexts.insert(contexts.end(), packet.anchorContexts.begin(), packet.anchorContexts.end());
    const int initial = int(packet.lengths.size());
    ResidentRooms rooms(mem, roomModule, packet, horizon);
    const int count = rooms.size();
    std::vector<sts::train::EpisodeClock> clocks(count);
    for (int g = 0; g < count; ++g) {
        const int slot = rooms.slots[g];
        const auto &state = packet.rooms.at(slot);
        std::pair<int, int> clock{state.elapsed, state.episodeLimit};
        if (clock.first < 0 && std::size_t(slot) < cp.episodeClocks.size())
            clock = cp.episodeClocks[slot];
        require(!trajectoryFile || clock.first >= 0, "full trajectory requires a saved episode clock");
        if (clock.first >= 0)
            clocks[g] = {clock.first, clock.second};
    }
    rooms.flow.clock = reinterpret_cast<sts::train::EpisodeClock *>(mem.upload(clocks));
    Roots saved;
    saved.rank = packet.rank;
    saved.round = packet.round;
    saved.slots = packet.slots;
    auto abi = mem.allocate(8 * sizeof(int));
    live.run("rollout_successor_layout", 1, 1, abi);
    auto layout = readback<int>(abi, 8);
    require(layout[0] > 0 && layout[1] == sizeof(int) && layout[2] > 0 &&
                layout[3] == sizeof(sts::train::RunInventory) && layout[4] == sizeof(sts::train::ExitRow) &&
                layout[5] == sizeof(sts::train::RoomResult) && layout[6] == sizeof(sts::train::RoomNotice) &&
                layout[7] == sizeof(sts::train::RoomFlow),
            "incompatible battle kernels");
    require(count > 0, "empty rollout");
    const int budget = leafStride(cp, packet);
    const auto samples = std::size_t(count) * horizon;
    const auto maxIndex = std::size_t(std::numeric_limits<int>::max());
    require(samples <= maxIndex / sts::train::studentButtons &&
                samples * budget <= maxIndex - packet.anchors.size(),
            "combat window exceeds device indices");
    live.run("rollout_battle_storage_layout", 1, 1, abi);
    const auto parts = readback<int>(abi, 2);
    require(parts[0] > 0 && parts[1] > 0, "invalid native battle storage sizes");
    std::cout << "battle_context_bytes=" << layout[2] << " branch_data_bytes=" << parts[0]
              << " origin_bytes=" << parts[1] << '\n';
    const auto rootData = mem.allocate(std::size_t(count) * parts[0], false);
    const auto origins = mem.allocate(std::size_t(count) * parts[1], false);
    const auto states = mem.allocate(std::size_t(count) * layout[2], false);
    const auto made = mem.allocate(count * sizeof(int));
    const auto words = initial ? mem.upload(packet.words) : CUdeviceptr{},
               lengths = initial ? mem.upload(packet.lengths) : CUdeviceptr{};
    auto allLanes = packet.lanes;
    for (int i = initial; i < count; ++i)
        allLanes.push_back(packet.rooms.at(rooms.slots[i]).lane);
    const auto lanes = mem.upload(allLanes);
    auto initialPrefix = packet.prefixes, initialBudget = packet.budgets;
    initialPrefix.resize(count);
    initialBudget.resize(count);
    const auto prefix = mem.upload(initialPrefix), budgets = mem.upload(initialBudget);
    using sts::train::RealReceipt;
    const auto receipts = mem.allocate(count * sizeof(RealReceipt));
    const auto boundaryWords = mem.allocate(std::size_t(count) * Roots::maxWords * sizeof(Word), false);
    const auto headers = mem.allocate(count * 5 * sizeof(int));
    auto ints = [&](std::size_t n) { return reinterpret_cast<int *>(mem.allocate(n * sizeof(int))); };
    auto floats = [&](std::size_t n) { return reinterpret_cast<float *>(mem.allocate(n * sizeof(float))); };
    auto epochs = [&](int n) { return reinterpret_cast<Word *>(mem.allocate(n * sizeof(Word))); };
    const auto traceColumns = samples * sts::train::studentButtons;
#ifdef STS_VERIFY_MODEL
    auto *history = floats(traceColumns);
    auto *visitHistory = ints(traceColumns);
#else
    auto *history = trajectoryFile ? floats(traceColumns) : nullptr;
    int *visitHistory = nullptr;
#endif
    using sts::train::CombatStep;
    const sts::train::CombatWindow window{
        count,
        horizon,
        int(packet.anchors.size()),
        ints(count),
        ints(1),
        epochs(1),
        epochs(1),
        ints(count),
        ints(count),
        reinterpret_cast<CombatStep *>(mem.allocate(samples * sizeof(CombatStep))),
        history,
        visitHistory};
    const sts::train::RealWork real{reinterpret_cast<Word *>(mem.allocate(sizeof(Word))),
                                    reinterpret_cast<int *>(mem.allocate(count * sizeof(int), false)),
                                    reinterpret_cast<RealReceipt *>(receipts),
                                    reinterpret_cast<Word *>(boundaryWords),
                                    reinterpret_cast<int *>(headers),
                                    window,
                                    rooms.flow};
    const auto order = mem.allocate(std::size_t(count) * layout[0]);
    const auto worlds = mem.allocate(count * sizeof(int));
    const auto leaves = std::size_t(count) * budget;
    std::unique_ptr<sts::train::RolloutFile> archive;
    sts::train::DeviceTrajectory bank{};
    if (trajectoryFile) {
        archive = std::make_unique<sts::train::RolloutFile>(trajectoryFile, rooms.slots, horizon, cp.rank,
                                                            cp.round, sha256(cp.archiveBytes()), cp.normalBudget,
                                                            cp.bossBudget);
        const std::size_t rows = samples + count;
        bank = {reinterpret_cast<sts::train::Observation *>(mem.allocate(rows * sizeof(sts::train::Observation))),
                reinterpret_cast<sts::train::UpperRow *>(mem.allocate(count * sizeof(sts::train::UpperRow), false)),
                ints(rows), ints(1), reinterpret_cast<const int *>(mem.upload(archive->ownerColumns())), count, horizon};
    }
    std::size_t available{}, totalMemory{};
    check(cuMemGetInfo(&available, &totalMemory), "available search memory");
    const auto desired = std::max<std::size_t>(budget, std::size_t(count) * cp.normalBudget);
    const auto studentAbi = mem.allocate(13 * sizeof(int));
    live.run("rollout_student_layout", 1, 1, studentAbi);
    const auto studentLayout = readback<int>(studentAbi, 13);
    require(studentLayout[10] > 0 && studentLayout[11] > 0, "missing student page layout");
    const auto bytesPerPage = std::size_t(layout[2]) + parts[0] + studentLayout[10] + studentLayout[11];
    int physicalPages = int(std::min({leaves, desired, available / 3 / bytesPerPage}));
    if (tune.maxPages > 0)
        physicalPages = std::min(physicalPages, tune.maxPages);
    require(physicalPages > 0, "insufficient memory for a search battle");
    const auto storage = mem.allocate(std::size_t(physicalPages) * layout[2], false);
    const auto branchData = mem.allocate(std::size_t(physicalPages) * parts[0], false);
    const auto leases = mem.allocate(leaves * sizeof(int));
    const auto played = mem.allocate(leaves * sizeof(int));
    constexpr int shards = 16;
    const auto remaining = mem.upload(std::vector<int>{count});
    const int capacity = int(leaves + packet.anchors.size() + count);
    const std::size_t columns = std::size_t(count) * sts::train::studentButtons;
    const sts::train::ScoreWork scores{
        epochs(shards), epochs(1),       ints(capacity), ints(count),
        ints(count),    ints(columns),   ints(columns),  ints(count),
        floats(leaves), floats(columns), epochs(1),      epochs(1),
        ints(count),    ints(leaves),    ints(count),
        reinterpret_cast<unsigned *>(mem.allocate(leaves * sizeof(unsigned), false)),
        reinterpret_cast<sts::train::RootRaceState *>(mem.allocate(std::size_t(count) * sizeof(sts::train::RootRaceState)))};
    auto inventories = packet.inventories;
    for (const auto &ctx : packet.anchorContexts)
        inventories.push_back(ctx.inventory);
    inventories.resize(count);
    const auto inventory = mem.upload(inventories);
    const auto exits = mem.allocate(std::size_t(capacity) * sizeof(sts::train::ExitRow));
    const auto exitCount = mem.upload(std::vector<int>{int(packet.anchors.size())});
    restoreExits(mem, live, packet, states + std::size_t(initial) * layout[2], made + initial * sizeof(int),
                 int(leaves), exits, rooms.flow, rootData + std::size_t(initial) * parts[0], origins + std::size_t(initial) * parts[1]);

    if (initial)
        live.run("rollout_restore_battles", (initial + 7) / 8, 8, states, made, words, lengths, initial, rootData, origins);
    sts::train::CombatTeacher model(cp, contexts, at::Device(at::kCUDA, 0));
    const int anchors = int(packet.anchors.size());
    if (anchors) {
        scorePublished(model, exits, anchors, capacity, live, rooms.flow, initial);
    }
    const auto searchStart = std::chrono::steady_clock::now();
    const auto search =
        runStudentSearch(mem, live, model, packet, count, budget, shards, lanes, states, prefix, budgets, order,
                         worlds, storage, leases, played, remaining, inventory, exits, exitCount,
                         real, scores, rooms, made, cp, bank, physicalPages, studentLayout, rootData, origins, branchData, tune);
    const double searchSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - searchStart).count();
    const int resolved = readback<int>(exitCount, 1)[0];
    const auto cursors = readback<sts::rollout::Decision>(lanes, count);
    const auto upper = readback<sts::train::UpperLane>(search.upperLanes, count);
    const auto lastBudget = readback<int>(budgets, count);
    const auto prefixes = readback<int>(prefix, count);
    if (archive) {
        const int received = readback<int>(reinterpret_cast<CUdeviceptr>(bank.arrivals), 1)[0];
        archive->receiveObservations(received, [&](void *destination, std::size_t bytes) {
            check(cuMemcpyDtoH(destination, reinterpret_cast<CUdeviceptr>(bank.observations), bytes),
                  "deliver completed observation window");
        });
    }
    int searched = 0, actions = 0, moves = 0, concurrent = 0, upperActions = 0, upperMoves = 0,
        anchorActions = 0;
    long long allocations = 0, transitions = 0;
    Word digest = 14695981039346656037ull;
    require(readback<int>(remaining, 1)[0] == 0, "unfinished rollout work");
    require(readback<int>(reinterpret_cast<CUdeviceptr>(window.initialPending), 1)[0] == 0,
            "missing initial actions");
    for (int g = 0; g < count; ++g) {
        const auto first = allLanes[g];
        for (int step = 0; step < horizon; ++step) {
            const auto index = std::size_t(step) * count + g;
            const auto &combat = search.steps[index];
            const auto &room = search.rooms[index];
            require(bool(combat.action.started) != (room.phase != 0),
                    "missing or duplicate trajectory decision");
            int action;
            if (combat.action.started) {
                const auto &r = combat.action;
                require(r.nextOrdinal == first.ordinal + step + 1 && (combat.receipts & 1u) && std::isfinite(combat.value) &&
                            std::isfinite(combat.logp) &&
                            combat.buttons == combat.leaves + combat.draws + combat.forced,
                        "invalid combat decision");
                action = r.button;
                ++actions;
                moves += r.moved;
                concurrent += r.otherWork > 0;
                searched += combat.leaves > 0;
                allocations += combat.leaves;
                transitions += combat.firstMoves;
            } else {
                require(room.owner == g && room.decision.lane_key == first.lane_key &&
                            room.decision.ordinal == first.ordinal + step && std::isfinite(room.value) &&
                            std::isfinite(room.logp),
                        "invalid room decision");
                action = room.action;
                if (room.phase == 1)
                    ++anchorActions;
                else {
                    ++upperActions;
                    upperMoves += room.transition;
                }
            }
            digest = (digest ^ unsigned(action)) * 1099511628211ull;
        }
        const bool combat = upper[g].state == sts::train::InBattle;
        require(combat || upper[g].state == sts::train::WindowDone, "owner still has outstanding room work");
        const auto last = combat ? cursors[g] : upper[g].decision;
        require(last.ordinal == first.ordinal + horizon, "game did not finish its own decision window");
    }
    require(search.buttons == allocations + search.draws + search.forced &&
                allocations == resolved - anchors + search.cutoffs + search.losses,
            "missing search leaf");
    require(search.scoredCuts == search.cutoffs && search.policies == actions &&
                search.scoredExits + anchors == resolved - anchors + anchorActions,
            "missing teacher result");
    std::vector<unsigned char> starts(count);
    for (int g = 0; g < count; ++g) {
        const int slot = rooms.slots[g];
        const auto &saved = packet.rooms.at(slot);
        if (saved.episodeStart >= 0)
            starts[g] = saved.episodeStart;
        else if (saved.room.outcome != sts::GameOutcome::UNDECIDED || saved.room.act > 3 ||
                 std::find(packet.lossGames.begin(), packet.lossGames.end(), slot) != packet.lossGames.end())
            starts[g] = 1;
        else if (std::size_t(slot) < cp.starts.size())
            starts[g] = cp.starts[slot];
        else
            require(!archive, "boundary and checkpoint both omit episode start");
    }
    const int blockSteps = std::max(1, int((4u << 20) / (columns * sizeof(float))));
    std::vector<float> behavior;
    int epWins = 0, epLosses = 0, epTruncs = 0;
    long long epFloorSum = 0, epActSum = 0;
    double totalEnvReward = 0.0;
    std::vector<int> curFloor(count, 0), curAct(count, 1);
    for (int g = 0; g < count; ++g) {
        const auto &r = packet.rooms.at(rooms.slots[g]).room;
        curFloor[g] = r.floorNum;
        curAct[g] = r.act;
    }
    for (int step = 0; step < horizon; ++step) {
        if (archive && step % blockSteps == 0) {
            const auto base =
                reinterpret_cast<CUdeviceptr>(window.behavior) + std::size_t(step) * columns * sizeof(float);
            behavior = readback<float>(base, columns * std::min(blockSteps, horizon - step));
        }
        for (int g = 0; g < count; ++g) {
            auto index = std::size_t(step) * count + g;
            const auto &combat = search.steps[index];
            const auto &room = search.rooms[index];
            const auto limit = search.timeLimits[index];
            const bool endedNaturally =
                room.phase ? room.outcome != int(sts::GameOutcome::UNDECIDED) || room.newAct > 3
                           : combat.outcome == int(sts::Outcome::PLAYER_LOSS);
            const bool end = endedNaturally || limit.truncated;
            double stepReward = 0.0;
            if (room.phase) {
                curFloor[g] = room.newFloor;
                curAct[g] = room.newAct;
                stepReward = .002 * std::max(0, room.newFloor - room.floor);
                if (room.act <= 1 && room.newAct > 1)
                    stepReward += .1;
                if (room.act <= 2 && room.newAct > 2)
                    stepReward += .2;
                if (end && (room.outcome == int(sts::GameOutcome::PLAYER_VICTORY) || room.newAct > 3))
                    stepReward += 1.;
                totalEnvReward += stepReward;
            }
            if (endedNaturally) {
                const bool won = room.phase && (room.outcome == int(sts::GameOutcome::PLAYER_VICTORY) || room.newAct > 3);
                if (won) ++epWins;
                else ++epLosses;
                epFloorSum += curFloor[g];
                epActSum += curAct[g];
            } else if (limit.truncated) {
                ++epTruncs;
                epFloorSum += curFloor[g];
                epActSum += curAct[g];
            }
            if (end) {
                curFloor[g] = 0;
                curAct[g] = 1;
            }
            if (archive) {
                sts::train::TrainingTarget target{};
                target.starts = starts[g];
                target.actions = room.phase ? room.action : combat.action.button;
                target.logp = room.phase ? room.logp : combat.logp;
                target.values = room.phase ? room.value : combat.value;
                target.ending = endedNaturally
                                    ? (room.phase && (room.outcome == int(sts::GameOutcome::PLAYER_VICTORY) ||
                                                      room.newAct > 3)
                                           ? 1
                                           : 2)
                                    : (limit.truncated ? 3 : 0);
                if (room.phase) {
                    target.endAct = room.newAct;
                    target.endFloor = room.newFloor;
                    target.environmentReward = stepReward;
                    target.rewards = float(stepReward);
                }
                target.rewards += limit.bootstrap;
                if (room.phase == 1) {
                    std::fill_n(target.behavior, 198, -std::numeric_limits<float>::infinity());
                    target.behavior[0] = 0.f;
                } else
                    std::copy_n(behavior.data() + (step % blockSteps) * columns + g * 198, 198,
                                target.behavior);
                require(target.actions >= 0 && target.actions < 198 &&
                            target.logp == target.behavior[target.actions],
                        "training action and behavior disagree");
                archive->outcome(step, g, target);
            }
            starts[g] = end;
        }
    }
    if (advancedFile || archive) {
        const auto finalClocks =
            readback<sts::train::EpisodeClock>(reinterpret_cast<CUdeviceptr>(rooms.flow.clock), count);
        std::vector<int> battles;
        for (int g = 0; g < count; ++g)
            if (upper[g].state == sts::train::InBattle)
                battles.push_back(g);
        if (!battles.empty())
            live.run("live_export_battles", (int(battles.size()) + 7) / 8, 8, states, mem.upload(battles),
                     boundaryWords, headers, int(battles.size()));
        const auto h = readback<int>(headers, battles.size() * 5);
        std::vector<int> positions(count, -1);
        for (int i = 0; i < int(battles.size()); ++i)
            positions[battles[i]] = i;
        rooms.exportRooms([&](int g, const std::string &encoded) {
            std::istringstream stream(encoded, std::ios::binary);
            auto room = sts::train::readRoom(stream);
            require(stream.peek() == std::char_traits<char>::eof(), "trailing room output");
            const int i = positions[g], slot = rooms.slots[g];
            if (i < 0)
                saved.captureRoom(slot, room, upper[g].decision, upper[g].cursor);
            else {
                const int length = h[i * 5];
                require(length > 0 && length <= Roots::maxWords && h[i * 5 + 4], "invalid exported battle");
                saved.captureDevice(
                    slot, room, prefixes[g], lastBudget[g], cursors[g], upper[g].cursor,
                    readback<Word>(boundaryWords + std::size_t(i) * Roots::maxWords * sizeof(Word), length));
            }
            saved.rooms.at(slot).episodeStart = starts[g];
            saved.rooms.at(slot).elapsed = finalClocks[g].elapsed;
            saved.rooms.at(slot).episodeLimit = finalClocks[g].limit;
        });
        if (advancedFile)
            writeAdvanced(saved, advancedFile);
        if (archive) {
            saved.round = cp.round + 1;
            writeAdvanced(saved, archive->nextBoundary().string().c_str());
        }
    }
    std::cout << "real_actions=" << samples << " real_combat_actions=" << actions
              << " upper_actions=" << upperActions << " real_anchor_actions=" << anchorActions
              << " real_transitions=" << moves + upperMoves << " advanced_with_other_work=" << concurrent
              << '\n';
#ifdef STS_VERIFY_MODEL
    const auto archivedLogp = readback<float>(reinterpret_cast<CUdeviceptr>(window.behavior), traceColumns);
    const auto visits = readback<int>(reinterpret_cast<CUdeviceptr>(window.visits), traceColumns);
    for (std::size_t i = 0; i < samples; ++i) {
        if (search.rooms[i].phase == 1)
            continue;
        const int owner = int(i % count);
        auto cursor = allLanes[owner];
        cursor.ordinal += i / count;
        const float *p = archivedLogp.data() + i * sts::train::studentButtons;
        double total = 0;
        for (int a = 0; a < sts::train::studentButtons; ++a)
            total += std::exp(double(p[a]));
        require(std::abs(total - 1.) < 1e-5, "behavior distribution is not normalized");
        const auto ticket = sts::rollout::ticket(cursor, sts::rollout::Draw::RealAction);
        double threshold = double(ticket >> 11) * 0x1.0p-53 * total, sum = std::exp(double(p[0]));
        int selected = 0;
        while (sum <= threshold && selected + 1 < sts::train::studentButtons)
            sum += std::exp(double(p[++selected]));
        const auto &combat = search.steps[i];
        const auto &room = search.rooms[i];
        const int *begin = visits.data() + i * sts::train::studentButtons;
        require(std::accumulate(begin, begin + sts::train::studentButtons, 0) == combat.leaves,
                "invalid action visits");
        require(selected == (room.phase ? room.action : combat.action.button) &&
                    p[selected] == (room.phase ? room.logp : combat.logp),
                "ticket disagrees with stored action");
    }
    if (handoffFile) {
        require(initial > 0, "single combat handoff needs a live battle");
        const auto original = mem.allocate(layout[2], false), fresh = mem.allocate(sizeof(int));
        live.run("rollout_restore_battles", 1, 1, original, fresh, words, lengths, 1, mem.allocate(parts[0], false), mem.allocate(parts[1], false));
        checkCurrentHandoff(live, original, packet, handoffFile);
        live.run("rollout_destroy_battles", 1, 1, original, fresh, 1);
    }
    std::cout << "online_cached_full_max_abs=" << search.maxExitError
              << " live_cached_full_max_abs=" << search.maxPolicyError << '\n';
#endif
    live.run("rollout_destroy_battles", (count + 7) / 8, 8, states, made, count);
    rooms.release();
    check(cuCtxSynchronize(), "retire battle packet");
    const double totalSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    const int epTotal = epWins + epLosses + epTruncs;
    const double winRate = (epWins + epLosses) ? double(epWins) / double(epWins + epLosses) : 0.0;
    const double avgFloor = epTotal ? double(epFloorSum) / double(epTotal) : 0.0;
    const double avgLeaves = searched ? double(allocations) / double(searched) : 0.0;
    std::cout << "timing total_sec=" << totalSec << " search_sec=" << searchSec
              << " avg_leaves_per_root=" << avgLeaves
              << " episodes=" << epTotal << " wins=" << epWins << " losses=" << epLosses
              << " truncations=" << epTruncs << " win_rate=" << winRate
              << " avg_end_floor=" << avgFloor << " total_env_reward=" << totalEnvReward << '\n';
    if (archive)
        archive->finish(starts, totalSec,
                        samples, moves + upperMoves, searched, allocations, search.buttons, search.transitions,
                        physicalPages, search.draws, search.cutoffs, resolved - anchors);
    std::cout << "rank=" << cp.rank << " round=" << cp.round << " owners=" << count << " battles=" << initial
              << " search_pages=" << physicalPages << " search_roots=" << searched
              << " upper=" << packet.upper() << " exits=" << packet.anchors.size()
              << " branch_buttons=" << allocations << " first_transitions=" << transitions
              << " search_buttons=" << search.buttons << " search_transitions=" << search.transitions
              << " student_draws=" << search.draws << " forced=" << search.forced
              << " depth_cuts=" << search.cutoffs << " search_losses=" << search.losses
              << " last_first_action_digest=" << std::hex << digest << " last_leaf_digest=" << search.digest
              << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        const char *handoffFile = nullptr;
        const char *advancedFile = nullptr;
        const char *trajectoryFile = nullptr;
        require(argc >= 5 && (argc - 5) % 2 == 0,
                "expected model.pt current-state.stsbat live.cubin room.cubin [--steps N] [--save-advanced "
                "FILE] [--trajectory DIR] [--race-preset off|hq|balanced|fast]");
        int horizon = 768;
        RolloutTune tune{};
        auto applyRacePreset = [&](const std::string &name) {
            if (name == "off") {
                tune.race.enabled = 0;
            } else if (name == "hq") {
                tune.race.enabled = 1;
                tune.race.w0Normal = 6;
                tune.race.w0Boss = 10;
                tune.race.stepNormal = 256;
                tune.race.stepBoss = 1024;
                tune.race.maxWorldsNormal = 48;
                tune.race.maxWorldsBoss = 160;
                tune.race.maxSurvivorsWave1 = 0;
                tune.race.zElim = 2.0f;
                tune.race.elimMargin = 0.005f;
                tune.race.tieMargin = 0.005f;
            } else if (name == "balanced") {
                tune.race.enabled = 1;
                tune.race.w0Normal = 4;
                tune.race.w0Boss = 6;
                tune.race.stepNormal = 256;
                tune.race.stepBoss = 1024;
                tune.race.maxWorldsNormal = 32;
                tune.race.maxWorldsBoss = 96;
                tune.race.maxSurvivorsWave1 = 0;
                tune.race.zElim = 1.65f;
                tune.race.elimMargin = 0.008f;
                tune.race.tieMargin = 0.008f;
            } else if (name == "fast") {
                tune.race.enabled = 1;
                tune.race.w0Normal = 3;
                tune.race.w0Boss = 5;
                tune.race.stepNormal = 256;
                tune.race.stepBoss = 1024;
                tune.race.maxWorldsNormal = 24;
                tune.race.maxWorldsBoss = 80;
                tune.race.maxSurvivorsWave1 = 0;
                tune.race.zElim = 1.60f;
                tune.race.elimMargin = 0.008f;
                tune.race.tieMargin = 0.01f;
            } else {
                throw std::runtime_error("unknown race preset: " + name);
            }
        };
        auto parseInt = [](const char *s, int minVal, const char *err) {
            std::size_t end;
            int v = std::stoi(s, &end);
            require(end == std::strlen(s) && v >= minVal, err);
            return v;
        };
        auto parseFloat = [](const char *s, float minVal, const char *err) {
            std::size_t end;
            float v = std::stof(s, &end);
            require(end == std::strlen(s) && std::isfinite(v) && v >= minVal, err);
            return v;
        };
        for (int i = 5; i < argc; i += 2) {
            const std::string flag(argv[i]);
            const char *val = argv[i + 1];
            if (flag == "--save-advanced")
                advancedFile = val;
            else if (flag == "--trajectory")
                trajectoryFile = val;
            else if (flag == "--steps" || flag == "--combat-steps")
                horizon = parseInt(val, 1, "invalid combat step limit");
            else if (flag == "--effect-block-dim")
                tune.effectBlockDim = parseInt(val, 1, "invalid effect block dim");
            else if (flag == "--effect-blocks")
                tune.effectBlocks = parseInt(val, 0, "invalid effect blocks");
            else if (flag == "--action-block-dim")
                tune.actionBlockDim = parseInt(val, 1, "invalid action block dim");
            else if (flag == "--input-block-dim") {
                tune.inputBlockDim = parseInt(val, 32, "invalid input block dim");
                require(tune.inputBlockDim % 32 == 0, "input block dim must be a multiple of 32");
            } else if (flag == "--normal-block-dim") {
                tune.normalBlockDim = parseInt(val, 32, "invalid normal block dim");
                require(tune.normalBlockDim % 32 == 0, "normal block dim must be a multiple of 32");
            } else if (flag == "--decision-block-dim") {
                tune.decisionBlockDim = parseInt(val, 32, "invalid decision block dim");
                require(tune.decisionBlockDim % 32 == 0, "decision block dim must be a multiple of 32");
            } else if (flag == "--max-warp-blocks")
                tune.maxWarpBlocks = parseInt(val, 0, "invalid max warp blocks");
            else if (flag == "--max-pages")
                tune.maxPages = parseInt(val, 0, "invalid max pages");
            else if (flag == "--live-batch")
                tune.liveBatch = parseInt(val, 1, "invalid live batch");
            else if (flag == "--wave-limit")
                tune.waveLimit = parseInt(val, 1, "invalid wave limit");
            else if (flag == "--race-preset")
                applyRacePreset(val);
            else if (flag == "--race")
                tune.race.enabled = parseInt(val, 0, "invalid race flag");
            else if (flag == "--race-w0")
                tune.race.w0Normal = parseInt(val, 1, "invalid race w0");
            else if (flag == "--race-boss-w0")
                tune.race.w0Boss = parseInt(val, 1, "invalid race boss w0");
            else if (flag == "--race-step")
                tune.race.stepNormal = parseInt(val, 1, "invalid race step");
            else if (flag == "--race-boss-step")
                tune.race.stepBoss = parseInt(val, 1, "invalid race boss step");
            else if (flag == "--race-max-worlds")
                tune.race.maxWorldsNormal = parseInt(val, 1, "invalid race max worlds");
            else if (flag == "--race-boss-max-worlds")
                tune.race.maxWorldsBoss = parseInt(val, 1, "invalid race boss max worlds");
            else if (flag == "--race-halve")
                tune.race.maxSurvivorsWave1 = parseInt(val, 0, "invalid race halve");
            else if (flag == "--race-z")
                tune.race.zElim = parseFloat(val, 0.f, "invalid race z");
            else if (flag == "--race-elim")
                tune.race.elimMargin = parseFloat(val, 0.f, "invalid race elim margin");
            else if (flag == "--race-tie")
                tune.race.tieMargin = parseFloat(val, 0.f, "invalid race tie margin");
            else if (flag == "--max-depth")
                tune.race.maxDepth = parseInt(val, 1, "invalid max depth");
            else if (flag == "--max-turns")
                tune.race.maxTurns = parseInt(val, 0, "invalid max turns");
#ifdef STS_VERIFY_MODEL
            else if (flag == "--save-test-boundary")
                handoffFile = val;
#endif
            else
                throw std::runtime_error("unknown option: " + flag);
        }
        require(!handoffFile || horizon == 1, "single-step handoff fixture requires one combat step");
        std::ifstream snapshot(argv[2], std::ios::binary);
        require(bool(snapshot), "cannot open current-state snapshot");
        auto packet = Roots::read(snapshot);
        const auto checkpoint = sts::train::Checkpoint::readModel(argv[1]);
        if (!checkpoint.nativeBoundaryDigest.empty()) {
            snapshot.clear();
            snapshot.seekg(0);
            std::string bytes{std::istreambuf_iterator<char>(snapshot), std::istreambuf_iterator<char>()};
            require(sha256(bytes) == checkpoint.nativeBoundaryDigest,
                    "updated checkpoint and boundary do not match");
        }
        require(checkpoint.rank == packet.rank && checkpoint.round == packet.round,
                "model and snapshot rank or round differ");
        const int cap = leafStride(checkpoint, packet);
        const auto maxIndex = std::size_t(std::numeric_limits<int>::max());
        require(packet.rooms.size() <= (maxIndex - packet.anchors.size()) / (std::size_t(cap) + 1),
                "rollout exceeds device indices");
        for (std::size_t i = 0; i < packet.anchors.size(); ++i) {
            packet.anchors[i].owner = int(packet.games.size() + i);
            packet.anchors[i].leaf = int(packet.rooms.size()) * cap + int(i);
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
            Module live(argv[3]), rooms(argv[4]);
            execute(checkpoint, packet, live, rooms, handoffFile, advancedFile, trajectoryFile, horizon, tune);
        }
        check(cuDevicePrimaryCtxRelease(device), "release context");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
