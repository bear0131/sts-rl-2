// Import the actual rank and open searches at its live combat decisions.
#include "journal_restore.h"
#include <cuda.h>
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>
#ifdef STS_VERIFY_BRANCH_STATES
#include "../tests/checkpoint_digest.h"
#include "sim/search/CombatChoices.h"
#include "native/include/state_codec.h"
#include "split_targets.cuh"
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
    template <class... T> void run(const char *name, int blocks, int threads, T... values) const {
        CUfunction fn;
        check(cuModuleGetFunction(&fn, handle, name), name);
        void *args[] = {static_cast<void *>(&values)...};
        check(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, nullptr, args, nullptr), name);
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
struct Roots {
    std::vector<int> lengths, prefixes, budgets;
    std::vector<sts::rollout::Decision> lanes;
    std::vector<Word> words;
    int upper = 0, exits = 0;
    explicit Roots(const sts::train::Checkpoint &cp) {
        for (std::size_t i = 0; i < cp.episodes.size(); ++i) {
            sts::train::RestoredGame game(cp.episodes[i]);
            if (game.exitAnchor) {
                ++exits;
                continue;
            }
            if (!game.battle) {
                ++upper;
                continue;
            }
            const auto snapshot = game.battleWords();
            const auto offset = words.size();
            words.resize(offset + maxWords);
            std::copy(snapshot.begin(), snapshot.end(), words.begin() + offset);
            lengths.push_back(int(snapshot.size()));
            lanes.push_back(cp.lanes.at(i));
            prefixes.push_back(game.prefix);
            budgets.push_back(game.run.curRoom == sts::Room::BOSS ? cp.bossBudget : cp.normalBudget);
        }
    }
};

#ifdef STS_VERIFY_BRANCH_STATES
#include "../tests/branch_equivalence.h"
#endif
void execute(const sts::train::Checkpoint &cp, const Roots &packet, const Module &live) {
    Arena mem;
    const int count = int(packet.lengths.size());
    if (!count) {
        std::cout << "rank=" << cp.rank << " round=" << cp.round << " battles=0 upper=" << packet.upper
                  << " exits=" << packet.exits << " search_roots=0 branch_buttons=0 branch_transitions=0\n";
        return;
    }
    const int budget = *std::max_element(packet.budgets.begin(), packet.budgets.end());
    auto abi = mem.allocate(3 * sizeof(int));
    live.run("rollout_successor_layout", 1, 1, abi);
    auto layout = readback<int>(abi, 3);
    require(layout[0] > 0 && layout[1] == sizeof(Played) && layout[2] > 0, "incompatible battle kernels");
    std::vector<int> indices(count);
    std::iota(indices.begin(), indices.end(), 0);
    const auto states = mem.allocate(std::size_t(count) * layout[2], false);
    const auto made = mem.allocate(count * sizeof(int));
    const auto words = mem.upload(packet.words), lengths = mem.upload(packet.lengths);
    const auto lanes = mem.upload(packet.lanes);
    const auto prefix = mem.upload(packet.prefixes), budgets = mem.upload(packet.budgets);
    const auto order = mem.allocate(std::size_t(count) * layout[0]);
    const auto worlds = mem.allocate(count * sizeof(int));
    const auto leaves = std::size_t(count) * budget;
    const auto storage = mem.allocate(2 * leaves * layout[2], false);
    const auto leases = mem.allocate(2 * leaves * sizeof(int));
    const auto played = mem.allocate(leaves * sizeof(Played));
    constexpr int shards = 16;
    const auto nextRoot = mem.allocate(sizeof(int)), remaining = mem.upload(std::vector<int>{count});
    const auto heads = mem.allocate(shards * sizeof(Word));
    const auto next = mem.allocate(leaves * sizeof(int), false);

    live.run("rollout_restore_battles", (count + 7) / 8, 8, states, made, words, lengths, count);
    constexpr int threads = 32;
    const int blocks = live.workerBlocks("rollout_run_first_actions", threads);
    live.run("rollout_run_first_actions", blocks, threads, count, lanes, states, prefix, budgets, order,
             worlds, storage, leases, played, nextRoot, remaining, heads, next, shards, budget);
    require(readback<int>(remaining, 1)[0] == 0, "unfinished branch work");
    const auto counts = readback<int>(worlds, count);
    const auto published = readback<int>(leases, leaves * 2);
    const auto outputs = readback<Played>(played, leaves);
#ifdef STS_VERIFY_BRANCH_STATES
    BranchEquivalence audit(packet, budget, counts, outputs);
    audit.compare(live, storage, states, lanes, order, budget, layout[2], false);
    audit.compare(live, storage, states, lanes, order, budget, layout[2], true);
    std::cout << "verified_state_words=" << audit.wordsCompared << " checked_branches=" << audit.slots.size()
              << '\n';
#endif
    int searched = 0, transitions = 0, allocations = 0;
    Word digest = 14695981039346656037ull;
    for (int i : indices) {
        const bool hasSearch = counts[i] > 0;
        searched += hasSearch;
        const int bank = int(packet.lanes[i].ordinal & 1);
        for (int j = 0; j < budget; ++j) {
            const bool assigned = hasSearch && j < packet.budgets[i];
            require(published[(2 * i + bank) * budget + j] == int(assigned) &&
                        !published[(2 * i + 1 - bank) * budget + j],
                    "unexpected search page ownership");
            if (!assigned)
                continue;
            const auto out = outputs[i * budget + j];
            require(out.moved == 0 || out.moved == 1, "invalid transition flag");
            ++allocations;
            transitions += out.moved;
            for (auto value : {out.executed, unsigned(out.prefix), unsigned(out.moved)})
                digest = (digest ^ value) * 1099511628211ull;
        }
    }
    live.run("rollout_destroy_battles", (2 * leaves + 7) / 8, 8, storage, leases, int(2 * leaves));
    live.run("rollout_destroy_battles", (count + 7) / 8, 8, states, made, count);
    check(cuCtxSynchronize(), "retire battle packet");
    std::cout << "rank=" << cp.rank << " round=" << cp.round << " battles=" << count
              << " search_roots=" << searched << " upper=" << packet.upper << " exits=" << packet.exits
              << " branch_buttons=" << allocations << " branch_transitions=" << transitions
              << " first_action_digest=" << std::hex << digest << '\n';
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 3, "expected checkpoint and live cubin");
        const auto checkpoint = sts::train::Checkpoint::read(argv[1]);
        const Roots packet(checkpoint);
        check(cuInit(0), "CUDA init");
        CUdevice device;
        CUcontext context;
        check(cuDeviceGet(&device, 0), "GPU");
        check(cuDevicePrimaryCtxRetain(&context, device), "GPU context");
        check(cuCtxSetCurrent(context), "select context");
        check(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 65536), "rule stack");
        check(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 512ull << 20), "device heap");
        {
            Module live(argv[2]);
            execute(checkpoint, packet, live);
        }
        check(cuDevicePrimaryCtxRelease(device), "release context");
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
