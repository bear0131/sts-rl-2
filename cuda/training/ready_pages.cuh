#pragma once
#include "training/ready_pages.h"

namespace sts::train {
__device__ inline void publishBits(unsigned *word, unsigned bits) {
    unsigned old;
    // RMWs on one word may publish pages from several unrelated rule CTAs.
    asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;"
                 : "=r"(old) : "l"(word), "r"(bits) : "memory");
    if (old & bits) asm volatile("trap;");
}
__device__ inline void publishPage(ReadyPages pages, int page) {
    publishBits(pages.words + page / 32, 1u << (page % 32));
}
__device__ inline unsigned takeBits(unsigned *word) {
    unsigned bits;
    asm volatile("atom.acq_rel.gpu.global.exch.b32 %0, [%1], %2;"
                 : "=r"(bits) : "l"(word), "r"(0u) : "memory");
    return bits;
}
__device__ inline void publishWorlds(BattlePages pool, int game, unsigned budget) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(pool.unseeded + game), "r"(budget) : "memory");
}
// The owner of this ticket constructs the immutable paired worlds. Other
// page workers carry on claiming ordinary leaves from other roots.
__device__ inline bool takePreparation(unsigned *address) {
    unsigned seen;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(seen) : "l"(address) : "memory");
    if (seen != prepareWorlds) return false;
    asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, 0;"
                 : "=r"(seen) : "l"(address), "r"(prepareWorlds) : "memory");
    return seen == prepareWorlds;
}
// A root owns the contiguous leaf numbers [0, unseeded). Reserve the high end.
// A successful claim pins the root until every claimed leaf has returned its score.
__device__ inline unsigned claimWorlds(unsigned *left, unsigned limit, unsigned &first) {
    unsigned before;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(before) : "l"(left) : "memory");
    while (before && before != prepareWorlds) {
        const unsigned n = before < limit ? before : limit;
        unsigned seen;
        asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                     : "=r"(seen) : "l"(left), "r"(before), "r"(before - n) : "memory");
        if (seen == before) {
            first = before - n;
            return n;
        }
        before = seen;
    }
    return 0;
}
// All 32 lanes enter, including the padding lanes of the last physical page word.
__device__ inline int assignWorld(BattlePages pool, unsigned page, int cap) {
    const unsigned word = page / 32, lane = page % 32;
    unsigned bits = lane == 0 ? takeBits(pool.freeWords + word) : 0;
    bits = __shfl_sync(~0u, bits, 0);
    if (!bits) return -1;
    unsigned n = 0, first = 0;
    int game = word % pool.games;
    if (!lane) {
        const unsigned available = __popc(bits);
        for (int tried = 0; tried < pool.games; ++tried) {
            n = claimWorlds(pool.unseeded + game, available, first);
            if (n) break;
            if (++game == pool.games) game = 0;
        }
    }
    n = __shfl_sync(~0u, n, 0);
    first = __shfl_sync(~0u, first, 0);
    game = __shfl_sync(~0u, game, 0);
    const unsigned bit = 1u << lane, index = __popc(bits & (bit - 1));
    const bool unused = (bits & bit) && index >= n;
    const unsigned returned = __ballot_sync(~0u, unused);
    if (!lane && returned) publishBits(pool.freeWords + word, returned);
    __syncwarp();
    return (bits & bit) && index < n ? game * cap + int(first + index) : -1;
}

__device__ inline int studentCount(StudentReady queue, int capacity) {
    const auto available = queue.cursor->tail - queue.cursor->head;
    if (available > static_cast<unsigned>(queue.pages.count)) asm volatile("trap;");
    return available < static_cast<unsigned>(capacity) ? static_cast<int>(available) : capacity;
}

__device__ inline int studentTask(StudentReady queue, int row) {
    return queue.fifo[(static_cast<unsigned>(queue.cursor->head) + row) & queue.ringMask];
}
// One warp takes a snapshot of up to 32 pages. Publications after the exchange
// survive for the next pass. Competing rule streams take disjoint bits.
template <class Counter>
__device__ inline void collectPages(ReadyPages pages, Counter *tail, int *output, unsigned ringMask) {
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned word = index / 32, lane = index % 32;
    if (word * 32 >= static_cast<unsigned>(pages.count)) return;
    unsigned bits = 0, start = 0;
    if (!lane) {
        bits = takeBits(pages.words + word);
        if (bits)
            start = static_cast<unsigned>(atomicAdd(tail, static_cast<Counter>(__popc(bits))));
    }
    bits = __shfl_sync(0xffffffffu, bits, 0);
    start = __shfl_sync(0xffffffffu, start, 0);
    __syncwarp();
    const unsigned bit = 1u << lane;
    if (bits & bit) {
        const unsigned pos = start + __popc(bits & (bit - 1u));
        output[pos & ringMask] = pages.tasks[index];
    }
}
} // namespace sts::train

extern "C" __global__ void rollout_collect_students(sts::train::StudentReady queue) {
    sts::train::collectPages(queue.pages, &queue.cursor->tail, queue.fifo, queue.ringMask);
}

extern "C" __global__ void rollout_collect_rule_stages(sts::train::ReadyPages actions,
        sts::train::ReadyPages effects, sts::train::ReadyPages normal, sts::train::ReadyPages decisions,
        sts::train::RuleBatches out) {
    sts::train::collectPages(actions, out.actions.count, out.actions.tasks, ~0u);
    sts::train::collectPages(effects, out.effects.count, out.effects.tasks, ~0u);
    sts::train::collectPages(normal, out.normal.count, out.normal.tasks, ~0u);
    sts::train::collectPages(decisions, out.decisions.count, out.decisions.tasks, ~0u);
}
