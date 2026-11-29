#pragma once
#include "training/ready_pages.h"

namespace sts::train {
__device__ inline void publishPage(ReadyPages pages, int page) {
    const unsigned bit = 1u << (page % 32);
    unsigned old;
    // RMWs on one word may publish pages from several unrelated rule CTAs.
    asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;"
                 : "=r"(old) : "l"(pages.words + page / 32), "r"(bit) : "memory");
    if (old & bit) asm volatile("trap;");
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
        asm volatile("atom.acq_rel.gpu.global.exch.b32 %0, [%1], %2;"
                     : "=r"(bits) : "l"(pages.words + word), "r"(0u) : "memory");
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

extern "C" __global__ void rollout_collect_rules(sts::train::ReadyPages pages, sts::train::RuleBatch batch) {
    sts::train::collectPages(pages, batch.count, batch.tasks, ~0u);
}
