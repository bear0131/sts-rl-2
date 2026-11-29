#pragma once
#include "training/ready_pages.cuh"

namespace sts::train {
// All lanes participate. Transfer only the pages this warp can start now;
// unclaimed bits remain visible to the other rule service and its collectors.
__device__ inline int refillEffect(ReadyPages pages, unsigned &tile, int task) {
    constexpr unsigned full = 0xffffffffu;
    const unsigned empty = __ballot_sync(full, task < 0);
    if (!empty) return task;
    const unsigned lane = threadIdx.x & 31u, lower = (1u << lane) - 1u;
    const unsigned words = (pages.count + 31u) / 32u;
    const unsigned index = tile + lane;
    unsigned initial = 0;
    if (index < words) {
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(initial) : "l"(pages.words + index) : "memory");
    }
    unsigned present = __ballot_sync(full, initial != 0);
    tile = tile + 32 < words ? tile + 32 : 0;
    const unsigned capacity = __popc(empty);
    while (present) {
        const int leader = __ffs(present) - 1;
        const unsigned word = __shfl_sync(full, index, leader);
        unsigned claimed = 0;
        if (lane == unsigned(leader)) {
            unsigned observed = initial;
            while (observed) {
                claimed = observed;
                if (unsigned(__popc(observed)) > capacity) {
                    const unsigned next = __fns(observed, 0, capacity + 1);
                    claimed &= (1u << next) - 1u;
                }
                unsigned old;
                asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                             : "=r"(old) : "l"(pages.words + word), "r"(observed), "r"(observed ^ claimed) : "memory");
                if (old == observed) break;
                observed = old;
                claimed = 0;
            }
        }
        claimed = __shfl_sync(full, claimed, leader);
        if (claimed) {
            __syncwarp();
            const unsigned rank = __popc(empty & lower);
            if (task < 0 && rank < unsigned(__popc(claimed)))
                task = pages.tasks[word * 32 + __fns(claimed, 0, rank + 1)];
            return task;
        }
        present &= present - 1;
    }
    return task;
}
} // namespace sts::train
