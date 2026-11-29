#pragma once
#include "training/ready_pages.h"

namespace sts::train {
// The collector freezes this batch before launching its consumer. The count
// is then a stack cursor private to this rule service. The other service has
// its own snapshot and cursor. The tasks array stays immutable.
__device__ inline unsigned claimEffectRows(unsigned *left, unsigned slots, unsigned &first) {
    unsigned available;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(available) : "l"(left) : "memory");
    while (available) {
        const unsigned take = available < slots ? available : slots;
        const unsigned prior = atomicCAS(left, available, available - take);
        if (prior == available) {
            first = available - take;
            return take;
        }
        available = prior;
    }
    first = 0;
    return 0;
}

// Each lane owns its task up to a genuine game boundary. It publishes at
// that boundary even if another lane is still executing a long enemy turn.
// Idle lanes pull other tasks out of the snapshot without a new graph sweep.
template<class Worker>
__device__ inline void runEffectWorkers(RuleBatch batch, Worker &worker) {
    constexpr unsigned all = 0xffffffffu;
    const unsigned lane = threadIdx.x & 31;
    int task = -1;
    bool hasInput = true;
    for (;;) {
        const unsigned free = __ballot_sync(all, task < 0);
        bool fresh = false;
        if (free && hasInput) {
            unsigned first = 0, take = 0;
            if (!lane) take = claimEffectRows(batch.count, __popc(free), first);
            first = __shfl_sync(all, first, 0);
            take = __shfl_sync(all, take, 0);
            hasInput = first != 0;
            const unsigned rank = __popc(free & ((1u << lane) - 1u));
            fresh = task < 0 && rank < take;
            if (fresh) task = batch.tasks[first + rank];
        }
        if (!__any_sync(all, task >= 0)) return;
        if (task >= 0 && !worker.advance(task, fresh)) {
            worker.publish(task);
            task = -1;
        }
    }
}
} // namespace sts::train
