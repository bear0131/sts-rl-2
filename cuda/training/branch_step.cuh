#pragma once
#include "training/branch_rules.h"
namespace successor_branches {
// A tagged head prevents a delayed reader from removing a recycled entry.
// Zero names an empty list. next[] is atomic because a competing reader
// can still be looking at a node that has since been removed and reinserted.
using sts::rollout::U64;
// The producer owns every node in [first, last] until the release CAS.
__device__ inline void pushRange(U64 *head, int *next, int first, int last) {
    for (int i = first; i < last; ++i)
        atomicExch(next + i, i + 2);
    auto before = sts::rollout::loadEpoch(head);
    for (;;) {
        atomicExch(next + last, int(unsigned(before)));
        const U64 after = ((before >> 32) + 1) << 32 | unsigned(first + 1);
        if (sts::rollout::exchangeEpoch(head, before, after))
            return;
        before = sts::rollout::loadEpoch(head);
    }
}
__device__ inline int popTask(U64 *head, int *next) {
    auto before = sts::rollout::loadEpoch(head);
    while (unsigned(before)) {
        const int i = int(unsigned(before)) - 1;
        const U64 after = ((before >> 32) + 1) << 32 | unsigned(atomicAdd(next + i, 0));
        if (sts::rollout::exchangeEpoch(head, before, after))
            return i;
        before = sts::rollout::loadEpoch(head);
    }
    return -1;
}
__device__ inline bool changeOwner(int *location, int from, int to) {
    int seen;
    asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(seen)
                 : "l"(location), "r"(from), "r"(to)
                 : "memory");
    return seen == from;
}
} // namespace successor_branches
