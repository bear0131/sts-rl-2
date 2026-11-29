#pragma once
#include "training/branch_rules.h"
#include "training/task_queue.cuh"
namespace successor_branches {
__device__ inline bool changeOwner(int *location, int from, int to) {
    int seen;
    asm volatile("atom.acq_rel.gpu.global.cas.b32 %0, [%1], %2, %3;"
                 : "=r"(seen)
                 : "l"(location), "r"(from), "r"(to)
                 : "memory");
    return seen == from;
}
} // namespace successor_branches
