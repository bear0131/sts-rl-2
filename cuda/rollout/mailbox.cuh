#pragma once
#include "random.h"

namespace sts::rollout {
__device__ inline U64 loadEpoch(const U64* address) {
    U64 value;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
    return value;
}
__device__ inline void storeEpoch(U64* address, U64 value) {
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(address), "l"(value) : "memory");
}
__device__ inline bool exchangeEpoch(U64* address, U64 old, U64 next) {
    U64 seen;
    asm volatile("atom.acq_rel.gpu.global.cas.b64 %0, [%1], %2, %3;"
                 : "=l"(seen) : "l"(address), "l"(old), "l"(next) : "memory");
    return seen == old;
}
}
