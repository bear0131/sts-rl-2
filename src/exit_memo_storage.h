#pragma once
#include "rollout_driver.h"
#include "training/exit_memo.h"

namespace sts::train::driver {
template<class T> T *memoArray(Arena &mem, std::size_t n, bool clear = false) {
    return reinterpret_cast<T *>(mem.allocate(n * sizeof(T), clear));
}
inline ExitMemo allocateExitMemo(Arena &mem, int owners, int capacity, int slotsPerOwner) {
    require(capacity > 0 && !(capacity & (capacity - 1)) && slotsPerOwner > 0 &&
                !(slotsPerOwner & (slotsPerOwner - 1)), "invalid exit memo capacity");
    const auto slots = std::size_t(owners) * slotsPerOwner;
    auto ints = [&](std::size_t n, bool clear = false) { return memoArray<int>(mem, n, clear); };
    return {memoArray<ExitRow>(mem, slots), memoArray<ExitRow>(mem, capacity), memoArray<ExitRow>(mem, capacity),
            memoArray<float>(mem, slots), ints(owners, true), ints(slots, true), ints(slots),
            ints(capacity), ints(2 * capacity), ints(capacity), ints(capacity), ints(1, true),
            memoArray<unsigned long long>(mem, 1, true), capacity, slotsPerOwner};
}
}
