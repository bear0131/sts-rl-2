#pragma once
#include "training/exit_memo.h"

namespace exit_memo {
using sts::train::ExitRow;
using sts::train::ExitMemo;
constexpr unsigned warpMask = 0xffffffffu;

__device__ inline unsigned word(const ExitRow &row, int idx) {
    unsigned value;
    auto *dst = reinterpret_cast<unsigned char *>(&value);
    const auto *src = reinterpret_cast<const unsigned char *>(&row) + 4 * idx;
    for (int j = 0; j < 4; ++j) dst[j] = src[j];
    return value;
}

__device__ inline void copy(ExitRow &dst, const ExitRow &src, int lane) {
    for (int i = lane; i < int(sizeof(ExitRow)); i += 32)
        reinterpret_cast<unsigned char *>(&dst)[i] = reinterpret_cast<const unsigned char *>(&src)[i];
}

__device__ inline bool equal(const ExitRow &a, const ExitRow &b, int lane) {
    bool same = true;
    // Owner is in the slot, and leaf identifies only the result destination.
    for (int i = 2 + lane; i < int(sizeof(ExitRow) / 4); i += 32)
        same &= word(a, i) == word(b, i);
    return __all_sync(warpMask, same);
}

__device__ inline unsigned mix(unsigned x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return x * 0x846ca68bu;
}
}

extern "C" __global__ void rollout_exit_scope(sts::train::ExitMemo memo, const int *owners, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ++memo.scopes[owners[i]];
}

extern "C" __global__ void rollout_key_exits(sts::train::ExitMemo memo, const sts::train::RunInventory *inventory) {
    using namespace exit_memo;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= *memo.rawCount) return;
    auto &source = memo.raw[row];
    const auto &inv = inventory[source.owner];
    for (int j = inv.relicCount + lane; j < sts::train::relicSlots; j += 32) source.counters[j] = 0;
    for (int j = inv.deckCount + lane; j < sts::Deck::MAX_SIZE; j += 32) source.misc[j] = 0;
    __syncwarp();
    unsigned hash = 0;
    for (int i = 2 + lane; i < int(sizeof(ExitRow) / 4); i += 32)
        hash ^= mix(word(source, i) + unsigned(i) * 0x9e3779b9u);
    for (int d = 16; d; d >>= 1) hash ^= __shfl_xor_sync(warpMask, hash, d);
    if (!lane) {
        int slot = source.owner * memo.slotsPerOwner + (hash & (memo.slotsPerOwner - 1));
        memo.slots[row] = slot;
        atomicExch(memo.winners + slot, -1);
        if (!row) atomicAdd(memo.delivered, static_cast<unsigned long long>(*memo.rawCount));
    }
}

extern "C" __global__ void rollout_lookup_exits(sts::train::ExitMemo memo, int *misses,
        sts::train::ScoreWork scores, const int *budgets, int *remaining, sts::train::RoomFlow rooms) {
    using namespace exit_memo;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= *memo.rawCount) return;
    const auto &source = memo.raw[row];
    const int slot = memo.slots[row];
    if (memo.storedScopes[slot] == 1 + memo.scopes[source.owner] && equal(source, memo.keys[slot], lane)) {
        if (!lane) {
            memo.representative[row] = -1;
            deliver_exit_value(scores, budgets, source, memo.values[slot], remaining, rooms);
        }
        return;
    }
    const unsigned mask = unsigned(2 * memo.capacity - 1);
    unsigned pos = mix(slot) & mask;
    for (;;) {
        int other = -1;
        if (!lane) other = atomicCAS(memo.table + pos, -1, row);
        other = __shfl_sync(warpMask, other, 0);
        if (other < 0) {
            int target = 0;
            if (!lane) {
                target = atomicAdd(misses, 1);
                memo.position[row] = target;
                memo.representative[row] = row;
                atomicMax(memo.winners + slot, row);
            }
            target = __shfl_sync(warpMask, target, 0);
            copy(memo.unique[target], source, lane);
            return;
        }
        if (memo.slots[other] == slot && equal(source, memo.raw[other], lane)) {
            if (!lane) memo.representative[row] = other;
            return;
        }
        pos = (pos + 1) & mask;
    }
}

// Plan widths for all cache misses in the receipt that already goes to the host.
extern "C" __global__ void rollout_exit_shapes(const sts::train::ExitRow *rows, const int *misses,
        const sts::train::RunInventory *inventory, sts::train::ExitShape *shapes) {
    using namespace sts::train;
    const int lane = threadIdx.x % 32, row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= *misses) return;
    const auto &out = rows[row];
    const auto &inv = inventory[out.owner];
    int relics = 0;
    for (int k = lane; k < inv.relicCount; k += 32)
        relics += (inv.relics[k] != 0 && out.counters[k] != 0);
    relics = __reduce_add_sync(0xffffffffu, relics);
    const int potions = __popc(__ballot_sync(0xffffffffu, lane < 5 && out.potions[lane] != 0));
    bool different = false;
    for (int k = lane; k < inv.deckCount; k += 32) different |= inv.misc[k] != out.misc[k];
    const int changed = __any_sync(0xffffffffu, different);
    if (!lane) {
        auto &group = shapes[row / exitBlockRows];
        atomicMax(&group.relics, relics);
        atomicMax(&group.resources, 3 + relics + potions);
        if (changed) atomicExch(&group.changed, 1);
    }
}
extern "C" __global__ void rollout_publish_exits(sts::train::ExitMemo memo, const float *values,
        sts::train::ScoreWork scores, const int *budgets, int *remaining, sts::train::RoomFlow rooms) {
    using namespace exit_memo;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= *memo.rawCount) return;
    const int rep = memo.representative[row];
    if (rep < 0) return;
    const int slot = memo.slots[row];
    const auto &source = memo.raw[row];
    const float value = values[memo.position[rep]];
    if (row == memo.winners[slot]) {
        copy(memo.keys[slot], source, lane);
        if (!lane) {
            memo.values[slot] = value;
            memo.storedScopes[slot] = 1 + memo.scopes[source.owner];
        }
    }
    if (!lane) deliver_exit_value(scores, budgets, source, value, remaining, rooms);
}
