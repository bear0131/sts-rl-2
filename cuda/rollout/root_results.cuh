#pragma once
#include "root_admission.cuh"

namespace sts::rollout {
// Called by the warp constructing an admitted root. Tickets distinguish a late
// leaf from a new search occupying the same physical slot.
__device__ inline void armRootResults(RootAdmission pool, ReadyRoot root, int capacity) {
    const int lane = threadIdx.x & 31;
    const auto generation = pool.leases[root.game].generation;
    const U64 base = U64(root.arena) * capacity;
    for (int leaf = lane; leaf < root.budget; leaf += 32)
        storeEpoch(pool.results.leaf_ticket + base + leaf, generation);
    if (lane == 0) pool.results.remaining[root.arena] = root.budget;
    __syncwarp();
    if (lane == 0) {
        const U64 epoch = (root.decision.ordinal + 1) << 3;
        if (!exchangeEpoch(pool.game_state + root.game, epoch | U64(RootPhase::Assigned),
                           epoch | U64(RootPhase::Ready))) asm volatile("trap;");
    }
}

struct ScoredLeaf {
    int leaf;
    float value;
};
struct LeafPacket {
    RootLease lease;
    int first;
    int size;
};

// The policy can take a result on another stream, in any model-row order.
// The real game's two output rows stay owned until that consumer finishes
// reading them. The physical search slot can already belong to another game.
__device__ inline bool takeRootResult(RootResults result, int game, U64 ordinal) {
    const U64 tag = (ordinal + 1) << 1;
    if (!(loadMask(result.available + (game >> 5)) & (1u << (game & 31)))) return false;
    if (!exchangeEpoch(result.ready + game, tag, tag | 1)) return false;
    removeBits(result.available + (game >> 5), 1u << (game & 31));
    return true;
}
__device__ inline void finishRootRead(RootResults result, int game, U64 ordinal) {
    if (!exchangeEpoch(result.ready + game, ((ordinal + 1) << 1) | 1, 0)) asm volatile("trap;");
}

// Accumulate a button's worlds in the same precision as the original reference.
// For bounded exponent spread the complete sum is exact in double. For the
// remaining cases use the original world order to preserve rounding.
__device__ inline float meanWorlds(const float* values, int stride, int n) {
    const int lane = threadIdx.x & 31;
    int lo = 256, hi = 0;
    double sum = 0;
    for (int w = lane; w < n; w += 32) {
        const float x = values[w * stride];
        sum += double(x);
        if (x != 0) {
            const int e = max(1, int((__float_as_uint(x) >> 23) & 255u));
            lo = min(lo, e);
            hi = max(hi, e);
        }
    }
    lo = __reduce_min_sync(~0u, lo);
    hi = __reduce_max_sync(~0u, hi);
    if (hi - lo + 24 + (32 - __clz(n-1)) > 53) {
        if (!lane) {
            sum = 0;
            for (int w = 0; w < n; ++w) sum += double(values[w * stride]);
        }
    } else {
        for (int delta = 16; delta; delta >>= 1) sum += __shfl_down_sync(~0u, sum, delta);
    }
    return float(sum / n);
}

// One CTA receives scored leaves of one root, in any order or fragment size.
// Only the final arrival reduces this root and publishes its table to the
// real policy. Other CTAs can receive leaves, publish, and reuse slots.
template<class Leaves>
__device__ inline bool acceptScoredLeaves(RootAdmission pool, RootTables tables, RootLease lease,
                                          Leaves leaves, int size) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (lease.arena < 0 || lease.arena >= pool.slots || lease.game < 0 || lease.game >= pool.games ||
        !(lease.generation & 1) || size < 0) asm volatile("trap;");
    const U64 base = U64(lease.arena) * tables.budget_capacity;
    auto results = pool.results;
    __shared__ int partial[32], last, live;
    if (!t) live = loadEpoch(pool.slot_state + lease.arena) == lease.generation;
    __syncthreads();
    if (!live) return false;
    int received = 0;
    for (int i = t; i < size; i += blockDim.x) {
        const auto entry = leaves[i];
        if (entry.leaf < 0 || entry.leaf >= tables.budget_capacity || !isfinite(entry.value)) asm volatile("trap;");
        if (exchangeEpoch(results.leaf_ticket + base + entry.leaf, lease.generation, lease.generation + 1)) {
            results.value[base + entry.leaf] = entry.value;
            ++received;
        }
    }
    received = __reduce_add_sync(~0u, received);
    if (!lane) partial[warp] = received;
    __syncthreads();
    if (t == 0) {
        int n = 0;
        for (int i=0; i<int(blockDim.x)/32; ++i) n += partial[i];
        last = 0;
        if (n) {
            int before;
            asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;"
                         : "=r"(before) : "l"(results.remaining + lease.arena), "r"(-n) : "memory");
            if (n > before) asm volatile("trap;");
            last = n == before;
        }
    }
    __syncthreads();
    if (!last) return false;
    const auto request = pool.requests[lease.game];
    const int count = tables.action_count[lease.arena];
    const int dst = lease.game * public_buttons;
    for (int b=t; b<public_buttons; b+=blockDim.x) {
        results.mean[dst+b] = 0;
        results.visits[dst+b] = 0;
    }
    __syncthreads();
    for (int a=warp; a<min(count,request.budget); a+=blockDim.x/32) {
        const int n = 1 + (request.budget - 1 - a) / count;
        const float mean = meanWorlds(results.value + base + a, count, n);
        if (!lane) {
            const int button = tables.public_order[lease.arena * public_buttons + a];
            results.mean[dst+button] = mean;
            results.visits[dst+button] = n;
        }
    }
    __syncthreads();
    if (!t) {
        const U64 ready = (request.decision.ordinal + 1) << 1;
        if (!exchangeEpoch(results.ready + lease.game, 0, ready)) asm volatile("trap;");
        retireRoot(pool, lease);
        offerBit(results.available, lease.game);
    }
    __syncthreads();
    return true;
}
}
extern "C" __global__ void rollout_accept_scored(sts::rollout::RootAdmission, sts::rollout::RootTables,
                                                const sts::rollout::LeafPacket*, const int*, const sts::rollout::ScoredLeaf*);
