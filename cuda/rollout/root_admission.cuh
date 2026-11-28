#pragma once
#include "ready_roots.cuh"
#include "mailbox.cuh"

namespace sts::rollout {
struct RootRequest {
    Decision decision;
    int game;
    int budget;
};
struct RootLease {
    U64 generation;
    int game;
    int arena;
};
static_assert(sizeof(RootRequest) == 24 && sizeof(RootLease) == 16);

struct RootResults {
    U64* leaf_ticket;  // [slot, leaf], initialized to zero when the pool opens
    float* value;      // [slot, leaf]
    int* remaining;    // [slot]
    float* mean;       // [real game, public button]
    int* visits;       // [real game, public button]
    U64* ready;        // [real game], result sequence and reader ownership
    U32* available;    // one bit per real game, for the policy's ready queue
};

// The arena represents concurrent searches; the game table represents every
// real environment. No game owns a permanent search slot. Each allocation
// packet has its own output storage. A single allocation stream assigns slots
// for this pool. Publishers and retiring searches can run on other streams.
struct RootAdmission {
    RootRequest* requests;
    U32* pending;
    U32* free_slots;
    U64* game_state;
    U64* slot_state;
    RootLease* leases;  // by game, valid when the game's phase is Ready
    int* next_game;     // rotate which pending game gets the next available slot
    int games;
    int slots;
    RootResults results;
};

enum class RootPhase : U64 { Idle, Posting, Pending, Assigned, Ready };
__device__ inline U32 loadMask(const U32* address) {
    U32 value;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
    return value;
}
__device__ inline void offerBit(U32* words, int item) {
    U32 old;
    const U32 bit = 1u << (item & 31);
    asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;"
                 : "=r"(old) : "l"(words + (item >> 5)), "r"(bit) : "memory");
    if (old & bit) asm volatile("trap;");
}
__device__ inline void removeBits(U32* address, U32 used) {
    U32 old;
    asm volatile("atom.acq_rel.gpu.global.and.b32 %0, [%1], %2;"
                 : "=r"(old) : "l"(address), "r"(~used) : "memory");
    if ((old & used) != used) asm volatile("trap;");
}
__device__ inline void postRoot(RootAdmission pool, RootRequest job) {
    if (job.game < 0 || job.game >= pool.games || job.budget <= 0 || job.decision.ordinal >= (1ull<<61)-1)
        asm volatile("trap;");
    auto* state = pool.game_state + job.game;
    const U64 old = loadEpoch(state);
    const U64 epoch = (job.decision.ordinal + 1) << 3;
    if (old >= epoch) return;  // duplicate or stale submission, including after retirement
    if (loadEpoch(pool.results.ready + job.game)) asm volatile("trap;");
    if ((old & 7) != U64(RootPhase::Idle)) asm volatile("trap;");
    if (!exchangeEpoch(state, old, epoch | U64(RootPhase::Posting))) return;
    pool.requests[job.game] = job;
    storeEpoch(state, epoch | U64(RootPhase::Pending));
    offerBit(pool.pending, job.game);
}

__device__ inline void retireRoot(RootAdmission pool, RootLease lease) {
    if (lease.arena < 0 || lease.arena >= pool.slots || lease.game < 0 || lease.game >= pool.games ||
        !(lease.generation & 1)) asm volatile("trap;");
    // A late duplicate must never release the next user's slot. Even values
    // denote a free or retiring slot; only this allocator increments it again.
    if (!exchangeEpoch(pool.slot_state + lease.arena, lease.generation, lease.generation + 1)) return;
    const auto actual = pool.leases[lease.game];
    if (actual.generation != lease.generation || actual.arena != lease.arena || actual.game != lease.game)
        asm volatile("trap;");
    const U64 epoch = (pool.requests[lease.game].decision.ordinal + 1) << 3;
    if (!exchangeEpoch(pool.game_state + lease.game, epoch | U64(RootPhase::Ready), epoch)) asm volatile("trap;");
    offerBit(pool.free_slots, lease.arena);
}
}

extern "C" __global__ void rollout_open_root_pool(sts::rollout::RootAdmission, int budget_capacity);
extern "C" __global__ void rollout_post_roots(sts::rollout::RootAdmission, const sts::rollout::RootRequest*, const int*);
extern "C" __global__ void rollout_assign_roots(sts::rollout::RootAdmission, sts::rollout::ReadyRoot*, int*);
extern "C" __global__ void rollout_prepare_roots(sts::rollout::RootAdmission, const sts::rollout::ReadyRoot*, const int*,
                                                sts::rollout::RootTables);
