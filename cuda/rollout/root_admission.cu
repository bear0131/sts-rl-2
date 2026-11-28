#include "root_results.cuh"

using namespace sts::rollout;

extern "C" __global__ void rollout_open_root_pool(RootAdmission pool, int budget_capacity) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *pool.next_game = 0;
    if (i < pool.games) { pool.game_state[i] = 0; pool.results.ready[i] = 0; }
    for (U64 leaf=i; leaf<U64(pool.slots)*budget_capacity; leaf+=U64(gridDim.x)*blockDim.x)
        pool.results.leaf_ticket[leaf] = 0;
    if (i < pool.slots) pool.slot_state[i] = 0;
    if (i < (pool.games + 31)/32) { pool.pending[i] = 0; pool.results.available[i] = 0; }
    if (i < (pool.slots + 31)/32) {
        const int left = pool.slots - 32*i;
        pool.free_slots[i] = left >= 32 ? ~0u : (1u << left) - 1;
    }
}

extern "C" __global__ void rollout_post_roots(RootAdmission pool, const RootRequest* jobs, const int* count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < *count) postRoot(pool, jobs[i]);
}

// One warp matches at most min(real environments, arena slots) pairs; the
// much heavier shuffle, world generation and rules run in independent blocks.
// Mask operations clear only the work actually claimed. A later publication
// on another stream stays visible to the next packet, including on overflow.
extern "C" __global__ void rollout_assign_roots(RootAdmission pool, ReadyRoot* output, int* count) {
    if (blockDim.x != 32 || gridDim.x != 1) asm volatile("trap;");
    const int lane = threadIdx.x;
    const int origin = *pool.next_game;
    const int words = (pool.games+31)/32, offset = origin & 31;
    const int passes = words + (offset != 0);
    int visited = 0, slot_word = 0, total = 0, next = origin;
    U32 games = 0, slots = 0;
    while (visited < passes && slot_word < (pool.slots+31)/32) {
        const int game_word = ((origin >> 5) + visited) % words;
        if (!games) {
            games = __shfl_sync(~0u, lane == 0 ? loadMask(pool.pending + game_word) : 0u, 0);
            if (!visited) games &= ~0u << offset;
            if (visited == words) games &= (1u << offset)-1;
        }
        if (!slots) slots = __shfl_sync(~0u, lane == 0 ? loadMask(pool.free_slots + slot_word) : 0u, 0);
        if (!games || !slots) {
            visited += !games;
            slot_word += !slots;
            continue;
        }
        const int take = min(__popc(games), __popc(slots));
        U32 game_bit = 0, slot_bit = 0;
        if (lane < take) {
            U32 g = games, s = slots;
            for (int skip=0; skip<lane; ++skip) { g &= g-1; s &= s-1; }
            game_bit = g & (0u-g);
            slot_bit = s & (0u-s);
        }
        const U32 used_games = __reduce_or_sync(~0u, game_bit);
        const U32 used_slots = __reduce_or_sync(~0u, slot_bit);
        if (lane == 0) {
            removeBits(pool.pending + game_word, used_games);
            removeBits(pool.free_slots + slot_word, used_slots);
        }
        __syncwarp();
        if (lane < take) {
            const int game = 32*game_word + __ffs(game_bit)-1;
            const int arena = 32*slot_word + __ffs(slot_bit)-1;
            const auto job = pool.requests[game];
            const U64 epoch = (job.decision.ordinal+1) << 3;
            const U64 free = loadEpoch(pool.slot_state + arena);
            if ((free & 1) || job.game != game || loadEpoch(pool.game_state + game) != (epoch | U64(RootPhase::Pending)))
                asm volatile("trap;");
            output[total+lane] = {job.decision, game, arena, job.budget};
            pool.leases[game] = {free+1, game, arena};
            storeEpoch(pool.slot_state + arena, free+1);
            storeEpoch(pool.game_state + game, epoch | U64(RootPhase::Assigned));
        }
        total += take;
        next = (32*game_word + 32 - __clz(used_games)) % pool.games;
        games &= ~used_games;
        slots &= ~used_slots;
        visited += !games;
        slot_word += !slots;
    }
    __syncwarp();
    if (lane == 0) { *count = total; *pool.next_game = next; }
}

extern "C" __global__ void rollout_prepare_roots(RootAdmission pool, const ReadyRoot* assigned, const int* count,
                                                RootTables tables) {
    constexpr int warps = 4;
    if (blockDim.x != warps * 32) asm volatile("trap;");
    const int warp = threadIdx.x >> 5, i = blockIdx.x * warps + warp;
    if (i >= *count) return;
    __shared__ int buttons[warps][public_buttons];
    const auto job = assigned[i];
    publishRoot(job, tables, buttons[warp]);
    armRootResults(pool, job, tables.budget_capacity);
}

extern "C" __global__ void rollout_accept_scored(RootAdmission pool, RootTables tables, const LeafPacket* packets,
                                                 const int* count, const ScoredLeaf* leaves) {
    if (blockIdx.x >= *count) return;
    if (blockDim.x % 32 || blockDim.x > 1024) asm volatile("trap;");
    const auto packet = packets[blockIdx.x];
    acceptScoredLeaves(pool, tables, packet.lease, leaves + packet.first, packet.size);
}
