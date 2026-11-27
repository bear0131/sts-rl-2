// A block owns one successor from legal action enumeration to model-ready input.
// The public token features can be computed before action/query offsets are known.
#pragma once
#include "training/boundary.cuh"

namespace training_battle {
struct SuccessorScratch {
    RowScratch row;
    float feature[26][64];
};

inline unsigned visible_normal(const sts::BattleContext& b, int prefix) {
    unsigned mask = 1u | (15u << 21) | (((1u << b.cards.cardsInHand) - 1u) << 1);
    for (int j = 0; j < b.monsters.monsterCount; ++j)
        if (b.monsters.arr[j].id != sts::MonsterId::INVALID && int(b.monsters.arr[j].id) != 0)
            mask |= 1u << (11+j);
    for (int j = 0; j < b.potionCapacity; ++j)
        if (int(b.potions[j]) > 1) mask |= 1u << (16+j);
    if (split_target::pending(prefix) >= 0) mask |= 1u << 25;
    return mask;
}

inline void project_normal(const sts::BattleContext& b, unsigned slots, int prefix,
                           const BoundaryBuffers& io, int root, int branch, SuccessorScratch& s) {
    const int lane = threadIdx.x & 31;
    while (slots) {
        const int slot = __ffs(slots) - 1;
        slots &= slots - 1;
        const int source = slot == 25 ? split_target::source(split_target::pending(prefix)) : slot;
        // The planner can request a larger card table. Other warps can already
        // be here, even on a forced action for which no model row is emitted.
        if (source >= 1 && source <= 10 && source <= b.cards.cardsInHand &&
            b.cards.hand[source - 1].getUpgradeCount() >= deck_input::upgrade_levels(io.weights)[0])
            continue;
        for (int dim = lane; dim < 64; dim += 32)
            s.feature[slot][dim] = deck_input::token<true>(
                b, io.weights, deck_input::NormalScalars{b,s.row.intents},
                deck_input::NormalCategories{b,s.row.intents}, io.inputs+branch*68,
                io.relics+root*deck_input::RELIC_WIDTH, io.counters+root*deck_input::RELIC_WIDTH,
                prefix, slot, dim);
    }
}

inline void successor_block(const sts::BattleContext& b, int row, int root, int branch,
                            int prefix, bool value, const BoundaryBuffers& io,
                            Capacity cap, SuccessorScratch& s) {
    const bool native = deck_input::native_turn(b, prefix, value);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp == 0) {
        if (native && parallel_capable(b)) {
            prepare_normal(b, row, prefix, io, cap.actions);
        } else if (lane == 0) {
            prepare_row(b,row,prefix,value,io.weights,io.bits,io.keys,io.sources,io.targets,
                        io.meta,io.allocator,io.raw,io.cat,io.legal,io.selected,
                        io.remaining,io.masks,cap.actions);
        }
    } else if (native) {
        // Seven warps produce disjoint slots while the first warp writes actions.
        constexpr unsigned role_slots[7] = {
            1u, 31u<<11, 1u<<21, 7u<<22, 31u<<1, 31u<<6, (31u<<16)|(1u<<25)};
        if (warp == 2) {
            if (lane < 5) s.row.intents[lane] = deck_input::normal_intent(b,lane);
            __syncwarp();
        }
        project_normal(b,visible_normal(b,prefix)&role_slots[warp-1],prefix,io,root,branch,s);
    }
    __syncthreads();
    if (!io.meta[row*4+3]) return;
    write_row<true>(Block{},s.row,b,row,prefix,value,io.weights,io.meta,io.allocator,io.raw,io.cat,
                    io.legal,io.relics+root*deck_input::RELIC_WIDTH,io.counters+root*deck_input::RELIC_WIDTH,
                    io.inputs+branch*68,io.masks,io.features,io.symbols,io.slots,io.present,io.queries,
                    io.blocks1,io.blocks2,io.owners,io.starts,io.lengths,io.query_map,io.scores,io.totals,
                    cap.tokens,cap.queries,cap.blocks1,cap.blocks2);
    if (!native || io.meta[row*4] == 1 || s.row.overflow) return;
    // The normal public action ABI has at most 26 token slots. Query-only slots
    // (if any) require the same value as an ordinary token that is not visible.
    const unsigned missing = io.masks[row*8+4] & ~io.masks[row*8];
    if (missing) {
        if (!warp) project_normal(b,missing,prefix,io,root,branch,s);
        __syncthreads();
    }
    const int nt = io.meta[row*4+1];
    for (int k=threadIdx.x; k<nt*64; k+=blockDim.x) {
        const int t=k/64, dim=k%64, slot=s.row.token_slot[t];
        float* out=io.features+(static_cast<long long>(s.row.token_base)+t)*128;
        out[dim]=s.feature[slot][dim];
        out[dim+64]=0.f;
    }
}
} // namespace training_battle
