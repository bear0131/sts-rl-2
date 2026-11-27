// Ordinary decisions write final model rows on the device. Exceptional inputs
// have their own entry so the common block never allocates the dense codec's stack.
#pragma once
#include "training/boundary.cuh"

namespace training_battle {
inline bool direct_successor(const sts::BattleContext& b, int prefix, bool value) {
    return deck_input::native_turn(b, prefix, value) && parallel_capable(b);
}

inline void emit_direct_successor(const sts::BattleContext& b, int row, int root, int branch,
                                  int prefix, const BoundaryBuffers& io, Capacity cap, RowScratch& s) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int* relics = io.relics + root * deck_input::RELIC_WIDTH;
    const float* counters = io.counters + root * deck_input::RELIC_WIDTH;
    const float* input = io.inputs + branch * 68;
    if (warp == 0) {
        prepare_normal(b, row, prefix, io, cap.actions);
        __syncwarp();
        if (io.meta[row * 4 + 3]) {
            write_row<true, true>(Warp{}, s, b, row, prefix, false, io.weights, io.meta, io.allocator,
                io.raw, io.cat, io.legal, relics, counters, input, io.masks, io.features,
                io.symbols, io.slots, io.present, io.queries, io.blocks1, io.blocks2, io.owners,
                io.starts, io.lengths, io.query_map, io.scores, io.totals,
                cap.tokens, cap.queries, cap.blocks1, cap.blocks2);
        }
    } else if (warp == 1 && lane < 5) {
        s.intents[lane] = deck_input::normal_intent(b, lane);
    }
    __syncthreads();
    if (!io.meta[row * 4 + 3] || io.meta[row * 4] == 1 || s.overflow) return;
    const unsigned used = io.masks[row * 8] | io.masks[row * 8 + 4];
    constexpr unsigned roles[8] = {
        1u, 7u << 11, 1u << 21, 1u << 22, 3u << 23,
        31u << 1, 31u << 6, (3u << 14) | (31u << 16) | (1u << 25)};
    unsigned remaining = used & roles[warp];
    while (remaining) {
        const int slot = __ffs(remaining) - 1;
        remaining &= remaining - 1;
        const int token = __popc(used & ((1u << slot) - 1));
        float* out = io.features + (static_cast<long long>(s.token_base) + token) * 128;
        for (int dim = lane; dim < 64; dim += 32) {
            out[dim] = deck_input::token<true>(b, io.weights, deck_input::NormalScalars{b, s.intents},
                deck_input::NormalCategories{b, s.intents}, input, relics, counters, prefix, slot, dim);
            out[64 + dim] = 0.f;
        }
    }
}
} // namespace training_battle
