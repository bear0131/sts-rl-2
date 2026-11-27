// The planner assigns the final tensor addresses. Each warp handles one
// decision within one feature family and reads that branch's current state.
#pragma once
namespace training_battle {
enum class FeatureFamily { player, monsters, cards_and_potions, relics, piles };

template<FeatureFamily family>
inline void write_family(const sts::BattleContext &battle, int row, int root,
                         int branch, int prefix, const BoundaryBuffers &io,
                         deck_input::IntentFields *intents) {
    const int lane = threadIdx.x & 31;
    const unsigned used = io.masks[row * 8] | io.masks[row * 8 + 4];
    constexpr unsigned slots =
        family == FeatureFamily::player ? 1u :
        family == FeatureFamily::monsters ? (31u << 11) :
        family == FeatureFamily::relics ? (1u << 21) :
        family == FeatureFamily::piles ? (7u << 22) :
        (1023u << 1) | (31u << 16) | (1u << 25);
    unsigned remaining = used & slots;
    if constexpr (family == FeatureFamily::monsters) {
        if (lane < 5 && (remaining & (1u << (11 + lane))))
            intents[lane] = deck_input::normal_intent(battle, lane);
        __syncwarp();
    }
    const auto *relics = io.relics + root * deck_input::RELIC_WIDTH;
    const auto *counters = io.counters + root * deck_input::RELIC_WIDTH;
    const auto *inputs = io.inputs + branch * 68;
    const deck_input::NormalScalars scalars{battle, intents};
    const deck_input::NormalCategories categories{battle, intents};
    while (remaining) {
        const int slot = __ffs(remaining) - 1;
        remaining &= remaining - 1;
        const int index = __popc(used & ((1u << slot) - 1));
        float *out = io.features + (io.starts[row * 4] + index) * 128;
        for (int dim = lane; dim < 64; dim += 32) {
            out[dim] = deck_input::token<true>(battle, io.weights, scalars, categories,
                inputs, relics, counters, prefix, slot, dim);
            out[64 + dim] = 0.f;
        }
    }
}
} // namespace training_battle
