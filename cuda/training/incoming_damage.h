#pragma once

namespace training_battle {
enum class Hit { attack, damage, hpLoss };

// A hit resolves against the player at the time its instruction is consumed.
// An attack's input already includes Intangible in the enemy damage calculation.
struct HitDefences {
    int block;
    bool intangible, buffer, torii, tungsten;
};
struct HitResult {
    int block;
    int hpLoss;
    bool spendBuffer;
};
template<Hit hit>
inline HitResult resolveHit(HitDefences state, int amount) {
    if constexpr (hit != Hit::attack) {
        if (amount > 1 && state.intangible) amount = 1;
    }
    int block = state.block;
    if constexpr (hit != Hit::hpLoss) {
        block = state.block > amount ? state.block - amount : 0;
        amount -= state.block;
    }
    if (amount <= 0) return {block, 0, false};
    if (state.buffer) return {block, 0, true};
    if constexpr (hit == Hit::attack) {
        if (state.torii && amount <= 5) amount = 1;
    }
    return {block, amount - int(state.tungsten), false};
}
} // namespace training_battle
