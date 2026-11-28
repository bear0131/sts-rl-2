#pragma once

// A pre-reward exit reads resources of the finished fight. The public combat
// observation also builds intents, selection choices and pile histograms.
namespace training_battle {
template <class Destination>
inline void writeExitResources(const sts::BattleContext& battle, const unsigned long long* weights,
                               const int* ids, const float* initial, Destination out) {
    using namespace deck_input;
    device_state::require(battle.outcome == sts::Outcome::PLAYER_VICTORY || battle.outcome == sts::Outcome::PLAYER_ESCAPE);
    device_state::require(unsigned(battle.potionCapacity) <= compact_leaf::kPotionSlots);
    out[0] = fminf(float(battle.player.curHp), HP_SCALE) / HP_SCALE;
    out[1] = fminf(float(battle.player.maxHp), HP_SCALE) / HP_SCALE;
    for (int j=0; j<5; ++j) {
        const int identity = j < battle.potionCapacity ? int(battle.potions[j]) : 0;
        if (j < battle.potionCapacity)
            device_state::require(battle.potions[j] != sts::Potion::INVALID && unsigned(identity) < compact_leaf::kNativePotions);
        out[2+j] = potion(weights)[identity];
    }
    out[7] = float(battle.player.gold) / GOLD_SCALE;
    out[8] = battle.outcome == sts::Outcome::PLAYER_VICTORY;
    out[9] = battle.outcome == sts::Outcome::PLAYER_ESCAPE;
    // The relic schema reads player counters, turn, and the four trailing
    // relic fields from NormalScalars. None of those columns consumes intents.
    const NormalScalars scalars{battle, nullptr};
    for (int j=0; j<RELIC_WIDTH; ++j)
        out[10+j] = relic_value(weights, ids[j], initial[j], scalars);
}
}
