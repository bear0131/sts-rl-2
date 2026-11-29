#pragma once
#include "training_checkpoint.h"
#include "combat/BattleContext.h"
#include "game/GameContext.h"

namespace sts::train {
// Cold import of a complete archived run. Combat boundaries keep the run and
// its pending rewards intact. No action is chosen while restoring a journal.
struct RestoredGame {
    enum class Reward { Relic, Key, Gold, Potion, ReplacePotion, Card, Done };
    GameContext run;
    std::unique_ptr<BattleContext> battle;
    int prefix;
    bool exitAnchor = false, reviewing = false;
    Reward reward = Reward::Relic;
    int relic = 0, key = 0, gold = 0, potion = 0;
    explicit RestoredGame(const Episode &episode);
    std::vector<unsigned long long> battleWords();
    std::array<unsigned char, rollout::public_buttons> legalButtons() const;
};
} // namespace sts::train
