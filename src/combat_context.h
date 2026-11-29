#pragma once
#include "training/exit_row.h"
#include "game/GameContext.h"
#include <array>
#include <vector>

namespace sts::train {
struct MapToken {
    int slot, room;
    std::array<float, 12> features;
};
struct CombatContext {
    RunInventory inventory{};
    std::array<int, Deck::MAX_SIZE> cards{};
    std::array<float, Deck::MAX_SIZE> upgrades{};
    std::array<float, 3> run, keys;
    int character, boss;
    std::vector<MapToken> map;

    CombatContext() = default;
    CombatContext(const GameContext &game, const BattleContext &battle);
    int tokenCount() const { return 1 + inventory.deckCount + inventory.relicCount + int(map.size()); }
};
} // namespace sts::train
