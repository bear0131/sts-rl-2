#pragma once
#include "game/Deck.h"

namespace sts::train {
constexpr int relicSlots = 208;
struct RunInventory {
    int relicCount, deckCount;
    int relics[relicSlots]; // public vocabulary ID; zero is padding
    float initialCounters[relicSlots];
    int misc[sts::Deck::MAX_SIZE]; // physical deck slots, before this branch
};
struct ExitRow {
    int owner, leaf;
    float hp, maxHp, gold;
    int escaped, potions[5];
    float counters[relicSlots];
    int misc[sts::Deck::MAX_SIZE];
};
} // namespace sts::train
