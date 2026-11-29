#pragma once
#include "combat/BattleContext.h"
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
#ifdef __CUDACC_RTC__
#define STS_EXIT_HD __device__
#else
#define STS_EXIT_HD
#endif
// The static teacher sees permanent card growth. Temporary combat upgrades
// never change the master-deck embedding. IDs name physical master-deck slots.
STS_EXIT_HD inline void readGrowth(const BattleContext &b, int *misc, int size) {
    auto visit = [&](const CardInstance &card) {
        if (card.id == CardId::RITUAL_DAGGER && unsigned(card.uniqueId) < unsigned(size))
            misc[card.uniqueId] = card.specialData;
    };
    for (const auto &card : b.cards.drawPile)
        visit(card);
    for (const auto &card : b.cards.discardPile)
        visit(card);
    for (const auto &card : b.cards.exhaustPile)
        visit(card);
    for (int i = 0; i < b.cards.cardsInHand; ++i)
        visit(b.cards.hand[i]);
}
// Counters at pre-reward exit, after the teacher's canonical reset. Root
// counters are already in observation units. Persistent live counters use the
// combat instance, including the armed Pen Nib sentinel.
STS_EXIT_HD inline float exitCounter(RelicId id, float initial, const Player &p) {
    switch (id) {
    case RelicId::CENTENNIAL_PUZZLE:
        return 1.f;
    case RelicId::CAPTAINS_WHEEL:
    case RelicId::HORN_CLEAT:
    case RelicId::KUNAI:
    case RelicId::LETTER_OPENER:
    case RelicId::ORNAMENTAL_FAN:
    case RelicId::POCKETWATCH:
    case RelicId::SHURIKEN:
    case RelicId::STONE_CALENDAR:
    case RelicId::VELVET_CHOKER:
        return 0.f;
    case RelicId::HAPPY_FLOWER:
        return p.happyFlowerCounter / 10.f;
    case RelicId::INCENSE_BURNER:
        return p.incenseBurnerCounter / 10.f;
    case RelicId::INK_BOTTLE:
        return p.inkBottleCounter / 10.f;
    case RelicId::INSERTER:
        return p.inserterCounter / 10.f;
    case RelicId::LIZARD_TAIL:
        return float(p.hasRelicRuntime(RelicId::LIZARD_TAIL));
    case RelicId::NUNCHAKU:
        return p.nunchakuCounter / 10.f;
    case RelicId::PEN_NIB:
        return p.penNibCounter / 10.f;
    case RelicId::SUNDIAL:
        return p.sundialCounter / 10.f;
    case RelicId::NEOWS_LAMENT:
        return p.neowLamentRemaining / 10.f;
    default:
        return initial;
    }
}
STS_EXIT_HD inline void writeExit(const BattleContext &b, const RunInventory &inventory, int owner, int leaf,
                                  ExitRow &out) {
    out.owner = owner;
    out.leaf = leaf;
    out.hp = (b.player.curHp < 200 ? b.player.curHp : 200) / 200.f;
    out.maxHp = (b.player.maxHp < 200 ? b.player.maxHp : 200) / 200.f;
    out.gold = b.player.gold / 999.f;
    out.escaped = b.outcome == Outcome::PLAYER_ESCAPE;
    for (int j = 0; j < 5; ++j) {
        const int id = j < b.potionCapacity ? int(b.potions[j]) : 0;
        out.potions[j] = id > int(Potion::EMPTY_POTION_SLOT) ? id - 1 : 0;
    }
    for (int j = 0; j < inventory.relicCount; ++j)
        out.counters[j] =
            exitCounter(RelicId(inventory.relics[j] - 1), inventory.initialCounters[j], b.player);
    for (int j = 0; j < inventory.deckCount; ++j)
        out.misc[j] = inventory.misc[j];
    readGrowth(b, out.misc, inventory.deckCount);
}
#undef STS_EXIT_HD
} // namespace sts::train
