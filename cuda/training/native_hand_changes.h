#pragma once

namespace training_battle {
// No queued on-draw effect runs until CardManager::draw returns. For a given
// card the last Mind Blast refresh and the number of Corruption callbacks
// completely determine its state at that boundary.
inline void refreshHandCard(sts::CardInstance &card, int drawSize, bool corruption, int callbacks) {
    if (callbacks <= 0) return;
    if (card.id == sts::CardId::MIND_BLAST) card.cachedBaseDamage = drawSize;
    if (!corruption || !card.costForTurn || card.getType() != sts::CardType::SKILL) return;
    if (card.costForTurn > 0) {
        // An int8_t cost reaches zero in at most 15 callbacks.
        const int discount = 9 * std::min(callbacks, 15);
        card.costForTurn = static_cast<std::int8_t>(std::max(0, int(card.costForTurn) - discount));
        card.cost = card.costForTurn;
    } else if (card.cost >= 0) {
        // A negative turn cost with a nonnegative base becomes zero on the
        // first callback. Later callbacks explicitly skip a zero turn cost.
        card.cost = static_cast<std::int8_t>(std::max(0, int(card.cost) - 9));
        card.costForTurn = 0;
    }
}

inline int firstHandSlot(unsigned mask) {
#ifdef __CUDACC_RTC__
    return __ffs(static_cast<int>(mask)) - 1;
#else
    int slot = 0;
    while (!(mask & 1u)) { mask >>= 1; ++slot; }
    return slot;
#endif
}

inline void refreshDamage(sts::BattleContext &battle) {
    auto &cards = battle.cards;
    unsigned active = cards.handListeners(false);
    while (active) {
        cards.hand[firstHandSlot(active)].cachedBaseDamage = static_cast<int>(cards.drawPile.size());
        active &= active - 1;
    }
}

inline void finishDraw(sts::BattleContext &battle, int originalHand, int amount) {
    if (amount <= 0) return;
    auto &cards = battle.cards;
    const bool corruption = battle.player.hasStatus<PS::CORRUPTION>();
    const int drawSize = static_cast<int>(cards.drawPile.size());
    unsigned active = cards.handListeners(corruption);
    while (active) {
        const int i = firstHandSlot(active);
        active &= active - 1;
        const int callbacks = amount - std::max(0, i - originalHand);
        refreshHandCard(cards.hand[i], drawSize, corruption, callbacks);
    }
}
} // namespace training_battle
