#pragma once

namespace deck_chain {
inline void permanent_card(const sts::CardInstance& card, unsigned long long* output) {
    if (card.id == sts::CardId::RITUAL_DAGGER && card.uniqueId >= 0 && card.uniqueId < sts::Deck::MAX_SIZE)
        output[card.uniqueId] = static_cast<unsigned>(card.specialData);
}

__noinline__ void permanent_state(const sts::BattleContext& battle, unsigned long long* output) {
    for (int i = 0; i < sts::Deck::MAX_SIZE; ++i) output[i] = ~0ull;
    for (const auto& card : battle.cards.drawPile) permanent_card(card, output);
    for (const auto& card : battle.cards.discardPile) permanent_card(card, output);
    for (const auto& card : battle.cards.exhaustPile) permanent_card(card, output);
    for (int i = 0; i < battle.cards.cardsInHand; ++i) permanent_card(battle.cards.hand[i], output);
}
}
