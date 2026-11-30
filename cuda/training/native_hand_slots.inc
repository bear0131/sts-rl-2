// Derived indexes belong to the physical hand. Slots beyond the logical hand
// may retain their old cards and are masked out when delivering a callback.
unsigned mindBlastSlots = 0, skillSlots = 0;
void indexHandSlot(int i) {
    const auto &c = hand[i];
    const unsigned bit = 1u << i;
    mindBlastSlots = (mindBlastSlots & ~bit) | (c.id == CardId::MIND_BLAST ? bit : 0u);
    skillSlots = (skillSlots & ~bit) | (c.id != CardId::INVALID && c.getType() == CardType::SKILL ? bit : 0u);
}
void writeHandSlot(int i, const CardInstance &c) {
    hand[i] = c;
    indexHandSlot(i);
}
unsigned handListeners(bool corruption) const {
    return (mindBlastSlots | (corruption ? skillSlots : 0u)) & ((1u << cardsInHand) - 1u);
}
