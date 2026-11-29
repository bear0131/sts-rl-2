#pragma once

#ifdef __CUDACC_RTC__
#define STS_NATIVE_FACTORY inline
#else
#define STS_NATIVE_FACTORY
#endif

namespace sts {
// The pending effect owns the complete card at issue time. The draw position
// is sampled when applying the effect, after any earlier queue entries.
template<int Tag>
inline PendingInstruction nativeCardEffect(const CardInstance &card, int count, bool shuffle = false) {
    int flags = card.upgraded | (card.freeToPlayOnce << 1) | (card.retain << 2)
        | (card.exhaust << 3) | (shuffle << 4);
    return {RuleOperands::make<Tag>(card.id, card.uniqueId, card.specialData, card.cachedBaseDamage,
                                    card.cost, card.costForTurn, flags, count), true};
}
inline CardInstance nativeEffectCard(const int *args) {
    CardInstance card;
    card.id = static_cast<CardId>(args[0]);
    card.uniqueId = args[1];
    card.specialData = args[2];
    card.cachedBaseDamage = args[3];
    card.cost = args[4];
    card.costForTurn = args[5];
    card.upgraded = args[6] & 1;
    card.freeToPlayOnce = args[6] & 2;
    card.retain = args[6] & 4;
    card.exhaust = args[6] & 8;
    return card;
}
} // namespace sts
