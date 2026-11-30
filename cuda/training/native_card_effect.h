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
// Carry the exact failed autoplay item, including original limbo and cost flags.
template<int Tag> inline RuleOperands nativeQueueOperands(const CardQueueItem &item) {
    const auto &c = item.card;
    const unsigned ids = unsigned(c.id) | (unsigned(static_cast<unsigned short>(c.uniqueId)) << 16);
    const unsigned attributes = static_cast<unsigned short>(c.specialData) |
        (unsigned(static_cast<unsigned char>(c.cost)) << 16) |
        (unsigned(static_cast<unsigned char>(c.costForTurn)) << 24);
    const int flags = c.upgraded | c.freeToPlayOnce << 1 | c.retain << 2 | c.exhaust << 3 |
        item.isEndTurn << 4 | item.triggerOnUse << 5 | item.ignoreEnergyTotal << 6 |
        item.freeToPlay << 7 | item.randomTarget << 8 | item.autoplay << 9 |
        item.purgeOnUse << 10 | item.inLimbo << 11 | item.exhaustOnUse << 12;
    return RuleOperands::make<Tag>(ids, attributes, c.cachedBaseDamage, flags, item.target,
                                   item.energyOnUse, item.regretCardCount);
}
inline CardQueueItem nativeQueueItem(const int *args) {
    CardQueueItem item{};
    auto &c = item.card;
    const unsigned ids = args[0], attributes = args[1], flags = args[3];
    c.id = static_cast<CardId>(ids & 65535u);
    c.uniqueId = static_cast<short>(ids >> 16);
    c.specialData = static_cast<short>(attributes);
    c.cachedBaseDamage = args[2];
    c.cost = static_cast<signed char>(attributes >> 16);
    c.costForTurn = static_cast<signed char>(attributes >> 24);
    c.upgraded = flags & 1; c.freeToPlayOnce = flags & 2;
    c.retain = flags & 4; c.exhaust = flags & 8;
    item.isEndTurn = flags & 16; item.triggerOnUse = flags & 32;
    item.ignoreEnergyTotal = flags & 64; item.freeToPlay = flags & 128;
    item.randomTarget = flags & 256; item.autoplay = flags & 512;
    item.purgeOnUse = flags & 1024; item.inLimbo = flags & 2048; item.exhaustOnUse = flags & 4096;
    item.target = args[4]; item.energyOnUse = args[5]; item.regretCardCount = args[6];
    return item;
}
} // namespace sts
