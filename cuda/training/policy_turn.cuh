// Sources at a settled decision belong to the branch. A source selection
// retains them. Paying for a quiet card removes one source, then tests the
// surviving sources at the new energy. Arbitrary effects rebuild at settlement.
#pragma once
#include "training/normal_turn.cuh"

namespace training_battle {
struct PolicyCard {
    unsigned short id;
    short upgrade;
    signed char cost;  // Public cost, including freeToPlayOnce.
    unsigned char flags;
    enum { eligible = 1, free = 2, targeted = 4 };

    bool playable(int energy) const {
        return (flags & eligible) && ((flags & free) || energy >= cost);
    }
};

// Consecutive native battles share an arena. Its stride includes this entire
// object and must preserve the native battle's device alignment at every row.
struct alignas(16) PolicyTurn {
    NormalTurn normal;
    PolicyCard hand[10];
    unsigned char potions[5];

    bool card(const sts::BattleContext& b, int i, unsigned enemies, bool may_play) {
        const auto& c = b.cards.hand[i];
        const bool targeted = c.requiresTarget();
        const int target = targeted ? __ffs(enemies) - 1 : 0;
        // The engine's autoplay predicate waives only the energy check.
        const bool eligible = may_play && target >= 0 && c.canUse(b, target, true);
        hand[i] = {static_cast<unsigned short>(c.id), static_cast<short>(c.getUpgradeCount()),
                   static_cast<signed char>(c.freeToPlayOnce ? 0 : c.costForTurn),
                   static_cast<unsigned char>((eligible ? PolicyCard::eligible : 0) |
                       (c.isFreeToPlay(b) ? PolicyCard::free : 0) | (targeted ? PolicyCard::targeted : 0))};
        return hand[i].playable(b.player.energy);
    }
    void potion(int i, sts::Potion p) { potions[i] = static_cast<unsigned char>(p); }

    void publish(const sts::BattleContext& b, int prefix, bool alive) {
        if (!alive || (prefix & split_target::hand_mask)) normal.upgrade_levels = 0;
        else if (!normal.upgrade_levels) normal = NormalTurn::read(b, prefix, true, *this);
    }

    void after_quiet_card(const sts::BattleContext& b, int removed) {
        const int n = b.cards.cardsInHand;
        const bool capped = b.player.cardsPlayedThisTurn >= device_state::TURN_CARD_LIMIT;
        const bool may_play = !capped && b.isCardPlayAllowed();
        constexpr unsigned hand_bits = 0x3ffu;
        normal.source_masks &= capped ? 0 : ~(hand_bits | (hand_bits << 16));
        normal.visible = (normal.visible & ~(hand_bits << 1)) | (((1u << n) - 1) << 1);
        normal.upgrade_levels = 1;
        for (int i = 0; i < n; ++i) {
            if (i >= removed) hand[i] = hand[i+1];
            // Removing the last non-attack changes Clash's hand predicate.
            if (hand[i].id == static_cast<unsigned short>(sts::CardId::CLASH))
                card(b, i, normal.enemies, may_play);
            const auto& c = hand[i];
            normal.upgrade_levels = max(normal.upgrade_levels, int(c.upgrade) + 1);
            if (may_play && c.playable(b.player.energy)) {
                normal.source_masks |= 1u << i;
                if (c.flags & PolicyCard::targeted) normal.source_masks |= 1u << (16+i);
            }
        }
    }
};
static_assert(sizeof(PolicyCard) == 6 && sizeof(PolicyTurn) == 96);
static_assert(sizeof(PolicyTurn) % alignof(sts::BattleContext) == 0);
#ifdef __CUDACC__
static_assert(sizeof(sts::BattleContext) % alignof(PolicyTurn) == 0);
inline PolicyTurn& policy_turn(sts::BattleContext& b) { return *reinterpret_cast<PolicyTurn*>(&b + 1); }
inline const PolicyTurn& policy_turn(const sts::BattleContext& b) { return *reinterpret_cast<const PolicyTurn*>(&b + 1); }
#endif
} // namespace training_battle
