// A settled combat turn publishes its playable sources and targets next to
// this branch's native state. Roots and logical game saves keep their old ABI.
#pragma once
namespace training_battle {
struct NativeSources {
    bool card(const sts::BattleContext& b, int i, unsigned, bool may_play) const {
        return may_play && b.cards.hand[i].canUseOnAnyTarget(b);
    }
    void potion(int, sts::Potion) const {}
};

struct NormalTurn {
    unsigned source_masks, enemies, visible;
    int upgrade_levels;  // Zero delegates exceptional or suspended states to the full codec.

    unsigned playable() const { return source_masks & 0x7fffu; }
    unsigned targeted() const { return source_masks >> 16; }

    template<class Sources> static NormalTurn read(const sts::BattleContext& b, int prefix, bool alive, Sources& sources) {
        using namespace sts;
        NormalTurn turn{};
        if (!alive || b.inputState != InputState::PLAYER_NORMAL || (prefix & split_target::hand_mask))
            return turn;
        const int draw = b.cards.drawPile.size();
        if (!b.player.hasRelic<R::FROZEN_EYE>() && draw - std::clamp(b.cards.knownDrawTop, 0, draw) > 64)
            return turn;
        device_state::require(unsigned(b.cards.cardsInHand) <= 10 && unsigned(b.potionCapacity) <= 5 &&
                              unsigned(b.monsters.monsterCount) <= 5);
        turn.upgrade_levels = 1;
        turn.visible = 1u | (15u << 21);
        for (int i = 0; i < b.monsters.monsterCount; ++i) {
            const auto& m = b.monsters.arr[i];
            if (m.isTargetable()) turn.enemies |= 1u << i;
            if (m.id != MonsterId::INVALID && int(m.id) != 0) turn.visible |= 1u << (11 + i);
        }
        const bool capped = b.player.cardsPlayedThisTurn >= device_state::TURN_CARD_LIMIT;
        const bool may_play = !capped && b.isCardPlayAllowed();
        auto source = [&](int group, bool needs_target) {
            if (needs_target && !turn.enemies) return;
            turn.source_masks |= 1u << group;
            if (needs_target) turn.source_masks |= 1u << (16 + group);
        };
        for (int i = 0; i < b.cards.cardsInHand; ++i) {
            const auto& c = b.cards.hand[i];
            turn.visible |= 1u << (1 + i);
            turn.upgrade_levels = max(turn.upgrade_levels, c.getUpgradeCount() + 1);
            if (sources.card(b, i, turn.enemies, may_play))
                source(i, c.requiresTarget());
        }
        for (int i = 0; i < b.potionCapacity; ++i) {
            const auto p = b.potions[i];
            sources.potion(i, p);
            if (int(p) > 1) turn.visible |= 1u << (16 + i);
            if (!capped && p != Potion::INVALID && p != Potion::EMPTY_POTION_SLOT && b.canDrinkPotion(i))
                source(10 + i, potionRequiresTarget(p));
        }
        return turn;
    }

    static NormalTurn read(const sts::BattleContext& b, int prefix, bool alive) {
        NativeSources sources;
        return read(b, prefix, alive, sources);
    }

    int action_count(int prefix) const {
        const int pending = split_target::pending(prefix);
        if (pending >= 0)
            return (targeted() & (1u << pending)) ? __popc(enemies) : 0;
        if (prefix & split_target::mode)
            return 1 + __popc(playable());
        return 1 + __popc(playable() & ~targeted()) + __popc(targeted()) * __popc(enemies);
    }
};
static_assert(sizeof(NormalTurn) == 16);
static_assert(sizeof(sts::BattleContext) % alignof(NormalTurn) == 0);
static_assert(sizeof(NormalTurn) % alignof(sts::BattleContext) == 0);

inline const NormalTurn& settled_turn(const sts::BattleContext& b) {
    return *reinterpret_cast<const NormalTurn*>(&b + 1);
}

inline void publish_turn(sts::BattleContext& b, int prefix, bool alive) {
    new (&b + 1) NormalTurn(NormalTurn::read(b, prefix, alive));
}
} // namespace training_battle
