// The device uses bridge_common.h's CP568 cap and CUDA integer intrinsics.
// Run the same source-table writer against native game states on the host.
#pragma once
namespace device_state { constexpr int TURN_CARD_LIMIT = 128; }
namespace training_battle {
using std::max;
inline int __popc(unsigned mask) {
    int count = 0;
    while (mask) { mask &= mask - 1; ++count; }
    return count;
}
inline int __ffs(unsigned mask) {
    if (!mask) return 0;
    int index = 1;
    while (!(mask & 1)) { mask >>= 1; ++index; }
    return index;
}
}
#include "training/policy_turn.cuh"

struct CheckPolicyTurn {
    training_battle::PolicyTurn turn{};
    int removed = -1, size = 0, action_type = -1;
    bool count = false, observed = false;
    inline static long long paid = 0, rebuilt = 0, prefixes = 0;
    // Count post-action decisions separately from restoring each independent
    // sample. Columns are updated in place, rebuilt, and delegated to the codec.
    inline static std::array<std::array<long long,3>,8> by_action{};

    void selected(const sts::BattleContext& b, sts::search::Action action) {
        removed = -1;
        action_type = int(action.getActionType());
        if (!turn.normal.upgrade_levels || action.getActionType() != sts::search::ActionType::CARD ||
            (action.bits >> 29) == 7) return;
        auto copy = b;
        const int slot = action.getSourceIdx();
        const auto card = copy.cards.hand[slot];
        size = copy.cards.cardsInHand;
        for (int i = 0; i < slot; ++i) if (copy.cards.hand[i].uniqueId == card.uniqueId) return;
        copy.addToBotCard(sts::CardQueueItem(card,action.getTargetIdx(),copy.player.energy));
        copy.inputState = sts::InputState::EXECUTING_ACTIONS;
        if (copy.tryPlainPlayerCard()) removed = slot;
    }

    void settled(const sts::BattleContext& b, int prefix, bool changed) {
        if (changed) {
            if (removed >= 0 && b.cards.cardsInHand == size-1) {
                turn.after_quiet_card(b,removed);
                paid += count;
            }
            else turn.normal.upgrade_levels = 0;
        }
        const bool alive = b.outcome == sts::Outcome::UNDECIDED;
        const bool was_valid = turn.normal.upgrade_levels != 0;
        turn.publish(b,prefix,alive);
        if (count && observed && changed) {
            auto& row = by_action.at(action_type);
            if (!turn.normal.upgrade_levels) ++row[2];
            else if (was_valid) ++row[0];
            else ++row[1];
        }
        observed = true;
        if (turn.normal.upgrade_levels && count) {
            rebuilt += !was_valid;
            prefixes += was_valid && !changed;
        }
        const auto expected = training_battle::NormalTurn::read(b,prefix,alive);
        const auto& got = turn.normal;
        if (got.upgrade_levels != expected.upgrade_levels || (got.upgrade_levels &&
            (got.source_masks != expected.source_masks || got.enemies != expected.enemies ||
             got.visible != expected.visible || got.action_count(prefix) != expected.action_count(prefix))))
            throw std::runtime_error("incremental legal action or entity membership differs");
        if (!expected.upgrade_levels) return;
        for (int i=0; i<b.cards.cardsInHand; ++i) {
            const auto& c = b.cards.hand[i];
            const auto& row = turn.hand[i];
            if (row.id != unsigned(c.id) || row.upgrade != c.getUpgradeCount() ||
                row.cost != (c.freeToPlayOnce ? 0 : c.costForTurn))
                throw std::runtime_error("student card input differs from its native source");
        }
        for (int i=0; i<b.potionCapacity; ++i)
            if (turn.potions[i] != unsigned(b.potions[i]))
                throw std::runtime_error("student potion input differs from its native source");
    }
};
