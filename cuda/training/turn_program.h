#pragma once
#include "training/phase_step.h"

namespace successor_branches {
// Each card removed from the end of the hand triggers a refresh of the
// remaining cards. Draw-pile size stays constant during this instruction.
// Fold those identical notifications into the card's final state before
// moving it. The first discarded card has received zero notifications.
inline void refreshBeforeDiscard(sts::BattleContext &battle, sts::CardInstance &card, int hooks) {
    using namespace sts;
    if (!hooks) return;
    if (battle.player.hasStatus<PS::CORRUPTION>() && card.getType() == CardType::SKILL) {
        if (card.costForTurn > 0) {
            const int reduced = int(card.costForTurn) - 9 * hooks;
            card.cost = card.costForTurn = reduced > 0 ? reduced : 0;
        } else if (card.costForTurn < 0 && card.cost >= 0) {
            card.cost = card.cost > 9 ? card.cost - 9 : 0;
            card.costForTurn = 0;
        }
    }
    card.applyPowers(battle);
}

template<class Group>
inline void discardHand(sts::BattleContext &battle, Group group) {
    if (battle.outcome != sts::Outcome::UNDECIDED) return;
    auto &cards = battle.cards;
    const int size = cards.cardsInHand;
    device_state::require(size <= 32767 - battle.player.cardsDiscardedThisTurn);
    for (int i = group.lane; i < size; i += group.width)
        refreshBeforeDiscard(battle, cards.hand[i], size - 1 - i);
    group.sync();
    if (!group.lane) {
        for (int i = size - 1; i >= 0; --i) {
            cards.notifyRemoveFromHand(cards.hand[i]);
            --cards.cardsInHand;
            cards.moveToDiscardPile(cards.hand[i]);
        }
        battle.player.cardsDiscardedThisTurn += size;
    }
    group.sync();
}

template<class Group>
inline void endPlayerTurn(sts::BattleContext &battle, Group group) {
    using namespace sts;
    if (!group.lane) {
        battle.monsters.skipTurn.reset();
        battle.endTurnQueued = false;
        battle.player.applyEndOfTurnPowers(battle);
        battle.addToBot(Actions::ClearCardQueue());
        battle.addToBot(Actions::DiscardAtEndOfTurn());
    }
    group.sync();
    auto &cards = battle.cards;
    for (int i = group.lane; i < cards.cardsInHand; i += group.width)
        cards.hand[i].setCostForTurn(cards.hand[i].cost);
    for (int i = group.lane; i < int(cards.discardPile.size()); i += group.width)
        cards.discardPile[i].setCostForTurn(cards.discardPile[i].cost);
    for (int i = group.lane; i < int(cards.drawPile.size()); i += group.width)
        cards.drawPile[i].setCostForTurn(cards.drawPile[i].cost);
    group.sync();
    if (!group.lane) battle.addToBot(Actions::UnnamedEndOfTurnAction());
    group.sync();
}

// The same team owns the branch through the actual choice, exit or loss.
// Ordered enemy and effect handlers commit on the leader. Its peers share
// the card-zone work without reordering RNG draws or reactions.
template<class Group>
inline void runEndTurn(sts::BattleContext &battle, Group group) {
    using training_battle::Phase;
    if (!group.lane) {
        battle.endTurn();
        battle.inputState = sts::InputState::EXECUTING_ACTIONS;
    }
    group.sync();
    for (;;) {
        // Only the owner inspects the effect head and commits its retirement.
        constexpr int discard = -1;
        int op = 0;
        if (!group.lane) {
            const auto phase = training_battle::phase(battle);
            op = int(phase);
            if (phase == Phase::effect &&
                battle.actionQueue.head().id == sts::Actions::DiscardAtEndOfTurnHelper().op.id) {
                battle.actionQueue.consume();
                op = discard;
            }
            if (op == discard || phase == Phase::endTurn) ++battle.loopCount;
        }
        op = group.share(op);
        if (op == discard) {
            discardHand(battle, group);
        } else if (op == int(Phase::endTurn)) {
            endPlayerTurn(battle, group);
        } else {
            int more = 0;
            if (!group.lane) more = stepPhase(battle, Phase(op));
            group.sync();
            if (!group.share(more)) return;
        }
    }
}
} // namespace successor_branches
