// The turn worker runs ordered hooks and enemy actions to the next decision.
// A cold continuation identifies the exact native drain that owns the event.
#pragma once
namespace training_battle {
using namespace sts;
bool advanceTurnEffect(BattleContext &battle);

inline bool advanceTurnCard(BattleContext &b) {
    const auto &next = b.cardQueue.front();
    if (next.isEndTurn) {
        b.curCardQueueItem = b.cardQueue.popFront();
        b.callEndOfTurnActions();
        return true;
    }
    if (next.triggerOnUse || next.randomTarget) return false;
    b.curCardQueueItem = b.cardQueue.popFront();
    b.useNoTriggerCard();
    return true;
}

enum class TurnStop { settled, rules, valueEffects };

inline TurnStop settleTurnBoundary(BattleContext &b) {
    if (!b.skipMonsterTurn) b.applyEndOfRoundPowers();
    while (b.inputState == InputState::EXECUTING_ACTIONS &&
           b.outcome != Outcome::PLAYER_LOSS && b.outcome != Outcome::PLAYER_ESCAPE) {
        if (b.actionQueue.isEmpty() && (b.outcome != Outcome::UNDECIDED || b.cardQueue.isEmpty())) break;
        if (b.loopCount >= 1000000) return TurnStop::valueEffects;
        ++b.loopCount;
        if (!(b.actionQueue.isEmpty() ? advanceTurnCard(b) : advanceTurnEffect(b))) {
            --b.loopCount;
            return TurnStop::valueEffects;
        }
    }
    b.finishPostEnemyTurnBoundary();
    return TurnStop::settled;
}

inline TurnStop advanceTurnDecision(BattleContext &b) {
    while (b.loopCount < 1000000 && b.turn <= 500 && b.monsters.monstersAlive >= 0) {
        // Native counts the iteration before executing any body, including
        // the iteration that observes death, a selection, or an empty queue.
        ++b.loopCount;
        if (b.inputState != InputState::EXECUTING_ACTIONS ||
            b.outcome == Outcome::PLAYER_LOSS || b.outcome == Outcome::PLAYER_ESCAPE) return TurnStop::settled;
        if (!b.actionQueue.isEmpty()) {
            if (advanceTurnEffect(b)) continue;
        } else if (b.outcome != Outcome::UNDECIDED) {
            return TurnStop::settled;
        } else if (!b.cardQueue.isEmpty()) {
            if (advanceTurnCard(b)) continue;
        } else if (b.monsters.areMonstersBasicallyDead()) {
            b.outcome = Outcome::PLAYER_VICTORY;
            return TurnStop::settled;
        } else if (b.monsterTurnIdx < b.monsters.monsterCount) {
            const int i = b.monsterTurnIdx;
            auto &m = b.monsters.arr[i];
            if (m.id != MonsterId::INVALID && !m.isDying() && !m.isEscaping()) {
                if (b.monsters.skipTurn[i]) b.monsters.skipTurn.set(i, false);
                else if (!m.takeDecisionTurn(b)) {
                    --b.loopCount;
                    return TurnStop::rules;
                }
            }
            // Native extra-roll bookkeeping follows the move and precedes its queued effects.
            const int slot = b.monsterTurnIdx;
            if (slot < int(b.monsters.extraRollMoveOnTurn.size()) && b.monsters.extraRollMoveOnTurn.test(slot)) {
                b.noOpRollMove();
                b.monsters.extraRollMoveOnTurn.set(slot, false);
            }
            ++b.monsterTurnIdx;
            continue;
        } else {
            b.monsters.skipTurn.reset();
            if (b.turnHasEnded) {
                if (b.stopAfterEnemyTurn) return settleTurnBoundary(b);
                b.afterMonsterTurns();
                continue;
            }
            if (b.endTurnQueued) {
                b.endTurnQueued = false;
                b.onTurnEnding();
                continue;
            }
            if (!b.cards.cardsInHand && b.player.hasRelic<R::UNCEASING_TOP>()) {
                b.drawCards(1);
                if (!b.actionQueue.isEmpty()) continue;
            }
            b.setState(InputState::PLAYER_NORMAL);
            return TurnStop::settled;
        }
        --b.loopCount; // The unconsumed event still owns its native iteration.
        return TurnStop::rules;
    }
    return TurnStop::rules;
}

inline void resumeTurnDecision(BattleContext &b, TurnStop stop) {
    if (stop == TurnStop::valueEffects) b.drainPostEnemyTurnBoundary();
    else if (stop == TurnStop::rules) b.executeActions();
}
} // namespace training_battle
