// The turn worker runs ordered hooks and enemy actions to the next decision.
// A cold continuation identifies the exact native drain that owns the event.
#pragma once
namespace training_battle {
using namespace sts;
#include "training_producers.h"
inline bool quietEnemyHits(BattleContext &b, Monster &m, int base, int hits) {
    auto &p = b.player;
    if (hits < 1 || m.isDeadOrEscaped() || p.block < 0 || p.hasStatus<PS::THORNS>() ||
        p.hasStatus<PS::FLAME_BARRIER>() || m.hasStatus<MS::PAINFUL_STABS>() ||
        p.hasRelic<R::CENTENNIAL_PUZZLE>() || p.hasRelic<R::RUNIC_CUBE>()) return false;
    const int damage = m.calculateDamageToPlayer(b, base);
    if (damage < 0 || static_cast<long long>(damage) * hits >= static_cast<long long>(p.curHp) + p.block)
        return false;
    // The source is live, HP remains positive and each hit has no queued
    // reaction. All hits use the damage captured by attackPlayerHelper.
    for (int i = 0; i < hits; ++i) p.attacked(b, m.idx, damage);
    b.loopCount += hits;
    return true;
}
#include "decision_enemy_moves.h"

bool runQueuedEffect(BattleContext &b);
inline bool advanceTurnEffect(BattleContext &b) {
    const auto op = b.actionQueue.head();
    const int arg = op.args[0];
    if (op.id == emit_DrawCards(0).op.id || op.id == -1 - int(OpeningAction::Draw)) {
        b.actionQueue.consume();
        b.drawCards(arg);
    } else if (op.id == emit_GainBlock(0).op.id || op.id == -1 - int(OpeningAction::Block)) {
        b.actionQueue.consume();
        b.player.gainBlock(b, arg);
    } else if (op.id == emit_GainEnergy(0).op.id || op.id == -1 - int(OpeningAction::Energy)) {
        b.actionQueue.consume();
        b.player.gainEnergy(arg);
    } else return runQueuedEffect(b);
    return true;
}

inline bool advanceTurnCard(BattleContext &b) {
    const auto &next = b.cardQueue.front();
    if (next.triggerOnUse || next.isEndTurn || next.randomTarget) return false;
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
            // Extra rolls must occur before any queued intent or damage.
            if (b.loopCount < 999900 && !b.monsters.extraRollMoveOnTurn.test(i) &&
                !b.monsters.skipTurn[i] && m.id != MonsterId::INVALID && !m.isDying() && !m.isEscaping() &&
                advanceEnemyMove(b, m)) ++b.monsterTurnIdx;
            else b.monsters.doMonsterTurn(b);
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
