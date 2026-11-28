// Advance a committed End Turn until a player choice or the first event
// requiring the general interpreter. Every return preserves the next event.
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
    } else return false;
    return true;
}

inline bool advanceEnemyPhase(BattleContext &b) {
    while (b.loopCount < 999900 && b.turn <= 500 && b.monsters.monstersAlive >= 0 &&
           b.inputState == InputState::EXECUTING_ACTIONS && b.outcome == Outcome::UNDECIDED) {
        if (!b.actionQueue.isEmpty()) {
            if (!advanceTurnEffect(b)) return false;
        } else if (!b.cardQueue.isEmpty() || b.monsters.areMonstersBasicallyDead()) {
            return false;
        } else if (b.monsterTurnIdx < b.monsters.monsterCount) {
            const int i = b.monsterTurnIdx;
            if (b.monsters.extraRollMoveOnTurn.test(i)) return false;
            auto &m = b.monsters.arr[i];
            if (m.id != MonsterId::INVALID && !m.isDying() && !m.isEscaping()) {
                if (b.monsters.skipTurn[i]) b.monsters.skipTurn.set(i, false);
                else if (!advanceEnemyMove(b, m)) return false;
            }
            ++b.monsterTurnIdx;
        } else {
            b.monsters.skipTurn.reset();
            if (!b.turnHasEnded) {
                if (b.endTurnQueued || b.player.hasRelic<R::UNCEASING_TOP>()) return false;
                b.setState(InputState::PLAYER_NORMAL);
                ++b.loopCount;
                return true;
            }
            // Value-only leaves drain arbitrary end-of-round callbacks.
            if (b.stopAfterEnemyTurn) return false;
            b.afterMonsterTurns();
        }
        ++b.loopCount;
    }
    return false;
}
} // namespace training_battle
