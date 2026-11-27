// Each iteration commits exactly once. A rejected phase leaves the branch at
// the top of the original rules loop, including its counter and pending RNG.
#pragma once
#include "combat/BattleContext.h"

namespace training_battle {
enum class Phase {
    limit, finished, effect, card, victory, enemy, enemyBoundary,
    nextTurn, endTurn, emptyHand, decision
};

inline bool atLimit(const sts::BattleContext &b) {
    return b.loopCount >= 1000000 || b.monsters.monstersAlive < 0 || b.turn > 500;
}
inline bool executing(const sts::BattleContext &b) {
    using namespace sts;
    return b.inputState == InputState::EXECUTING_ACTIONS &&
           b.outcome != Outcome::PLAYER_LOSS && b.outcome != Outcome::PLAYER_ESCAPE;
}
inline Phase phase(sts::BattleContext &b) {
    using namespace sts;
    if (atLimit(b)) return Phase::limit;
    if (!executing(b)) return Phase::finished;
    if (!b.actionQueue.isEmpty()) return Phase::effect;
    if (b.outcome != Outcome::UNDECIDED) return Phase::finished;
    if (!b.cardQueue.isEmpty()) return Phase::card;
    if (b.monsters.areMonstersBasicallyDead()) return Phase::victory;
    if (b.monsterTurnIdx < b.monsters.monsterCount) return Phase::enemy;
    if (b.turnHasEnded) return b.stopAfterEnemyTurn ? Phase::enemyBoundary : Phase::nextTurn;
    if (b.endTurnQueued) return Phase::endTurn;
    if (b.cards.cardsInHand == 0 && b.player.hasRelic<R::UNCEASING_TOP>())
        return Phase::emptyHand;
    return Phase::decision;
}

template<class Rules>
bool advance(sts::BattleContext &b, Rules &rules) {
    using namespace sts;
    while (true) {
        const Phase next = phase(b);
        if (next == Phase::effect) {
            // Drain consecutive operations from this card or turn in place.
            // A handler can interrupt for a choice, finish combat or hit a limit.
            do {
                if (!rules.accepts(Phase::effect, b) || !rules.effect(b)) return false;
            } while (!b.actionQueue.isEmpty() && executing(b) && !atLimit(b));
            continue;
        }
        if (next == Phase::limit || !rules.accepts(next, b)) return false;
        ++b.loopCount;
        switch (next) {
        case Phase::finished: return true;
        case Phase::effect: return false; // drained above
        case Phase::card: rules.card(b); break;
        case Phase::victory:
            b.outcome = Outcome::PLAYER_VICTORY;
            return true;
        case Phase::enemy: rules.enemy(b); break;
        case Phase::enemyBoundary:
            b.monsters.skipTurn.reset();
            rules.enemyBoundary(b);
            return true;
        case Phase::nextTurn:
            b.monsters.skipTurn.reset();
            rules.nextTurn(b);
            break;
        case Phase::endTurn:
            b.monsters.skipTurn.reset();
            b.endTurnQueued = false;
            rules.endTurn(b);
            break;
        case Phase::emptyHand:
            b.monsters.skipTurn.reset();
            rules.drawOne(b);
            if (!b.actionQueue.isEmpty()) break;
            b.inputState = InputState::PLAYER_NORMAL;
            return true;
        case Phase::decision:
            b.monsters.skipTurn.reset();
            b.inputState = InputState::PLAYER_NORMAL;
            return true;
        case Phase::limit: return false;
        }
    }
}
} // namespace training_battle
