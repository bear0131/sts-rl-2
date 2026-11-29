#pragma once
#include "training/advance.h"

namespace successor_branches {
#ifdef __CUDACC_RTC__
#define STS_BRANCH_FUNCTION __device__ __noinline__
#else
#define STS_BRANCH_FUNCTION inline
#endif
// A scheduled item owns exactly one battle. Finish at the same loop boundary
// as the simulator. The task can give up the worker between any two effects.
STS_BRANCH_FUNCTION bool stepPhase(sts::BattleContext &b, training_battle::Phase phase) {
    using training_battle::Phase;
    using namespace sts;
    ++b.loopCount;
    switch (phase) {
    case Phase::limit:
        b.outcome = Outcome::PLAYER_LOSS;
        return false;
    case Phase::finished:
        return false;
    case Phase::effect:
        b.actionQueue.runFront(b);
        return true;
    case Phase::card:
        b.playCardQueueItem(b.cardQueue.popFront());
        return true;
    case Phase::victory:
        b.outcome = Outcome::PLAYER_VICTORY;
        return false;
    case Phase::enemy:
        b.monsters.doMonsterTurn(b);
        return true;
    default:
        break;
    }
    b.monsters.skipTurn.reset();
    switch (phase) {
    case Phase::enemyBoundary:
        b.enterPostEnemyTurnBoundary();
        return false;
    case Phase::nextTurn:
        b.afterMonsterTurns();
        return true;
    case Phase::endTurn:
        b.endTurnQueued = false;
        b.onTurnEnding();
        return true;
    case Phase::emptyHand:
        b.drawCards(1);
        if (!b.actionQueue.isEmpty())
            return true;
        break;
    case Phase::decision:
        break;
    default:
        device_state::require(false);
    }
    b.inputState = InputState::PLAYER_NORMAL;
    return false;
}
#undef STS_BRANCH_FUNCTION
} // namespace successor_branches
