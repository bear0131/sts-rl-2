#pragma once
#include "training/advance.h"

namespace successor_branches {
#ifdef __CUDACC_RTC__
#define STS_BRANCH_FUNCTION __device__ __noinline__
#else
#define STS_BRANCH_FUNCTION inline
#endif
inline void enqueuePlayerCard(sts::BattleContext &b, sts::search::Action a) {
    b.addToBotCard(sts::CardQueueItem(b.cards.hand[a.getSourceIdx()], a.getTargetIdx(), b.player.energy));
    b.inputState = sts::InputState::EXECUTING_ACTIONS;
}

// Start the native button but leave its pending effects in the branch. In
// particular, a partial grid pick returns control without draining that queue.
STS_BRANCH_FUNCTION bool begin(sts::BattleContext &b, sts::search::Action a) {
    using Kind = sts::search::ActionType;
    switch (a.getActionType()) {
    case Kind::CARD:
        enqueuePlayerCard(b, a);
        return true;
    case Kind::POTION:
        if (a.getTargetIdx() > 5)
            b.discardPotion(a.getSourceIdx());
        else
            b.drinkPotion(a.getSourceIdx(), a.getTargetIdx());
        break;
    case Kind::SINGLE_CARD_SELECT:
        if (!executeSingleCardSelectActionHelper(b, a))
            return false;
        break;
    case Kind::MULTI_CARD_SELECT:
        executeMultiCardSelectActionHelper(b, a);
        break;
    case Kind::END_TURN:
        b.endTurn();
        break;
    default:
        device_state::require(false);
    }
    b.inputState = sts::InputState::EXECUTING_ACTIONS;
    return true;
}

// A scheduled item owns exactly one battle. Finish at the same loop boundary
// as the simulator. The task can give up the worker between any two effects.
STS_BRANCH_FUNCTION bool step(sts::BattleContext &b) {
    using training_battle::Phase;
    using namespace sts;
    const Phase phase = training_battle::phase(b);
    ++b.loopCount;
    switch (phase) {
    case Phase::limit:
        b.outcome = Outcome::PLAYER_LOSS;
        return false;
    case Phase::finished:
        return false;
    case Phase::effect: {
        auto action = std::move(b.actionQueue.popFront());
        action(b);
        return true;
    }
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
