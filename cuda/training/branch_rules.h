#pragma once
#include "training/phase_step.h"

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

inline bool step(sts::BattleContext &b) { return stepPhase(b, training_battle::phase(b)); }
#undef STS_BRANCH_FUNCTION
} // namespace successor_branches
