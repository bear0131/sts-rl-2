// Start an ordered End Turn. On return the next pending hook belongs to this
// branch. A rejected admission has consumed neither the action nor its RNG.
#pragma once
namespace training_battle {
inline bool beginTurnDecision(sts::BattleContext &b) {
    using namespace sts;
    if (b.inputState != InputState::PLAYER_NORMAL || b.outcome != Outcome::UNDECIDED ||
        !b.actionQueue.isEmpty() || !b.cardQueue.isEmpty() || b.turnHasEnded || b.endTurnQueued ||
        b.monsterTurnIdx < b.monsters.monsterCount || b.monsters.monstersAlive < 1 ||
        b.monsters.areMonstersBasicallyDead() || b.turn > 500 || b.loopCount >= 1000000)
        return false;
#ifdef STS_ENABLE_RULE_TRACE
    if (b.atomicStepObserver) return false;
#endif
    b.endTurn();
    b.inputState = InputState::EXECUTING_ACTIONS;
    ++b.loopCount;
    b.curCardQueueItem = b.cardQueue.popFront();
    b.callEndOfTurnActions();
    return true;
}
} // namespace training_battle
