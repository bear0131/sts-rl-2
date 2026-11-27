// Entered after the end-of-turn powers have run. If any effect, retain, or
// exhaust needs ordered execution, the caller appends the original sequence.
#pragma once
bool sts::BattleContext::tryBeginEnemyTurn() {
#ifdef STS_ENABLE_RULE_TRACE
    if (atomicStepObserver) return false;
#endif
    if (!actionQueue.isEmpty() || outcome != Outcome::UNDECIDED ||
        inputState != InputState::EXECUTING_ACTIONS || loopCount > 999994 ||
        monsters.monstersAlive < 0 || turn > 500) return false;
    for (int i = 0; i < cards.cardsInHand; ++i) {
        const auto &c = cards.hand[i];
        if (c.isEthereal() || c.hasSelfRetain() || c.retain) return false;
    }
    cards.resetAttributesAtEndOfTurn();
    cardQueue.clear();
    const bool discard = !player.hasRelic<R::RUNIC_PYRAMID>() && !player.hasStatus<PS::EQUILIBRIUM>();
    if (discard) discardAtEndOfTurnHelper();
    turnHasEnded = true;
    // ClearCardQueue, DiscardAtEndOfTurn, [DiscardAtEndOfTurnHelper],
    // UnnamedEndOfTurnAction, EndTurnAction, [MonsterStartTurnAction].
    loopCount += 4 + int(discard) + int(!skipMonsterTurn);
    if (!skipMonsterTurn) {
        monsterTurnIdx = 0;
        monsters.applyPreTurnLogic(*this);
    }
    return true;
}
