void BattleInstruction::execute(BattleContext &battle) const {
    if (op.id > 0) {
        ProgramEffect::applyNumbered(op, battle);
    } else if (op.id < 0) {
        OpeningAction{static_cast<OpeningAction::Kind>(-1 - op.id), op.args[0], op.args[1], op.args[2]}(battle);
    } else {
        assert(list);
        for (const auto &entry : *list) battle.cards.createTempCardInHand(battle, entry.card);
    }
}

// Run the actions emitted by AbstractRoom::endTurn up to the first point
// where an earlier callback can intervene. The normal path never builds the
// clear/discard/end/start instruction chain in the branch's effect ring.
void BattleContext::settleTurnEnd() {
    player.applyEndOfTurnPowers(*this);
    cards.resetAttributesAtEndOfTurn();
    if (!actionQueue.isEmpty() || outcome != Outcome::UNDECIDED ||
        inputState != InputState::EXECUTING_ACTIONS || monsters.monstersAlive < 0 ||
        turn > 500 || loopCount > 999994) {
        actionQueue.pushBack(emit_ClearCardQueue());
        actionQueue.pushBack(emit_DiscardAtEndOfTurn());
        actionQueue.pushBack(emit_UnnamedEndOfTurnAction());
        return;
    }
    cardQueue.clear();
    loopCount += 2; // ClearCardQueue and DiscardAtEndOfTurn.
    for (int i = 0; i < cards.cardsInHand; ++i) {
        const auto &c = cards.hand[i];
        if (c.isEthereal() || c.hasSelfRetain() || c.retain) {
            // Exhaust, discard, and restore can insert effects ahead of this
            // continuation. Later callbacks can also append behind it.
            actionQueue.pushBack(emit_UnnamedEndOfTurnAction());
            discardAtEndOfTurn();
            return;
        }
    }
    if (!player.hasRelic<R::RUNIC_PYRAMID>() && !player.hasStatus<PS::EQUILIBRIUM>()) {
        discardAtEndOfTurnHelper();
        ++loopCount;
    }
    loopCount += 2; // UnnamedEndOfTurnAction and EndTurnAction.
    turnHasEnded = true;
    if (!skipMonsterTurn) {
        ++loopCount;
        monsterTurnIdx = 0;
        monsters.applyPreTurnLogic(*this);
    }
}

// Own a branch through its next observable choice, terminal result or explicit
// post-enemy boundary. The game handlers may insert effects at either end,
// interrupt for a card selection, or retain an effect after victory.
void BattleContext::resolveDecision() {
    for (;;) {
        if (++loopCount > 1000000 || monsters.monstersAlive < 0 || turn > 500) {
            outcome = Outcome::PLAYER_LOSS;
            return;
        }
        if (inputState != InputState::EXECUTING_ACTIONS ||
            outcome == Outcome::PLAYER_LOSS || outcome == Outcome::PLAYER_ESCAPE) return;
        if (!actionQueue.isEmpty()) {
            do {
                actionQueue.runFront(*this);
                if (actionQueue.isEmpty() || inputState != InputState::EXECUTING_ACTIONS ||
                    outcome == Outcome::PLAYER_LOSS || outcome == Outcome::PLAYER_ESCAPE ||
                    loopCount >= 1000000 || monsters.monstersAlive < 0 || turn > 500) break;
                ++loopCount;
            } while (true);
            continue;
        }
        if (outcome != Outcome::UNDECIDED) return;
        if (!cardQueue.isEmpty()) {
            playCardQueueItem(cardQueue.popFront(), true);
            continue;
        }
        if (monsters.areMonstersBasicallyDead()) {
            outcome = Outcome::PLAYER_VICTORY;
            return;
        }
        if (monsterTurnIdx < monsters.monsterCount) {
            monsters.doMonsterTurn(*this);
            continue;
        }
        monsters.skipTurn.reset();
        if (turnHasEnded) {
            if (stopAfterEnemyTurn) {
                enterPostEnemyTurnBoundary();
                return;
            }
            afterMonsterTurns();
            continue;
        }
        if (endTurnQueued) {
            endTurnQueued = false;
            settleTurnEnd();
            continue;
        }
        if (!cards.cardsInHand && player.hasRelic<R::UNCEASING_TOP>()) {
            drawCards(1);
            if (!actionQueue.isEmpty()) continue;
        }
        inputState = InputState::PLAYER_NORMAL;
        return;
    }
}

void BattleContext::executeActions() {
    if (!tryPlainPlayerCard()) resolveDecision();
}
