// Consume the player half of End Turn through the first enemy event. The
// caller can resume executeActions() here without replaying input or RNG.
#pragma once
namespace training_battle {
inline bool beginEnemyPhase(sts::BattleContext &b) {
    using namespace sts;
    if (b.inputState != InputState::PLAYER_NORMAL || b.outcome != Outcome::UNDECIDED ||
        !b.actionQueue.isEmpty() || !b.cardQueue.isEmpty() || b.turnHasEnded || b.endTurnQueued ||
        b.monsterTurnIdx < b.monsters.monsterCount || b.monsters.monstersAlive < 1 ||
        b.monsters.areMonstersBasicallyDead() || b.turn > 500 || b.loopCount > 999980)
        return false;
#ifdef STS_ENABLE_RULE_TRACE
    if (b.atomicStepObserver) return false;
#endif
    const auto &p = b.player;
    if (!p.endTurnPowerOrder.empty() || p.orbSlots || p.hasStatus<PS::METALLICIZE>() ||
        p.hasStatus<PS::PLATED_ARMOR>() ||
        (p.hasStatus<PS::LIKE_WATER>() && p.stance == Stance::CALM)) return false;
    for (auto relic : b.onEndTurnRelicOrder) {
        if ((relic == R::ORICHALCUM && p.block > 0) ||
            (relic == R::STONE_CALENDAR && b.turn != 6)) continue;
        return false;
    }
    for (int i = 0; i < b.cards.cardsInHand; ++i) {
        const auto &card = b.cards.hand[i];
        if (card.isEthereal() || card.hasSelfRetain() || card.retain) return false;
        switch (card.id) {
            case CardId::BURN: case CardId::DECAY: case CardId::DOUBT:
            case CardId::SHAME: case CardId::REGRET: return false;
            default: break;
        }
    }

    // Keep limbo and the ring cursor observable in a save at the next choice.
    b.endTurn();
    b.inputState = InputState::EXECUTING_ACTIONS;
    b.curCardQueueItem = b.cardQueue.popFront();
    b.monsters.skipTurn.reset();
    b.endTurnQueued = false;
    b.cards.resetAttributesAtEndOfTurn();
    b.cardQueue.clear();
    const bool discard = !p.hasRelic<R::RUNIC_PYRAMID>() && !p.hasStatus<PS::EQUILIBRIUM>();
    if (discard) b.discardAtEndOfTurnHelper();
    b.turnHasEnded = true;
    // End-turn card, onTurnEnding, clear, discard, optional discard helper,
    // unnamed end action, end action and optional enemy start.
    b.loopCount += 6 + int(discard) + int(!b.skipMonsterTurn);
    if (!b.skipMonsterTurn) {
        b.monsterTurnIdx = 0;
        b.monsters.applyPreTurnLogic(b);
    }
    return true;
}
} // namespace training_battle
