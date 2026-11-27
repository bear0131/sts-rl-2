// A complete player decision for ordinary single-hit and block cards. Decline
// before changing the branch if any action, choice or RNG draw may intervene.
#pragma once
bool sts::BattleContext::tryPlainPlayerCard() {
    using namespace sts;
    using namespace training_battle;
    if (inputState != InputState::EXECUTING_ACTIONS || outcome != Outcome::UNDECIDED ||
        !actionQueue.isEmpty() || cardQueue.size != 1 || turnHasEnded || endTurnQueued ||
        monsterTurnIdx < monsters.monsterCount || monsters.monstersAlive < 1 ||
        loopCount > 999996 || turn > 500 || player.cardsPlayedThisTurn >= 100)
        return false;
#ifdef STS_ENABLE_RULE_TRACE
    if (atomicStepObserver) return false;
#endif
    const auto &item = cardQueue.front();
    const auto &card = item.card;
    if (item.isEndTurn || item.autoplay || item.randomTarget || !item.triggerOnUse ||
        item.purgeOnUse || item.exhaustOnUse || card.doesExhaust()) return false;
    const auto type = card.getType();
    if (type != CardType::ATTACK && type != CardType::SKILL) return false;
    if (cards.handPainCount || player.hasStatus<PS::THOUSAND_CUTS>() ||
        player.hasStatus<PS::REBOUND>() || player.hasStatus<PS::CORRUPTION>() ||
        player.hasRelic<R::UNCEASING_TOP>()) return false;
    constexpr auto afterCard = (1ull << int(MS::TIME_WARP)) | (1ull << int(MS::SLOW)) |
                               (1ull << int(MS::BEAT_OF_DEATH));
    if ((monsters.arr[0].statusBits & afterCard) || monsters.areMonstersBasicallyDead() ||
        (type == CardType::ATTACK ? hasCardListener<CardType::ATTACK>(*this)
                                  : hasCardListener<CardType::SKILL>(*this))) return false;
    if (card.requiresTarget() && (item.target < 0 || item.target >= monsters.monsterCount ||
                                  !monsters.arr[item.target].isTargetable())) return false;
    if (!card.canUse(*this, item.target, false)) return false;
    PendingInstruction op;
    if (!plainCardOperands(card, item.target, op)) return false;
    const auto effect = quietEffect(*this, op);
    if (!effect.ready) return false;

    // All four native iterations have known successors: pay for the card,
    // resolve its effect, discard it, return control to the player.
    curCardQueueItem = cardQueue.popFront();
    auto &played = curCardQueueItem.card;
    ++player.cardsPlayedThisTurn;
    if (type == CardType::ATTACK) ++player.attacksPlayedThisTurn;
    else ++player.skillsPlayedThisTurn;
    if (played.requiresTarget()) player.lastTargetedMonster = curCardQueueItem.target;
    cards.removeFromHandById(played.uniqueId);
    if (played.costForTurn > 0 && !played.isFreeToPlay(*this)) player.useEnergy(played.costForTurn);
    effect.apply(*this);
    played.freeToPlayOnce = false;
    cards.moveToDiscardPile(played);
    applyPowersToHand();
    monsters.skipTurn.reset();
    loopCount += 4;
    setState(InputState::PLAYER_NORMAL);
    return true;
}
