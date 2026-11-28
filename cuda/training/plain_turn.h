// A complete player decision for ordinary single-hit and block cards. Decline
// before changing the branch if any action, choice or RNG draw may intervene.
#pragma once
namespace training_battle {
inline bool preparePlainCard(const BattleContext &b, const CardQueueItem &item, QuietEffect &effect) {
    if (b.outcome != Outcome::UNDECIDED || !b.actionQueue.isEmpty() || b.turnHasEnded ||
        b.endTurnQueued || b.monsterTurnIdx < b.monsters.monsterCount || b.monsters.monstersAlive < 1 ||
        b.loopCount > 999996 || b.turn > 500 || b.player.cardsPlayedThisTurn >= 100)
        return false;
#ifdef STS_ENABLE_RULE_TRACE
    if (b.atomicStepObserver) return false;
#endif
    const auto &card = item.card;
    if (item.isEndTurn || item.autoplay || item.randomTarget || !item.triggerOnUse ||
        item.purgeOnUse || item.exhaustOnUse || card.doesExhaust()) return false;
    const auto type = card.getType();
    if (type != CardType::ATTACK && type != CardType::SKILL) return false;
    if (b.cards.handPainCount || b.player.hasStatus<PS::THOUSAND_CUTS>() ||
        b.player.hasStatus<PS::REBOUND>() || b.player.hasStatus<PS::CORRUPTION>() ||
        b.player.hasRelic<R::UNCEASING_TOP>()) return false;
    constexpr auto afterCard = (1ull << int(MS::TIME_WARP)) | (1ull << int(MS::SLOW)) |
                               (1ull << int(MS::BEAT_OF_DEATH));
    if ((b.monsters.arr[0].statusBits & afterCard) || b.monsters.areMonstersBasicallyDead() ||
        (type == CardType::ATTACK ? hasCardListener<CardType::ATTACK>(b)
                                  : hasCardListener<CardType::SKILL>(b))) return false;
    if (card.requiresTarget() && (item.target < 0 || item.target >= b.monsters.monsterCount ||
                                  !b.monsters.arr[item.target].isTargetable())) return false;
    if (!card.canUse(b, item.target, false)) return false;
    PendingInstruction op;
    if (!b.plainCardOperands(card, item.target, op)) return false;
    effect = quietEffect(b, op);
    return effect.ready;
}

inline void settlePlainCard(BattleContext &b, const QuietEffect &effect) {
    // All four native iterations have known successors: pay for the card,
    // resolve its effect, discard it, return control to the player.
    b.curCardQueueItem = b.cardQueue.popFront();
    auto &played = b.curCardQueueItem.card;
    ++b.player.cardsPlayedThisTurn;
    if (played.getType() == CardType::ATTACK) ++b.player.attacksPlayedThisTurn;
    else ++b.player.skillsPlayedThisTurn;
    if (played.requiresTarget()) b.player.lastTargetedMonster = b.curCardQueueItem.target;
    b.cards.removeFromHandById(played.uniqueId);
    if (played.costForTurn > 0 && !played.isFreeToPlay(b)) b.player.useEnergy(played.costForTurn);
    effect.apply(b);
    played.freeToPlayOnce = false;
    b.cards.moveToDiscardPile(played);
    b.applyPowersToHand();
    b.monsters.skipTurn.reset();
    b.loopCount += 4;
    b.setState(InputState::PLAYER_NORMAL);
}
} // namespace training_battle

bool sts::BattleContext::tryPlainPlayerCard() {
    if (inputState != InputState::EXECUTING_ACTIONS || cardQueue.size != 1) return false;
    training_battle::QuietEffect effect;
    if (!training_battle::preparePlainCard(*this, cardQueue.front(), effect)) return false;
    training_battle::settlePlainCard(*this, effect);
    return true;
}
