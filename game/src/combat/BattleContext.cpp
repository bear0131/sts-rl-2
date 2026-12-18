//
// Created by gamerpuppy on 7/4/2021.
//

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include "combat/BattleContext.h"
#include "game/CombatExitRelics.h"
#include "game/GameContext.h"
#include "game/Game.h"
#include "combat/RoomOpening.h"

using namespace sts;

namespace sts {
    thread_local BattleContext *g_debug_bc;
}

namespace {
bool hasBossMonster(const MonsterGroup &monsters) {
    // Both Smoke Bomb and Slaver's Collar inspect actual enemy types, not the
    // room class. Dead Boss entities remain relevant (e.g. Slime Boss split).
    for (int i = 0; i < monsters.monsterCount; ++i) {
        switch (monsters.arr[i].id) {
            case MonsterId::SLIME_BOSS:
            case MonsterId::THE_GUARDIAN:
            case MonsterId::HEXAGHOST:
            case MonsterId::BRONZE_AUTOMATON:
            case MonsterId::THE_CHAMP:
            case MonsterId::THE_COLLECTOR:
            case MonsterId::AWAKENED_ONE:
            case MonsterId::DONU:
            case MonsterId::DECA:
            case MonsterId::TIME_EATER:
            case MonsterId::CORRUPT_HEART:
                return true;
            default:
                break;
        }
    }
    return false;
}
}


// assume all bc fields have just been initialized by in class member initializers
void BattleContext::init(const GameContext &gc) {
    init(gc, gc.info.encounter);
}

void BattleContext::init(const GameContext &gc, MonsterEncounter encounterToInit) {
    const int buff = gc.curRoom == Room::ELITE && gc.map->burningEliteX == gc.curMapNodeX &&
                     gc.map->burningEliteY == gc.curMapNodeY ? gc.map->burningEliteBuff : -1;
    startRoomBattle(*this, gc, encounterToInit, buff, hasBossMonster);
}

// this doesnt apply powers in order, so if that matters in the future all relics will have to be sorted
void BattleContext::initRelics(const GameContext &gc) {
    prepareOpeningRelics(*this, gc, hasBossMonster);
}

void BattleContext::exitBattle(GameContext &g) const {
    // do this first so that darkstone periapt is overridden by curHp and maxHp are set afterwards
    const auto &m = monsters.arr[0];
    if (m.id == MonsterId::WRITHING_MASS && m.miscInfo == Monster::IMPLANT_PENDING) {
        if (player.hasRelic<R::OMAMORI>()) {
            --g.relics.getRelicValueRef(RelicId::OMAMORI);
        } else {
            g.deck.obtain(g, CardId::PARASITE);

        }
    }

    g.potionCount = potionCount;
    g.potions = potions;

    // not sure its really necessary to sync these every time, (i believe colosseum is the only time two battles occur on the same floor)
    g.aiRng = aiRng;
    g.cardRandomRng = cardRandomRng;
    if (!g.fixedRewardWorldline) g.miscRng = miscRng;
    g.monsterHpRng = monsterHpRng;
    if (!g.fixedRewardWorldline) g.potionRng = potionRng;
    g.shuffleRng = shuffleRng;

    g.curHp = player.curHp;
    g.maxHp = player.maxHp;
    g.gold = player.gold;


    if (player.lessonLearnedUpgrades > 0 && outcome == Outcome::PLAYER_VICTORY) {
        g.deck.upgradeRandomCards(g.miscRng, player.lessonLearnedUpgrades);
    }

    // relic counters
    updateRelicsOnExit(g);

    // cards
    updateCardsOnExit(g.deck);

    g.info.stolenGold = 0;
    if (outcome != Outcome::PLAYER_ESCAPE && requiresStolenGoldCheck()) {
        for (int i = 0; i < monsters.monsterCount; ++i) {
            const auto &m = monsters.arr[i];

            const bool canHaveStolenGold = m.id == MonsterId::LOOTER || m.id == MonsterId::MUGGER;
            const bool escaped = m.curHp > 0 && (m.moveHistory[0] == MMID::LOOTER_ESCAPE ||
                                                 m.moveHistory[0] == MMID::MUGGER_ESCAPE);

            if (canHaveStolenGold && !escaped) {
                g.info.stolenGold += m.miscInfo;
            }
        }
    }

    if (outcome == Outcome::PLAYER_LOSS) {
        g.outcome = GameOutcome::PLAYER_LOSS;
    } else if (outcome == Outcome::PLAYER_ESCAPE) {
        g.afterEscape();
    } else {
        // player victory
        g.regainControl();
    }

    BattleContext::sum.fetch_add(g.curHp + g.maxHp + g.gold + g.act
            + g.ascension + g.floorNum + potionRng.counter + cardRandomRng.counter,
            std::memory_order_relaxed);
}

void BattleContext::updateRelicsOnExit(GameContext &g) const {
    const bool survived = player.curHp > 0 &&
        (outcome == Outcome::PLAYER_VICTORY || outcome == Outcome::PLAYER_ESCAPE);
    applyCombatExitRelics(g, player, survived, player.hasRelic<R::LIZARD_TAIL>());
}

void cardOnExit(const CardInstance &c, Deck &deck) {
    const auto isDeckCard = c.uniqueId < deck.size();
    if (!isDeckCard) {
        return;
    }

    const auto deckIdx = c.uniqueId;
    auto &deckCard = deck.cards[deckIdx];

    if (c.getId() == CardId::RITUAL_DAGGER) {
        deckCard.misc = c.specialData;
    }

    if (c.getId() == CardId::GENETIC_ALGORITHM) {
        deckCard.misc = c.specialData;
    }
}

void BattleContext::updateCardsOnExit(Deck &deck) const {
    for (const auto &c : cards.drawPile) {
        cardOnExit(c, deck);
    }

    for (const auto &c : cards.discardPile) {
        cardOnExit(c, deck);
    }

    for (const auto &c : cards.exhaustPile) {
        cardOnExit(c, deck);
    }

    for (int i = 0; i < cards.cardsInHand; ++i) {
        cardOnExit(cards.hand[i], deck);
    }

//    if (curCardQueueItem)

}


void BattleContext::setRequiresStolenGoldCheck(bool value) {
    miscBits.set(0, value);
}

bool BattleContext::requiresStolenGoldCheck() const {
    return miscBits.test(0);
}

int BattleContext::getMonsterTurnNumber() const {
    return turn+1; // todo;
}

void BattleContext::setState(InputState s) {
    inputState = s;
}

void BattleContext::addToTop(const Action &a) {
    actionQueue.pushFront(a);
}

void BattleContext::addToBot(const Action &a) {
    actionQueue.pushBack(a);
}

// todo remove or replace other method that does this
void BattleContext::addToTopCard(CardQueueItem item) {
    cardQueue.pushFront(item);
}

void BattleContext::addToBotCard(CardQueueItem item) {
    cardQueue.pushBack(item);
}

void BattleContext::checkCombat() {
    if (outcome == Outcome::PLAYER_VICTORY) {
        clearPostCombatActions();
    }
}

void BattleContext::clearPostCombatActions() {
    cleanCardQueue(); // this is actually done when monsters are damaged but we can do here?
    actionQueue.clearOnCombatVictory();
}

void BattleContext::cleanCardQueue() {
    // todo
    // not sure where this matters, as we don't queue more than 1 item at a time in the hand
}

bool BattleContext::isCardPlayAllowed() const {
    if (player.hasRelic<R::VELVET_CHOKER>() && player.cardsPlayedThisTurn >= 6) {
        return false;
    }

    if (cards.handNormalityCount && player.cardsPlayedThisTurn >= 3) {
        return false;
    }

    return true;
}

void BattleContext::executeActions() {
    // todo find a place for checking where card queue is empty and player doesn't have control for calling onEndingTurn
    sum.fetch_add(1, std::memory_order_relaxed);
    g_debug_bc = this;

    while (true)
    {
        if (++loopCount > 1000000 || monsters.monstersAlive < 0 || turn > 500) {
            // something went wrong
            if (turn > 500) {
                outcome = Outcome::PLAYER_LOSS;
                break;
            }

            // Dump the broken state for diagnosis (this is how the slime-split
            // bug was tracked down). The old code then assert(false)'d, which is
            // a no-op under NDEBUG and — crucially — did NOT break, so the loop
            // re-entered this branch every iteration and dumped the whole
            // BattleContext a million times (the log spam). Keep the dump, but
            // fail closed: record the loss and break so it prints exactly once.
            std::cerr << seed << std::endl;
            std::cout << *this << '\n';
            assert(false);
            outcome = Outcome::PLAYER_LOSS;
            break;
        }

        if (inputState != InputState::EXECUTING_ACTIONS) {
            break;
        }

        if (outcome == Outcome::PLAYER_LOSS || outcome == Outcome::PLAYER_ESCAPE) {
            break;
        }

        if (!actionQueue.isEmpty()) {
            // do a action
            auto a = std::move(actionQueue.popFront());
            a(*this);
#ifdef STS_ENABLE_RULE_TRACE
            if (atomicStepObserver) {
                atomicStepObserver(*this);
            }
#endif
            continue;
        }

        if (outcome != Outcome::UNDECIDED) {
            break;
        }

        if (!cardQueue.isEmpty()) {
            // play a card queue item
            auto item = cardQueue.popFront();
            playCardQueueItem(item);
#ifdef STS_ENABLE_RULE_TRACE
            if (atomicStepObserver) {
                atomicStepObserver(*this);
            }
#endif
            continue;
        }

        // Empty card piles are not a terminal condition. Potions, generated
        // cards and passive effects may still win; return normal control and
        // let actual death/escape/victory or the existing budget settle it.

        // Use the same explicit death/escape/rebirth predicate as damage and
        // target selection; do not silently rewrite a cached count to win.
        if (monsters.areMonstersBasicallyDead()) {
            outcome = Outcome::PLAYER_VICTORY;
            break;
        }

        if (monsterTurnIdx < monsters.monsterCount) {
            // do a monster turn
            monsters.doMonsterTurn(*this);
#ifdef STS_ENABLE_RULE_TRACE
            if (atomicStepObserver) {
                atomicStepObserver(*this);
            }
#endif
            continue;
        }
        monsters.skipTurn.reset();

        if (outcome != Outcome::UNDECIDED) {
            break;
        }

        if (turnHasEnded) {
            // after all monster turns
            if (stopAfterEnemyTurn) {
                // All queued effects from every enemy have completed.  Settle
                // the deterministic end-of-round state, but do not run the
                // next player turn's start effects, draw, or energy recharge.
                enterPostEnemyTurnBoundary();
                break;
            }
            afterMonsterTurns();
#ifdef STS_ENABLE_RULE_TRACE
            if (atomicStepObserver) {
                atomicStepObserver(*this);
            }
#endif
            continue;

        }

        if (endTurnQueued) {
            endTurnQueued = false;
            onTurnEnding();
#ifdef STS_ENABLE_RULE_TRACE
            if (atomicStepObserver) {
                atomicStepObserver(*this);
            }
#endif
            continue;

        }

        if (player.hasRelic<R::UNCEASING_TOP>()) {
            // turn cannot have ended here
#ifdef sts_asserts
            assert(!endTurnQueued);
            assert(actionQueue.isEmpty());
            assert(cardQueue.isEmpty());
#endif

            if (cards.cardsInHand == 0) {
                drawCards(1);
#ifdef STS_ENABLE_RULE_TRACE
                if (atomicStepObserver) {
                    atomicStepObserver(*this);
                }
#endif
                // A shuffle or on-draw effect is still part of this draw,
                // not a future player decision. Blocked/empty draws enqueue
                // nothing and must not spin here waiting for a card.
                if (!actionQueue.isEmpty()) continue;
            }
        }

        setState(InputState::PLAYER_NORMAL);
#ifdef STS_ENABLE_RULE_TRACE
        if (atomicStepObserver) {
            atomicStepObserver(*this);
        }
#endif
        break;
    }
}

void BattleContext::playCardQueueItem(CardQueueItem playItem) {
    // if c is null callEndOfTurnActions()
    // if cardQueueSize is 1 and carditem is endTurnAutoplay diable unceasing top

    curCardQueueItem = playItem;
    auto &item = curCardQueueItem;
    auto &c = item.card;

    if (item.isEndTurn) {
        // the game removes this card from limbo - don't think necessary
        callEndOfTurnActions();
        return;
    }


    // if cardQueueItem random target, assign a target
    if (item.randomTarget) {
        item.target = monsters.getRandomMonsterIdx(cardRandomRng);
    }

    const bool canUseCard = item.triggerOnUse && c.canUse(*this, item.target, item.autoplay);
    if (canUseCard) {

        if (c.isFreeToPlay(*this)) {
            c.freeToPlayOnce = true;
        }

        // GameActionManager counts onPlay before checking isDeadOrEscaped.
        // A half-dead Darkling can invalidate a queued copy without rejecting
        // its admission (and without running UseCardAction/onUse callbacks).
        ++player.cardsPlayedThisTurn;
        if (player.cardsPlayedThisTurn > 100 && applyHeavenlyPunishment()) return;

        const bool canUseTarget = !c.requiresTarget() ||
                (item.target >= 0 && item.target < monsters.monsterCount &&
                 monsters.arr[item.target].isTargetable());
        if (canUseTarget) {
            if (c.requiresTarget() && !item.autoplay && !item.randomTarget) {
                player.lastTargetedMonster = static_cast<std::int8_t>(item.target);
            }
            useCard();
        } else if (item.autoplay && !item.purgeOnUse) {
            // PlayTop already removed this physical card from draw. Java drops
            // it, not into exhaust/discard; purge copies never own that cache.
            cards.notifyRemoveFromCombat(c);
        }

    }

    if (!item.triggerOnUse) {
        useNoTriggerCard(); // for burn, decay, doubt, regret and shame,
    } else if (!canUseCard && item.autoplay) {
        // GameActionManager still queues UseCardAction for a failed autoplay.
        // It does not play the card or fire its end-of-turn curse/status effect.
        addToBot(Actions::ResolveUnplayedCard(item));
    }
}

void BattleContext::useCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;

    // AbstractPlayer.useCard makes every autoplayed X card free, including
    // same-UUID Double Tap/Duplication copies, not just PlayTopCard actions.
    // Ordinary autoplay does not itself set a fixed-cost card's free-once flag.
    if (c.cost == -1 && item.autoplay) c.freeToPlayOnce = true;

    item.exhaustOnUse |= c.doesExhaust();

    switch (c.getType()) {
        case CardType::ATTACK:
            useAttackCard();
            onUseAttackCard();
            break;

        case CardType::SKILL:
            useSkillCard();
            onUseSkillCard();
            if (player.hasStatus<PS::CORRUPTION>()) {
                item.exhaustOnUse = true;
            }
            break;

        case CardType::POWER:
            usePowerCard();
            onUsePowerCard();
            break;

        case CardType::STATUS:
        case CardType::CURSE:
            onUseStatusOrCurseCard();
            break;

        default:
            // unreachable
            break;
    }

    player.lastCardTypePlayed = c.getType();
    addToBot(OpeningAction::create(OpeningAction::AfterCardUsed));
    triggerOnOtherCardPlayed(c);

    if (!item.purgeOnUse) { // todo change to checking the card queue item
        cards.removeFromHandById(c.uniqueId);
        if (c.costForTurn > 0 && !c.isFreeToPlay(*this) && !item.autoplay && !(player.hasStatus<PS::CORRUPTION>() && c.getType() == CardType::SKILL)) {
            player.useEnergy(c.costForTurn);
        }
    }
}

void BattleContext::useNoTriggerCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;

    switch (c.id) {
        case CardId::BURN:
            addToTop( Actions::DamagePlayer(c.isUpgraded() ? 4 : 2, true));
            break;

        case CardId::DECAY:
            addToTop( Actions::DamagePlayer(2, true));
            break;

        case CardId::DOUBT:
            player.debuff<PS::WEAK>(1, true);
            break;

        case CardId::REGRET:
            addToTop( Actions::PlayerLoseHp(item.regretCardCount, true));
            break;

        case CardId::SHAME:
            // todo this is fixed just test -> this and doubt are bugged if you are already weak i think. because the apply power action does not create a new power and justapplied is not set to true
            player.debuff<PS::FRAIL>(1, true);
            break;


        default:
            // this can actually be called on any card now because of time warp power

//#ifdef sts_asserts
//            assert(false);
//#endif // sts_asserts
            break;
    }

    cards.removeFromHandById(c.uniqueId);
    addToBot(Actions::DiscardNoTriggerCard()); // todo what if havoc plays one of these
}

void BattleContext::useAttackCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;

    const auto t = item.target;
    const bool up = c.isUpgraded();

    // todo test vigor with multi attacks and necro/double tap
    switch (c.getId()) {
        case CardId::STRIKE_RED:
        case CardId::STRIKE_BLUE:
        case CardId::STRIKE_GREEN:
        case CardId::STRIKE_PURPLE: {
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 9 : 6)) );
            break;
        }

        case CardId::ANGER:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 8 : 6)) );
            addToBot( Actions::MakeTempCardInDiscard(c.makeStatEquivalentCopy(), 1) );
            break;

        case CardId::BASH:
            // technically calculate attack damage is called first, keep note if we optimize addToBot later
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 8)) );
            addToBot( Actions::DebuffEnemy<MS::VULNERABLE>(t, up ? 3 : 2, false) );
            break;

        case CardId::BITE:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 8 : 7)) );
            addToBot( Actions::HealPlayer(up ? 3 : 2) );
            break;

        case CardId::BODY_SLAM:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, player.block)) );
            break;

        case CardId::BLOOD_FOR_BLOOD:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 22 : 18)) );
            break;

        case CardId::BLUDGEON:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 42 : 32)) );
            break;

        case CardId::CARNAGE:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 28 : 20)) );
            break;

        case CardId::CLASH:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 18 : 14)) );
            break;

        case CardId::CLEAVE:  {
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 11 : 8)));
            break;
        }

        case CardId::CLOTHESLINE:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 14 : 12)) );
            addToBot( Actions::DebuffEnemy<MS::WEAK>(t, up ? 3 : 2, false) );
            break;

        case CardId::DRAMATIC_ENTRANCE: {
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 12 : 8)));
            break;
        }

        case CardId::DROPKICK:
            addToBot(Actions::DropkickAction(t, calculateCardDamage(c, t, up ? 8 : 5)));
            break;

        case CardId::FEED:
            addToBot( Actions::FeedAction(t, calculateCardDamage(c, t, up ? 12 : 10), up) );
            break;

        case CardId::FIEND_FIRE:
            addToBot( Actions::FiendFireAction(t, calculateCardDamage(c, t, up ? 10 : 7)) );
            break;

        case CardId::FLASH_OF_STEEL:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 6 : 3)) );
            addToBot( Actions::DrawCards(1) );
            break;

        case CardId::HAND_OF_GREED:
            addToBot( Actions::HandOfGreedAction(t, calculateCardDamage(c, t, up ? 25 : 20), up) );
            break;

        case CardId::HEADBUTT:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 12 : 9)) );
            addToBot( Actions::HeadbuttAction() );
            break;

        case CardId::HEAVY_BLADE: {
            const int dmg1 = 14 + ((up ? 4 : 2) * player.getStatus<PS::STRENGTH>());
            const int dmg2 = calculateCardDamage(c, t, dmg1);
            addToBot( Actions::AttackEnemy(t, dmg2) );
            break;
        }

        case CardId::HEMOKINESIS:
            //  attack enemy should recalculate damage, because we can lose hp and therefore gain strength before the dmg, need to test
           // actually no i dont think that is true ^^
            addToBot( Actions::PlayerLoseHp(2, true) );
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 20 : 15)) );
            break;

        case CardId::IMMOLATE: {
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 28 : 21)));
            addToBot( Actions::MakeTempCardInDiscard({CardId::BURN}, 1) );
            break;
        }

        case CardId::IRON_WAVE: {
            addToBot( Actions::GainBlock(calculateCardBlock(up  ? 7 : 5)) );
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 7 : 5)) );
            break;
        }

        case CardId::MIND_BLAST: {
            const auto damage = calculateCardDamage(c, t, c.cachedBaseDamage);
            addToBot( Actions::AttackEnemy(t, damage) );
            break;
        }

        case CardId::PERFECTED_STRIKE: {
            // PerfectedStrike.countCards visits these three actual piles only.
            // PlayTopCard has already removed an autoplayed card from draw;
            // the combat-wide cache can still include that transient card.
            const auto isStrike = [](const CardInstance &card) { return card.isStrikeCard(); };
            const int strikeCount = static_cast<int>(
                std::count_if(cards.hand.begin(), cards.hand.begin() + cards.cardsInHand, isStrike)
                + std::count_if(cards.drawPile.begin(), cards.drawPile.end(), isStrike)
                + std::count_if(cards.discardPile.begin(), cards.discardPile.end(), isStrike));
            const int strikeDmg = strikeCount * (up ? 3 : 2);
            const int baseDamage = 6 + strikeDmg;
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, baseDamage)) );
            break;
        }

        case CardId::POMMEL_STRIKE:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 9)) );
            addToBot( Actions::DrawCards(up  ? 2 : 1) );
            break;

        case CardId::PUMMEL: {
            const auto attackCount = up ? 5 : 4;
            const auto damage = calculateCardDamage(c, t, 2);
            for (int i = 0; i < attackCount; ++i) {
                addToBot( Actions::AttackEnemy(t, damage) );
            }
            break;
        }

        case CardId::RAMPAGE: {
            const int damage = calculateCardDamage(c, t, 8+c.specialData);
            addToBot( Actions::AttackEnemy(t, damage) );
            // Java's ModifyDamageAction runs after damage, and can be removed
            // by combat victory. It updates all same-UUID live/limbo objects.
            addToBot(Actions::IncreaseCardSpecialData(c.uniqueId, up ? 8 : 5));
            break;
        }

        case CardId::REAPER: {
            addToBot(Actions::ReaperAction(calculateCardDamageMatrix(c, up ? 5 : 4)));
            break;
        }

        case CardId::RECKLESS_CHARGE:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 7)) );
            addToBot( Actions::MakeTempCardInDrawPile({CardId::DAZED}, 1, true) );
            break;

        case CardId::RITUAL_DAGGER:
            addToBot(Actions::RitualDaggerAction(t, calculateCardDamage(c, t, c.specialData),
                                               c.uniqueId, up ? 5 : 3));
            break;

        case CardId::SEARING_BLOW: {
            const int n = c.getUpgradeCount();
            const int baseDmg = n * (n+7) / 2 + 12;
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, baseDmg)) );
            break;
        }

        case CardId::SEVER_SOUL:
            // Java captures damage at use(), before the queued exhausts.
            addToBot( Actions::SeverSoulExhaustAction() );
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 22 : 16)) );
            break;

        case CardId::SWIFT_STRIKE:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 7)) );
            break;

        case CardId::SWORD_BOOMERANG:
            for (int i = 0; i < (up ? 4 : 3); ++i) {
                addToBot(Actions::SwordBoomerangAction(c));
            }
            break;

        case CardId::THUNDERCLAP: {
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 7 : 4)));
            addToBot( Actions::DebuffAllEnemy<MS::VULNERABLE>(1, false) );
            break;
        }

        case CardId::TWIN_STRIKE: { // todo test with breaking block on first hit and drill relic
            const int dmg = calculateCardDamage(c, t, up ? 7 : 5);
            addToBot(Actions::AttackEnemy(t, dmg));
            addToBot(Actions::AttackEnemy(t, dmg));
            break;
        }

        case CardId::UPPERCUT:
            addToBot( Actions::AttackEnemy(t, calculateCardDamage(c, t, 13)) );
            addToBot( Actions::DebuffEnemy<MS::WEAK>(t, up ? 2 : 1, false) );
            addToBot( Actions::DebuffEnemy<MS::VULNERABLE>(t, up ? 2 : 1, false) );
            break;

        case CardId::WHIRLWIND: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            // Java passes the card's current multiDamage into WhirlwindAction,
            // before onUse/onAfterUse callbacks can change powers or piles.
            const auto damageMatrix = calculateCardDamageMatrix(c, up ? 8 : 5);
            addToBot(Actions::WhirlwindAction(damageMatrix, item.energyOnUse,
                                             !(item.freeToPlay || c.freeToPlayOnce)));
            break;
        }

        case CardId::WILD_STRIKE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 17 : 12)));
            addToBot( Actions::MakeTempCardInDrawPile( CardInstance(CardId::WOUND), 1, true) );
            break;

        // ==================== SILENT ATTACKS & SHIV ====================
        case CardId::SHIV:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 6 : 4)));
            break;

        case CardId::ALL_OUT_ATTACK:
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 14 : 10)));
            addToBot({[](BattleContext &bc) { bc.triggerDiscardChoice(1, true); }});
            break;

        case CardId::BACKSTAB:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 15 : 11)));
            break;

        case CardId::BANE: {
            const int dmg = calculateCardDamage(c, t, up ? 10 : 7);
            addToBot(Actions::AttackEnemy(t, dmg));
            addToBot({[t, dmg](BattleContext &bc) {
                if (t >= 0 && t < bc.monsters.monsterCount) {
                    auto &m = bc.monsters.arr[t];
                    if (!m.isDeadOrEscaped() && m.hasStatus<MS::POISON>()) {
                        bc.addToTop(Actions::AttackEnemy(t, dmg));
                    }
                }
            }});
            break;
        }

        case CardId::CHOKE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, 12)));
            addToBot(Actions::DebuffEnemy<MS::CHOKED>(t, up ? 5 : 3, false));
            break;

        case CardId::DAGGER_SPRAY: {
            const auto dm = calculateCardDamageMatrix(c, up ? 6 : 4);
            addToBot(Actions::AttackAllEnemy(dm));
            addToBot(Actions::AttackAllEnemy(dm));
            break;
        }

        case CardId::DAGGER_THROW:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 12 : 9)));
            addToBot(Actions::DrawCards(1));
            addToBot({[](BattleContext &bc) { bc.triggerDiscardChoice(1, false); }});
            break;

        case CardId::DASH:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 13 : 10)));
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 13 : 10)));
            break;

        case CardId::DIE_DIE_DIE:
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 17 : 13)));
            break;

        case CardId::ENDLESS_AGONY:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 6 : 4)));
            break;

        case CardId::EVISCERATE: {
            const int dmg = calculateCardDamage(c, t, up ? 9 : 7);
            for (int i = 0; i < 3; ++i) {
                addToBot(Actions::AttackEnemy(t, dmg));
            }
            break;
        }

        case CardId::FINISHER: {
            const int dmg = calculateCardDamage(c, t, up ? 8 : 6);
            const int count = player.attacksPlayedThisTurn;
            for (int i = 0; i < count; ++i) {
                addToBot(Actions::AttackEnemy(t, dmg));
            }
            break;
        }

        case CardId::FLECHETTES: {
            const int dmg = calculateCardDamage(c, t, up ? 6 : 4);
            addToBot({[t, dmg](BattleContext &bc) {
                int skillCount = 0;
                for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                    if (bc.cards.hand[i].getType() == CardType::SKILL) ++skillCount;
                }
                for (int i = 0; i < skillCount; ++i) {
                    bc.addToTop(Actions::AttackEnemy(t, dmg));
                }
            }});
            break;
        }

        case CardId::FLYING_KNEE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 11 : 8)));
            addToBot(Actions::BuffPlayer<PS::ENERGIZED>(1));
            break;

        case CardId::GLASS_KNIFE: {
            const int base = std::max(0, (up ? 12 : 8) - static_cast<int>(c.specialData));
            const int dmg = calculateCardDamage(c, t, base);
            addToBot(Actions::AttackEnemy(t, dmg));
            addToBot(Actions::AttackEnemy(t, dmg));
            addToBot(Actions::IncreaseCardSpecialData(c.uniqueId, 2));
            break;
        }

        case CardId::GRAND_FINALE:
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 60 : 50)));
            break;

        case CardId::HEEL_HOOK: {
            const int dmg = calculateCardDamage(c, t, up ? 8 : 5);
            addToBot({[t, dmg](BattleContext &bc) {
                if (t >= 0 && t < bc.monsters.monsterCount) {
                    auto &m = bc.monsters.arr[t];
                    if (!m.isDeadOrEscaped() && m.hasStatus<MS::WEAK>()) {
                        bc.addToTop(Actions::DrawCards(1));
                        bc.addToTop(Actions::GainEnergy(1));
                    }
                }
                bc.addToTop(Actions::AttackEnemy(t, dmg));
            }});
            break;
        }

        case CardId::MASTERFUL_STAB:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 16 : 12)));
            break;

        case CardId::NEUTRALIZE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 4 : 3)));
            addToBot(Actions::DebuffEnemy<MS::WEAK>(t, up ? 2 : 1, false));
            break;

        case CardId::POISONED_STAB:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 8 : 6)));
            addToBot(Actions::DebuffEnemy<MS::POISON>(t, up ? 4 : 3, false));
            break;

        case CardId::PREDATOR:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 20 : 15)));
            addToBot(Actions::BuffPlayer<PS::DRAW_CARD_NEXT_TURN>(2));
            break;

        case CardId::QUICK_SLASH:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 12 : 8)));
            addToBot(Actions::DrawCards(1));
            break;

        case CardId::RIDDLE_WITH_HOLES: {
            const int dmg = calculateCardDamage(c, t, up ? 4 : 3);
            for (int i = 0; i < 5; ++i) {
                addToBot(Actions::AttackEnemy(t, dmg));
            }
            break;
        }

        case CardId::SKEWER: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            const int dmg = calculateCardDamage(c, t, up ? 10 : 7);
            const int energyOnUse = item.energyOnUse;
            const bool spendEnergy = !(item.freeToPlay || c.freeToPlayOnce);
            addToBot({[t, dmg, energyOnUse, spendEnergy](BattleContext &bc) {
                int effect = energyOnUse >= 0 ? energyOnUse : bc.player.energy;
                if (bc.player.hasRelic<R::CHEMICAL_X>()) effect += 2;
                if (effect > 0) {
                    for (int i = 0; i < effect; ++i) {
                        bc.addToBot(Actions::AttackEnemy(t, dmg));
                    }
                    if (spendEnergy) bc.player.useEnergy(bc.player.energy);
                }
            }});
            break;
        }

        case CardId::SLICE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 9 : 6)));
            break;

        case CardId::SNEAKY_STRIKE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 16 : 12)));
            addToBot({[](BattleContext &bc) {
                if (bc.player.cardsDiscardedThisTurn > 0) {
                    bc.addToTop(Actions::GainEnergy(2));
                }
            }});
            break;

        case CardId::SUCKER_PUNCH:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 9 : 7)));
            addToBot(Actions::DebuffEnemy<MS::WEAK>(t, up ? 2 : 1, false));
            break;

        case CardId::UNLOAD:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 18 : 14)));
            addToBot({[](BattleContext &bc) {
                fixed_list<CardInstance, 10> discarded;
                for (int i = bc.cards.cardsInHand - 1; i >= 0; --i) {
                    if (bc.cards.hand[i].getType() != CardType::ATTACK) {
                        discarded.push_back(bc.cards.hand[i]);
                        bc.cards.removeFromHandAtIdx(i);
                    }
                }
                for (const auto &dc : discarded) {
                    bc.cards.moveToDiscardPile(dc);
                    ++bc.player.cardsDiscardedThisTurn;
                    bc.onManualDiscard(dc);
                }
                if (!discarded.empty()) {
                    bc.onCardDrawOrDiscard();
                }
            }});
            break;

        // ==================== DEFECT ATTACKS ====================
        case CardId::ALL_FOR_ONE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 14 : 10)));
            addToBot({[](BattleContext &bc) {
                for (int i = static_cast<int>(bc.cards.discardPile.size()) - 1; i >= 0; --i) {
                    const auto &dc = bc.cards.discardPile[i];
                    if (dc.cost == 0 || dc.costForTurn == 0 || dc.freeToPlayOnce) {
                        if (bc.cards.cardsInHand >= CardManager::MAX_HAND_SIZE) break;
                        CardInstance card = dc;
                        bc.cards.removeFromDiscard(i);
                        bc.moveToHandHelper(card);
                    }
                }
                bc.applyPowersToHand();
            }});
            break;

        case CardId::BALL_LIGHTNING:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 7)));
            addToBot({[](BattleContext &bc) { bc.player.channelOrb(bc, Orb::LIGHTNING); }});
            break;

        case CardId::BARRAGE: {
            const int dmg = calculateCardDamage(c, t, up ? 6 : 4);
            addToBot({[t, dmg](BattleContext &bc) {
                const int hits = bc.player.filledOrbCount();
                for (int i = 0; i < hits; ++i) {
                    bc.addToTop(Actions::AttackEnemy(t, dmg));
                }
            }});
            break;
        }

        case CardId::BEAM_CELL:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 4 : 3)));
            addToBot(Actions::DebuffEnemy<MS::VULNERABLE>(t, up ? 2 : 1, false));
            break;

        case CardId::BLIZZARD: {
            const int base = (up ? 3 : 2) * static_cast<int>(player.frostChanneledThisCombat);
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, base)));
            break;
        }

        case CardId::BULLSEYE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 11 : 8)));
            addToBot(Actions::DebuffEnemy<MS::LOCK_ON>(t, up ? 3 : 2, false));
            break;

        case CardId::CLAW: {
            const int base = (up ? 5 : 3) + static_cast<int>(player.clawBonus);
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, base)));
            addToBot({[](BattleContext &bc) { bc.player.clawBonus += 2; }});
            break;
        }

        case CardId::COLD_SNAP:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 9 : 6)));
            addToBot({[](BattleContext &bc) { bc.player.channelOrb(bc, Orb::FROST); }});
            break;

        case CardId::COMPILE_DRIVER:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 7)));
            addToBot({[](BattleContext &bc) {
                bool seen[5]{};
                int uniqueOrbs = 0;
                for (int i = 0; i < bc.player.orbCount; ++i) {
                    const int oi = static_cast<int>(bc.player.orbs[i].type);
                    if (oi > 0 && oi < 5 && !seen[oi]) {
                        seen[oi] = true;
                        ++uniqueOrbs;
                    }
                }
                if (uniqueOrbs > 0) {
                    bc.addToTop(Actions::DrawCards(uniqueOrbs));
                }
            }});
            break;

        case CardId::CORE_SURGE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 15 : 11)));
            addToBot(Actions::BuffPlayer<PS::ARTIFACT>(1));
            break;

        case CardId::DOOM_AND_GLOOM:
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 14 : 10)));
            addToBot({[](BattleContext &bc) { bc.player.channelOrb(bc, Orb::DARK); }});
            break;

        case CardId::FTL: {
            const int threshold = up ? 4 : 3;
            const bool shouldDraw = (player.cardsPlayedThisTurn - 1) < threshold;
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 6 : 5)));
            if (shouldDraw) {
                addToBot(Actions::DrawCards(1));
            }
            break;
        }

        case CardId::GO_FOR_THE_EYES:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 4 : 3)));
            addToBot({[t, amt = up ? 2 : 1](BattleContext &bc) {
                if (t >= 0 && t < bc.monsters.monsterCount) {
                    auto &m = bc.monsters.arr[t];
                    if (!m.isDeadOrEscaped() && m.isAttacking()) {
                        bc.debuffEnemy<MS::WEAK>(t, amt, false);
                    }
                }
            }});
            break;

        case CardId::HYPERBEAM:
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 34 : 26)));
            addToBot(Actions::DebuffPlayer<PS::FOCUS>(-3, false));
            break;

        case CardId::MELTER:
            addToBot({[t](BattleContext &bc) {
                if (t >= 0 && t < bc.monsters.monsterCount) {
                    bc.monsters.arr[t].block = 0;
                }
            }});
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 14 : 10)));
            break;

        case CardId::METEOR_STRIKE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 30 : 24)));
            addToBot({[](BattleContext &bc) {
                for (int i = 0; i < 3; ++i) bc.player.channelOrb(bc, Orb::FUSION);
            }});
            break;

        case CardId::REBOUND:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 12 : 9)));
            addToBot(Actions::BuffPlayer<PS::REBOUND>(2));
            break;

        case CardId::RIP_AND_TEAR: {
            const int baseDmg = up ? 9 : 7;
            const CardInstance cardCopy = c;
            for (int i = 0; i < 2; ++i) {
                addToBot({[cardCopy, baseDmg](BattleContext &bc) {
                    const int target = bc.monsters.getRandomMonsterIdx(bc.cardRandomRng, true);
                    if (target >= 0) {
                        const int dmg = bc.calculateCardDamage(cardCopy, target, baseDmg);
                        bc.addToTop(Actions::AttackEnemy(target, dmg));
                    }
                }});
            }
            break;
        }

        case CardId::SCRAPE: {
            const int n = up ? 5 : 4;
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 7)));
            addToBot({[n](BattleContext &bc) {
                const int before = bc.cards.cardsInHand;
                bc.addToTop({[before](BattleContext &ctx) {
                    fixed_list<CardInstance, 10> toDiscard;
                    for (int i = ctx.cards.cardsInHand - 1; i >= before; --i) {
                        const auto &hc = ctx.cards.hand[i];
                        if (hc.costForTurn != 0 && !hc.freeToPlayOnce) {
                            toDiscard.push_back(hc);
                            ctx.cards.removeFromHandAtIdx(i);
                        }
                    }
                    for (const auto &dc : toDiscard) {
                        ctx.cards.moveToDiscardPile(dc);
                        ++ctx.player.cardsDiscardedThisTurn;
                        ctx.onManualDiscard(dc);
                    }
                    if (!toDiscard.empty()) ctx.onCardDrawOrDiscard();
                }});
                bc.addToTop(Actions::DrawCards(n));
            }});
            break;
        }

        case CardId::STREAMLINE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 20 : 15)));
            if (c.cost > 0) c.updateCost(-1);
            break;

        case CardId::SUNDER: {
            const int dmg = calculateCardDamage(c, t, up ? 32 : 24);
            addToBot({[t, dmg](BattleContext &bc) {
                if (t < 0 || t >= bc.monsters.monsterCount) return;
                auto &m = bc.monsters.arr[t];
                if (m.isDeadOrEscaped()) return;
                m.attackedUnblockedHelper(bc, dmg);
                if (m.isDying() || m.curHp <= 0) {
                    bc.addToBot(Actions::GainEnergy(3));
                }
            }});
            break;
        }

        case CardId::SWEEPING_BEAM:
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 9 : 6)));
            addToBot(Actions::DrawCards(1));
            break;

        case CardId::THUNDER_STRIKE: {
            const int baseDmg = up ? 9 : 7;
            const int hits = static_cast<int>(player.lightningChanneledThisCombat);
            const CardInstance cardCopy = c;
            for (int i = 0; i < hits; ++i) {
                addToBot({[cardCopy, baseDmg](BattleContext &bc) {
                    const int target = bc.monsters.getRandomMonsterIdx(bc.cardRandomRng, true);
                    if (target >= 0) {
                        const int dmg = bc.calculateCardDamage(cardCopy, target, baseDmg);
                        bc.addToTop(Actions::AttackEnemy(target, dmg));
                    }
                }});
            }
            break;
        }

        // ==================== WATCHER ATTACKS & TOKENS ====================
        case CardId::SMITE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 16 : 12)));
            break;

        case CardId::THROUGH_VIOLENCE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 30 : 20)));
            break;

        case CardId::EXPUNGER: {
            const int hits = std::max(1, static_cast<int>(c.specialData));
            const int dmg = calculateCardDamage(c, t, up ? 15 : 9);
            for (int i = 0; i < hits; ++i) {
                addToBot(Actions::AttackEnemy(t, dmg));
            }
            break;
        }

        case CardId::BOWLING_BASH: {
            const int dmg = calculateCardDamage(c, t, up ? 10 : 7);
            int alive = 0;
            for (int i = 0; i < monsters.monsterCount; ++i) {
                if (!monsters.arr[i].isDeadOrEscaped()) ++alive;
            }
            for (int i = 0; i < alive; ++i) {
                addToBot(Actions::AttackEnemy(t, dmg));
            }
            break;
        }

        case CardId::BRILLIANCE: {
            const int base = (up ? 16 : 12) + static_cast<int>(player.totalMantraGained);
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, base)));
            break;
        }

        case CardId::CARVE_REALITY:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 6)));
            addToBot(Actions::MakeTempCardInHand(CardId::SMITE, false, 1));
            break;

        case CardId::CONCLUDE:
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 16 : 12)));
            addToBot({[](BattleContext &bc) {
                if (!bc.endTurnQueued) bc.endTurn();
            }});
            break;

        case CardId::CONSECRATE:
            addToBot(Actions::AttackAllEnemy(calculateCardDamageMatrix(c, up ? 8 : 5)));
            break;

        case CardId::CRUSH_JOINTS: {
            const bool prevSkill = (player.lastCardTypePlayed == CardType::SKILL);
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 8)));
            if (prevSkill) {
                addToBot(Actions::DebuffEnemy<MS::VULNERABLE>(t, up ? 2 : 1, false));
            }
            break;
        }

        case CardId::CUT_THROUGH_FATE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 9 : 7)));
            addToBot({[n = up ? 3 : 2](BattleContext &bc) { bc.triggerScry(n); }});
            addToBot(Actions::DrawCards(1));
            break;

        case CardId::EMPTY_FIST:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 14 : 9)));
            addToBot(Actions::ChangeStance(Stance::NEUTRAL));
            break;

        case CardId::ERUPTION:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, 9)));
            addToBot(Actions::ChangeStance(Stance::WRATH));
            break;

        case CardId::FEAR_NO_EVIL:
            addToBot({[t, dmg = calculateCardDamage(c, t, up ? 11 : 8)](BattleContext &bc) {
                if (t >= 0 && t < bc.monsters.monsterCount) {
                    const bool attacking = !bc.monsters.arr[t].isDeadOrEscaped() && bc.monsters.arr[t].isAttacking();
                    if (attacking) {
                        bc.addToTop(Actions::ChangeStance(Stance::CALM));
                    }
                }
                bc.addToTop(Actions::AttackEnemy(t, dmg));
            }});
            break;

        case CardId::FLURRY_OF_BLOWS:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 6 : 4)));
            break;

        case CardId::FLYING_SLEEVES: {
            const int dmg = calculateCardDamage(c, t, up ? 6 : 4);
            addToBot(Actions::AttackEnemy(t, dmg));
            addToBot(Actions::AttackEnemy(t, dmg));
            break;
        }

        case CardId::FOLLOW_UP: {
            const bool prevAttack = (player.lastCardTypePlayed == CardType::ATTACK);
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 11 : 7)));
            if (prevAttack) {
                addToBot(Actions::GainEnergy(1));
            }
            break;
        }

        case CardId::JUST_LUCKY:
            addToBot({[n = up ? 2 : 1](BattleContext &bc) { bc.triggerScry(n); }});
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 3 : 2)));
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 4 : 3)));
            break;

        case CardId::LESSON_LEARNED: {
            const int dmg = calculateCardDamage(c, t, up ? 13 : 10);
            addToBot({[t, dmg](BattleContext &bc) {
                if (t < 0 || t >= bc.monsters.monsterCount) return;
                auto &m = bc.monsters.arr[t];
                if (m.isDeadOrEscaped()) return;
                const bool isMinion = m.hasStatus<MS::MINION>();
                m.attackedUnblockedHelper(bc, dmg);
                if (!isMinion && (m.isDying() || m.curHp <= 0)) {
                    ++bc.player.lessonLearnedUpgrades;
                }
            }});
            break;
        }

        case CardId::RAGNAROK: {
            const int baseDmg = up ? 6 : 5;
            const int hits = up ? 6 : 5;
            const CardInstance cardCopy = c;
            for (int i = 0; i < hits; ++i) {
                addToBot({[cardCopy, baseDmg](BattleContext &bc) {
                    const int target = bc.monsters.getRandomMonsterIdx(bc.cardRandomRng, true);
                    if (target >= 0) {
                        const int dmg = bc.calculateCardDamage(cardCopy, target, baseDmg);
                        bc.addToTop(Actions::AttackEnemy(target, dmg));
                    }
                }});
            }
            break;
        }

        case CardId::REACH_HEAVEN:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 15 : 10)));
            addToBot(Actions::MakeTempCardInDrawPile(CardInstance(CardId::THROUGH_VIOLENCE), 1, true));
            break;

        case CardId::SANDS_OF_TIME:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 26 : 20)));
            break;

        case CardId::SASH_WHIP: {
            const bool prevAttack = (player.lastCardTypePlayed == CardType::ATTACK);
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 10 : 8)));
            if (prevAttack) {
                addToBot(Actions::DebuffEnemy<MS::WEAK>(t, up ? 2 : 1, false));
            }
            break;
        }

        case CardId::SIGNATURE_MOVE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 40 : 30)));
            break;

        case CardId::TALK_TO_THE_HAND:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 7 : 5)));
            addToBot(Actions::DebuffEnemy<MS::BLOCK_RETURN>(t, up ? 3 : 2, false));
            break;

        case CardId::TANTRUM: {
            const int dmg = calculateCardDamage(c, t, 3);
            const int hits = up ? 4 : 3;
            for (int i = 0; i < hits; ++i) {
                addToBot(Actions::AttackEnemy(t, dmg));
            }
            addToBot(Actions::ChangeStance(Stance::WRATH));
            break;
        }

        case CardId::WALLOP: {
            const int dmg = calculateCardDamage(c, t, up ? 12 : 9);
            addToBot({[t, dmg](BattleContext &bc) {
                if (t < 0 || t >= bc.monsters.monsterCount) return;
                auto &m = bc.monsters.arr[t];
                if (m.isDeadOrEscaped()) return;
                const int beforeHp = m.curHp;
                m.attackedUnblockedHelper(bc, dmg);
                const int dealt = std::max(0, beforeHp - std::max(0, m.curHp));
                if (dealt > 0) {
                    bc.addToTop(Actions::GainBlock(dealt));
                }
            }});
            break;
        }

        case CardId::WEAVE:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 6 : 4)));
            break;

        case CardId::WHEEL_KICK:
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, up ? 20 : 15)));
            addToBot(Actions::DrawCards(2));
            break;

        case CardId::WINDMILL_STRIKE: {
            const int base = (up ? 10 : 7) + static_cast<int>(c.specialData);
            addToBot(Actions::AttackEnemy(t, calculateCardDamage(c, t, base)));
            break;
        }

        default:
            throw std::logic_error(
                std::string("attempted to use unimplemented attack card: ")
                + c.getName());
    }
}

// todo a lot of things can be done immediately
void BattleContext::useSkillCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;
    const auto t = item.target;
    const bool up = c.isUpgraded();

    switch (c.getId()) {
        case CardId::DEFEND_RED:
        case CardId::DEFEND_BLUE:
        case CardId::DEFEND_GREEN:
        case CardId::DEFEND_PURPLE:
            addToBot( Actions::GainBlock(calculateCardBlock(up ? 8 : 5)) );
            break;

        case CardId::ARMAMENTS:
            addToBot(Actions::GainBlock(calculateCardBlock(5)) );
            if (up) {
                addToBot(Actions::UpgradeAllCardsInHand());
            } else {
                addToBot(Actions::ArmamentsAction());
            }
            break;

        case CardId::APOTHEOSIS:
            addToBot( Actions::ApotheosisAction() );
            break;

        case CardId::APPARITION:
            addToBot( Actions::BuffPlayer<PS::INTANGIBLE>(1) );
            break;

        case CardId::BANDAGE_UP:
            addToBot( Actions::HealPlayer(up ? 6 : 4) );
            break;

        case CardId::BATTLE_TRANCE:
            addToBot( Actions::DrawCards(up ? 4 : 3) );
            addToBot( Actions::DebuffPlayer<PS::NO_DRAW>() );
            break;

        case CardId::BLIND:
            if (up) {
                addToBot( Actions::DebuffAllEnemy<MS::WEAK>(2, false) );
            } else {
                addToBot( Actions::DebuffEnemy<MS::WEAK>(t, 2, false) );
            }
            break;

        case CardId::BLOODLETTING:
            addToBot( Actions::PlayerLoseHp(3, true) );
            addToBot( Actions::GainEnergy(up ? 3 : 2) );
            break;

        case CardId::BURNING_PACT:
            addToBot( Actions::ChooseExhaustOne() );
            addToBot( OpeningAction::create(OpeningAction::Draw, up ? 3 : 2) );
            break;

        case CardId::CHRYSALIS:
        case CardId::METAMORPHOSIS: {
            // Java samples all identities in use(), then inserts each card
            // through its queued action. X/unplayable costs are not reduced.
            const auto type = c.getId() == CardId::CHRYSALIS ? CardType::SKILL : CardType::ATTACK;
            for (int i = 0; i < (up ? 5 : 3); ++i) {
                auto generated = makeCardCopy(getTrulyRandomCardInCombat(cardRandomRng, player.cc, type));
                if (generated.cost > 0) {
                    generated.cost = 0;
                    generated.costForTurn = 0;
                }
                addToBot(Actions::MakeTempCardInDrawPile(generated, 1, true));
            }
            break;
        }

        case CardId::DARK_SHACKLES:
            addToBot( Actions::DebuffEnemy<MS::STRENGTH>(t, up ? -15 : -9) );
            if (!monsters.arr[t].hasStatus<MS::ARTIFACT>()) {
                addToBot( Actions::BuffEnemy<MS::SHACKLED>(t, up ? 15 : 9) );
            }
            break;

        case CardId::DEEP_BREATH:
            if (!cards.discardPile.empty()) {
                onShuffle();
                addToBot( Actions::EmptyDeckShuffle() );
                addToBot( Actions::ShuffleDrawPile() );
            }
            addToBot( Actions::DrawCards(up ? 2 : 1) );
            break;

        case CardId::DISARM:
            addToBot( Actions::DebuffEnemy<MS::STRENGTH>(t, up ? -3 : -2, false) );
            break;

        case CardId::DISCOVERY:
            undefinedBehaviorEvoked = true;
            addToBot(Actions::DiscoveryAction(CardType::INVALID, 1));
            break;

        case CardId::DOUBLE_TAP:
            addToBot(Actions::BuffPlayer<PS::DOUBLE_TAP>(up ? 2 : 1));
            break;

        case CardId::DUAL_WIELD:
            addToBot( Actions::DualWieldAction(up ? 2 : 1) );
            break;

        case CardId::ENLIGHTENMENT:
            addToBot( Actions::EnlightenmentAction(up) );
            break;

        case CardId::ENTRENCH:
            addToBot(Actions::EntrenchAction());
            break;

        case CardId::EXHUME:
            addToBot( Actions::ExhumeAction() );
            break;

        case CardId::FINESSE:
            addToBot( Actions::GainBlock(calculateCardBlock(up ? 4 : 2)) );
            addToBot( Actions::DrawCards(1) );
            break;

        case CardId::FORETHOUGHT:
            addToBot( Actions::ForethoughtAction(up) );
            break;

        case CardId::FLAME_BARRIER:
            addToBot( Actions::GainBlock(calculateCardBlock(up ? 16 : 12)) );
            addToBot( Actions::BuffPlayer<PS::FLAME_BARRIER>(up ? 6 : 4) );
            break;

        case CardId::FLEX:
            addToBot( Actions::BuffPlayer<PS::STRENGTH>(up ? 4 : 2) );
            addToBot( Actions::DebuffPlayer<PS::LOSE_STRENGTH>(up ? 4 : 2) );
            break;

        case CardId::GHOSTLY_ARMOR:
            addToBot( Actions::GainBlock(calculateCardBlock(up  ?  13 : 10)) );
            break;

        case CardId::GOOD_INSTINCTS:
            addToBot( Actions::GainBlock(calculateCardBlock(up  ?  9 : 6)) );
            break;

        case CardId::HAVOC:
            addToBot( Actions::PlayTopCard(monsters.getRandomMonsterIdx(cardRandomRng, true), true) );
            break;

        case CardId::IMPATIENCE:
            addToBot(Actions::ConditionalDraw(up ? 3 : 2, CardType::ATTACK));
            break;

        case CardId::IMPERVIOUS:
            addToBot( Actions::GainBlock(calculateCardBlock(up  ?  40 : 30)) );
            break;

        case CardId::INFERNAL_BLADE: {
            // Java chooses the attack in use(), before any queued on-play
            // reactions can draw/randomize another card.
            const auto id = getTrulyRandomCardInCombat(cardRandomRng, player.cc, CardType::ATTACK);
            auto generated = makeCardCopy(id);
            generated.setCostForTurn(0);
            addToBot(Actions::MakeTempCardInHand(generated));
            break;
        }

        case CardId::INTIMIDATE:
            addToBot( Actions::DebuffAllEnemy<MS::WEAK>(up ? 2 : 1, false) ); // game justs adds one for each enemy in order
            break;

        case CardId::JACK_OF_ALL_TRADES:
            // Java samples in use(), before queued card/relic effects, and
            // resolves generated cards in sample order (also when hand is full).
            for (int i = 0; i < (up ? 2 : 1); ++i) {
                const auto id = sts::getTrulyRandomColorlessCardInCombat(cardRandomRng);
                addToBot(Actions::MakeTempCardInHand(makeCardCopy(id)));
            }
            break;

        case CardId::JAX:
            addToBot( Actions::PlayerLoseHp(3, true) );
            addToBot( Actions::BuffPlayer<PS::STRENGTH>(up ? 3 : 2) );
            break;

        case CardId::LIMIT_BREAK:
            addToBot( Actions::LimitBreakAction() );
            break;

        case CardId::MADNESS:
            addToBot( Actions::MadnessAction() );
            break;

        case CardId::MASTER_OF_STRATEGY:
            addToBot( Actions::DrawCards(up ? 4 : 3) );
            break;

        case CardId::OFFERING:
            addToBot( Actions::PlayerLoseHp(6, true) );
            addToBot( Actions::GainEnergy(2) );
            addToBot( Actions::DrawCards(up ? 5 : 3) );
            break;

        case CardId::PANACEA:
            addToBot( Actions::BuffPlayer<PS::ARTIFACT>(up ? 2 : 1) );
            break;

        case CardId::PANIC_BUTTON:
            addToBot( Actions::GainBlock(calculateCardBlock(up ? 40 : 30)) );
            addToBot( Actions::DebuffPlayer<PS::NO_BLOCK>(2) );
            break;

        case CardId::POWER_THROUGH:
            addToBot( Actions::MakeTempCardInHand(CardId::WOUND, false, 2) );
            addToBot( Actions::GainBlock(calculateCardBlock(up ? 20 : 15)) );
            break;

        case CardId::PURITY:
            addToBot( Actions::ExhaustMany(up ? 5 : 3) );
            break;

        case CardId::RAGE:
            addToBot( Actions::BuffPlayer<PS::RAGE>(up ? 5 : 3) );
            break;

        case CardId::SECRET_TECHNIQUE:
            addToBot( Actions::DrawToHandAction(CardSelectTask::SECRET_TECHNIQUE, CardType::SKILL) );
            break;

        case CardId::SECRET_WEAPON:
            addToBot( Actions::DrawToHandAction(CardSelectTask::SECRET_WEAPON, CardType::ATTACK) );
            break;

        case CardId::SECOND_WIND:
            addToBot( Actions::SecondWindAction(calculateCardBlock(up ? 7 : 5)) );
            break;

        case CardId::SEEING_RED:
            addToBot( Actions::GainEnergy(2) );
            break;

        case CardId::SENTINEL:
            addToBot( Actions::GainBlock(calculateCardBlock(up ? 8 : 5)) );
            break;

        case CardId::SHOCKWAVE:
            addToBot( Actions::DebuffAllEnemy<MS::WEAK>(up ? 5 : 3, false) );
            addToBot( Actions::DebuffAllEnemy<MS::VULNERABLE>(up ? 5 : 3, false) );
            break;

        case CardId::SHRUG_IT_OFF:
            addToBot( Actions::GainBlock(calculateCardBlock(up ? 11 : 8)) );
            addToBot( Actions::DrawCards(1) );
            break;

        case CardId::SPOT_WEAKNESS:
            addToBot( Actions::SpotWeaknessAction(t, up ? 4 : 3) );
            break;

        case CardId::THE_BOMB:
            addToBot( Actions::BuffPlayer<PS::THE_BOMB>(up ? 50 : 40) );
            break;

        case CardId::THINKING_AHEAD:
            addToBot( Actions::DrawCards(2) );
            // Java decides this in use(), before drawing or removing the
            // played card from hand. An empty-hand autoplay draws only.
            if (cards.cardsInHand > 0) {
                addToBot( Actions::WarcryAction() );
            }
            break;

        case CardId::TRANSMUTATION:
            if (player.energy > item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }

            addToBot( Actions::TransmutationAction(up, item.energyOnUse, !(item.freeToPlay || c.freeToPlayOnce)) );
            break;

        case CardId::TRIP: // maybe fixed --- todo this doesn't work properly because it only requires a target when not upgraded, also the trip card doesn't uses its own implementation of debuff all enemy
            if (up) {
                addToBot( Actions::DebuffAllEnemy<MS::VULNERABLE>(2, false) );
            } else {
                addToBot( Actions::DebuffEnemy<MS::VULNERABLE>(t, 2, false) );
            }
            break;

        case CardId::TRUE_GRIT:
            addToBot( Actions::GainBlock(calculateCardBlock(up ? 9 : 7)) );
            if (up) {
                addToBot( Actions::ChooseExhaustOne() );
            } else {
                addToBot( Actions::ExhaustRandomCardInHand(1) );
            }
            break;

        case CardId::VIOLENCE:
            addToBot( Actions::ViolenceAction(up ? 4 : 3) );
            break;

        case CardId::WARCRY:
            addToBot( Actions::DrawCards(up ? 2 : 1) );
            addToBot( Actions::WarcryAction() );
            break;

        // ==================== SILENT SKILLS ====================
        case CardId::ACROBATICS:
            addToBot(Actions::DrawCards(up ? 4 : 3));
            addToBot({[](BattleContext &bc) { bc.triggerDiscardChoice(1, false); }});
            break;

        case CardId::ADRENALINE:
            addToBot(Actions::GainEnergy(up ? 2 : 1));
            addToBot(Actions::DrawCards(2));
            break;

        case CardId::ALCHEMIZE:
            addToBot({[](BattleContext &bc) {
                bc.obtainPotion(getRandomPotion(bc.potionRng, bc.player.cc));
            }});
            break;

        case CardId::BACKFLIP:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 8 : 5)));
            addToBot(Actions::DrawCards(2));
            break;

        case CardId::BLADE_DANCE:
            addToBot(Actions::MakeTempCardInHand(CardId::SHIV, false, up ? 4 : 3));
            break;

        case CardId::BLUR:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 8 : 5)));
            addToBot(Actions::BuffPlayer<PS::BLUR>(1));
            break;

        case CardId::BOUNCING_FLASK: {
            const int times = up ? 4 : 3;
            addToBot({[times](BattleContext &bc) {
                for (int i = 0; i < times; ++i) {
                    if (bc.monsters.areMonstersBasicallyDead()) break;
                    const int target = bc.monsters.getRandomMonsterIdx(bc.cardRandomRng, true);
                    if (target >= 0) {
                        bc.debuffEnemy<MS::POISON>(target, 3, false);
                    }
                }
            }});
            break;
        }

        case CardId::BULLET_TIME:
            addToBot(Actions::DebuffPlayer<PS::NO_DRAW>());
            addToBot({[](BattleContext &bc) {
                for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                    auto &hc = bc.cards.hand[i];
                    if (hc.costForTurn > 0) hc.setCostForTurn(0);
                }
            }});
            break;

        case CardId::BURST:
            addToBot(Actions::BuffPlayer<PS::BURST>(up ? 2 : 1));
            break;

        case CardId::CALCULATED_GAMBLE:
            addToBot({[](BattleContext &bc) {
                const int count = bc.cards.cardsInHand;
                if (count <= 0) return;
                fixed_list<CardInstance, 10> discarded;
                for (int i = count - 1; i >= 0; --i) {
                    discarded.push_back(bc.cards.hand[i]);
                    bc.cards.removeFromHandAtIdx(i);
                }
                for (const auto &dc : discarded) {
                    bc.cards.moveToDiscardPile(dc);
                    ++bc.player.cardsDiscardedThisTurn;
                    bc.onManualDiscard(dc);
                }
                bc.onCardDrawOrDiscard();
                bc.addToTop(Actions::DrawCards(count));
            }});
            break;

        case CardId::CATALYST:
            addToBot({[t, up](BattleContext &bc) {
                if (t >= 0 && t < bc.monsters.monsterCount) {
                    auto &m = bc.monsters.arr[t];
                    if (!m.isDeadOrEscaped() && m.hasStatus<MS::POISON>()) {
                        const int cur = m.getStatus<MS::POISON>();
                        const int add = up ? cur * 2 : cur;
                        bc.debuffEnemy<MS::POISON>(t, add, false);
                    }
                }
            }});
            break;

        case CardId::CLOAK_AND_DAGGER:
            addToBot(Actions::GainBlock(calculateCardBlock(6)));
            addToBot(Actions::MakeTempCardInHand(CardId::SHIV, false, up ? 2 : 1));
            break;

        case CardId::CONCENTRATE: {
            const int discardAmt = up ? 2 : 3;
            addToBot({[discardAmt](BattleContext &bc) { bc.triggerDiscardChoice(discardAmt, false); }});
            addToBot(Actions::GainEnergy(2));
            break;
        }

        case CardId::CORPSE_EXPLOSION:
            addToBot(Actions::DebuffEnemy<MS::POISON>(t, up ? 9 : 6, false));
            addToBot(Actions::DebuffEnemy<MS::CORPSE_EXPLOSION>(t, 1, false));
            break;

        case CardId::CRIPPLING_CLOUD:
            addToBot(Actions::DebuffAllEnemy<MS::POISON>(up ? 7 : 4, false));
            addToBot(Actions::DebuffAllEnemy<MS::WEAK>(2, false));
            break;

        case CardId::DEADLY_POISON:
            addToBot(Actions::DebuffEnemy<MS::POISON>(t, up ? 7 : 5, false));
            break;

        case CardId::DEFLECT:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 7 : 4)));
            break;

        case CardId::DISTRACTION: {
            const auto id = getTrulyRandomCardInCombat(cardRandomRng, player.cc, CardType::SKILL);
            auto generated = makeCardCopy(id);
            generated.setCostForTurn(0);
            addToBot(Actions::MakeTempCardInHand(generated));
            break;
        }

        case CardId::DODGE_AND_ROLL: {
            const int blk = calculateCardBlock(up ? 6 : 4);
            addToBot(Actions::GainBlock(blk));
            addToBot(Actions::BuffPlayer<PS::NEXT_TURN_BLOCK>(blk));
            break;
        }

        case CardId::DOPPELGANGER: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            const int energyOnUse = item.energyOnUse;
            const bool spendEnergy = !(item.freeToPlay || c.freeToPlayOnce);
            addToBot({[up, energyOnUse, spendEnergy](BattleContext &bc) {
                int effect = energyOnUse >= 0 ? energyOnUse : bc.player.energy;
                if (bc.player.hasRelic<R::CHEMICAL_X>()) effect += 2;
                if (up) ++effect;
                if (effect > 0) {
                    bc.addToBot(Actions::BuffPlayer<PS::ENERGIZED>(effect));
                    bc.addToBot(Actions::BuffPlayer<PS::DRAW_CARD_NEXT_TURN>(effect));
                    if (spendEnergy) bc.player.useEnergy(bc.player.energy);
                }
            }});
            break;
        }

        case CardId::ESCAPE_PLAN: {
            const int blk = calculateCardBlock(up ? 5 : 3);
            addToBot({[blk](BattleContext &bc) {
                const int before = bc.cards.cardsInHand;
                bc.addToTop({[blk, before](BattleContext &ctx) {
                    if (ctx.cards.cardsInHand > before &&
                        ctx.cards.hand[before].getType() == CardType::SKILL) {
                        ctx.addToTop(Actions::GainBlock(blk));
                    }
                }});
                bc.addToTop(Actions::DrawCards(1));
            }});
            break;
        }

        case CardId::EXPERTISE: {
            const int targetHand = up ? 7 : 6;
            addToBot({[targetHand](BattleContext &bc) {
                const int toDraw = targetHand - bc.cards.cardsInHand;
                if (toDraw > 0) {
                    bc.addToTop(Actions::DrawCards(toDraw));
                }
            }});
            break;
        }

        case CardId::LEG_SWEEP:
            addToBot(Actions::DebuffEnemy<MS::WEAK>(t, up ? 3 : 2, false));
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 14 : 11)));
            break;

        case CardId::MALAISE: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            const int energyOnUse = item.energyOnUse;
            const bool spendEnergy = !(item.freeToPlay || c.freeToPlayOnce);
            addToBot({[t, up, energyOnUse, spendEnergy](BattleContext &bc) {
                int effect = energyOnUse >= 0 ? energyOnUse : bc.player.energy;
                if (bc.player.hasRelic<R::CHEMICAL_X>()) effect += 2;
                if (up) ++effect;
                if (effect > 0) {
                    bc.addToBot(Actions::DebuffEnemy<MS::STRENGTH>(t, -effect, false));
                    bc.addToBot(Actions::DebuffEnemy<MS::WEAK>(t, effect, false));
                    if (spendEnergy) bc.player.useEnergy(bc.player.energy);
                }
            }});
            break;
        }

        case CardId::NIGHTMARE:
            addToBot({[](BattleContext &bc) {
                if (bc.cards.cardsInHand == 0) return;
                if (bc.cards.cardsInHand == 1) {
                    bc.chooseNightmareCard(0);
                } else {
                    bc.openSimpleCardSelectScreen(CardSelectTask::NIGHTMARE, 1);
                }
            }});
            break;

        case CardId::OUTMANEUVER:
            addToBot(Actions::BuffPlayer<PS::ENERGIZED>(up ? 3 : 2));
            break;

        case CardId::PHANTASMAL_KILLER:
            addToBot(Actions::BuffPlayer<PS::PHANTASMAL>(1));
            break;

        case CardId::PIERCING_WAIL: {
            const int amt = up ? 8 : 6;
            for (int i = 0; i < monsters.monsterCount; ++i) {
                if (monsters.arr[i].isDeadOrEscaped()) continue;
                addToBot(Actions::DebuffEnemy<MS::STRENGTH>(i, -amt, false));
                if (!monsters.arr[i].hasStatus<MS::ARTIFACT>()) {
                    addToBot(Actions::BuffEnemy<MS::SHACKLED>(i, amt));
                }
            }
            break;
        }

        case CardId::PREPARED: {
            const int n = up ? 2 : 1;
            addToBot(Actions::DrawCards(n));
            addToBot({[n](BattleContext &bc) { bc.triggerDiscardChoice(n, false); }});
            break;
        }

        case CardId::REFLEX:
        case CardId::TACTICIAN:
            // Unplayable; no-op if autoplayed via Havoc / Distilled Chaos.
            break;

        case CardId::SETUP:
            addToBot({[](BattleContext &bc) {
                if (bc.cards.cardsInHand == 0) return;
                if (bc.cards.cardsInHand == 1) {
                    bc.chooseSetupCard(0);
                } else {
                    bc.openSimpleCardSelectScreen(CardSelectTask::SETUP, 1);
                }
            }});
            break;

        case CardId::STORM_OF_STEEL:
            addToBot({[up](BattleContext &bc) {
                const int count = bc.cards.cardsInHand;
                if (count <= 0) return;
                fixed_list<CardInstance, 10> discarded;
                for (int i = count - 1; i >= 0; --i) {
                    discarded.push_back(bc.cards.hand[i]);
                    bc.cards.removeFromHandAtIdx(i);
                }
                for (const auto &dc : discarded) {
                    bc.cards.moveToDiscardPile(dc);
                    ++bc.player.cardsDiscardedThisTurn;
                    bc.onManualDiscard(dc);
                }
                bc.onCardDrawOrDiscard();
                bc.addToTop(Actions::MakeTempCardInHand(CardId::SHIV, up, count));
            }});
            break;

        case CardId::SURVIVOR:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 11 : 8)));
            addToBot({[](BattleContext &bc) { bc.triggerDiscardChoice(1, false); }});
            break;

        case CardId::TERROR:
            addToBot(Actions::DebuffEnemy<MS::VULNERABLE>(t, 99, false));
            break;

        // ==================== DEFECT SKILLS ====================
        case CardId::AGGREGATE: {
            const int denom = up ? 3 : 4;
            addToBot({[denom](BattleContext &bc) {
                const int gain = static_cast<int>(bc.cards.drawPile.size()) / denom;
                if (gain > 0) bc.addToTop(Actions::GainEnergy(gain));
            }});
            break;
        }

        case CardId::AMPLIFY:
            addToBot(Actions::BuffPlayer<PS::AMPLIFY>(up ? 2 : 1));
            break;

        case CardId::AUTO_SHIELDS: {
            const int blk = calculateCardBlock(up ? 15 : 11);
            addToBot({[blk](BattleContext &bc) {
                if (bc.player.block == 0) {
                    bc.addToTop(Actions::GainBlock(blk));
                }
            }});
            break;
        }

        case CardId::BOOT_SEQUENCE:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 13 : 10)));
            break;

        case CardId::CHAOS: {
            const int cnt = up ? 2 : 1;
            addToBot({[cnt](BattleContext &bc) {
                static constexpr Orb kRandomOrbs[4] = {Orb::LIGHTNING, Orb::FROST, Orb::DARK, Orb::FUSION};
                for (int i = 0; i < cnt; ++i) {
                    const int pick = bc.cardRandomRng.random(0, 3);
                    bc.player.channelOrb(bc, kRandomOrbs[pick]);
                }
            }});
            break;
        }

        case CardId::CHARGE_BATTERY:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 10 : 7)));
            addToBot(Actions::BuffPlayer<PS::ENERGIZED>(1));
            break;

        case CardId::CHILL:
            addToBot({[](BattleContext &bc) {
                int alive = 0;
                for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                    if (!bc.monsters.arr[i].isDeadOrEscaped()) ++alive;
                }
                for (int i = 0; i < alive; ++i) {
                    bc.player.channelOrb(bc, Orb::FROST);
                }
            }});
            break;

        case CardId::CONSUME:
            addToBot(Actions::BuffPlayer<PS::FOCUS>(up ? 3 : 2));
            addToBot({[](BattleContext &bc) { bc.player.decreaseOrbSlots(1); }});
            break;

        case CardId::COOLHEADED:
            addToBot({[](BattleContext &bc) { bc.player.channelOrb(bc, Orb::FROST); }});
            addToBot(Actions::DrawCards(up ? 2 : 1));
            break;

        case CardId::DARKNESS:
            addToBot({[up](BattleContext &bc) {
                bc.player.channelOrb(bc, Orb::DARK);
                if (up) {
                    bc.player.triggerImpulse(bc, true);
                }
            }});
            break;

        case CardId::DOUBLE_ENERGY:
            addToBot({[](BattleContext &bc) {
                if (bc.player.energy > 0) {
                    bc.player.gainEnergy(bc.player.energy);
                }
            }});
            break;

        case CardId::DUALCAST:
            addToBot({[](BattleContext &bc) {
                if (bc.player.orbCount <= 0) return;
                bc.player.evokeWithoutRemovingOrb(bc);
                bc.player.evokeOrb(bc);
            }});
            break;

        case CardId::EQUILIBRIUM:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 16 : 13)));
            addToBot(Actions::BuffPlayer<PS::EQUILIBRIUM>(1));
            break;

        case CardId::FISSION:
            addToBot({[up](BattleContext &bc) {
                const int n = bc.player.filledOrbCount();
                if (n <= 0) return;
                if (up) {
                    for (int i = 0; i < n; ++i) bc.player.evokeOrb(bc);
                } else {
                    for (int i = 0; i < n; ++i) bc.player.removeNextOrb();
                }
                bc.addToBot(Actions::GainEnergy(n));
                bc.addToBot(Actions::DrawCards(n));
            }});
            break;

        case CardId::FORCE_FIELD:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 16 : 12)));
            break;

        case CardId::FUSION:
            addToBot({[](BattleContext &bc) { bc.player.channelOrb(bc, Orb::FUSION); }});
            break;

        case CardId::GENETIC_ALGORITHM: {
            const int baseBlk = std::max(1, static_cast<int>(c.specialData));
            addToBot(Actions::GainBlock(calculateCardBlock(baseBlk)));
            addToBot(Actions::IncreaseCardSpecialData(c.uniqueId, up ? 3 : 2));
            break;
        }

        case CardId::GLACIER:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 10 : 7)));
            addToBot({[](BattleContext &bc) {
                bc.player.channelOrb(bc, Orb::FROST);
                bc.player.channelOrb(bc, Orb::FROST);
            }});
            break;

        case CardId::HOLOGRAM:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 5 : 3)));
            addToBot(Actions::BetterDiscardPileToHandAction(1, CardSelectTask::HOLOGRAM));
            break;

        case CardId::LEAP:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 12 : 9)));
            break;

        case CardId::MULTI_CAST: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            const int energyOnUse = item.energyOnUse;
            const bool spendEnergy = !(item.freeToPlay || c.freeToPlayOnce);
            addToBot({[up, energyOnUse, spendEnergy](BattleContext &bc) {
                int effect = energyOnUse >= 0 ? energyOnUse : bc.player.energy;
                if (bc.player.hasRelic<R::CHEMICAL_X>()) effect += 2;
                if (up) ++effect;
                if (effect > 0) {
                    if (bc.player.orbCount > 0) {
                        for (int i = 0; i < effect - 1; ++i) {
                            bc.player.evokeWithoutRemovingOrb(bc);
                        }
                        bc.player.evokeOrb(bc);
                    }
                    if (spendEnergy) bc.player.useEnergy(bc.player.energy);
                }
            }});
            break;
        }

        case CardId::OVERCLOCK:
            addToBot(Actions::DrawCards(up ? 3 : 2));
            addToBot(Actions::MakeTempCardInDiscard(CardInstance(CardId::BURN), 1));
            break;

        case CardId::RAINBOW:
            addToBot({[](BattleContext &bc) {
                bc.player.channelOrb(bc, Orb::LIGHTNING);
                bc.player.channelOrb(bc, Orb::FROST);
                bc.player.channelOrb(bc, Orb::DARK);
            }});
            break;

        case CardId::REBOOT:
            addToBot({[drawAmt = up ? 6 : 4](BattleContext &bc) {
                while (bc.cards.cardsInHand > 0) {
                    CardInstance hc = bc.cards.hand[bc.cards.cardsInHand - 1];
                    bc.cards.removeFromHandAtIdx(bc.cards.cardsInHand - 1);
                    bc.cards.moveToDrawPileTop(hc);
                }
                bc.onShuffle();
                bc.cards.moveDiscardPileIntoToDrawPile();
                bc.addToTop(Actions::DrawCards(drawAmt));
                bc.addToTop(Actions::ShuffleDrawPile());
            }});
            break;

        case CardId::RECURSION:
            addToBot({[](BattleContext &bc) {
                if (bc.player.orbCount <= 0) return;
                Player::OrbSlot front = bc.player.orbs[0];
                bc.player.evokeOrb(bc);
                bc.player.channelOrbSlot(bc, front);
            }});
            break;

        case CardId::RECYCLE:
            addToBot({[](BattleContext &bc) {
                if (bc.cards.cardsInHand == 0) return;
                if (bc.cards.cardsInHand == 1) {
                    bc.chooseRecycleCard(0);
                } else {
                    bc.openSimpleCardSelectScreen(CardSelectTask::RECYCLE, 1);
                }
            }});
            break;

        case CardId::REINFORCED_BODY: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            const int blk = calculateCardBlock(up ? 9 : 7);
            const int energyOnUse = item.energyOnUse;
            const bool spendEnergy = !(item.freeToPlay || c.freeToPlayOnce);
            addToBot({[blk, energyOnUse, spendEnergy](BattleContext &bc) {
                int effect = energyOnUse >= 0 ? energyOnUse : bc.player.energy;
                if (bc.player.hasRelic<R::CHEMICAL_X>()) effect += 2;
                if (effect > 0) {
                    for (int i = 0; i < effect; ++i) {
                        bc.addToBot(Actions::GainBlock(blk));
                    }
                    if (spendEnergy) bc.player.useEnergy(bc.player.energy);
                }
            }});
            break;
        }

        case CardId::REPROGRAM:
            addToBot(Actions::DebuffPlayer<PS::FOCUS>(up ? -2 : -1, false));
            addToBot(Actions::BuffPlayer<PS::STRENGTH>(up ? 2 : 1));
            addToBot(Actions::BuffPlayer<PS::DEXTERITY>(up ? 2 : 1));
            break;

        case CardId::SEEK: {
            const int n = up ? 2 : 1;
            addToBot({[n](BattleContext &bc) {
                const int dsz = static_cast<int>(bc.cards.drawPile.size());
                if (dsz == 0) return;
                if (dsz <= n) {
                    for (int i = 0; i < dsz; ++i) {
                        const int idx = static_cast<int>(bc.cards.drawPile.size()) - 1;
                        bc.chooseDrawToHandCards(&idx, 1);
                    }
                    bc.applyPowersToHand();
                } else {
                    bc.openSimpleCardSelectScreen(CardSelectTask::SEEK, n);
                }
            }});
            break;
        }

        case CardId::SKIM:
            addToBot(Actions::DrawCards(up ? 4 : 3));
            break;

        case CardId::STACK: {
            const int base = static_cast<int>(cards.discardPile.size()) + (up ? 3 : 0);
            addToBot(Actions::GainBlock(calculateCardBlock(base)));
            break;
        }

        case CardId::STEAM_BARRIER: {
            const int base = std::max(0, (up ? 8 : 6) - static_cast<int>(c.specialData));
            addToBot(Actions::GainBlock(calculateCardBlock(base)));
            addToBot(Actions::IncreaseCardSpecialData(c.uniqueId, 1));
            break;
        }

        case CardId::TEMPEST: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            const int energyOnUse = item.energyOnUse;
            const bool spendEnergy = !(item.freeToPlay || c.freeToPlayOnce);
            addToBot({[up, energyOnUse, spendEnergy](BattleContext &bc) {
                int effect = energyOnUse >= 0 ? energyOnUse : bc.player.energy;
                if (bc.player.hasRelic<R::CHEMICAL_X>()) effect += 2;
                if (up) ++effect;
                if (effect > 0) {
                    for (int i = 0; i < effect; ++i) {
                        bc.player.channelOrb(bc, Orb::LIGHTNING);
                    }
                    if (spendEnergy) bc.player.useEnergy(bc.player.energy);
                }
            }});
            break;
        }

        case CardId::TURBO:
            addToBot(Actions::GainEnergy(up ? 3 : 2));
            addToBot(Actions::MakeTempCardInDiscard(CardInstance(CardId::VOID), 1));
            break;

        case CardId::WHITE_NOISE: {
            const auto id = getTrulyRandomCardInCombat(cardRandomRng, player.cc, CardType::POWER);
            auto generated = makeCardCopy(id);
            generated.setCostForTurn(0);
            addToBot(Actions::MakeTempCardInHand(generated));
            break;
        }

        case CardId::ZAP:
            addToBot({[](BattleContext &bc) { bc.player.channelOrb(bc, Orb::LIGHTNING); }});
            break;

        // ==================== WATCHER SKILLS & TOKENS ====================
        case CardId::MIRACLE:
            addToBot(Actions::GainEnergy(up ? 2 : 1));
            break;

        case CardId::INSIGHT:
            addToBot(Actions::DrawCards(up ? 3 : 2));
            break;

        case CardId::SAFETY:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 16 : 12)));
            break;

        case CardId::BETA:
            addToBot(Actions::MakeTempCardInDrawPile(CardInstance(CardId::OMEGA), 1, true));
            break;

        case CardId::BECOME_ALMIGHTY:
            addToBot(Actions::BuffPlayer<PS::STRENGTH>(up ? 4 : 3));
            break;

        case CardId::FAME_AND_FORTUNE:
            player.gainGold(*this, up ? 30 : 25);
            break;

        case CardId::LIVE_FOREVER:
            addToBot(Actions::BuffPlayer<PS::PLATED_ARMOR>(up ? 8 : 6));
            break;

        case CardId::ALPHA:
            addToBot(Actions::MakeTempCardInDrawPile(CardInstance(CardId::BETA), 1, true));
            break;

        case CardId::BLASPHEMY:
            addToBot(Actions::ChangeStance(Stance::DIVINITY));
            addToBot(Actions::BuffPlayer<PS::BLASPHEMER>(1));
            break;

        case CardId::COLLECT: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            const int energyOnUse = item.energyOnUse;
            const bool spendEnergy = !(item.freeToPlay || c.freeToPlayOnce);
            addToBot({[up, energyOnUse, spendEnergy](BattleContext &bc) {
                int effect = energyOnUse >= 0 ? energyOnUse : bc.player.energy;
                if (bc.player.hasRelic<R::CHEMICAL_X>()) effect += 2;
                if (up) ++effect;
                if (effect > 0) {
                    bc.addToBot(Actions::BuffPlayer<PS::COLLECT>(effect));
                    if (spendEnergy) bc.player.useEnergy(bc.player.energy);
                }
            }});
            break;
        }

        case CardId::CONJURE_BLADE: {
            if (!item.ignoreEnergyTotal && !item.autoplay && player.energy < item.energyOnUse) {
                item.energyOnUse = player.energy;
            }
            const int energyOnUse = item.energyOnUse;
            const bool spendEnergy = !(item.freeToPlay || c.freeToPlayOnce);
            addToBot({[up, energyOnUse, spendEnergy](BattleContext &bc) {
                int effect = energyOnUse >= 0 ? energyOnUse : bc.player.energy;
                if (bc.player.hasRelic<R::CHEMICAL_X>()) effect += 2;
                if (up) ++effect;
                CardInstance expunger(CardId::EXPUNGER, false);
                expunger.specialData = static_cast<std::int16_t>(std::max(0, effect));
                bc.addToBot(Actions::MakeTempCardInDrawPile(expunger, 1, true));
                if (effect > 0 && spendEnergy) bc.player.useEnergy(bc.player.energy);
            }});
            break;
        }

        case CardId::CRESCENDO:
            addToBot(Actions::ChangeStance(Stance::WRATH));
            break;

        case CardId::DECEIVE_REALITY:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 7 : 4)));
            addToBot(Actions::MakeTempCardInHand(CardId::SAFETY, false, 1));
            break;

        case CardId::DEUS_EX_MACHINA:
            // Unplayable; no-op if autoplayed.
            break;

        case CardId::EMPTY_BODY:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 10 : 7)));
            addToBot(Actions::ChangeStance(Stance::NEUTRAL));
            break;

        case CardId::EMPTY_MIND:
            addToBot(Actions::DrawCards(up ? 3 : 2));
            addToBot(Actions::ChangeStance(Stance::NEUTRAL));
            break;

        case CardId::EVALUATE:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 10 : 6)));
            addToBot(Actions::MakeTempCardInDrawPile(CardInstance(CardId::INSIGHT), 1, true));
            break;

        case CardId::FOREIGN_INFLUENCE:
            undefinedBehaviorEvoked = true;
            addToBot({[up](BattleContext &bc) {
                std::array<CardId, 3> choices{};
                int filled = 0;
                int guard = 0;
                while (filled < 3 && guard < 100) {
                    ++guard;
                    const auto cc = static_cast<CharacterClass>(bc.cardRandomRng.random(0, 3));
                    const CardId cid = getTrulyRandomCardInCombat(bc.cardRandomRng, cc, CardType::ATTACK);
                    bool dup = false;
                    for (int j = 0; j < filled; ++j) if (choices[j] == cid) dup = true;
                    if (!dup) choices[filled++] = cid;
                }
                while (filled < 3) choices[filled++] = CardId::STRIKE_PURPLE;
                bc.openDiscoveryScreen(choices, 1);
                bc.cardSelectInfo.discoveryFreeForTurn = up;
            }});
            break;

        case CardId::HALT: {
            const int baseBlk = calculateCardBlock(up ? 4 : 3);
            const int wrathBlk = calculateCardBlock(up ? 14 : 9);
            addToBot({[baseBlk, wrathBlk](BattleContext &bc) {
                bc.addToTop(Actions::GainBlock(baseBlk));
                if (bc.player.stance == Stance::WRATH) {
                    bc.addToTop(Actions::GainBlock(wrathBlk));
                }
            }});
            break;
        }

        case CardId::INDIGNATION:
            addToBot({[vuln = up ? 5 : 3](BattleContext &bc) {
                if (bc.player.stance == Stance::WRATH) {
                    bc.addToTop(Actions::DebuffAllEnemy<MS::VULNERABLE>(vuln, false));
                } else {
                    bc.addToTop(Actions::ChangeStance(Stance::WRATH));
                }
            }});
            break;

        case CardId::INNER_PEACE:
            addToBot({[drawAmt = up ? 4 : 3](BattleContext &bc) {
                if (bc.player.stance == Stance::CALM) {
                    bc.addToTop(Actions::DrawCards(drawAmt));
                } else {
                    bc.addToTop(Actions::ChangeStance(Stance::CALM));
                }
            }});
            break;

        case CardId::JUDGMENT:
            addToBot({[t, thresh = up ? 40 : 30](BattleContext &bc) {
                if (t >= 0 && t < bc.monsters.monsterCount) {
                    auto &m = bc.monsters.arr[t];
                    if (!m.isDeadOrEscaped() && m.curHp <= thresh) {
                        m.suicideAction(bc, true);
                    }
                }
            }});
            break;

        case CardId::MEDITATE: {
            const int n = up ? 2 : 1;
            addToBot({[n](BattleContext &bc) {
                const int dsz = static_cast<int>(bc.cards.discardPile.size());
                if (dsz > 0) {
                    if (dsz <= n) {
                        for (int i = dsz - 1; i >= 0; --i) {
                            if (bc.cards.cardsInHand >= CardManager::MAX_HAND_SIZE) break;
                            CardInstance dc = bc.cards.discardPile[i];
                            dc.retain = true;
                            bc.cards.removeFromDiscard(i);
                            bc.moveToHandHelper(dc);
                        }
                        bc.applyPowersToHand();
                    } else {
                        bc.openSimpleCardSelectScreen(CardSelectTask::MEDITATE, n);
                    }
                }
            }});
            addToBot(Actions::ChangeStance(Stance::CALM));
            addToBot({[](BattleContext &bc) {
                if (!bc.endTurnQueued) bc.endTurn();
            }});
            break;
        }

        case CardId::OMNISCIENCE:
            addToBot({[](BattleContext &bc) {
                if (bc.cards.drawPile.empty()) return;
                bc.openSimpleCardSelectScreen(CardSelectTask::OMNISCIENCE, 1);
            }});
            break;

        case CardId::PERSEVERANCE: {
            const int base = (up ? 7 : 5) + static_cast<int>(c.specialData);
            addToBot(Actions::GainBlock(calculateCardBlock(base)));
            break;
        }

        case CardId::PRAY:
            addToBot({[amt = up ? 4 : 3](BattleContext &bc) { bc.gainMantra(amt); }});
            addToBot(Actions::MakeTempCardInDrawPile(CardInstance(CardId::INSIGHT), 1, true));
            break;

        case CardId::PRESSURE_POINTS: {
            const int amt = up ? 11 : 8;
            addToBot(Actions::DebuffEnemy<MS::MARK>(t, amt, false));
            addToBot({[](BattleContext &bc) {
                for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                    auto &m = bc.monsters.arr[i];
                    if (!m.isDeadOrEscaped() && m.hasStatus<MS::MARK>()) {
                        const int markDmg = m.hasStatus<MS::INTANGIBLE>() ? 1 : m.getStatus<MS::MARK>();
                        m.damageUnblockedHelper(bc, markDmg);
                    }
                }
            }});
            break;
        }

        case CardId::PROSTRATE:
            addToBot({[amt = up ? 3 : 2](BattleContext &bc) { bc.gainMantra(amt); }});
            addToBot(Actions::GainBlock(calculateCardBlock(4)));
            break;

        case CardId::PROTECT:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 16 : 12)));
            break;

        case CardId::SANCTITY: {
            const bool prevSkill = (player.lastCardTypePlayed == CardType::SKILL);
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 9 : 6)));
            if (prevSkill) {
                addToBot(Actions::DrawCards(2));
            }
            break;
        }

        case CardId::SCRAWL:
            addToBot({[](BattleContext &bc) {
                const int toDraw = CardManager::MAX_HAND_SIZE - bc.cards.cardsInHand;
                if (toDraw > 0) bc.addToTop(Actions::DrawCards(toDraw));
            }});
            break;

        case CardId::SIMMERING_FURY:
            addToBot(Actions::BuffPlayer<PS::WRATH_NEXT_TURN>(1));
            addToBot(Actions::BuffPlayer<PS::DRAW_CARD_NEXT_TURN>(up ? 3 : 2));
            break;

        case CardId::SPIRIT_SHIELD:
            addToBot({[perCard = up ? 4 : 3](BattleContext &bc) {
                const int blk = bc.calculateCardBlock(bc.cards.cardsInHand * perCard);
                if (blk > 0) bc.addToTop(Actions::GainBlock(blk));
            }});
            break;

        case CardId::SWIVEL:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 11 : 8)));
            addToBot(Actions::BuffPlayer<PS::FREE_ATTACK_POWER>(1));
            break;

        case CardId::THIRD_EYE:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 9 : 7)));
            addToBot({[n = up ? 5 : 3](BattleContext &bc) { bc.triggerScry(n); }});
            break;

        case CardId::TRANQUILITY:
            addToBot(Actions::ChangeStance(Stance::CALM));
            break;

        case CardId::VAULT:
            addToBot({[](BattleContext &bc) {
                bc.skipMonsterTurn = true;
                if (!bc.endTurnQueued) bc.endTurn();
            }});
            break;

        case CardId::VIGILANCE:
            addToBot(Actions::GainBlock(calculateCardBlock(up ? 12 : 8)));
            addToBot(Actions::ChangeStance(Stance::CALM));
            break;

        case CardId::WAVE_OF_THE_HAND:
            addToBot(Actions::BuffPlayer<PS::WAVE_OF_THE_HAND>(up ? 2 : 1));
            break;

        case CardId::WISH:
            addToBot({[up](BattleContext &bc) {
                bc.openSimpleCardSelectScreen(CardSelectTask::WISH, 1);
                bc.cardSelectInfo.data0 = up ? 1 : 0;
            }});
            break;

        case CardId::WORSHIP:
            addToBot({[](BattleContext &bc) { bc.gainMantra(5); }});
            break;

        case CardId::WREATH_OF_FLAME:
            addToBot(Actions::BuffPlayer<PS::VIGOR>(up ? 8 : 5));
            break;

        default:
            throw std::logic_error(
                std::string("attempted to use unimplemented skill card: ")
                + c.getName());
    }
}

void BattleContext::usePowerCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;

    const auto t = item.target;
    const bool up = c.isUpgraded();

    switch (c.getId()) {

        case CardId::BARRICADE:
            player.setHasStatus<PS::BARRICADE>(true);
            break;

        case CardId::BERSERK:
            ++player.energyPerTurn;
            addToBot( Actions::DebuffPlayer<PS::VULNERABLE>(up ? 1 : 2, false) );
            break;

        case CardId::BRUTALITY:
            addToBot( Actions::BuffPlayer<PS::BRUTALITY>(1) );
            break;

        case CardId::CORRUPTION:
            if (!player.hasStatus<PS::CORRUPTION>()) {
                // ApplyPowerAction's constructor changes costs during use(),
                // before Mummified Hand selects an onUseCard target.
                cards.onBuffCorruption();
                addToBot( Actions::BuffPlayer<PS::CORRUPTION>() );
            }
            break;

        case CardId::COMBUST:
            addToBot( Actions::BuffPlayer<PS::COMBUST>(up ? 7 : 5) );
            break;

        case CardId::DEMON_FORM:
            addToBot( Actions::BuffPlayer<PS::DEMON_FORM>(up ? 3 : 2) );
            break;

        case CardId::DARK_EMBRACE:
            addToBot( Actions::BuffPlayer<PS::DARK_EMBRACE>(1) );
            break;

        case CardId::EVOLVE:
            addToBot( Actions::BuffPlayer<PS::EVOLVE>(up ? 2 : 1) );
            break;

        case CardId::FEEL_NO_PAIN:
            addToBot( Actions::BuffPlayer<PS::FEEL_NO_PAIN>(up ? 4 : 3) );
            break;

        case CardId::FIRE_BREATHING:
            addToBot( Actions::BuffPlayer<PS::FIRE_BREATHING>(up ? 10 : 6) );
            break;

        case CardId::INFLAME:
            addToBot( Actions::BuffPlayer<PS::STRENGTH>(up ? 3 : 2) );
            break;

        case CardId::JUGGERNAUT:
            addToBot( Actions::BuffPlayer<PS::JUGGERNAUT>(up ? 7 : 5) );
            break;

        case CardId::MAGNETISM:
            addToBot( Actions::BuffPlayer<PS::MAGNETISM>(1) );
            break;

        case CardId::MAYHEM:
            addToBot( Actions::BuffPlayer<PS::MAYHEM>(1) );
            break;

        case CardId::METALLICIZE:
            addToBot( Actions::BuffPlayer<PS::METALLICIZE>(up ? 4 : 3) );
            break;

        case CardId::PANACHE:
            addToBot( Actions::BuffPlayer<PS::PANACHE>(up ? 14 : 10) );
            break;

        case CardId::RUPTURE:
            addToBot(Actions::BuffPlayer<PS::RUPTURE>(up ? 2 : 1));
            break;

        case CardId::SADISTIC_NATURE:
            addToBot( Actions::BuffPlayer<PS::SADISTIC>(up ? 7 : 5) );
            break;

        case CardId::WRAITH_FORM:
            addToBot( Actions::BuffPlayer<PS::INTANGIBLE>(up ? 3 : 2) );
            addToBot( Actions::DebuffPlayer<PS::WRAITH_FORM>(1) );
            break;

        // ==================== SILENT POWERS ====================
        case CardId::ACCURACY:
            addToBot(Actions::BuffPlayer<PS::ACCURACY>(up ? 6 : 4));
            break;

        case CardId::AFTER_IMAGE:
            addToBot(Actions::BuffPlayer<PS::AFTER_IMAGE>(1));
            break;

        case CardId::A_THOUSAND_CUTS:
            addToBot(Actions::BuffPlayer<PS::THOUSAND_CUTS>(up ? 2 : 1));
            break;

        case CardId::CALTROPS:
            addToBot(Actions::BuffPlayer<PS::THORNS>(up ? 5 : 3));
            break;

        case CardId::ENVENOM:
            addToBot(Actions::BuffPlayer<PS::ENVENOM>(1));
            break;

        case CardId::FOOTWORK:
            addToBot(Actions::BuffPlayer<PS::DEXTERITY>(up ? 3 : 2));
            break;

        case CardId::INFINITE_BLADES:
            addToBot(Actions::BuffPlayer<PS::INFINITE_BLADES>(1));
            break;

        case CardId::NOXIOUS_FUMES:
            addToBot(Actions::BuffPlayer<PS::NOXIOUS_FUMES>(up ? 3 : 2));
            break;

        case CardId::TOOLS_OF_THE_TRADE:
            addToBot(Actions::BuffPlayer<PS::TOOLS_OF_THE_TRADE>(1));
            break;

        case CardId::WELL_LAID_PLANS:
            addToBot(Actions::BuffPlayer<PS::WELL_LAID_PLANS>(up ? 2 : 1));
            break;

        // ==================== DEFECT POWERS ====================
        case CardId::BIASED_COGNITION:
            addToBot(Actions::BuffPlayer<PS::FOCUS>(up ? 5 : 4));
            addToBot(Actions::DebuffPlayer<PS::BIAS>(1, false));
            break;

        case CardId::BUFFER:
            addToBot(Actions::BuffPlayer<PS::BUFFER>(up ? 2 : 1));
            break;

        case CardId::CAPACITOR:
            addToBot(Actions::IncreaseOrbSlots(up ? 3 : 2));
            break;

        case CardId::CREATIVE_AI:
            addToBot(Actions::BuffPlayer<PS::CREATIVE_AI>(1));
            break;

        case CardId::DEFRAGMENT:
            addToBot(Actions::BuffPlayer<PS::FOCUS>(up ? 2 : 1));
            break;

        case CardId::ECHO_FORM:
            addToBot(Actions::BuffPlayer<PS::ECHO_FORM>(1));
            break;

        case CardId::ELECTRODYNAMICS:
            addToBot(Actions::BuffPlayer<PS::ELECTRO>(1));
            addToBot({[cnt = up ? 3 : 2](BattleContext &bc) {
                for (int i = 0; i < cnt; ++i) bc.player.channelOrb(bc, Orb::LIGHTNING);
            }});
            break;

        case CardId::HEATSINKS:
            addToBot(Actions::BuffPlayer<PS::HEATSINKS>(up ? 2 : 1));
            break;

        case CardId::HELLO_WORLD:
            addToBot(Actions::BuffPlayer<PS::HELLO_WORLD>(1));
            break;

        case CardId::LOOP:
            addToBot(Actions::BuffPlayer<PS::LOOP>(up ? 2 : 1));
            break;

        case CardId::MACHINE_LEARNING:
            ++player.cardDrawPerTurn;
            addToBot(Actions::BuffPlayer<PS::MACHINE_LEARNING>(1));
            break;

        case CardId::SELF_REPAIR:
            addToBot(Actions::BuffPlayer<PS::SELF_REPAIR>(up ? 10 : 7));
            break;

        case CardId::STATIC_DISCHARGE:
            addToBot(Actions::BuffPlayer<PS::STATIC_DISCHARGE>(up ? 2 : 1));
            break;

        case CardId::STORM:
            addToBot(Actions::BuffPlayer<PS::STORM>(1));
            break;

        // ==================== WATCHER POWERS & OMEGA ====================
        case CardId::OMEGA:
            addToBot(Actions::BuffPlayer<PS::OMEGA>(up ? 60 : 50));
            break;

        case CardId::BATTLE_HYMN:
            addToBot(Actions::BuffPlayer<PS::BATTLE_HYMN>(1));
            break;

        case CardId::DEVA_FORM:
            addToBot(Actions::BuffPlayer<PS::DEVA>(1));
            break;

        case CardId::DEVOTION:
            addToBot(Actions::BuffPlayer<PS::DEVOTION>(up ? 3 : 2));
            break;

        case CardId::ESTABLISHMENT:
            addToBot(Actions::BuffPlayer<PS::ESTABLISHMENT>(1));
            break;

        case CardId::FASTING:
            addToBot(Actions::BuffPlayer<PS::STRENGTH>(up ? 4 : 3));
            addToBot(Actions::BuffPlayer<PS::DEXTERITY>(up ? 4 : 3));
            player.energyPerTurn = static_cast<int8_t>(std::max(0, static_cast<int>(player.energyPerTurn) - 1));
            addToBot(Actions::DebuffPlayer<PS::FASTING>(1, false));
            break;

        case CardId::FORESIGHT:
            addToBot(Actions::BuffPlayer<PS::FORESIGHT>(up ? 4 : 3));
            break;

        case CardId::LIKE_WATER:
            addToBot(Actions::BuffPlayer<PS::LIKE_WATER>(up ? 7 : 5));
            break;

        case CardId::MASTER_REALITY:
            addToBot(Actions::BuffPlayer<PS::MASTER_REALITY>(1));
            break;

        case CardId::MENTAL_FORTRESS:
            addToBot(Actions::BuffPlayer<PS::MENTAL_FORTRESS>(up ? 6 : 4));
            break;

        case CardId::NIRVANA:
            addToBot(Actions::BuffPlayer<PS::NIRVANA>(up ? 4 : 3));
            break;

        case CardId::RUSHDOWN:
            addToBot(Actions::BuffPlayer<PS::RUSHDOWN>(2));
            break;

        case CardId::STUDY:
            addToBot(Actions::BuffPlayer<PS::STUDY>(1));
            break;

        default:
            throw std::logic_error(
                std::string("attempted to use unimplemented power card: ")
                + c.getName());
    }

}


bool BattleContext::hasOnUseCardHook(RelicId relic) {
    switch (relic) {
        case R::BIRD_FACED_URN: case R::BLUE_CANDLE: case R::DUALITY:
        case R::INK_BOTTLE: case R::KUNAI: case R::LETTER_OPENER:
        case R::MEDICAL_KIT: case R::MUMMIFIED_HAND: case R::NECRONOMICON:
        case R::NUNCHAKU: case R::ORANGE_PELLETS: case R::ORNAMENTAL_FAN:
        case R::PEN_NIB: case R::SHURIKEN:
            return true;
        default:
            return false;
    }
}

void BattleContext::onUseCardRelics() {
    auto &item = curCardQueueItem;
    auto &c = item.card;
    auto &p = player;
    const auto type = c.getType();
    for (const auto relic : onUseRelicOrder) {
        switch (relic) {
            case R::BIRD_FACED_URN:
                if (type == CardType::POWER) p.heal(2);
                break;
            case R::BLUE_CANDLE:
                if (type == CardType::CURSE) {
                    addToBot(OpeningAction::create(OpeningAction::PlayerHpLoss, 1, true));
                    c.exhaust = true;
                    item.exhaustOnUse = true;
                }
                break;
            case R::MEDICAL_KIT:
                if (type == CardType::STATUS) {
                    c.exhaust = true;
                    item.exhaustOnUse = true;
                }
                break;
            case R::INK_BOTTLE:
                if (++p.inkBottleCounter == 10) {
                    p.inkBottleCounter = 0;
                    addToBot(OpeningAction::create(OpeningAction::Draw, 1));
                }
                break;
            case R::ORANGE_PELLETS:
                if (type == CardType::ATTACK || type == CardType::SKILL || type == CardType::POWER)
                    p.orangePelletsCardTypesPlayed.set(static_cast<int>(type), true);
                if (p.orangePelletsCardTypesPlayed.all()) {
                    p.orangePelletsCardTypesPlayed.reset();
                    addToBot(OpeningAction::create(OpeningAction::Cleanse));
                }
                break;
            case R::KUNAI:
                if (type == CardType::ATTACK && p.attacksPlayedThisTurn % 3 == 0)
                    addToBot(OpeningAction::create(OpeningAction::PlayerBuff, int(PS::DEXTERITY), 1));
                break;
            case R::ORNAMENTAL_FAN:
                if (type == CardType::ATTACK && p.attacksPlayedThisTurn % 3 == 0)
                    addToBot(OpeningAction::create(OpeningAction::Block, 4));
                break;
            case R::SHURIKEN:
                if (type == CardType::ATTACK && p.attacksPlayedThisTurn % 3 == 0)
                    addToBot(OpeningAction::create(OpeningAction::PlayerBuff, int(PS::STRENGTH), 1));
                break;
            case R::NECRONOMICON:
                if (type == CardType::ATTACK && !p.haveUsedNecronomiconThisTurn
                        && ((c.costForTurn >= 2 && !c.freeToPlayOnce)
                            || (c.cost == -1 && item.energyOnUse >= 2))) {
                    queuePurgeCard(c, item.target, false);
                    p.haveUsedNecronomiconThisTurn = true;
                }
                break;
            case R::PEN_NIB:
                if (type == CardType::ATTACK && ++p.penNibCounter == 9) {
                    addToBot(OpeningAction::create(OpeningAction::PlayerBuff, int(PS::PEN_NIB), 1));
                    p.penNibCounter = -1;
                }
                break;
            case R::DUALITY:
                if (type == CardType::ATTACK) addToBot(OpeningAction::create(OpeningAction::Duality));
                break;
            case R::NUNCHAKU:
                if (type == CardType::ATTACK && ++p.nunchakuCounter >= 10) {
                    p.nunchakuCounter = 0;
                    addToBot(OpeningAction::create(OpeningAction::Energy, 1));
                }
                break;
            case R::LETTER_OPENER:
                if (type == CardType::SKILL && p.skillsPlayedThisTurn >= 3 && p.skillsPlayedThisTurn % 3 == 0)
                    addToBot(OpeningAction::create(OpeningAction::DamageAll, 5));
                break;
            case R::MUMMIFIED_HAND:
                if (type == CardType::POWER) mummifiedHandOnUsePower();
                break;
            default:
                throw std::logic_error("unsupported relic in onUseCard callback order");
        }
    }
}

bool BattleContext::hasOnPostDrawHook(RelicId relic) {
    return relic == R::POCKETWATCH || relic == R::WARPED_TONGS;
}

bool BattleContext::hasOnPlayerEndTurnHook(RelicId relic) {
    switch (relic) {
        case R::CLOAK_CLASP: case R::FROZEN_CORE: case R::NILRYS_CODEX:
        case R::ORICHALCUM: case R::STONE_CALENDAR:
            return true;
        default:
            return false;
    }
}

void BattleContext::onUseAttackCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;

    auto &p = player;
    ++p.attacksPlayedThisTurn;

    // ********* Powers onUseCard *********

    if (p.hasStatus<PS::AFTER_IMAGE>()) {
        addToBot(OpeningAction::create(OpeningAction::Block, p.getStatus<PS::AFTER_IMAGE>()));
    }

    if (!item.purgeOnUse && p.hasStatus<PS::DOUBLE_TAP>()) {
        queuePurgeCard(c, item.target);
        p.decrementStatus<PS::DOUBLE_TAP>();
    }

    if (!item.purgeOnUse && p.hasStatus<PS::DUPLICATION>()) {
        queuePurgeCard(c, item.target);
        p.decrementStatus<PS::DUPLICATION>();
    }

    const auto echoForm = p.getStatus<PS::ECHO_FORM>();
    if (!item.purgeOnUse && echoForm) {
        const bool echoFormActive = player.cardsPlayedThisTurn - player.echoFormCardsDoubled <= echoForm;
        if (echoFormActive) {
            ++player.echoFormCardsDoubled;
            queuePurgeCard(c, item.target);
        }
    }

    if (p.hasStatus<PS::PANACHE>() && --p.panacheCounter <= 0) {
        p.panacheCounter = 5;
        addToBot( OpeningAction::create(OpeningAction::DamageAll, p.getStatus<PS::PANACHE>()) );
    }

    if (p.hasStatus<PS::RAGE>()) {
        addToBot( OpeningAction::create(OpeningAction::Block, p.getStatus<PS::RAGE>()) );
    }

    if (p.hasStatus<PS::VIGOR>()) {
        addToBot(OpeningAction::create(OpeningAction::PlayerRemove, int(PS::VIGOR)));
    }

    if (p.hasStatus<PS::FREE_ATTACK_POWER>()) {
        p.decrementStatus<PS::FREE_ATTACK_POWER>();
    }

    if (p.hasStatus<PS::PEN_NIB>()) {
        // todo does this need to be added to bot?
        addToBot( OpeningAction::create(OpeningAction::PlayerRemove, int(PS::PEN_NIB)) );
    }

    onUseCardRelics();

    /*
     *  for each card in hand : TriggerOnCardPlayed
     *  for each card in discardPile : TriggerOnCardPlayed
     *  for each card in drawPile : TriggerOnCardPlayed
     */

    // ********* Enemy Powers onUseCard *********

    triggerChoke();

    for (int i = 0; i < monsters.monsterCount; ++i) {
        const auto &m = monsters.arr[i];
        if (m.id != MonsterId::INVALID && m.hasStatus<MS::SHARP_HIDE>()) {
            addToBot(OpeningAction::create(OpeningAction::PlayerDamage, m.getStatus<MS::SHARP_HIDE>()));
        }
    }

}

void BattleContext::onUseSkillCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;

    auto &p = player;
    ++p.skillsPlayedThisTurn;

    // ********* Powers onUseCard *********

    if (p.hasStatus<PS::AFTER_IMAGE>()) {
        addToBot(OpeningAction::create(OpeningAction::Block, p.getStatus<PS::AFTER_IMAGE>()));
    }

    if (!item.purgeOnUse && p.hasStatus<PS::BURST>()) {
        queuePurgeCard(c, item.target);
        p.decrementStatus<PS::BURST>();
    }

    if (!item.purgeOnUse && p.hasStatus<PS::DUPLICATION>()) {
        queuePurgeCard(c, item.target);
        p.decrementStatus<PS::DUPLICATION>();
    }

    const auto echoForm = p.getStatus<PS::ECHO_FORM>();
    if (!item.purgeOnUse && echoForm) {
        const bool echoFormActive = player.cardsPlayedThisTurn - player.echoFormCardsDoubled <= echoForm;
        if (echoFormActive) {
            ++player.echoFormCardsDoubled;
            queuePurgeCard(c, item.target);
        }
    }

    if (p.hasStatus<PS::HEX>()) {
        addToBot( OpeningAction::create(OpeningAction::TempDraw, int(CardId::DAZED), 1, true) );
    }

    if (p.hasStatus<PS::PANACHE>() && --p.panacheCounter <= 0) {
        p.panacheCounter = 5;
        addToBot( OpeningAction::create(OpeningAction::DamageAll, p.getStatus<PS::PANACHE>()) );
    }

    // todo Storm
    // todo Heatsinks
    // todo BirdFacedUrn

    onUseCardRelics();

    /*
     *  for each card in hand : TriggerOnCardPlayed
     *  for each card in discardPile : TriggerOnCardPlayed
     *  for each card in drawPile : TriggerOnCardPlayed
     */

    // ********* Enemy Powers onUseCard *********
    triggerChoke();

    for (int i = 0; i < monsters.monsterCount; ++i) {
        const auto &m = monsters.arr[i];
        if (m.id != MonsterId::INVALID && m.hasStatus<MS::ENRAGE>()) {
            const int strength = m.getStatus<MS::ENRAGE>();
            // AngerPower adds to TOP; Nob is slot 1 in Colosseum fight two.
            addToTop({[i, strength](BattleContext &ctx) {
                auto &target = ctx.monsters.arr[i];
                if (!target.isDeadOrEscaped()) target.buff<MS::STRENGTH>(strength);
            }});
        }
    }
}

void BattleContext::onUsePowerCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;
    auto &p = player;

    ++p.powersPlayedThisCombat;
    for (int i = 0; i < cards.cardsInHand; ++i) {
        if (cards.hand[i].id == CardId::FORCE_FIELD) cards.hand[i].updateCost(-1);
    }
    for (auto &dc : cards.drawPile) {
        if (dc.id == CardId::FORCE_FIELD) dc.updateCost(-1);
    }
    for (auto &dc : cards.discardPile) {
        if (dc.id == CardId::FORCE_FIELD) dc.updateCost(-1);
    }

    if (p.hasStatus<PS::AFTER_IMAGE>()) {
        addToBot(OpeningAction::create(OpeningAction::Block, p.getStatus<PS::AFTER_IMAGE>()));
    }

    if (!item.purgeOnUse && p.hasStatus<PS::AMPLIFY>()) {
        queuePurgeCard(c, item.target);
        p.decrementStatus<PS::AMPLIFY>();
    }

    if (!item.purgeOnUse && p.hasStatus<PS::DUPLICATION>()) {
        queuePurgeCard(c, item.target);
        p.decrementStatus<PS::DUPLICATION>();
    }

    const auto echoForm = p.getStatus<PS::ECHO_FORM>();
    if (!item.purgeOnUse && echoForm) {
        const bool echoFormActive = player.cardsPlayedThisTurn - player.echoFormCardsDoubled <= echoForm;
        if (echoFormActive) {
            ++player.echoFormCardsDoubled;
            queuePurgeCard(c, item.target);
        }
    }

    if (p.hasStatus<PS::STORM>()) {
        const int cnt = p.getStatus<PS::STORM>();
        addToBot({[cnt](BattleContext &ctx) {
            for (int i = 0; i < cnt; ++i) ctx.player.channelOrb(ctx, Orb::LIGHTNING);
        }});
    }

    if (p.hasStatus<PS::HEATSINKS>()) {
        addToTop(Actions::DrawCards(p.getStatus<PS::HEATSINKS>()));
    }

    if (p.hasStatus<PS::HEX>()) {
        addToBot( OpeningAction::create(OpeningAction::TempDraw, int(CardId::DAZED), 1, true) );
    }

    if (p.hasStatus<PS::PANACHE>() && --p.panacheCounter <= 0) {
        p.panacheCounter = 5;
        addToBot( OpeningAction::create(OpeningAction::DamageAll, p.getStatus<PS::PANACHE>()) );
    }

    onUseCardRelics();

    triggerChoke();

    for (int i = 0; i < monsters.monsterCount; ++i) {
        const auto &m = monsters.arr[i];
        if (m.id != MonsterId::INVALID && m.hasStatus<MS::CURIOSITY>()) {
            const int strength = m.getStatus<MS::CURIOSITY>();
            // Curiosity adds to BOTTOM. If earlier Panache damage ends form
            // one, ApplyPowerAction rejects the now half-dead owner instead
            // of carrying this extra Strength into form two.
            addToBot({[i, strength](BattleContext &ctx) {
                auto &target = ctx.monsters.arr[i];
                if (!target.isDeadOrEscaped()) target.buff<MS::STRENGTH>(strength);
            }});
        }
    }
}

void BattleContext::onUseStatusOrCurseCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;
    auto &p = player;

    if (p.hasStatus<PS::AFTER_IMAGE>()) {
        addToBot(OpeningAction::create(OpeningAction::Block, p.getStatus<PS::AFTER_IMAGE>()));
    }

    if (!item.purgeOnUse && p.hasStatus<PS::DUPLICATION>()) {
        queuePurgeCard(c, item.target);
        p.decrementStatus<PS::DUPLICATION>();
    }

    const auto echoForm = p.getStatus<PS::ECHO_FORM>();
    if (!item.purgeOnUse && echoForm) {
        const bool echoFormActive = player.cardsPlayedThisTurn - player.echoFormCardsDoubled <= echoForm;
        if (echoFormActive) {
            ++player.echoFormCardsDoubled;
            queuePurgeCard(c, item.target);
        }
    }

    if (p.hasStatus<PS::HEX>()) {
        addToBot( OpeningAction::create(OpeningAction::TempDraw, int(CardId::DAZED), 1, true) );
    }

    if (p.hasStatus<PS::PANACHE>() && --p.panacheCounter <= 0) {
        p.panacheCounter = 5;
        addToBot( OpeningAction::create(OpeningAction::DamageAll, p.getStatus<PS::PANACHE>()) );
    }

    onUseCardRelics();

    triggerChoke();
}

void BattleContext::onAfterUseCard() {
    auto &item = curCardQueueItem;
    auto &c = item.card;

    if (item.triggerOnUse) {
        auto &m = monsters.arr[0];
        if (m.hasStatus<MS::TIME_WARP>()) {
            auto timeWarp = m.getStatus<MS::TIME_WARP>();
            if (timeWarp == 11) {
                m.setStatus<MS::TIME_WARP>(0);
                m.buff<MS::STRENGTH>(2);
                callEndTurnEarlySequence();

            } else {
                m.setStatus<MS::TIME_WARP>(timeWarp + 1);
                ++timeWarp;
            }
        }
        if (m.hasStatus<MS::SLOW>()) {
            m.buff<MS::SLOW>(1);
        }
        if (m.hasStatus<MS::BEAT_OF_DEATH>()) {
            addToBot( Actions::DamagePlayer(m.getStatus<MS::BEAT_OF_DEATH>()) );
        }
    }

    // UseCardAction clears this even for copies that are purged on use.
    c.freeToPlayOnce = false;
    if (item.purgeOnUse) {
        return;
    }

    bool rebound = false;

    if (c.getType() == CardType::POWER) {
        c.id = CardId::INVALID;
        applyPowersToHand(); // UseCardAction's explicit hand.applyPowers.
        return;
    }

    if (player.hasStatus<PS::REBOUND>()) {
        if (player.getStatus<PS::REBOUND>() == 1) {
            rebound = true;
            player.setHasStatus<PS::REBOUND>(false);

        } else {
            player.setStatusValueNoChecks<PS::REBOUND>(1);
        }
    }

    bool spoonProc = false;
    if (item.exhaustOnUse && player.hasRelic<R::STRANGE_SPOON>()) {
        spoonProc = cardRandomRng.randomBoolean();
    }

    if (item.exhaustOnUse && !spoonProc) {
        triggerAndMoveToExhaustPile(c);

    } else {
        // targetCard.exhaustOnUseOnce = false;
        // targetCard.dontTriggerOnUseCard = false;
        // this.addToBot(new HandCheckAction());

        if (rebound) { // these methods all call resetCardBeforeMoving but it looks unnecessary
            cards.moveToDrawPileTop(c);

        } else if (c.id == CardId::TANTRUM) {
            cards.shuffleIntoDrawPile(cardRandomRng, c);

        } else {
            cards.moveToDiscardPile(c);
            onCardDrawOrDiscard();
        }
    }
    // TODO these must be done in the cards method itself
    applyPowersToHand(); // The non-purge UseCardAction queues HandCheckAction.
    // todo make Accuracy part of calculateBaseDamage

    // this.targetCard.exhaustOnUseOnce = false;
    //            this.targetCard.dontTriggerOnUseCard = false;
    //            this.addToBot(new HandCheckAction());
}

// **********************

void BattleContext::endTurn() {
#ifdef sts_assert
    assert(!endTurnQueued);
#endif //sts_assert
    // todo probably dont need a card queue item for this
    energyWasted += player.energy;
    cardQueue.pushBack(CardQueueItem::endTurnItem());
    endTurnQueued = true;
}

void BattleContext::callEndOfTurnActions() {

    // ********************* Player Relics OnPlayerEndTurn *********************

    for (const auto relic : onEndTurnRelicOrder) {
        switch (relic) {
            case R::CLOAK_CLASP:
                addToBot(OpeningAction::create(OpeningAction::Block, cards.cardsInHand));
                break;
            case R::FROZEN_CORE:
                if (player.hasEmptyOrb()) player.channelOrb(*this, Orb::FROST);
                break;
            case R::NILRYS_CODEX:
                addToBot(Actions::CodexAction());
                break;
            case R::ORICHALCUM:
                if (player.block <= 0) addToTop(OpeningAction::create(OpeningAction::Block, 6));
                break;
            case R::STONE_CALENDAR:
                if (turn == 6) addToBot(OpeningAction::create(OpeningAction::DamageAll, 52));
                break;
            default:
                throw std::logic_error("unsupported relic in onPlayerEndTurn callback order");
        }
    }

    // ********************* Player Powers AtEndOfTurnPreEndTurnCards *********************

    if (player.hasStatus<PS::METALLICIZE>()) {
        addToBot( OpeningAction::create(OpeningAction::Block,  player.getStatus<PS::METALLICIZE>()) );
    }

    if (player.hasStatus<PS::PLATED_ARMOR>()) {
        addToBot( OpeningAction::create(OpeningAction::Block, player.getStatus<PS::PLATED_ARMOR>()) );
    }

    if (player.hasStatus<PS::LIKE_WATER>() && player.stance == Stance::CALM) {
        addToBot( OpeningAction::create(OpeningAction::Block, player.getStatus<PS::LIKE_WATER>()) );
    }

    if (player.orbSlots) {
        addToBot(OpeningAction::create(OpeningAction::EndTurnOrbs));
    }

    // todo for cards in hand call triggerOnEndOfTurnForPlayingCard

    for (int i = 0; i < cards.cardsInHand; ++i) {

        const auto &c = cards.hand[i];

        switch (c.id) {
            case CardId::BURN:
            case CardId::DECAY:
            case CardId::DOUBT:
            case CardId::SHAME:
            case CardId::REGRET: {
                CardQueueItem item;
                item.triggerOnUse = false;
                item.regretCardCount = cards.cardsInHand;
                item.card = c;
                addToBotCard(item);
                break;
            }
            default:
                break;
        }
    }

    // todo stance onEndOfTurn
}

void BattleContext::onTurnEnding() {
    // AbstractRoom endTurn()

    // ********************* Player Powers atEndOfTurn *********************
    player.applyEndOfTurnPowers(*this);
    addToBot(Actions::ClearCardQueue());
    addToBot(Actions::DiscardAtEndOfTurn());

    // todo reset card attributes here in draw, discard and hand
    cards.resetAttributesAtEndOfTurn();

    addToBot(Actions::UnnamedEndOfTurnAction());
}

void BattleContext::callEndTurnEarlySequence() {
    while (!cardQueue.isEmpty()) {
        auto item = cardQueue.popFront();
        if (item.autoplay && !item.purgeOnUse) {
            addToBot( Actions::ResolveUnplayedCard(item) );
        }
    }
    addToTopCard(CardQueueItem::endTurnItem());
    endTurnQueued = true;
}

void BattleContext::applyEndOfRoundPowers() {
    for (int i = 0; i < monsters.monsterCount; i++) {
        auto &m = monsters.arr[i];
        if (m.isDying() || m.isEscaping()) {
            continue;
        }
        m.applyEndOfTurnTriggers(*this);
    }

    player.applyAtEndOfRoundPowers();

    for (int i = 0; i < monsters.monsterCount; i++) {
        auto &m = monsters.arr[i];
        if (m.isDying() || m.isEscaping()) {
            continue;
        }
        m.applyEndOfRoundPowers(*this);
    }
}

void BattleContext::enterPostEnemyTurnBoundary() {
    // This state is used only as a value leaf.  It represents the completed
    // enemy phase, not an in-flight action queue and not a partially initialized
    // player turn.
    if (!skipMonsterTurn) {
        applyEndOfRoundPowers();
    }

    // Round-end powers can append actions (notably monster regeneration).
    // The caller stopped the normal pump here, so settle them before exposing
    // a value-only leaf. Never run the next turn's start/draw/recharge path.
    while (inputState == InputState::EXECUTING_ACTIONS &&
            outcome != Outcome::PLAYER_LOSS && outcome != Outcome::PLAYER_ESCAPE) {
        if (actionQueue.isEmpty() &&
                (outcome != Outcome::UNDECIDED || cardQueue.isEmpty())) break;
        if (++loopCount > 1000000)
            throw std::runtime_error("round-end settlement exceeded combat action budget");
        if (!actionQueue.isEmpty()) {
            auto action = std::move(actionQueue.popFront());
            action(*this);
        } else {
            playCardQueueItem(cardQueue.popFront());
        }
#ifdef STS_ENABLE_RULE_TRACE
        if (atomicStepObserver) atomicStepObserver(*this);
#endif
    }
    if (outcome != Outcome::UNDECIDED || inputState != InputState::EXECUTING_ACTIONS)
        return; // Preserve a real terminal or input, not a fictitious boundary.

    ++turn;
    skipMonsterTurn = false;
    turnHasEnded = false;
    endTurnQueued = false;

    // Project deterministic start-of-turn cleanup so expired block and
    // per-turn counters cannot make two otherwise equivalent value leaves look
    // different.  Start-of-turn relic/power effects are deliberately excluded:
    // they belong to the random continuation beyond this boundary.
    if (player.hasStatus<PS::BARRICADE>()) {
        // Barricade intentionally carries block across turns.
    } else if (player.hasStatus<PS::BLUR>()) {
        player.decrementStatus<PS::BLUR>();
    } else if (player.hasRelic<R::CALIPERS>()) {
        player.block = std::max(0, player.block - 15);
    } else {
        player.block = 0;
    }
    if (player.stance == Stance::DIVINITY) {
        player.stance = Stance::NEUTRAL;
    }
    if (player.hasStatus<PS::FLAME_BARRIER>()) {
        player.removeStatus<PS::FLAME_BARRIER>();
    }
    // Carryover is a future resource, not a turn-local counter.
    if (!player.hasRelic<R::ICE_CREAM>()) {
        player.energy = 0;
    }
    pocketwatchCardsAtBoundary = player.hasRelic<R::POCKETWATCH>() ? player.cardsPlayedThisTurn : 0;
    player.cardsPlayedThisTurn = 0;
    player.attacksPlayedThisTurn = 0;
    player.skillsPlayedThisTurn = 0;
    player.cardsDiscardedThisTurn = 0;
    player.echoFormCardsDoubled = 0;
    player.haveUsedNecronomiconThisTurn = false;
    player.hoveringKiteTriggeredThisTurn = false;
    player.damagedLastTurn = player.damagedThisTurn;
    player.damagedThisTurn = false;
    player.orangePelletsCardTypesPlayed.reset();

    // Enemy moves rolled while finishing the enemy action queue describe the
    // next player turn.  They are beyond this pre-draw boundary and, under
    // NOSL, depend on the sampled future world line.  Do not expose them to the
    // boundary value estimate.
    for (int i = 0; i < monsters.monsterCount; ++i) {
        if (!monsters.arr[i].isDeadOrEscaped()) {
            monsters.arr[i].moveHistory[0] = MonsterMoveId::INVALID;
        }
    }

    postEnemyTurnBoundary = true;
}

void BattleContext::afterMonsterTurns() {
    postEnemyTurnBoundary = false;
    // ********* Enemy powers atEndOfRound *********
    if (!skipMonsterTurn) {
        applyEndOfRoundPowers();
    }

    ++turn;
    // Value-only post-enemy leaves exclude next-turn effects; actual turns pay here.
    if (turn >= 20 && applyHeavenlyPunishment()) return; // native turn 0 is game turn 1
    skipMonsterTurn = false;
    turnHasEnded = false;

    // player stance atStartOfTurn
    if (player.stance == Stance::DIVINITY) {
        addToBot(Actions::ChangeStance(Stance::NEUTRAL));
    }

    player.applyStartOfTurnRelics(*this);

    // player applyStartOfTurnPreDrawCards() // no cards implement this
    // player.applyStartOfTurnCards() // only Eviscerate implements this

    player.applyStartOfTurnPowers(*(this));

    player.triggerAllOrbsStartOfTurn(*this);

    if (player.hasStatus<PS::BARRICADE>()) {

    } else if (player.hasStatus<PS::BLUR>()) {
        player.decrementStatus<PS::BLUR>();

    } else if (player.hasRelic<R::CALIPERS>()) {
        player.block = std::max(0, player.block-15);

    } else {
        player.block = 0;
    }

    if (isBattleOver) {
        return;
    }

    addToBot(Actions::DrawCards(player.cardDrawPerTurn)); // in this action, an effect queue item is added to rechard energy lol

    if (player.hasStatus<PS::DRAW_REDUCTION>()) {
        if (player.wasJustApplied<PS::DRAW_REDUCTION>()) {
            player.setJustApplied<PS::DRAW_REDUCTION>(false);
        } else {
            // The already-created DrawCardAction keeps its captured amount.
            // Only final removal restores hand size, not every duration tick.
            player.decrementStatus<PS::DRAW_REDUCTION>();
            if (!player.hasStatus<PS::DRAW_REDUCTION>()) ++player.cardDrawPerTurn;
        }
    }

    player.applyStartOfTurnPostDrawRelics(*this);
    player.applyStartOfTurnPostDrawPowers(*this);

    // this has to be here because some relics check this info.
    player.cardsPlayedThisTurn = 0;
    player.attacksPlayedThisTurn = 0;
    player.skillsPlayedThisTurn = 0;
    player.cardsDiscardedThisTurn = 0;
    player.hoveringKiteTriggeredThisTurn = false;
    player.damagedLastTurn = player.damagedThisTurn;
    player.damagedThisTurn = false;

    player.rechargeEnergy(*this); // this is called by the PlayerTurnEffect in game, I think it can be done here
}

void BattleContext::obtainPotion(Potion p) {
    if (potionCount == potionCapacity || player.hasRelic<R::SOZU>()) {
        return; // no empty potion slots
    }

    for (int i = 0; i < potionCapacity; ++i) {
        if (potions[i] == Potion::EMPTY_POTION_SLOT) {
            ++potionCount;
            potions[i] = p;
            return;
        }
    }

//  todo prevent this, do nothing for now
//    assert(false); // unreachable
}

void BattleContext::discardPotion(int idx) {
    potions[idx] = Potion::EMPTY_POTION_SLOT;
    --potionCount;
}

bool BattleContext::canDrinkPotion(int idx) const {
    if (outcome != Outcome::UNDECIDED || inputState != InputState::PLAYER_NORMAL ||
            idx < 0 || idx >= potionCapacity || idx >= static_cast<int>(potions.size())) {
        return false;
    }
    const auto p = potions[idx];
    if (p == Potion::INVALID || p == Potion::EMPTY_POTION_SLOT || p == Potion::FAIRY_POTION)
        return false;
    if (p != Potion::SMOKE_BOMB) return true;

    if (hasBossMonster(monsters)) return false;
    // Act 4 / BackAttack restoration is explicitly outside the current bridge
    // contract. Do not advertise escape for that unsupported encounter.
    return encounter != MonsterEncounter::SHIELD_AND_SPEAR;
}

void BattleContext::drinkPotion(int idx, int target) {
    if (!canDrinkPotion(idx) || (potionRequiresTarget(potions[idx]) &&
            (target < 0 || target >= monsters.monsterCount || target >= 5 ||
             !monsters.arr[target].isTargetable()))) {
        throw std::invalid_argument("illegal combat potion use");
    }
    const bool hasBark = player.hasRelic<R::SACRED_BARK>();
    const Potion p = potions[idx];
    if (potionRequiresTarget(p)) {
        player.lastTargetedMonster = static_cast<std::int8_t>(target);
    }
    discardPotion(idx);

    // todo - dont need to add to bot because always will have nothing in actionQueue?

    switch (p) {
        case Potion::AMBROSIA:
            addToBot(Actions::ChangeStance(Stance::DIVINITY));
            break;

        case Potion::ANCIENT_POTION:
            addToBot(Actions::BuffPlayer<PS::ARTIFACT>(hasBark ? 2 : 1));
            break;

        case Potion::ATTACK_POTION:
            addToBot(Actions::DiscoveryAction(CardType::ATTACK, hasBark ? 2 : 1, p));
            break;

        case Potion::BLESSING_OF_THE_FORGE:
            addToBot(Actions::UpgradeAllCardsInHand());
            break;

        case Potion::BLOCK_POTION:
            addToBot(Actions::GainBlock(hasBark ? 24 : 12));
            break;


        case Potion::BLOOD_POTION: {
            // BloodPotion.use multiplies maxHealth by the float potency ratio
            // and truncates; Sacred Bark doubles 20% to 40%, not the reverse.
            const int healAmt = static_cast<int>(
                static_cast<float>(player.maxHp) * (hasBark ? 0.40f : 0.20f));
            addToBot(Actions::HealPlayer(healAmt));
            break;
        }

        case Potion::BOTTLED_MIRACLE:
            addToBot(Actions::MakeTempCardInHand(CardId::MIRACLE, false, hasBark ? 4 : 2));
            break;

        case Potion::COLORLESS_POTION:
            addToBot( Actions::DiscoveryAction(CardType::STATUS, hasBark ? 2 : 1, p) ); // status card type is being used to indicate colorless
            break;

        case Potion::CULTIST_POTION:
            addToBot(Actions::BuffPlayer<PS::RITUAL>(hasBark ? 2 : 1));
            break;

        case Potion::CUNNING_POTION:
            addToBot(Actions::MakeTempCardInHand(CardId::SHIV, true, hasBark ? 6 : 3));
            break;

        case Potion::DEXTERITY_POTION:
            addToBot(Actions::BuffPlayer<PS::DEXTERITY>(hasBark ? 4 : 2));
            break;

        case Potion::DISTILLED_CHAOS: {
            const auto cardsToPlay = hasBark ? 6 : 3;
            for (int i = 0; i < cardsToPlay; ++i) {
                addToBot( Actions::PlayTopCard(monsters.getRandomMonsterIdx(cardRandomRng), false) );
            }
            break;
        }

        case Potion::DUPLICATION_POTION:
            addToBot(Actions::BuffPlayer<PS::DUPLICATION>(hasBark ? 2 : 1));
            break;

        case Potion::ELIXIR_POTION:
            addToBot( Actions::ExhaustMany(10, p) );
            break;

        case Potion::ENERGY_POTION:
            addToBot(Actions::GainEnergy(hasBark ? 4 : 2));
            break;

        case Potion::ENTROPIC_BREW: {
            for (int i = 0; i < potionCapacity; ++i) {
                Potion randomPotion = returnRandomPotion(potionRng, player.cc, true);
                addToBot({[randomPotion](BattleContext &bc) {
                    bc.obtainPotion(randomPotion);
                }});
            }
            break;
        }

        case Potion::ESSENCE_OF_DARKNESS:
            addToBot( Actions::EssenceOfDarkness(hasBark ? 2 : 1) );
            break;

        case Potion::ESSENCE_OF_STEEL:
            addToBot( Actions::BuffPlayer<PS::PLATED_ARMOR>(hasBark ? 8 : 4) );
            break;

        case Potion::EXPLOSIVE_POTION: {
            const auto damage = hasBark ? 20 : 10;
            addToBot( Actions::DamageAllEnemy(damage) ); // todo does not having player be owner here matter?
            break;
        }

        case Potion::FEAR_POTION:
            addToBot( Actions::DebuffEnemy<MS::VULNERABLE>(target, hasBark ? 6 : 3, false) );
            break;

        case Potion::FIRE_POTION:
            addToBot( Actions::DamageEnemy(target, hasBark ? 40 : 20) );
            break;

        case Potion::FLEX_POTION:
            addToBot( Actions::BuffPlayer<PS::STRENGTH>(hasBark ? 10 : 5) );
            addToBot( Actions::DebuffPlayer<PS::LOSE_STRENGTH>(hasBark ? 10 : 5) );
            break;

        case Potion::FOCUS_POTION:
            addToBot(Actions::BuffPlayer<PS::FOCUS>(hasBark ? 4 : 2));
            break;

        case Potion::FRUIT_JUICE:
            player.increaseMaxHp(hasBark ? 10 : 5);
            break;

        case Potion::GAMBLERS_BREW:
            if (cards.cardsInHand > 0) addToBot(Actions::GambleAction(SelectOrigin::Potion,int(p)));
            break;

        case Potion::GHOST_IN_A_JAR:
            addToBot(Actions::BuffPlayer<PS::INTANGIBLE>(hasBark ? 2 : 1));
            break;

        case Potion::HEART_OF_IRON:
            addToBot(Actions::BuffPlayer<PS::METALLICIZE>(hasBark ? 12 : 6));
            break;

        case Potion::LIQUID_BRONZE:
            addToBot(Actions::BuffPlayer<PS::THORNS>(hasBark ? 6 : 3));
            break;

        case Potion::LIQUID_MEMORIES:
            addToBot( Actions::BetterDiscardPileToHandAction(hasBark ? 2 : 1, CardSelectTask::LIQUID_MEMORIES_POTION) );
            break;

        case Potion::POISON_POTION:
            addToBot( Actions::DebuffEnemy<MS::POISON>(target, hasBark ? 12 : 6) );
            break;

        case Potion::POTION_OF_CAPACITY:
            addToBot( Actions::IncreaseOrbSlots(hasBark ? 4 : 2) );
            break;

        case Potion::POWER_POTION:
            haveUsedDiscoveryAction = true;
            addToBot( Actions::DiscoveryAction(CardType::POWER, hasBark ? 2 : 1, p) );
            break;

        case Potion::REGEN_POTION:
            addToBot(Actions::BuffPlayer<PS::REGEN>(hasBark ? 10 : 5));
            break;

        case Potion::SKILL_POTION:
            addToBot(Actions::DiscoveryAction(CardType::SKILL, hasBark ? 2 : 1, p));
            break;

        case Potion::SMOKE_BOMB:
            // Escape finishes below, after the onUsePotion healing action.
            break;

        case Potion::SNECKO_OIL:
            addToBot(Actions::DrawCards(hasBark ? 10 : 5));
            addToBot(Actions::RandomizeHandCost());
            break;

        case Potion::SPEED_POTION:
            addToBot(Actions::BuffPlayer<PS::DEXTERITY>(hasBark ? 10 : 5));
            addToBot(Actions::DebuffPlayer<PS::LOSE_DEXTERITY>(hasBark ? 10 : 5));
            break;

        case Potion::STANCE_POTION:
            addToBot({[](BattleContext &bc) {
                bc.openSimpleCardSelectScreen(CardSelectTask::STANCE_CHOICE, 1);
            }});
            break;

        case Potion::STRENGTH_POTION:
            addToBot(Actions::BuffPlayer<PS::STRENGTH>(hasBark ? 4 : 2));
            break;

        case Potion::SWIFT_POTION:
            addToBot(Actions::DrawCards(hasBark ? 6 : 3));
            break;

        case Potion::WEAK_POTION:
            addToBot(Actions::DebuffEnemy<MS::WEAK>(target, hasBark ? 6 : 3, false));
            break;

        case Potion::INVALID:
        case Potion::EMPTY_POTION_SLOT:
        case Potion::FAIRY_POTION:
        default:
            std::cerr << seed << "invalid drink potion: " << static_cast<int>(p) << std::endl;
            assert(false);
            break;
    }

    // PotionPopUp calls onUsePotion after potion.use. Automatic Fairy revival
    // and discarding a potion never go through this callback.
    if (player.hasRelic<R::TOY_ORNITHOPTER>()) {
        addToBot(OpeningAction::create(OpeningAction::PlayerHeal, 5));
    }
    if (p == Potion::SMOKE_BOMB) {
        addToBot({[](BattleContext &bc) {
            bc.outcome = Outcome::PLAYER_ESCAPE;
            bc.isBattleOver = true;
            bc.actionQueue.clear();
            bc.cardQueue.clear();
        }});
    }
}

void BattleContext::drawCards(int count) {
    if (count <= 0 ||
        player.hasStatus<PS::NO_DRAW>() ||
         cards.drawPile.size() + cards.discardPile.size() == 0 ||
         cards.cardsInHand == 10 ) {
        return;
    }

    int amountToDraw = std::min(10-cards.cardsInHand, count);

    if (cards.drawPile.size() < amountToDraw) {
        const auto temp = amountToDraw-static_cast<int>(cards.drawPile.size());
        addToTop( Actions::DrawCards(temp) );
        onShuffle();
        addToTop( Actions::EmptyDeckShuffle() );

        if (!cards.drawPile.empty()) {
            drawCards(static_cast<int>(cards.drawPile.size())); // the game adds this to top
        }
        return;
    }

    cardsDrawn += amountToDraw; // statistic for monte carlo search
    cards.draw(*this, amountToDraw);
}

void BattleContext::discardAtEndOfTurn() {
    int retainCount = 0;
    for (int i = 0; i < cards.cardsInHand; ++i) {
        auto c = cards.hand[i];
        if (c.hasSelfRetain() || c.retain) {
            cards.limbo[retainCount++] = c;
        }
    }
    if (retainCount > 0) {
        addToTop(Actions::RestoreRetainedCards(retainCount));

        int placeIdx = 0;
        for (int i = 0; i < cards.cardsInHand; ++i) {
            auto c = cards.hand[i];
            if (c.hasSelfRetain() || c.retain) {
                continue;
            } else {
                cards.hand[placeIdx++] = cards.hand[i];
            }
        }
        cards.cardsInHand -= retainCount;
    }

    if (!player.hasRelic<R::RUNIC_PYRAMID>() && !player.hasStatus<PS::EQUILIBRIUM>()) {
        addToTop(Actions::DiscardAtEndOfTurnHelper());
    }

    for (int i = 0; i < cards.cardsInHand; ++i) {
        const auto &c = cards.hand[i];
        if (c.isEthereal()) {
            addToTop(Actions::ExhaustSpecificCardInHand(i, c.uniqueId)); // c.triggerOnEndOfPlayerTurn
        }
    }

}

void BattleContext::discardAtEndOfTurnHelper() {
    if (outcome != Outcome::UNDECIDED) {
        return;
    }

    int temp = cards.cardsInHand;
    if (temp > std::numeric_limits<std::int16_t>::max() - player.cardsDiscardedThisTurn)
        throw std::overflow_error("discard count exceeds native storage");
    for (int i = temp-1; i >= 0; --i) {
        cards.notifyRemoveFromHand(cards.hand[i]);
        --cards.cardsInHand;
        cards.moveToDiscardPile(cards.hand[i]);
        onCardDrawOrDiscard();
        ++player.cardsDiscardedThisTurn;
    }
    cards.cardsInHand = 0;
}

void BattleContext::playTopCardInDrawPile(int monsterTargetIdx, bool exhausts) {
    if (cards.drawPile.empty()) {
        if (!cards.discardPile.empty()) {
            addToTop( Actions::PlayTopCard(monsterTargetIdx, exhausts) );
            // EmptyDeckShuffleAction triggers relics in its constructor.
            onShuffle();
            addToTop( Actions::EmptyDeckShuffle() );
        }
        return;
    }

    CardQueueItem item(cards.popFromDrawPile(), monsterTargetIdx, player.energy);
    item.card.applyPowers(*this); // PlayTopCardAction applies after removing from draw.
    item.exhaustOnUse = exhausts;
    item.autoplay = true;
    item.freeToPlay = true; // todo remove the autoplay boolean? added this instead
    addToTopCard(item);
}

CardInstance BattleContext::makeCardCopy(CardId id) const {
    CardInstance card(id);
    // BloodForBlood.makeCopy discounts a NEW card for past hits. Copies of
    // existing cards instead preserve their own (possibly overridden) cost.
    if (id == CardId::BLOOD_FOR_BLOOD)
        card.updateCost(-player.timesDamagedThisCombat);
    return card;
}

void BattleContext::moveToHandHelper(CardInstance c) {
    if (cards.cardsInHand < CardManager::MAX_HAND_SIZE) {
        cards.moveToHand(c);
    } else {
        cards.moveToDiscardPile(c);
    }
    // CardGroup.moveToHand and deck/discard retrieval actions refresh the hand.
    applyPowersToHand();
}

void BattleContext::moveGeneratedCardToHand(CardInstance c) {
    if (cards.cardsInHand >= CardManager::MAX_HAND_SIZE) {
        // ShowCardAndAddToDiscardEffect has no onCardDrawOrDiscard callback.
        cards.moveToDiscardPile(c);
        return;
    }
    cards.moveToHand(c);
    // This must run before the generated skill's explicit turn-only discount:
    // Corruption refreshes every nonzero-turn-cost skill currently in hand.
    onCardDrawOrDiscard();
    auto &added = cards.hand[cards.cardsInHand - 1];
    if (player.hasStatus<PS::CORRUPTION>() && added.getType() == CardType::SKILL)
        added.setCostForTurn(-9);
}

void BattleContext::exhaustSpecificCardInHand(int idx, std::int16_t uniqueId) {

    int foundIdx = -1;

    if (idx >= 0 && idx < cards.cardsInHand && cards.hand[idx].uniqueId == uniqueId) {
        foundIdx = idx;
    } else {
        for (int i = 0; i < cards.cardsInHand; ++i) {
            if (cards.hand[i].uniqueId == uniqueId) {
               foundIdx = i;
               break;
            }
        }
    }

    if (foundIdx == -1) {
        std::cerr << "exhaustSpecificCardInHand: card not found in hand\n";
        return;
    }

    cards.notifyRemoveFromHand(cards.hand[foundIdx]);
    triggerAndMoveToExhaustPile(cards.hand[foundIdx]);
    // ExhaustSpecificCardAction clears this after moveToExhaustPile and its
    // callbacks. Generic ExhaustAction deliberately does not clear the flag.
    cards.exhaustPile.back().freeToPlayOnce = false;
    --cards.cardsInHand;

    for (int i = foundIdx; i < cards.cardsInHand; ++i) {
        cards.hand[i] = cards.hand[i+1];
    } // todo fixed the cached variables in cardmanager
}

void BattleContext::restoreRetainedCards(int count) {
    const int est = player.hasStatus<PS::ESTABLISHMENT>() ? player.getStatus<PS::ESTABLISHMENT>() : 0;
    for (int i = 0; i < count; ++i) {
        auto &c = cards.limbo[i];
        if (c.id == CardId::SANDS_OF_TIME && c.cost > 0) {
            c.updateCost(-1);
        } else if (c.id == CardId::PERSEVERANCE) {
            c.specialData = static_cast<std::int16_t>(std::min(30000, static_cast<int>(c.specialData) + (c.isUpgraded() ? 3 : 2)));
        } else if (c.id == CardId::WINDMILL_STRIKE) {
            c.specialData = static_cast<std::int16_t>(std::min(30000, static_cast<int>(c.specialData) + (c.isUpgraded() ? 5 : 4)));
        }
        if (est > 0 && c.cost > 0) {
            c.updateCost(-est);
        }
        c.retain = false;
        cards.hand[cards.cardsInHand++] = c;
    }
}

void BattleContext::exhaustTopCardInHand() {
    if (cards.cardsInHand <= 0) {
        std::cerr << "exhaustTopCardInHand: no cards in hand";
        return;
    }

    auto &c = cards.hand[--cards.cardsInHand];
    cards.notifyRemoveFromHand(c);
    triggerAndMoveToExhaustPile(c);
}

//void BattleContext::incrementDiscard() { // not for end of turn
//    player.cardsDiscardedThisTurn++;
//    if (!turnHasEnded) {
//        // todo
//    }
//
////    ++totalDiscardedThisTurn;
////    if (!AbstractDungeon.actionManager.turnHasEnded && !endOfTurn) {
////        AbstractDungeon.player.updateCardsOnDiscard();
////        Iterator var1 = AbstractDungeon.player.relics.iterator();
////
////        while(var1.hasNext()) {
////            AbstractRelic r = (AbstractRelic)var1.next();
////            r.onManualDiscard();
////        }
////    }
//}

void BattleContext::triggerOnEndOfTurnForPlayingCards() {
//
//    bool foundCurse;
//    do {
//        foundCurse = false;
//
//        for (int i = 0; i <= hand.size(); ++i) {
//            switch (hand[i].id) {
//                case CardId::DECAY:
//                    addToTop(Actions::DamagePlayer(2));
//                    foundCurse = true;
//                    break;
//
//                case CardId::DOUBT:
//                    addToTop( Actions::DebuffPlayer<PS::WEAK>(1) );
//                    foundCurse = true;
//                    break;
//
//                case CardId::SHAME:
//                    addToTop( Actions::DebuffPlayer<PS::FRAIL>(1) );
//                    foundCurse = true;
//                    break;
//
//                case CardId::REGRET:
//                    addToTop( Actions::PlayerLoseHp(hand.size(), true) );
//                    foundCurse = true;
//                    break;
//
//                case CardId::BURN:
//                    addToTop( Actions::DamagePlayer(hand[i].upgraded ? 4 : 2) );
//                    foundCurse = true;
//                    break;
//
//                default:
//                    break;
//            }
//
//            if (foundCurse) {
//                hand.removeCardAtIdx(i);
//            }
//
//        }
//
//    } while (foundCurse);

}

void BattleContext::triggerOnOtherCardPlayed(const CardInstance &usedCard) {
    int painCount = cards.handPainCount;
    if (usedCard.getId() == CardId::PAIN) {
        --painCount;
    }
    for (int i = 0; i < painCount; ++i) {
        addToTop(OpeningAction::create(OpeningAction::PlayerHpLoss, 1, true));
    }

    const auto thousandCuts = player.getStatus<PS::THOUSAND_CUTS>();
    if (thousandCuts) {
        addToBot(OpeningAction::create(OpeningAction::DamageAll, thousandCuts));
    }
}

int BattleContext::calculateCardDamage(const CardInstance &card, int targetIdx, int baseDamage) const {

    auto damage = static_cast<float>(baseDamage);

    // ****** Player Relics AtDamageModify ******

    if (player.hasRelic<R::STRIKE_DUMMY>() && card.isStrikeCard()) {
        damage += 3;
    }

    if (player.hasRelic<R::WRIST_BLADE>() &&
        (card.costForTurn == 0 || (card.freeToPlayOnce && card.cost != -1))) {
        damage += 4;
    }

    if (card.getId() == CardId::SHIV && player.hasStatus<PS::ACCURACY>()) {
        damage += static_cast<float>(player.getStatus<PS::ACCURACY>());
    }


    // ****** Player Powers AtDamageGive ******

    damage += static_cast<float>(player.getStatus<PS::STRENGTH>());

    if (player.hasStatus<PS::VIGOR>()) {
        damage += static_cast<float>(player.getStatus<PS::VIGOR>());
    }

    if (player.hasStatus<PS::DOUBLE_DAMAGE>()) {
        damage *= 2;
    }

    if (player.hasStatus<PS::PEN_NIB>()) {
        damage *= 2;
    }

    if (player.hasStatus<PS::WEAK>()) {
        damage *= .75f;
    }

    // ****** Stance AtDamageGive ******

    if (player.stance == Stance::WRATH) {
        damage *= 2;
    } else if (player.stance == Stance::DIVINITY) {
        damage *= 3;
    }

    // ****** Enemy Powers AtDamageReceive ******
    const Monster &monster = monsters.arr[targetIdx];

    if (monster.hasStatus<MS::SLOW>()) {
        damage *= 1 + static_cast<float>(monster.getStatus<MS::SLOW>()) * 0.1f;
    }

    if (monster.hasStatus<MS::VULNERABLE>()) {
        if (player.hasRelic<R::PAPER_PHROG>()) {
            damage *= 1.75f;
        } else {
            damage *= 1.5f;
        }
    }


    // ****** Player Powers AtDamageGiveFinal ****** (none ?)
    // ****** Monster Powers AtDamageReceiveFinal ******

    if (monster.hasStatus<MS::FLIGHT>()) {
        damage *= .5;
    }

    if (monster.hasStatus<MS::INTANGIBLE>()) {
        damage = std::min(damage, 1.0f);
    }

    return std::max(0, static_cast<int>(damage));
}

DamageMatrix BattleContext::calculateCardDamageMatrix(const CardInstance &card, int baseDamage) const {
    DamageMatrix result{};
    for (int i = 0; i < monsters.monsterCount; ++i) {
        if (!monsters.arr[i].isDeadOrEscaped())
            result[i] = calculateCardDamage(card, i, baseDamage);
    }
    return result;
}

int BattleContext::calculateCardBlock(int baseBlock) const {
    if (player.hasStatus<PS::NO_BLOCK>()) {
        return 0;
    }

    int block = baseBlock;
    if (player.hasStatus<PS::DEXTERITY>()) {
        block = std::max(0, block + player.getStatus<PS::DEXTERITY>());
    }

    if (player.hasStatus<PS::FRAIL>()) {
        return block * 3 / 4;
    }

    return block;
}

void BattleContext::queuePurgeCard(const CardInstance &c, int target, bool inLimbo) {
    CardQueueItem item;
    // AbstractCard.makeSameInstanceOf is a stat-equivalent copy with the
    // original UUID, not an unrestricted copy of all instance flags.
    item.card = c.makeStatEquivalentCopy();
    item.card.uniqueId = c.uniqueId;
    // Necronomicon explicitly applies powers to its new copy. Power-created
    // limbo copies only calculate damage and retain the copied baseDamage.
    if (!inLimbo) item.card.applyPowers(*this);
    item.purgeOnUse = true;
    item.inLimbo = inLimbo;
    item.target = target;
    item.energyOnUse = curCardQueueItem.energyOnUse;
    item.ignoreEnergyTotal = true;
    item.autoplay = true;
    // Java inserts at index 1 while the current card still occupies index 0.
    // Native already popped the current card, so the equivalent index is 0.
    cardQueue.pushFront(item);
}

void BattleContext::increaseCardSpecialData(std::int16_t uniqueId, int amount) {
    if (uniqueId < 0 || amount <= 0)
        throw std::invalid_argument("invalid combat card growth identity/amount");
    std::vector<CardInstance *> instances;
    auto include = [&](CardInstance &card) {
        if (card.uniqueId == uniqueId) instances.push_back(&card);
    };
    if (!curCardQueueItem.isEndTurn) include(curCardQueueItem.card);
    for (int i = 0; i < cards.cardsInHand; ++i) include(cards.hand[i]);
    for (auto &card : cards.drawPile) include(card);
    for (auto &card : cards.discardPile) include(card);
    for (auto &card : cards.exhaustPile) include(card);
    for (int i = 0; i < cardQueue.size; ++i) {
        auto &queued = cardQueue.arr[(cardQueue.frontIdx + i) % CardQueue::capacity];
        if (!queued.isEndTurn && queued.inLimbo) include(queued.card);
    }
    // Validate before mutating any instance. Do not silently wrap int16 growth.
    if (instances.empty())
        throw std::logic_error("combat card growth has no live instance");
    for (const auto *card : instances) {
        if ((card->id != CardId::RAMPAGE && card->id != CardId::RITUAL_DAGGER &&
             card->id != CardId::GLASS_KNIFE && card->id != CardId::WINDMILL_STRIKE &&
             card->id != CardId::PERSEVERANCE && card->id != CardId::GENETIC_ALGORITHM &&
             card->id != CardId::STEAM_BARRIER) ||
            amount > 32767 - card->specialData)
            throw std::overflow_error("unrepresentable combat card growth");
    }
    for (auto *card : instances)
        card->specialData = static_cast<std::int16_t>(card->specialData + amount);
}

void BattleContext::noOpRollMove() {
    aiRng.random(99);
}

void BattleContext::onManualDiscard(const CardInstance &c) {
    if (c.getId() == CardId::TACTICIAN) {
        player.gainEnergy(c.isUpgraded() ? 2 : 1);
    } else if (c.getId() == CardId::REFLEX) {
        addToBot( Actions::DrawCards(c.isUpgraded() ? 3 : 2) );
    }
    for (int i = 0; i < cards.cardsInHand; ++i) {
        auto &hc = cards.hand[i];
        if (hc.getId() == CardId::EVISCERATE && hc.costForTurn > 0) {
            hc.setCostForTurn(hc.costForTurn - 1);
        }
    }
    if (player.hasRelic<R::TOUGH_BANDAGES>()) {
        addToBot(Actions::GainBlock(3));
    }
    if (player.hasRelic<R::TINGSHA>()) {
        addToBot(Actions::DamageRandomEnemy(3));
    }
    if (player.hasRelic<R::HOVERING_KITE>() && !player.hoveringKiteTriggeredThisTurn) {
        player.hoveringKiteTriggeredThisTurn = true;
        addToBot(Actions::GainEnergy(1));
    }
}

void BattleContext::triggerDiscardChoice(int count, bool isRandom) {
    if (count <= 0 || cards.cardsInHand <= 0) return;
    if (count >= cards.cardsInHand) {
        fixed_list<CardInstance, 10> discarded;
        for (int i = cards.cardsInHand - 1; i >= 0; --i) {
            discarded.push_back(cards.hand[i]);
            cards.removeFromHandAtIdx(i);
        }
        for (const auto &dc : discarded) {
            cards.moveToDiscardPile(dc);
            ++player.cardsDiscardedThisTurn;
            onManualDiscard(dc);
        }
        onCardDrawOrDiscard();
        return;
    }
    if (isRandom) {
        for (int i = 0; i < count && cards.cardsInHand > 0; ++i) {
            const int idx = cardRandomRng.random(0, cards.cardsInHand - 1);
            CardInstance dc = cards.hand[idx];
            cards.removeFromHandAtIdx(idx);
            cards.moveToDiscardPile(dc);
            ++player.cardsDiscardedThisTurn;
            onManualDiscard(dc);
        }
        onCardDrawOrDiscard();
        return;
    }
    if (count == 1) {
        openSimpleCardSelectScreen(CardSelectTask::DISCARD_ONE, 1);
    } else {
        openSimpleCardSelectScreen(CardSelectTask::DISCARD_MANY, count);
    }
}

void BattleContext::triggerChoke() {
    for (int i = 0; i < monsters.monsterCount; ++i) {
        const auto &m = monsters.arr[i];
        if (!m.isDeadOrEscaped() && m.hasStatus<MS::CHOKED>()) {
            const int amt = m.getStatus<MS::CHOKED>();
            addToBot({[i, amt](BattleContext &ctx) {
                auto &target = ctx.monsters.arr[i];
                if (!target.isDeadOrEscaped()) {
                    const int dmg = target.hasStatus<MS::INTANGIBLE>() ? std::min(amt, 1) : amt;
                    target.damageUnblockedHelper(ctx, dmg);
                }
            }});
        }
    }
}

void BattleContext::changeStance(Stance newStance) {
    if (player.stance == newStance) return;
    const Stance oldStance = player.stance;
    player.stance = newStance;

    if (oldStance == Stance::CALM) {
        const int energyGain = player.hasRelic<R::VIOLET_LOTUS>() ? 3 : 2;
        addToBot(Actions::GainEnergy(energyGain));
    }

    if (newStance == Stance::DIVINITY) {
        addToBot(Actions::GainEnergy(3));
    } else if (newStance == Stance::WRATH && player.hasStatus<PS::RUSHDOWN>()) {
        addToBot(Actions::DrawCards(player.getStatus<PS::RUSHDOWN>()));
    }

    if (player.hasStatus<PS::MENTAL_FORTRESS>()) {
        addToBot(Actions::GainBlock(player.getStatus<PS::MENTAL_FORTRESS>()));
    }

    // Flurry of Blows returns from discard pile to hand on any stance change.
    for (int i = static_cast<int>(cards.discardPile.size()) - 1; i >= 0; --i) {
        if (cards.discardPile[i].id == CardId::FLURRY_OF_BLOWS) {
            if (cards.cardsInHand < CardManager::MAX_HAND_SIZE) {
                CardInstance fb = cards.discardPile[i];
                cards.removeFromDiscard(i);
                moveToHandHelper(fb);
            }
        }
    }
    applyPowersToHand();
}

void BattleContext::gainMantra(int amount) {
    if (amount <= 0) return;
    player.totalMantraGained = static_cast<std::int16_t>(
        std::min(30000, static_cast<int>(player.totalMantraGained) + amount));
    player.buff<PS::MANTRA>(amount);
    while (player.getStatus<PS::MANTRA>() >= 10) {
        player.decrementStatus<PS::MANTRA>(10);
        changeStance(Stance::DIVINITY);
    }
}

void BattleContext::triggerScry(int count) {
    if (player.hasRelic<R::GOLDEN_EYE>()) {
        count += 2;
    }
    if (count <= 0) return;
    if (player.hasStatus<PS::NIRVANA>()) {
        addToBot(Actions::GainBlock(player.getStatus<PS::NIRVANA>()));
    }
    const int nCand = std::min(count, static_cast<int>(cards.drawPile.size()));
    if (nCand <= 0) {
        // Still trigger Weave in discard pile even if draw pile is empty.
        for (int i = static_cast<int>(cards.discardPile.size()) - 1; i >= 0; --i) {
            if (cards.discardPile[i].id == CardId::WEAVE) {
                if (cards.cardsInHand < CardManager::MAX_HAND_SIZE) {
                    CardInstance w = cards.discardPile[i];
                    cards.removeFromDiscard(i);
                    moveToHandHelper(w);
                }
            }
        }
        return;
    }
    openSimpleCardSelectScreen(CardSelectTask::SCRY, nCand);
    cardSelectInfo.data0 = nCand;
    cardSelectInfo.canPickZero = true;
    cardSelectInfo.canPickAnyNumber = true;
}

void BattleContext::onCardDrawOrDiscard() {
    // Most damage is calculated on demand; MindBlast retains an instance cache.
    // Corruption's cost mutation must occur only at actual draw/discard hooks.
    if (player.hasStatus<PS::CORRUPTION>()) cards.onCorruptionDrawOrDiscard();
    applyPowersToHand();
}

void BattleContext::applyPowersToHand() {
    // Never refresh limbo/queued copies: the Java hook visits the hand only.
    for (int i = 0; i < cards.cardsInHand; ++i) cards.hand[i].applyPowers(*this);
}

void BattleContext::onShuffle() {
    if (player.hasRelic<R::THE_ABACUS>()) {
        addToBot( OpeningAction::create(OpeningAction::Block, 6) );
    }

    if (player.hasRelic<R::MELANGE>()) {
        addToBot({[](BattleContext &bc) { bc.triggerScry(3); }});
    }

    if (player.hasRelic<R::SUNDIAL>()) {
        if (player.sundialCounter == 2) {
            player.sundialCounter = 0;
            addToBot( OpeningAction::create(OpeningAction::Energy, 2) );
        } else {
            ++player.sundialCounter;
        }
    }
}

void BattleContext::triggerAndMoveToExhaustPile(CardInstance c) {
    // player relics onExhaust
    // player powers onExhaust
    // (the card).triggerOnExhaust

    if (player.hasRelic<R::CHARONS_ASHES>()) {
        addToTop(Actions::DamageAllEnemy(3));
    }

    // UseCardAction survives victory, but these two onExhaust hooks explicitly
    // reject a finished fight before sampling/queuing anything.
    if (player.hasRelic<R::DEAD_BRANCH>() && !monsters.areMonstersBasicallyDead()) {
        CardId id = getTrulyRandomCardInCombat(cardRandomRng, player.cc);
        addToBot(Actions::MakeTempCardInHand(makeCardCopy(id)));
    }

    const auto darkEmbrace = [&] {
        if (player.hasStatus<PS::DARK_EMBRACE>() && !monsters.areMonstersBasicallyDead()) {
            addToBot(Actions::DrawCards(player.getStatus<PS::DARK_EMBRACE>()));
        }
    };
    const auto feelNoPain = [&] {
        if (player.hasStatus<PS::FEEL_NO_PAIN>()) {
            addToBot(Actions::GainBlock(player.getStatus<PS::FEEL_NO_PAIN>()));
        }
    };
    if (player.feelNoPainBeforeDarkEmbrace) {
        feelNoPain();
        darkEmbrace();
    } else {
        darkEmbrace();
        feelNoPain();
    }

    if (c.getId() == CardId::NECRONOMICURSE) {
        addToBot(Actions::MakeTempCardInHand(CardId::NECRONOMICURSE));
    }

    if (c.getId() == CardId::SENTINEL) {
        player.gainEnergy(c.isUpgraded() ? 3 : 2); // Sentinel's TOP gain precedes the other queued exhaust reactions.
    }

    cards.moveToExhaustPile(c);
    onCardDrawOrDiscard();
}

void BattleContext::mummifiedHandOnUsePower() {
    fixed_list<int,10> matchingIdxList;

    for (int i = 0; i < cards.cardsInHand; ++i) {
        const auto &c = cards.hand[i];
        bool canPick = c.cost > 0 && c.costForTurn > 0 && !c.freeToPlayOnce;
        if (canPick) {
            matchingIdxList.push_back(i);
        }
    }

    if (matchingIdxList.empty()) {
        return;
    }

    for (int i = matchingIdxList.size()-1; i >= 0; --i) {
        const auto uniqueId = cards.hand[matchingIdxList[i]].getUniqueId();
        if ((!curCardQueueItem.purgeOnUse && curCardQueueItem.card.uniqueId == uniqueId) ||
            cardQueue.containsPhysicalCardWithId(uniqueId)) {
            matchingIdxList.remove(i);
        }
    }

    if (matchingIdxList.empty()) {
        return;
    }

    const int selectedListIdx = cardRandomRng.random(0,matchingIdxList.size()-1);
    const int selectedHandIdx = matchingIdxList[selectedListIdx];
    cards.hand[selectedHandIdx].setCostForTurn(0);
}

void BattleContext::openDiscoveryScreen(std::array<CardId, 3> discoveryCards, int copyCount) {
    openSimpleCardSelectScreen(CardSelectTask::DISCOVERY, 1);
    cardSelectInfo.cards = discoveryCards;
    cardSelectInfo.discovery_CopyCount() = copyCount;
    cardSelectInfo.discoveryFreeForTurn = true;
}

void BattleContext::openSimpleCardSelectScreen(CardSelectTask task, int count) {
    cardSelectInfo = CardSelectInfo{};
    inputState = InputState::CARD_SELECT;
    cardSelectInfo.cardSelectTask = task;
    if (curCardQueueItem.card.id != CardId::INVALID)
        cardSelectInfo.setOrigin(SelectOrigin::Card,int(curCardQueueItem.card.id));
    cardSelectInfo.pickCount = count;
    cardSelectInfo.canPickAnyNumber = false;
    cardSelectInfo.canPickZero = false;
}



void BattleContext::chooseArmamentsCard(int handIdx) {
    // todo cleaner solution

    fixed_list<CardInstance,10> validCards;
    fixed_list<CardInstance,10> invalidCards;
    for (int i = 0; i < cards.cardsInHand; ++i) {
        const auto &c = cards.hand[i];
        if (i == handIdx) {
            continue;
        }
        if (c.canUpgrade()) {
            validCards.push_back(c);
        } else {
            invalidCards.push_back(c);
        }
    }

    CardInstance cardToUpgrade = cards.hand[handIdx];
    cardToUpgrade.upgrade();

    int i = 0;
    for (auto c : validCards) {
        cards.hand[i++] = c;
    }
    cards.hand[i++] = cardToUpgrade;
    for (auto c : invalidCards) {
        cards.hand[i++] = c;
    }

}

void BattleContext::chooseCodexCard(CardId id) {
    auto c = makeCardCopy(id);
    c.uniqueId = static_cast<std::int16_t>(cards.nextUniqueCardId++);
    cards.notifyAddCardToCombat(c);
    cards.shuffleIntoDrawPile(cardRandomRng, c);
    applyPowersToHand(); // Soul.onToDeck completion for the Codex card.
}

void BattleContext::chooseDualWieldCard(int handIdx) {

    // dual wield is so fucking buggy
    // if you dual wield a ritual dagger:
    // when there is no choice on which card to pick, the first one will change the card in the deck
    // when there **is** a choice on which card to pick, neither will change the card in the deck XDD

    const int copyCount = cardSelectInfo.dualWield_CopyCount();
    CardInstance dualWieldCard = cards.hand[handIdx].makeStatEquivalentCopy();

    // todo cleaner solution

    fixed_list<CardInstance,10> validCards;
    fixed_list<CardInstance,10> invalidCards;
    for (int i = 0; i < cards.cardsInHand; ++i) {
        const auto &c = cards.hand[i];
        if (i == handIdx) {
            continue;
        }
        if (c.getType() == CardType::ATTACK || c.getType() == CardType::POWER) {
            validCards.push_back(c);
        } else {
            invalidCards.push_back(c);
        }
    }


    int i = 0;
    for (auto c : validCards) {
        cards.hand[i++] = c;
    }
    for (auto c : invalidCards) {
        cards.hand[i++] = c;
    }

    dualWieldCard.uniqueId = static_cast<std::int16_t>(cards.nextUniqueCardId++); // dual wield buggy
    cards.hand[i++] = dualWieldCard;

    for (int x = 0; x < copyCount; ++x) {
        cards.createTempCardInHand(*this, dualWieldCard);
    }

}

void BattleContext::chooseDiscardToHandCard(int discardIdx, bool forZeroCost) {
    // Java leaves the chosen card in its original discard slot when full.
    // No cost mutation or remove-and-reappend is performed in that case.
    if (cards.cardsInHand >= CardManager::MAX_HAND_SIZE) {
        return;
    }
    CardInstance c = cards.discardPile[discardIdx];
    cards.removeFromDiscard(discardIdx);
    if (forZeroCost) {
        c.setCostForTurn(0);
    }
    moveToHandHelper(c);
}

bool BattleContext::chooseLiquidMemoriesCard(int discardIdx) {
    auto &info = cardSelectInfo;
    if (info.cardSelectTask != CardSelectTask::LIQUID_MEMORIES_POTION ||
        info.pickCount < 1 || info.pickCount > CardSelectInfo::GRID_PICK_CAPACITY ||
        info.selectedCount < 0 || info.selectedCount >= info.pickCount ||
        discardIdx < 0 || discardIdx >= cards.discardPile.size() ||
        info.hasSelectedUid(cards.discardPile[discardIdx].uniqueId)) {
        throw std::invalid_argument("invalid Liquid Memories selection progress");
    }
    auto selectedUids = info.selectedUids;
    selectedUids[info.selectedCount] = cards.discardPile[discardIdx].uniqueId;
    // Validate the entire prefix before changing progress or any source pile.
    // A rejected/stale snapshot must not partially settle the earlier pick.
    for (int i = 0; i <= info.selectedCount; ++i) {
        const auto uid = selectedUids[i];
        if (uid < 0 || std::count(selectedUids.begin(), selectedUids.begin() + i, uid) ||
            std::count_if(cards.discardPile.begin(), cards.discardPile.end(),
                [uid](const CardInstance &card) { return card.uniqueId == uid; }) != 1)
            throw std::logic_error("Liquid Memories selected identity is missing or duplicated");
    }
    info.selectedUids = selectedUids;
    ++info.selectedCount;
    if (info.selectedCount < info.pickCount) return false;
    for (int i = 0; i < info.selectedCount; ++i) {
        const auto uid = info.selectedUids[i];
        const auto it = std::find_if(cards.discardPile.begin(), cards.discardPile.end(),
            [uid](const CardInstance &card) { return card.uniqueId == uid; });
        if (it == cards.discardPile.end())
            throw std::logic_error("Liquid Memories selected card left its source pile");
        chooseDiscardToHandCard(static_cast<int>(it - cards.discardPile.begin()), true);
    }
    info.selectedCount = 0;
    info.selectedUids.fill(0);
    return true;
}

void BattleContext::chooseDiscoveryCard(CardId id) {
    const auto discoveryAmount = cardSelectInfo.data0;
    auto c = makeCardCopy(id);
    if (cardSelectInfo.discoveryFreeForTurn) c.setCostForTurn(0);

    for (int i = 0; i < discoveryAmount; ++i) {
        cards.createTempCardInHand(*this, c);
    }
}

void BattleContext::chooseExhaustOneCard(int handIdx) {
    auto c = cards.hand[handIdx];
    cards.removeFromHandAtIdx(handIdx);
    triggerAndMoveToExhaustPile(c);
}


void BattleContext::chooseExhumeCard(int exhaustIdx) {
    auto c = cards.exhaustPile[exhaustIdx];
    cards.removeFromExhaustPile(exhaustIdx);
    cards.notifyAddCardToCombat(c);

    // Exhume explicitly discounts the retrieved skill; ordinary deck/discard
    // transfers do not use ShowCardAndAddToHandEffect or this special case.
    if (player.hasStatus<PS::CORRUPTION>() && c.getType() == CardType::SKILL)
        c.setCostForTurn(-9);
    moveToHandHelper(c);
}

void BattleContext::chooseForethoughtCard(int handIdx) {
    if (cards.hand[handIdx].cost > 0) {
        cards.hand[handIdx].freeToPlayOnce = true;
    }

    cards.insertToDrawPile(0, cards.hand[handIdx]);
    cards.removeFromHandAtIdx(handIdx);
    applyPowersToHand();
}

void BattleContext::chooseHeadbuttCard(int discardIdx) {
#ifdef sts_asserts
    assert(discardIdx >= 0 && discardIdx < cards.discardPile.size());
#endif
    cards.moveToDrawPileTop(cards.discardPile[discardIdx]);
    cards.removeFromDiscard(discardIdx);
    applyPowersToHand();
}

void BattleContext::chooseForethoughtCards(const fixed_list<int, 10> &idxs) {
    // Subset actions have a canonical ascending source-slot order. Removing
    // an earlier selected card shifts the remaining source indices by one.
    auto ordered = idxs;
    std::sort(ordered.begin(), ordered.end());
    int removed = 0;
    for (const int idx : ordered) {
        chooseForethoughtCard(idx - removed);
        ++removed;
    }
}

void BattleContext::chooseRecycleCard(int handIdx) {
    auto c = cards.hand[handIdx];
    const int gain = c.isXCost() ? player.energy : std::max(0, static_cast<int>(c.freeToPlayOnce ? 0 : c.costForTurn));
    cards.removeFromHandAtIdx(handIdx);
    triggerAndMoveToExhaustPile(c);
    if (gain > 0) player.gainEnergy(gain);
    applyPowersToHand();
}

void BattleContext::chooseDiscardOneCard(int handIdx) {
    auto c = cards.hand[handIdx];
    cards.removeFromHandAtIdx(handIdx);
    cards.moveToDiscardPile(c);
    ++player.cardsDiscardedThisTurn;
    onManualDiscard(c);
    onCardDrawOrDiscard();
    applyPowersToHand();
}

void BattleContext::chooseDiscardCards(const fixed_list<int, 10> &idxs) {
    if (idxs.empty()) return;
    auto listCopy = idxs;
    std::sort(listCopy.begin(), listCopy.end(), [](auto a, auto b) { return b < a; });
    fixed_list<CardInstance, 10> selected;
    for (const auto handIdx : listCopy) {
        selected.push_back(cards.hand[handIdx]);
        cards.removeFromHandAtIdx(handIdx);
    }
    for (const auto &c : selected) {
        cards.moveToDiscardPile(c);
        ++player.cardsDiscardedThisTurn;
        onManualDiscard(c);
    }
    onCardDrawOrDiscard();
    applyPowersToHand();
}

void BattleContext::chooseRetainCards(const fixed_list<int, 10> &idxs) {
    for (const auto handIdx : idxs) {
        if (handIdx >= 0 && handIdx < cards.cardsInHand) {
            cards.hand[handIdx].retain = true;
        }
    }
}

void BattleContext::chooseNightmareCard(int handIdx) {
    auto c = cards.hand[handIdx];
    player.nightmareCards.push_back(c);
    player.buff<PS::NIGHTMARE>(3);
}

void BattleContext::chooseSetupCard(int handIdx) {
    auto c = cards.hand[handIdx];
    if (c.cost > 0) {
        c.freeToPlayOnce = true;
    }
    cards.removeFromHandAtIdx(handIdx);
    cards.moveToDrawPileTop(c);
    applyPowersToHand();
}

bool BattleContext::chooseSeekCard(int drawIdx) {
    auto &info = cardSelectInfo;
    if (info.cardSelectTask != CardSelectTask::SEEK ||
        info.pickCount < 1 || info.pickCount > CardSelectInfo::GRID_PICK_CAPACITY ||
        info.selectedCount < 0 || info.selectedCount >= info.pickCount ||
        drawIdx < 0 || drawIdx >= static_cast<int>(cards.drawPile.size()) ||
        info.hasSelectedUid(cards.drawPile[drawIdx].uniqueId)) {
        throw std::invalid_argument("invalid Seek selection progress");
    }
    info.selectedUids[info.selectedCount++] = cards.drawPile[drawIdx].uniqueId;
    if (info.selectedCount < info.pickCount &&
        info.selectedCount < static_cast<int>(cards.drawPile.size())) {
        return false;
    }
    for (int i = 0; i < info.selectedCount; ++i) {
        const auto uid = info.selectedUids[i];
        const auto it = std::find_if(cards.drawPile.begin(), cards.drawPile.end(),
            [uid](const CardInstance &card) { return card.uniqueId == uid; });
        if (it == cards.drawPile.end()) continue;
        const int idx = static_cast<int>(it - cards.drawPile.begin());
        chooseDrawToHandCards(&idx, 1);
    }
    info.selectedCount = 0;
    info.selectedUids.fill(0);
    applyPowersToHand();
    return true;
}

bool BattleContext::chooseMeditateCard(int discardIdx) {
    auto &info = cardSelectInfo;
    if (info.cardSelectTask != CardSelectTask::MEDITATE ||
        info.pickCount < 1 || info.pickCount > CardSelectInfo::GRID_PICK_CAPACITY ||
        info.selectedCount < 0 || info.selectedCount >= info.pickCount ||
        discardIdx < 0 || discardIdx >= static_cast<int>(cards.discardPile.size()) ||
        info.hasSelectedUid(cards.discardPile[discardIdx].uniqueId)) {
        throw std::invalid_argument("invalid Meditate selection progress");
    }
    info.selectedUids[info.selectedCount++] = cards.discardPile[discardIdx].uniqueId;
    if (info.selectedCount < info.pickCount &&
        info.selectedCount < static_cast<int>(cards.discardPile.size())) {
        return false;
    }
    for (int i = 0; i < info.selectedCount; ++i) {
        const auto uid = info.selectedUids[i];
        const auto it = std::find_if(cards.discardPile.begin(), cards.discardPile.end(),
            [uid](const CardInstance &card) { return card.uniqueId == uid; });
        if (it == cards.discardPile.end()) continue;
        if (cards.cardsInHand < CardManager::MAX_HAND_SIZE) {
            CardInstance c = *it;
            c.retain = true;
            cards.removeFromDiscard(static_cast<int>(it - cards.discardPile.begin()));
            moveToHandHelper(c);
        }
    }
    info.selectedCount = 0;
    info.selectedUids.fill(0);
    applyPowersToHand();
    return true;
}

void BattleContext::chooseScryCards(const fixed_list<int, 10> &idxs) {
    const int nScry = std::min(cardSelectInfo.data0, static_cast<int>(cards.drawPile.size()));
    const int drawSize = static_cast<int>(cards.drawPile.size());
    bool discardFlags[10]{};
    int discarded = 0;
    for (const int idx : idxs) {
        if (idx >= 0 && idx < nScry && !discardFlags[idx]) {
            discardFlags[idx] = true;
            ++discarded;
        }
    }
    // Remove discarded indices from top of draw pile (highest drawPile index first = lowest scry idx first)
    for (int i = 0; i < nScry; ++i) {
        if (!discardFlags[i]) continue;
        const int drawPos = drawSize - 1 - i;
        if (drawPos >= 0 && drawPos < static_cast<int>(cards.drawPile.size())) {
            CardInstance c = cards.drawPile[drawPos];
            cards.removeFromDrawPileAtIdx(drawPos);
            cards.moveToDiscardPile(c);
        }
    }
    const int kept = nScry - discarded;
    cards.knownDrawTop = std::min(static_cast<int>(cards.drawPile.size()),
                                  std::max(cards.knownDrawTop, kept));
    // Trigger Weave in discard pile: return all Weave cards in discard pile to hand on Scry!
    for (int i = static_cast<int>(cards.discardPile.size()) - 1; i >= 0; --i) {
        if (cards.discardPile[i].id == CardId::WEAVE) {
            if (cards.cardsInHand < CardManager::MAX_HAND_SIZE) {
                CardInstance w = cards.discardPile[i];
                cards.removeFromDiscard(i);
                moveToHandHelper(w);
            }
        }
    }
    applyPowersToHand();
}

void BattleContext::chooseStanceChoice(int choiceIdx) {
    if (choiceIdx == 0) {
        addToTop(Actions::ChangeStance(Stance::CALM));
    } else {
        addToTop(Actions::ChangeStance(Stance::WRATH));
    }
}

void BattleContext::chooseWishChoice(int choiceIdx) {
    const bool upg = (cardSelectInfo.data0 != 0);
    if (choiceIdx == 0) {
        // Become Almighty: gain 3 (4) Strength
        addToTop(Actions::BuffPlayer<PS::STRENGTH>(upg ? 4 : 3));
    } else if (choiceIdx == 1) {
        // Fame and Fortune: gain 25 (30) Gold
        player.gainGold(*this, upg ? 30 : 25);
    } else {
        // Live Forever: gain 6 (8) Plated Armor
        addToTop(Actions::BuffPlayer<PS::PLATED_ARMOR>(upg ? 8 : 6));
    }
}

void BattleContext::chooseOmniscienceCard(int drawIdx) {
    if (drawIdx < 0 || drawIdx >= static_cast<int>(cards.drawPile.size())) return;
    CardInstance c = cards.drawPile[drawIdx];
    cards.removeFromDrawPileAtIdx(drawIdx);
    c.exhaust = true;
    const int target = monsters.getRandomMonsterIdx(cardRandomRng, false);
    CardQueueItem first(c, target, player.energy);
    first.freeToPlay = true;
    first.ignoreEnergyTotal = true;
    first.exhaustOnUse = true;
    first.randomTarget = true;
    CardQueueItem second(c, target, player.energy);
    second.freeToPlay = true;
    second.ignoreEnergyTotal = true;
    second.purgeOnUse = true;
    second.randomTarget = true;
    // Play chosen card twice (first exhausts original, second is purged copy)
    addToTopCard(second);
    addToTopCard(first);
    applyPowersToHand();
}

void BattleContext::chooseWarcryCard(int handIdx) {
#ifdef sts_asserts
    assert(handIdx >= 0 && handIdx < cards.cardsInHand);
#endif
    cards.moveToDrawPileTop(cards.hand[handIdx]);
    cards.removeFromHandAtIdx(handIdx);
    applyPowersToHand();
}

void BattleContext::chooseDrawToHandCards(const int *idxs, int cardCount) {
    for (int i = 0; i < cardCount; ++i) {
        const auto drawIdx = idxs[i];
        auto c = cards.drawPile[drawIdx];
        cards.removeFromDrawPileAtIdx(drawIdx);
        const bool toDiscard = cards.cardsInHand == CardManager::MAX_HAND_SIZE;
        moveToHandHelper(c);
        if (toDiscard) onCardDrawOrDiscard();
    }
}

void BattleContext::chooseExhaustCards(const fixed_list<int, 10> &idxs) {
    if (idxs.empty()) {
        return;
    }
    auto listCopy = idxs;
    std::sort(listCopy.begin(), listCopy.end(), [](auto a, auto b) { return b < a; });

    // Java HAND_SELECT already moved every selected card out of hand before
    // any onExhaust/onDrawOrDiscard callback sees the remaining hand.
    fixed_list<CardInstance, 10> selected;
    for (const auto handIdx : listCopy) {
        selected.push_back(cards.hand[handIdx]);
        cards.removeFromHandAtIdx(handIdx);
    }
    for (const auto &c : selected) triggerAndMoveToExhaustPile(c);
}

void BattleContext::chooseGambleCards(const fixed_list<int, 10> &idxs) {
    if (idxs.empty()) {
        return;
    }
    if (idxs.size() > std::numeric_limits<std::int16_t>::max() - player.cardsDiscardedThisTurn)
        throw std::overflow_error("discard count exceeds native storage");
    auto listCopy = idxs;
    std::sort(listCopy.begin(), listCopy.end(), [](auto a, auto b) { return b < a; });

    // assume idxs is sorted in descending order
    addToTop( Actions::DrawCards(listCopy.size()) );
    fixed_list<CardInstance, 10> selected;
    for (const auto handIdx : listCopy) {
        selected.push_back(cards.hand[handIdx]);
        cards.removeFromHandAtIdx(handIdx);
    }
    for (const auto &c : selected) {
        cards.moveToDiscardPile(c);
        onCardDrawOrDiscard();
        ++player.cardsDiscardedThisTurn; // GameActionManager.incrementDiscard(false)
        onManualDiscard(c);
    }
}


namespace sts {


    void printRngCounters(std::ostream &os, const BattleContext &bc) {
        const std::string separator = " ";
        os << '\t';

        os << "aiRng: " << bc.aiRng.counter << separator;
        os << "cardRandomRng: " << bc.cardRandomRng.counter << separator;
        os << "shuffleRng: " << bc.shuffleRng.counter << separator;
        os << "miscRng: " << bc.miscRng.counter << separator;
        os << "monsterHpRng: " << bc.monsterHpRng.counter << separator;
        os << "potionRng: " << bc.potionRng.counter << separator;

        os << '\n';
    }

    void printPotions(std::ostream &os, const BattleContext &bc) {
        const auto s = "\n\t";
        os << "\t" << "potionCount: " << bc.potionCount;
        os << s << "potionCapacity: " << bc.potionCapacity;

        os << s << "{ ";
        for (int i = 0; i < bc.potionCapacity; ++i) {
            os << getPotionName(bc.potions[i]) << ", ";
        }
        os << "}\n";
    }

    std::ostream& operator<<(std::ostream &os, const BattleContext &bc) {
        os << "BattleContext: {\n";
        printPotions(os, bc);
        printRngCounters(os, bc);

        os << "\tactionQueueSize: " << bc.actionQueue.size
            << ", cardQueueSize: " << bc.cardQueue.size
            << ", turn: " << bc.turn
            << ", ascension " << bc.ascension
            << ", loopCount: " << bc.loopCount
            << ", sum: " << bc.sum
            << ", seed: " << bc.seed
            << "\n";

        os << bc.monsters;
        os << bc.player;
        os << bc.cards;
        os << "}\n";
        return os;
    }


}
