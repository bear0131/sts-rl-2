// Complete player events over the branch's actual ordered card and effect queues.
// Each operation admits its writes before consuming its input. An unsupported
// event remains at the head with its operands, captures and RNG untouched.
#pragma once
#include "sim/search/Action.h"
#include "training/decision_events.h"
namespace training_battle {
using namespace sts;
bool consumeDecisionStatus(BattleContext &, RuleOperands);

inline bool produceDecisionCard(BattleContext &b) {
    const auto &queued = b.cardQueue.front();
    if (queued.isEndTurn || !queued.triggerOnUse || queued.randomTarget ||
        b.player.cardsPlayedThisTurn >= 100)
        return false;
    auto card = queued.card;
    const auto type = card.getType();
    if ((type != CardType::ATTACK && type != CardType::SKILL) ||
        !card.canUse(b, queued.target, queued.autoplay) ||
        (card.requiresTarget() && (queued.target < 0 || queued.target >= b.monsters.monsterCount ||
                                   !b.monsters.arr[queued.target].isTargetable())))
        return false;
    if (card.isFreeToPlay(b) || (card.cost == -1 && queued.autoplay))
        card.freeToPlayOnce = true;
    PendingInstruction ops[4];
    const int n = b.decisionCardEffects(card, queued.target, ops);
    if (!n)
        return false;
    for (int i = 0; i < n; ++i)
        if (!ops[i].op.id)
            return false;
    const auto &p = b.player;
    int room = n + 1 + b.cards.handPainCount + int(p.hasStatus<PS::THOUSAND_CUTS>()) +
               int(p.hasStatus<PS::AFTER_IMAGE>()) + int(p.hasStatus<PS::PANACHE>());
    if (b.onUseRelicOrder.has(type))
        room += int(b.onUseRelicOrder.size());
    if (type == CardType::ATTACK)
        room +=
            int(p.hasStatus<PS::RAGE>()) + int(p.hasStatus<PS::VIGOR>()) + int(p.hasStatus<PS::PEN_NIB>());
    else
        room += int(p.hasStatus<PS::HEX>());
    for (int i = 0; i < b.monsters.monsterCount; ++i) {
        const auto &m = b.monsters.arr[i];
        if (m.id == MonsterId::INVALID)
            continue;
        if (type == CardType::SKILL && m.hasStatus<MS::ENRAGE>())
            return false;
        room += int(type == CardType::ATTACK && m.hasStatus<MS::SHARP_HIDE>());
    }
    if (!b.actionQueue.hasProgramRoom(room))
        return false;
    b.curCardQueueItem = b.cardQueue.popFront();
    auto &item = b.curCardQueueItem;
    auto &played = item.card;
    played.freeToPlayOnce = card.freeToPlayOnce;
    ++b.player.cardsPlayedThisTurn;
    if (played.requiresTarget())
        b.player.lastTargetedMonster = item.target;
    item.exhaustOnUse |= played.doesExhaust();
    for (int i = 0; i < n; ++i)
        b.actionQueue.programBack(ops[i]);
    if (type == CardType::ATTACK)
        b.decisionAttackHooks();
    else {
        b.decisionSkillHooks();
        if (p.hasStatus<PS::CORRUPTION>())
            item.exhaustOnUse = true;
    }
    b.actionQueue.programBack(decisionOpening(OpeningAction::AfterCardUsed));
    for (int i = 0; i < b.cards.handPainCount; ++i)
        b.actionQueue.programFront(decisionOpening(OpeningAction::PlayerHpLoss, 1, true));
    if (const int cuts = p.getStatus<PS::THOUSAND_CUTS>())
        b.actionQueue.programBack(decisionOpening(OpeningAction::DamageAll, cuts));
    if (!item.purgeOnUse) {
        b.cards.removeFromHandById(played.uniqueId);
        if (played.costForTurn > 0 && !played.isFreeToPlay(b) && !item.autoplay &&
            !(type == CardType::SKILL && p.hasStatus<PS::CORRUPTION>()))
            b.player.useEnergy(played.costForTurn);
    }
    return true;
}

inline bool afterDecisionCard(BattleContext &b) {
    auto &item = b.curCardQueueItem;
    auto &c = item.card;
    auto &p = b.player;
    auto &m = b.monsters.arr[0];
    const bool exhaust = !item.purgeOnUse && c.getType() != CardType::POWER && item.exhaustOnUse;
    if (item.triggerOnUse && m.hasStatus<MS::TIME_WARP>() && m.getStatus<MS::TIME_WARP>() == 11)
        return false;
    if (exhaust && ((p.hasRelic<R::DEAD_BRANCH>() && !b.monsters.areMonstersBasicallyDead()) ||
                    c.id == CardId::NECRONOMICURSE))
        return false;
    const int room = int(item.triggerOnUse && m.hasStatus<MS::BEAT_OF_DEATH>()) +
                     (exhaust ? int(p.hasRelic<R::CHARONS_ASHES>()) + int(p.hasStatus<PS::DARK_EMBRACE>()) +
                                    int(p.hasStatus<PS::FEEL_NO_PAIN>())
                              : 0);
    auto &q = b.actionQueue;
    if (!q.hasProgramRoom(room - 1))
        return false;
    q.consumeProgramHead();
    if (item.triggerOnUse) {
        if (m.hasStatus<MS::TIME_WARP>())
            m.setStatus<MS::TIME_WARP>(m.getStatus<MS::TIME_WARP>() + 1);
        if (m.hasStatus<MS::SLOW>())
            m.buff<MS::SLOW>(1);
        if (m.hasStatus<MS::BEAT_OF_DEATH>())
            q.programBack(emit_DamagePlayer(m.getStatus<MS::BEAT_OF_DEATH>()));
    }
    c.freeToPlayOnce = false;
    if (item.purgeOnUse)
        return true;
    if (c.getType() == CardType::POWER) {
        c.id = CardId::INVALID;
        b.applyPowersToHand();
        return true;
    }
    bool rebound = false;
    if (p.hasStatus<PS::REBOUND>()) {
        rebound = p.getStatus<PS::REBOUND>() == 1;
        if (rebound)
            p.setHasStatus<PS::REBOUND>(false);
        else
            p.setStatusValueNoChecks<PS::REBOUND>(1);
    }
    const bool spoon = exhaust && p.hasRelic<R::STRANGE_SPOON>() && b.cardRandomRng.randomBoolean();
    if (exhaust && !spoon) {
        if (p.hasRelic<R::CHARONS_ASHES>())
            q.programFront(emit_DamageAllEnemy(3));
        const int block = p.getStatus<PS::FEEL_NO_PAIN>(), draw = p.getStatus<PS::DARK_EMBRACE>();
        if (p.hasStatus<PS::FEEL_NO_PAIN>() && p.feelNoPainBeforeDarkEmbrace)
            q.programBack(emit_GainBlock(block));
        if (p.hasStatus<PS::DARK_EMBRACE>() && !b.monsters.areMonstersBasicallyDead())
            q.programBack(emit_DrawCards(draw));
        if (p.hasStatus<PS::FEEL_NO_PAIN>() && !p.feelNoPainBeforeDarkEmbrace)
            q.programBack(emit_GainBlock(block));
        if (c.id == CardId::SENTINEL)
            p.gainEnergy(c.isUpgraded() ? 3 : 2);
        b.cards.moveToExhaustPile(c);
        b.onCardDrawOrDiscard();
    } else if (rebound)
        b.cards.moveToDrawPileTop(c);
    else if (c.id == CardId::TANTRUM)
        b.cards.shuffleIntoDrawPile(b.cardRandomRng, c);
    else {
        b.cards.moveToDiscardPile(c);
        b.onCardDrawOrDiscard();
    }
    b.applyPowersToHand();
    return true;
}

inline bool decisionHits(BattleContext &b, const RuleOperands &op, bool all) {
    if (b.outcome != Outcome::UNDECIDED)
        return false;
    const int first = all ? 0 : op.args[0], end = all ? b.monsters.monsterCount : first + 1;
    // Area damage is a single event. Admit all live targets before the first hit.
    QuietEffect hits[5];
    for (int i = first; i < end; ++i) {
        if (b.monsters.arr[i].isDeadOrEscaped())
            continue;
        hits[i] = quietEffect(b, emit_AttackEnemy(i, all ? op.args[i] : op.args[1]));
        if (!hits[i].ready)
            return false;
    }
    b.actionQueue.consumeProgramHead();
    for (int i = first; i < end; ++i) {
        auto &m = b.monsters.arr[i];
        if (m.isDeadOrEscaped())
            continue;
        m.block = hits[i].blockAfter;
        if (hits[i].amount <= 0)
            continue;
        m.curHp -= hits[i].amount;
        if (m.curHp > m.maxHp / 2)
            continue;
        switch (m.id) {
        case MonsterId::ACID_SLIME_L:
            m.moveHistory[0] = MMID::ACID_SLIME_L_SPLIT;
            break;
        case MonsterId::SLIME_BOSS:
            m.moveHistory[0] = MMID::SLIME_BOSS_SPLIT;
            break;
        case MonsterId::SPIKE_SLIME_L:
            m.moveHistory[0] = MMID::SPIKE_SLIME_L_SPLIT;
            break;
        default:
            break;
        }
    }
    return true;
}

inline bool drawDecisionCards(BattleContext &b, int count) {
    auto &q = b.actionQueue;
    if (count <= 0 || b.player.hasStatus<PS::NO_DRAW>() || b.cards.cardsInHand == 10 ||
        (b.cards.drawPile.empty() && b.cards.discardPile.empty())) {
        q.consumeProgramHead();
        return true;
    }
    const int n = std::min(count, 10 - b.cards.cardsInHand);
    const int cards = int(b.cards.drawPile.size());
    if (cards < n)
        return false;
    int events = 0;
    const auto &pile = b.cards.drawPile;
    for (int i = 0; i < n; ++i) {
        const auto &c = pile[cards - i - 1];
        if (c.getType() == CardType::STATUS)
            events += int(bool(b.player.getStatus<PS::EVOLVE>())) + int(c.id == CardId::VOID);
        if (c.getType() == CardType::STATUS || c.getType() == CardType::CURSE)
            events += int(bool(b.player.getStatus<PS::FIRE_BREATHING>()));
    }
    if (!q.hasProgramRoom(events - 1))
        return false;
    q.consumeProgramHead();
    b.cardsDrawn += n;
    b.cards.drawDecisionCards(b, n);
    return true;
}

template <MonsterStatus s> inline bool decisionDebuff(BattleContext &b, const RuleOperands &op, bool all) {
    auto &q = b.actionQueue;
    if (all) {
        if (!q.hasProgramRoom(b.monsters.monsterCount - 1))
            return false;
        q.consumeProgramHead();
        for (int i = b.monsters.monsterCount - 1; i >= 0; --i)
            if (b.monsters.arr[i].isTargetable())
                q.programFront(decision_DebuffEnemy<s>(i, op.args[0], bool(op.args[1])));
        return true;
    }
    auto &m = b.monsters.arr[op.args[0]];
    const bool sadistic = b.player.hasStatus<PS::SADISTIC>();
    const bool belt = s == MS::VULNERABLE && b.player.hasRelic<R::CHAMPION_BELT>();
    if (!q.hasProgramRoom(int(sadistic) + int(belt) - 1))
        return false;
    q.consumeProgramHead();
    if (!m.isTargetable())
        return true;
    if (m.hasStatus<MS::ARTIFACT>()) {
        m.decrementStatus<MS::ARTIFACT>();
        b.applyPowersToHand();
        return true;
    }
    m.addDebuff<s>(op.args[1], bool(op.args[2]));
    b.applyPowersToHand();
    if (sadistic)
        q.programBack(
            decisionOpening(OpeningAction::EnemyDamage, op.args[0], b.player.getStatus<PS::SADISTIC>()));
    if (belt)
        q.programBack(decisionOpening(OpeningAction::TargetWeak, op.args[0], 1, false));
    return true;
}

inline bool advancePlayerEffect(BattleContext &b) {
    auto &q = b.actionQueue;
    const auto *head = q.programHead();
    if (!head)
        return false;
    const auto op = head->op;
    const int id = op.id, a = op.args[0];
    if (id == -1 - int(OpeningAction::AfterCardUsed) || id == emit_OnAfterCardUsed().op.id)
        return afterDecisionCard(b);
    if (id == emit_AttackEnemy(0, 0).op.id)
        return decisionHits(b, op, false);
    if (id == emit_AttackAllEnemy({}).op.id)
        return decisionHits(b, op, true);
    if (id == -1 - int(OpeningAction::Draw) || id == emit_DrawCards(0).op.id)
        return drawDecisionCards(b, a);
    if (id == -1 - int(OpeningAction::TargetWeak) || id == decision_DebuffEnemy<MS::WEAK>(0, 0).op.id)
        return decisionDebuff<MS::WEAK>(b, op, false);
    if (id == -1 - int(OpeningAction::TargetVulnerable) ||
        id == decision_DebuffEnemy<MS::VULNERABLE>(0, 0).op.id)
        return decisionDebuff<MS::VULNERABLE>(b, op, false);
    if (id == decision_DebuffAllEnemy<MS::WEAK>(0).op.id)
        return decisionDebuff<MS::WEAK>(b, op, true);
    if (id == decision_DebuffAllEnemy<MS::VULNERABLE>(0).op.id)
        return decisionDebuff<MS::VULNERABLE>(b, op, true);
    if (id == -1 - int(OpeningAction::Block) || id == emit_GainBlock(0).op.id) {
        q.consumeProgramHead();
        if (a > 0) {
            auto &p = b.player;
            p.block = std::clamp(p.block, 0, Player::MAX_BLOCK);
            p.block += std::min(a, Player::MAX_BLOCK - p.block);
            if (p.hasStatus<PS::JUGGERNAUT>())
                q.programBack(decisionOpening(OpeningAction::RandomDamage, p.getStatus<PS::JUGGERNAUT>()));
        }
        return true;
    }
    if (id == -1 - int(OpeningAction::Energy) || id == emit_GainEnergy(0).op.id) {
        q.consumeProgramHead();
        b.player.gainEnergy(a);
        return true;
    }
    if (id == -1 - int(OpeningAction::PlayerHeal) || id == emit_HealPlayer(0).op.id) {
        q.consumeProgramHead();
        b.player.heal(a);
        return true;
    }
    if (id == -1 - int(OpeningAction::VoidEnergy)) {
        q.consumeProgramHead();
        b.player.energy = std::max(0, b.player.energy - 1);
        return true;
    }
    return consumeDecisionStatus(b, op);
}

PlayerStop advancePlayerEvents(BattleContext &b) {
#ifdef STS_ENABLE_RULE_TRACE
    if (b.atomicStepObserver)
        return PlayerStop::native;
#endif
    while (b.loopCount < 1000000 && b.turn <= 500 && b.monsters.monstersAlive >= 0) {
        if (b.inputState != InputState::EXECUTING_ACTIONS || b.outcome == Outcome::PLAYER_LOSS ||
            b.outcome == Outcome::PLAYER_ESCAPE) {
            ++b.loopCount;
            return PlayerStop::settled;
        }
        if (!b.actionQueue.isEmpty()) {
            if (!advancePlayerEffect(b))
                return PlayerStop::native;
        } else if (b.outcome != Outcome::UNDECIDED) {
            ++b.loopCount;
            return PlayerStop::settled;
        } else if (!b.cardQueue.isEmpty()) {
            if (b.cardQueue.front().isEndTurn)
                return PlayerStop::turn;
            if (!produceDecisionCard(b))
                return PlayerStop::native;
        } else if (b.monsters.areMonstersBasicallyDead()) {
            b.outcome = Outcome::PLAYER_VICTORY;
            ++b.loopCount;
            return PlayerStop::settled;
        } else if (b.monsterTurnIdx < b.monsters.monsterCount || b.turnHasEnded || b.endTurnQueued) {
            return PlayerStop::turn;
        } else {
            if (!b.cards.cardsInHand && b.player.hasRelic<R::UNCEASING_TOP>())
                return PlayerStop::native;
            b.monsters.skipTurn.reset();
            b.setState(InputState::PLAYER_NORMAL);
            ++b.loopCount;
            return PlayerStop::settled;
        }
        ++b.loopCount;
    }
    return PlayerStop::native;
}
} // namespace training_battle
