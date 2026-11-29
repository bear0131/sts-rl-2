#include "combat/BattleContext.h"
#include "game/Game.h"
#include "game/GameContext.h"
#include "sim/search/Action.h"
#include "native/include/state_codec.h"
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace sts;
#ifdef CHECK_RULE_VALUES
#include "training/native_card_effect.h"
#include "training/turn_program.h"
struct SingleLane {
    static constexpr int lane = 0, width = 1;
    void sync() const {}
    int share(int value) const { return value; }
};
struct CustomCallback { void operator()(BattleContext &) const {} };
static_assert(!std::is_constructible_v<ProgramEffect, CustomCallback>);
static_assert(std::is_same_v<decltype(Actions::ResolveUnplayedCard(CardQueueItem{})), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::PoisonLoseHpAction(0, 1)), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::StealingAttackPlayer(0, 1, 2)), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::SwordBoomerangAction(CardInstance{})), PendingInstruction>);
static_assert(std::is_trivially_copyable_v<PendingInstruction>);
static_assert(!std::is_convertible_v<PendingInstruction, Action>);
static_assert(std::is_same_v<decltype(Actions::BuffPlayer<PS::COMBUST>(1)), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::DebuffEnemy<MS::WEAK>(1, 1)), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::HealMonster(0, 1)), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::MakeTempCardInDiscard(CardInstance{})), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::GainBlock(1)), PendingInstruction>);
#endif

// Compare the canonical logical state once the queue has drained. Include the
// ordered intermediate observations so an incorrectly commuted effect is seen.
void drain(BattleContext &b) {
    while (!b.actionQueue.isEmpty()) {
        b.actionQueue.runFront(b);
        std::cout << b.actionQueue.size << ' ' << b.monsters.arr[0].curHp << ' '
                  << b.player.getStatus<PS::WEAK>() << ' ' << b.cardRandomRng.counter << ' '
                  << b.cards.drawPile.size() << ' ' << b.cards.discardPile.size() << '\n';
    }
    std::vector<unsigned long long> words(8192);
    device_state::Archive<false> archive{words.data(), int(words.size())};
    archive.field(b);
    if (!archive.portable) throw std::runtime_error("nonportable drained boundary");
    for (int i = 0; i < archive.at; ++i) std::cout << words[i] << ' ';
    std::cout << '\n';
}

#ifdef CHECK_RULE_VALUES
void checkAutoplayOperands() {
    for (unsigned flags = 0; flags < (1u << 13); ++flags) {
        CardQueueItem item(CardInstance(CardId::RITUAL_DAGGER), -1, 1234);
        auto &card = item.card;
        card.uniqueId = -32767;
        card.specialData = -29876;
        card.cachedBaseDamage = 1934;
        card.cost = -2;
        card.costForTurn = -1;
        card.upgraded = flags & 1; card.freeToPlayOnce = flags & 2;
        card.retain = flags & 4; card.exhaust = flags & 8;
        item.isEndTurn = flags & 16; item.triggerOnUse = flags & 32;
        item.ignoreEnergyTotal = flags & 64; item.freeToPlay = flags & 128;
        item.randomTarget = flags & 256; item.autoplay = flags & 512;
        item.purgeOnUse = flags & 1024; item.inLimbo = flags & 2048;
        item.exhaustOnUse = flags & 4096;
        item.regretCardCount = 32768;
        auto restored = nativeQueueItem(nativeQueueOperands<1>(item).args);
        std::array<unsigned long long, 64> before{}, after{};
        device_state::Archive<false> a{before.data(), int(before.size())}, b{after.data(), int(after.size())};
        a.field(item); b.field(restored);
        if (before != after || a.at != b.at) throw std::runtime_error("queued autoplay operands changed");
    }
}
#endif

#ifdef CHECK_RULE_VALUES
void checkDiscardNotifications() {
    // Include unusual but representable generated costs, and a card whose
    // draw-pile damage is cached only while it remains in hand.
    BattleContext original{};
    original.player.buff<PS::CORRUPTION>(1);
    original.cards.drawPile.push_back(CardInstance(CardId::SLIMED));
    for (int base : {-2, 0, 1, 12, 31}) {
        for (int turn : {-2, -1, 0, 4, 23, 100}) {
            auto expected = original;
            for (int i = 0; i < 10; ++i) {
                CardInstance c(i % 3 ? CardId::DEFEND_RED : CardId::MIND_BLAST);
                c.cost = base;
                c.costForTurn = turn;
                c.cachedBaseDamage = 271;
                expected.cards.moveToHand(c);
            }
            auto actual = expected;
            expected.discardAtEndOfTurnHelper();
            successor_branches::discardHand(actual, SingleLane{});
            std::vector<unsigned long long> a(8192), b(a);
            device_state::Archive<false> ar{a.data(), int(a.size())}, br{b.data(), int(b.size())};
            ar.field(expected); br.field(actual);
            if (ar.at != br.at || a != b)
                throw std::runtime_error("folded discard notifications changed a card");
        }
    }
}
#endif

void checkTurns() {
    GameContext run(CharacterClass::IRONCLAD, 4209, 0);
    run.enterBattle(MonsterEncounter::CULTIST);
    BattleContext start{};
    start.init(run, MonsterEncounter::CULTIST);
    for (int scenario = 0; scenario < 10; ++scenario) {
        auto b = start;
        switch (scenario) {
        case 0: break; // A genuine enemy move followed by the next draw.
        case 1: b.stopAfterEnemyTurn = true; break;
        case 2: b.player.setHasRelic<R::RUNIC_PYRAMID>(true); break;
        case 3:
            b.cards.moveToHand(CardInstance(CardId::DAZED));
            b.cards.hand[0].retain = true;
            break;
        case 4:
            b.cards.moveToHand(CardInstance(CardId::BURN));
            b.cards.moveToHand(CardInstance(CardId::MIND_BLAST));
            break;
        case 5:
            b.player.buff<PS::CORRUPTION>(1);
            b.cards.hand[0] = CardInstance(CardId::DEFEND_RED);
            b.cards.hand[0].cost = b.cards.hand[0].costForTurn = 31;
            break;
        case 6:
            b.player.curHp = 1;
            b.monsters.arr[0].setMove(MMID::CULTIST_DARK_STRIKE);
            break;
        case 7: b.addToBot(Actions::SetState(InputState::CARD_SELECT)); break;
        case 8: b.turn = 501; break;
        case 9: b.skipMonsterTurn = true; break;
        }
#ifdef CHECK_RULE_VALUES
        successor_branches::runEndTurn(b, SingleLane{});
#else
        search::Action(search::ActionType::END_TURN).execute(b);
#endif
        std::cout << scenario << ' ' << b.loopCount << ' ' << b.cardQueue.isEmpty() << ' '
                  << int(b.inputState) << ' ' << int(b.outcome) << '\n';
        if (scenario == 7) {
            if (b.inputState != InputState::CARD_SELECT || b.cardQueue.isEmpty())
                throw std::runtime_error("end turn ran past a selection");
            b.inputState = InputState::EXECUTING_ACTIONS;
            b.executeActions();
        }
        drain(b);
    }
}

int main() {
    checkTurns();
#ifdef CHECK_RULE_VALUES
    checkAutoplayOperands();
    checkDiscardNotifications();
#endif
    for (int mask = 0; mask < 8; ++mask) {
        BattleContext b{};
        b.cardRandomRng = Random(267);
        b.player.curHp = b.player.maxHp = 40;
        b.monsters.monsterCount = b.monsters.monstersAlive = 2;
        for (int i = 0; i < 2; ++i) {
            auto &m = b.monsters.arr[i];
            m.idx = i;
            m.curHp = 3;
            m.maxHp = 10;
        }
        b.player.setHasRelic<R::GINGER>(bool(mask & 1));
        CardInstance card(CardId::RITUAL_DAGGER, true);
        card.specialData = 37;
        card.uniqueId = -17;
        card.cachedBaseDamage = 301;
        card.cost = -1;
        card.costForTurn = -2;
        card.freeToPlayOnce = true;
        card.retain = true;
        card.exhaust = true;
        const auto rng = b.cardRandomRng.counter;
        b.addToBot(Actions::MakeTempCardInDrawPile(card, 3, true));
        b.addToBot(Actions::MakeTempCardInDiscard(card, 2));
        b.addToBot(Actions::MakeTempCardInHand(card));
        b.addToBot(Actions::MakeTempCardInHand(CardId::SLIMED));
        b.addToBot(Actions::MakeTempCardInDrawPile(card, 1, false));
        b.addToBot(Actions::BuffPlayer<PS::COMBUST>(2));
        b.addToBot(Actions::RemoveStatus<PS::VIGOR>());
        b.addToBot(Actions::BuffPlayer<PS::REGEN>(2));
        b.addToBot(Actions::DecrementStatus<PS::REGEN>());
        b.addToTop(Actions::DebuffPlayer<PS::WEAK>(2, true));
        b.addToBot(Actions::DebuffAllEnemy<MS::WEAK>(2));
        b.addToBot(Actions::BuffEnemy<MS::STRENGTH>(0, 2));
        b.addToBot(Actions::GainBlock(4));
        b.addToBot(Actions::HealMonster(0, 4));
        // The list survives growth, branch copy, and independent victory filtering.
        std::vector<CardInstance> pending;
        for (int i = 0; i < (mask & 1 ? 0 : 7); ++i) {
            card.specialData = -10 - i;
            pending.push_back(card);
        }
        b.addToTop(Actions::MakeTempCardsInHand(pending));
        pending.clear();
        b.player.gold = 20;
        b.monsters.arr[0].curHp = b.monsters.arr[1].curHp = 28;
        b.monsters.arr[0].maxHp = b.monsters.arr[1].maxHp = 30;
        b.addToBot(Actions::StealingAttackPlayer(1, 1, 4));
        b.addToBot(Actions::PoisonLoseHpAction(0, 2));
        b.addToBot(Actions::SwordBoomerangAction(card));
        CardQueueItem failed(card, -1, 3);
        failed.autoplay = true;
        failed.purgeOnUse = true;
        b.addToBot(Actions::ResolveUnplayedCard(failed));
        card.specialData = -3;
        if (b.cardRandomRng.counter != rng) throw std::runtime_error("draw RNG consumed during issue");
        auto copy = b;
        if (mask & 2) copy.actionQueue.clearOnCombatVictory();
        if (mask & 4) copy.monsters.arr[1].curHp = 0;
        drain(copy);
        drain(b);
    }
}
