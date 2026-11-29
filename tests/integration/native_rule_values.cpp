#include "combat/BattleContext.h"
#include "game/Game.h"
#include "native/include/state_codec.h"
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace sts;
#ifdef CHECK_RULE_VALUES
static_assert(std::is_trivially_copyable_v<PendingInstruction>);
static_assert(!std::is_convertible_v<PendingInstruction, Action>);
static_assert(std::is_same_v<decltype(Actions::BuffPlayer<PS::COMBUST>(1)), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::DebuffEnemy<MS::WEAK>(1, 1)), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::HealMonster(0, 1)), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::MakeTempCardInDiscard(CardInstance{})), PendingInstruction>);
static_assert(std::is_same_v<decltype(Actions::GainBlock(1)), PendingInstruction>);
#endif

void snapshot(BattleContext &b) {
    std::vector<unsigned long long> words(8192);
    device_state::Archive<false> archive{words.data(), int(words.size())};
    archive.field(b);
    if (!archive.portable) throw std::runtime_error("nonportable drained boundary");
    for (int i = 0; i < archive.at; ++i) std::cout << words[i] << ' ';
    std::cout << '\n';
}

// Compare the canonical logical state once the queue has drained. Include the
// ordered intermediate observations so an incorrectly commuted effect is seen.
void drain(BattleContext &b) {
    while (!b.actionQueue.isEmpty()) {
        b.actionQueue.runFront(b);
        std::cout << b.actionQueue.size << ' ' << b.monsters.arr[0].curHp << ' '
                  << b.player.getStatus<PS::WEAK>() << ' ' << b.cardRandomRng.counter << ' '
                  << b.cards.drawPile.size() << ' ' << b.cards.discardPile.size() << '\n';
    }
    snapshot(b);
}

// Compare externally visible turn boundaries. A power or inserted effect may
// observe the hand before discard, open a selection, or delay the enemy.
void checkTurn(int scenario) {
    BattleContext b{};
    b.cardRandomRng = Random(267);
    b.inputState = InputState::EXECUTING_ACTIONS;
    b.outcome = Outcome::UNDECIDED;
    b.player.curHp = b.player.maxHp = 45;
    b.monsterTurnIdx = 2;
    b.skipMonsterTurn = scenario == 1;
    b.player.setHasRelic<R::RUNIC_PYRAMID>(scenario == 2);
    if (scenario == 3) b.player.buff<PS::EQUILIBRIUM>(1);
    if (scenario == 4) b.player.buff<PS::CORRUPTION>(1);
    if (scenario == 5) b.player.buff<PS::METALLICIZE>(3);
    b.cards.moveToHand(CardInstance(CardId::MIND_BLAST));
    b.cards.moveToHand(CardInstance(CardId::DEFEND_RED));
    b.cards.moveToDrawPileTop(CardInstance(CardId::STRIKE_RED));
    if (scenario == 6) b.cards.hand[0].retain = true;
    if (scenario == 7) b.cards.moveToHand(CardInstance(CardId::DAZED));
    if (scenario == 8) {
        b.addToBot(Action([](BattleContext &bc) {
            if (bc.turnHasEnded || bc.cards.cardsInHand != 2)
                throw std::runtime_error("turn interrupted after handoff");
            bc.inputState = InputState::CARD_SELECT;
            bc.addToBot(Action([](BattleContext &after) {
                if (after.turnHasEnded || after.cards.cardsInHand)
                    throw std::runtime_error("turn closed before queued callback");
            }));
        }));
    }
    b.onTurnEnding();
#ifdef CHECK_RULE_VALUES
    if (scenario <= 2 && !b.actionQueue.isEmpty())
        throw std::runtime_error("ordinary handoff was not settled at the native entry");
#endif
    while (!b.actionQueue.isEmpty()) {
        ++b.loopCount;
        b.actionQueue.runFront(b);
        if (b.inputState == InputState::CARD_SELECT) {
            std::cout << "selection " << b.loopCount << ' ' << b.cards.cardsInHand
                      << ' ' << b.turnHasEnded << '\n';
            b.inputState = InputState::EXECUTING_ACTIONS;
        }
    }
    std::cout << "end " << b.loopCount << '\n';
    snapshot(b);
}

void checkDraw(int scenario) {
    BattleContext b{};
    b.cardRandomRng = Random(37);
    b.player.energy = 3;
    if (scenario == 1) b.player.buff<PS::CORRUPTION>(1);
    if (scenario == 2) b.player.buff<PS::CONFUSED>(1);
    if (scenario == 3) {
        b.player.buff<PS::EVOLVE>(1);
        b.player.buff<PS::FIRE_BREATHING>(2);
    }
    b.cards.moveToHand(CardInstance(CardId::MIND_BLAST));
    if (scenario == 4)
        while (b.cards.cardsInHand < CardManager::MAX_HAND_SIZE)
            b.cards.moveToHand(CardInstance(CardId::STRIKE_RED));
    for (auto id : {CardId::MIND_BLAST, CardId::VOID, CardId::DEFEND_RED})
        b.cards.moveToDrawPileTop(CardInstance(id));
    b.cards.draw(b, 3);
    // Include the ordered deferred draw/damage/energy effects without
    // starting a new game step or drawing from an empty pile.
    snapshot(b);
}

int main() {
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
        card.specialData = -3;
        if (b.cardRandomRng.counter != rng) throw std::runtime_error("draw RNG consumed during issue");
        auto copy = b;
        if (mask & 2) copy.actionQueue.clearOnCombatVictory();
        if (mask & 4) copy.monsters.arr[1].curHp = 0;
        drain(copy);
        drain(b);
    }
    for (int i = 0; i < 9; ++i) checkTurn(i);
    for (int i = 0; i < 5; ++i) checkDraw(i);
}
