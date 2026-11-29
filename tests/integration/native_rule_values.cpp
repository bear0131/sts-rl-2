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
}
