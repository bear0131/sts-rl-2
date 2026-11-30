#include "combat/BattleContext.h"
#include "game/Game.h"
#include "native/include/state_codec.h"
#include <iostream>
#include <stdexcept>
#include <type_traits>
#include <vector>

using namespace sts;
#ifdef CHECK_RULE_VALUES
#include "training/native_card_effect.h"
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

#ifdef CHECK_RULE_VALUES
// This oracle reads only values visible in an ordinary model row.
using ZoneValues = std::array<std::vector<int>, 25>;
ZoneValues zoneValues(const BattleContext &b) {
    ZoneValues result;
    for (int i = 0; i < b.cards.cardsInHand; ++i) {
        const auto &c = b.cards.hand[i];
        result[1 + i] = {int(c.getId()), c.getUpgradeCount(), c.freeToPlayOnce ? 0 : int(c.costForTurn)};
    }
    for (int i = 0; i < b.monsters.monsterCount; ++i) {
        const auto &m = b.monsters.arr[i];
        result[11 + i] = {int(m.id), int(m.moveHistory[0]), m.curHp, m.block, int(m.strength)};
    }
    for (int i = 0; i < b.potionCapacity; ++i) result[16 + i] = {int(b.potions[i])};
    for (int i = 0; i < 3; ++i) {
        const auto &pile = i == 0 ? b.cards.drawPile : i == 1 ? b.cards.discardPile : b.cards.exhaustPile;
        for (const auto &c : pile) {
            result[22 + i].push_back(int(c.getId()));
            result[22 + i].push_back(c.getUpgradeCount());
        }
    }
    return result;
}
void checkZoneWrites() {
    using training_battle::takeEntityWrites;
    BattleContext b{};
    auto expect = [&](unsigned bits) {
        if (takeEntityWrites(b) != bits || takeEntityWrites(b) != 0)
            throw std::runtime_error("incorrect rule-owned entity mask");
    };
    expect(training_battle::zoneSlots);
    CardInstance card(CardId::STRIKE_RED);
    b.cards.moveToHand(card);
    b.cards.moveToDrawPileTop(card);
    b.potions[1] = Potion::EMPTY_POTION_SLOT;
    b.monsters.arr[2].block = 9;
    expect((1u << 1) | (1u << 22) | (1u << 17) | (1u << 13));
    auto copy = b;
    if (takeEntityWrites(copy) != training_battle::zoneSlots) throw std::runtime_error("copied stale observer");
    copy.cards.hand[0].upgrade();
    copy.cards.moveToDiscardPile(card);
    if (takeEntityWrites(copy) != ((1u << 1) | (1u << 23))) throw std::runtime_error("copied writes missing");
    (void)zoneValues(b);
    expect(0);
    b.monsters.arr[0].curHp = 30;
    const auto &enemy = static_cast<const BattleContext &>(b).monsters.arr[0];
    expect(1u << 11);
    const int shown = enemy.getIntentDamage(b, 10);
    b.player.stance = Stance::WRATH;
    if (!shown || enemy.getIntentDamage(b, 10) != 2 * shown) throw std::runtime_error("missing cross-entity intent");
    expect(0);  // The observer must use the newly computed intent even without a monster write.
    std::vector<unsigned long long> words(8192);
    device_state::Archive<false> written{words.data(), int(words.size())};
    written.field(b);
    expect(0);
    device_state::Archive<true> restored{words.data(), written.at};
    restored.field(b);
    expect(training_battle::zoneSlots);
}
#endif

// Compare the canonical logical state once the queue has drained. Include the
// ordered intermediate observations so an incorrectly commuted effect is seen.
void drain(BattleContext &b) {
    while (!b.actionQueue.isEmpty()) {
#ifdef CHECK_RULE_VALUES
        const auto before = zoneValues(b);
        training_battle::takeEntityWrites(b);
#endif
        b.actionQueue.runFront(b);
#ifdef CHECK_RULE_VALUES
        const auto after = zoneValues(b);
        const auto dirty = training_battle::takeEntityWrites(b);
        for (unsigned i = 0; i < after.size(); ++i)
            if (before[i] != after[i] && !(dirty & (1u << i)) &&
                (i >= 22 || before[i].empty() == after[i].empty()))
                throw std::runtime_error("rule changed a visible entity without publishing it");
#endif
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

int main() {
#ifdef CHECK_RULE_VALUES
    checkZoneWrites();
    checkAutoplayOperands();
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
