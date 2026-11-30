#include "combat/BattleContext.h"
#include "game/Game.h"
#include "native/include/state_codec.h"
#include <iostream>
#include <cstddef>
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

void snapshot(BattleContext &b) {
    std::vector<unsigned long long> words(8192);
    device_state::Archive<false> archive{words.data(), int(words.size())};
    archive.field(b);
    if (!archive.portable) throw std::runtime_error("nonportable battle boundary");
    for (int i = 0; i < archive.at; ++i) std::cout << words[i] << ' ';
    std::cout << '\n';
}

void drain(BattleContext &b) {
    while (!b.actionQueue.isEmpty()) {
        b.actionQueue.runFront(b);
        std::cout << b.actionQueue.size << ' ' << b.monsters.arr[0].curHp << ' '
                  << b.player.getStatus<PS::WEAK>() << ' ' << b.cardRandomRng.counter << ' '
                  << b.cards.drawPile.size() << ' ' << b.cards.discardPile.size() << '\n';
    }
    snapshot(b);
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

// Run the complete interpreter in both binaries. Public state and RNG are
// compared in their archive order after each completed boundary.
void checkDecisionBoundaries() {
    for (int scenario = 0; scenario < 23; ++scenario) {
#ifdef CHECK_RULE_VALUES
        alignas(BattleBranchData) std::byte data[sizeof(BattleBranchData)];
        alignas(BattleOrigin) std::byte origin[sizeof(BattleOrigin)];
        BattleContext b(reinterpret_cast<BattleBranchData *>(data), reinterpret_cast<BattleOrigin *>(origin));
#else
        BattleContext b{};
#endif
        b.cardRandomRng = Random(267);
        b.shuffleRng = Random(35);
        b.player.curHp = b.player.maxHp = 40;
        b.monsters.monsterCount = b.monsters.monstersAlive = 1;
        auto &monster = b.monsters.arr[0];
        monster.id = MonsterId::CULTIST;
        monster.idx = 0;
        monster.isDyingB = false;
        monster.curHp = 12;
        monster.maxHp = 20;
        b.monsterTurnIdx = 1;
        b.inputState = InputState::EXECUTING_ACTIONS;
        if (scenario == 0 || scenario == 1) {
            b.addToBot(Actions::GainBlock(2));
            if (scenario == 1) {
                b.player.cc = CharacterClass::IRONCLAD;
                b.addToBot(Actions::DiscoveryAction(CardType::ATTACK, 1, Potion::INVALID));
            }
            b.addToBot(Actions::GainBlock(5));
            b.executeActions();
            if (scenario == 1) {
                if (b.inputState != InputState::CARD_SELECT || b.actionQueue.size != 1 || b.player.block != 2)
                    throw std::runtime_error("discovery advanced past player input");
                b.chooseDiscoveryCard(b.cardSelectInfo.cards[1]);
                b.inputState = InputState::EXECUTING_ACTIONS;
                b.executeActions();
            }
            if (b.inputState != InputState::PLAYER_NORMAL || b.player.block != 7)
                throw std::runtime_error("ordinary effects failed to settle");
        } else if (scenario == 2) {
            b.player.setHasRelic<R::UNCEASING_TOP>(true);
            b.cards.drawPile.push_back(CardInstance(CardId::STRIKE_RED));
            b.executeActions();
            if (b.inputState != InputState::PLAYER_NORMAL || b.cards.cardsInHand != 1)
                throw std::runtime_error("forced draw did not reach a player choice");
        } else if (scenario == 3) {
            b.turnHasEnded = b.stopAfterEnemyTurn = b.skipMonsterTurn = true;
            b.executeActions();
            if (!b.postEnemyTurnBoundary || b.turn != 1)
                throw std::runtime_error("enemy boundary was skipped");
        } else if (scenario == 4) {
            b.outcome = Outcome::PLAYER_VICTORY;
            b.addToBot(Actions::HealMonster(0, 4));
            b.executeActions();
            if (monster.curHp != 16 || b.outcome != Outcome::PLAYER_VICTORY)
                throw std::runtime_error("effect surviving victory was skipped");
        } else if (scenario == 5) {
            b.turn = 501;
            b.executeActions();
            if (b.outcome != Outcome::PLAYER_LOSS)
                throw std::runtime_error("combat turn limit was ignored");
        } else if (scenario == 6) {
            b.monsters.monstersAlive = 0;
            monster.curHp = 0;
            monster.isDyingB = true;
            b.executeActions();
            if (b.outcome != Outcome::PLAYER_VICTORY)
                throw std::runtime_error("last enemy death was ignored");
        } else if (scenario < 15) {
            const int variant = scenario - 7;
            const CardId kind[] = {CardId::BASH, CardId::BITE, CardId::POMMEL_STRIKE, CardId::SHRUG_IT_OFF};
            CardInstance card(kind[variant % 4]);
            card.uniqueId = 10;
            b.player.curHp = 24;
            b.player.energy = 3;
            b.cards.moveToHand(card);
            b.cards.drawPile.push_back(CardInstance(CardId::DEFEND_RED));
            if (variant == 4) b.cards.moveToHand(CardInstance(CardId::PAIN));
            if (variant == 5) monster.curHp = 1;
            if (variant == 6) monster.buff<MS::THORNS>(3);
            if (variant == 7) b.player.buff<PS::AFTER_IMAGE>(1);
            b.addToBotCard(CardQueueItem(card, 0, 3));
            b.executeActions();
            if (!b.player.cardsPlayedThisTurn) throw std::runtime_error("card program did not play");
        } else {
            const int variant = scenario - 15;
            b.stopAfterEnemyTurn = true;
            b.skipMonsterTurn = variant == 1;
            monster.setMove(MMID::CULTIST_DARK_STRIKE);
            CardInstance card(variant == 2 ? CardId::DAZED : CardId::DEFEND_RED);
            card.uniqueId = 20;
            card.retain = variant == 3;
            b.cards.moveToHand(card);
            if (variant == 4) b.player.setHasRelic<R::RUNIC_PYRAMID>(true);
            if (variant == 5) b.player.buff<PS::REGEN>(2);
            if (variant == 6) b.cards.moveToHand(CardInstance(CardId::BURN));
            if (variant == 7) {
                b.player.curHp = 1;
                b.cards.moveToHand(CardInstance(CardId::BURN));
            }
            b.endTurn();
            b.executeActions();
            if (!b.postEnemyTurnBoundary && b.outcome == Outcome::UNDECIDED)
                throw std::runtime_error("end-turn program did not settle");
        }
        if (!b.actionQueue.isEmpty() && b.outcome == Outcome::UNDECIDED)
            throw std::runtime_error("pending effects left at a settled boundary " + std::to_string(scenario));
        if (b.actionQueue.isEmpty()) snapshot(b);
        else {
            // Terminal branches keep their unexecuted tail. The reference
            // codec cannot serialize every pending callback. Record the stop,
            // then exercise those callbacks solely for this differential test.
            std::cout << int(b.outcome) << ' ' << b.loopCount << ' ' << b.actionQueue.size
                      << ' ' << b.player.curHp << ' ' << b.cards.cardsInHand << '\n';
            drain(b);
        }
    }
}

// Bulk events must leave every original card instance (including discarded
// cards and inactive hand slots) identical to individual game callbacks.
void checkCardTransfers() {
    for (int mode = 0; mode < 8; ++mode) {
#ifdef CHECK_RULE_VALUES
        alignas(BattleBranchData) std::byte data[sizeof(BattleBranchData)];
        alignas(BattleOrigin) std::byte origin[sizeof(BattleOrigin)];
        BattleContext b(reinterpret_cast<BattleBranchData *>(data), reinterpret_cast<BattleOrigin *>(origin));
#else
        BattleContext b{};
#endif
        b.cardRandomRng = Random(1201);
        b.player.setHasStatus<PS::CORRUPTION>(mode & 1);
        b.player.setHasStatus<PS::CONFUSED>(mode & 2);
        const CardId ids[] = {CardId::MIND_BLAST, CardId::DEFEND_RED, CardId::BLOOD_FOR_BLOOD,
                              CardId::NORMALITY, CardId::PAIN, CardId::STRIKE_RED, CardId::MASTERFUL_STAB};
        const int hand = mode & 4 ? 8 : 3;
        for (int i = 0; i < hand + 7; ++i) {
            CardInstance card(ids[i % 7]);
            card.uniqueId = i;
            card.cachedBaseDamage = 101 + i;
            card.cost = 47;
            const int turnCosts[] = {0, 42, -1, 3};
            card.costForTurn = turnCosts[i % 4];
            if (i < hand) b.cards.moveToHand(card);
            else b.cards.drawPile.push_back(card);
        }
        b.cards.draw(b, 0);
        b.cards.draw(b, 5);
        drain(b);
        std::vector<unsigned long long> words(8192);
        device_state::Archive<false> out{words.data(), int(words.size())};
        out.field(b);
#ifdef CHECK_RULE_VALUES
        b.cards.skillSlots = b.cards.mindBlastSlots = 0;
#endif
        device_state::Archive<true> in{words.data(), out.at};
        in.field(b);
        if (!out.portable || in.at != out.at) throw std::runtime_error("hand boundary is not portable");
        b.onCardDrawOrDiscard();
        drain(b);
        b.discardAtEndOfTurnHelper();
        drain(b);
        b.cards.strikeCount = 251;
        b.cards.discardPileBloodCardCount = -1;
        b.cards.onTookDamage();
        drain(b);
    }
}

int main() {
    checkDecisionBoundaries();
    checkCardTransfers();
#ifdef CHECK_RULE_VALUES
    checkAutoplayOperands();
#endif
    for (int mask = 0; mask < 8; ++mask) {
#ifdef CHECK_RULE_VALUES
        alignas(BattleBranchData) std::byte rootData[sizeof(BattleBranchData)], childData[sizeof(BattleBranchData)];
        alignas(BattleOrigin) std::byte origin[sizeof(BattleOrigin)];
        BattleContext b(reinterpret_cast<BattleBranchData *>(rootData), reinterpret_cast<BattleOrigin *>(origin));
#else
        BattleContext b{};
#endif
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
#ifdef CHECK_RULE_VALUES
        static_assert(!std::is_copy_constructible_v<BattleContext>);
        BattleContext copy(reinterpret_cast<BattleBranchData *>(childData), b);
        if (&b.cards == &copy.cards || &b.monsters == &copy.monsters || &b.player == &copy.player ||
            &b.actionQueue == &copy.actionQueue || &b.onUseRelicOrder != &copy.onUseRelicOrder)
            throw std::runtime_error("branch state ownership is invalid");
#else
        auto copy = b;
#endif
        if (mask & 2) copy.actionQueue.clearOnCombatVictory();
        if (mask & 4) copy.monsters.arr[1].curHp = 0;
        drain(copy);
        drain(b);
    }
}
