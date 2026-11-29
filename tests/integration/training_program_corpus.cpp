// Feed the chosen action, all forced continuations and the logical states saved
// from packed_apply_selected. Repeat each frame with a cut before every phase.
#include "combat/BattleContext.h"
#include "game/Game.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "state_codec.h"
#include "split_targets.cuh"
#include "training/card_hooks.h"
#include "training/decision_turn.h"
#ifdef STS_FLAT_RULES
#include "training/advance.h"
#include "training/decision_enemy.h"
#include "training/decision_events.h"
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(STS_FLAT_RULES) && defined(STS_PLAIN_DECISION)
#include "policy_turn_check.h"
#endif
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#ifdef STS_FLAT_RULES
namespace player_program_test {
using namespace sts;
#include "training_producers.h"
#include "decision_status_producers.h"

void checkOpeningInstructions() {
    using O = OpeningAction;
    for (auto op : {O{O::AfterCardUsed}, O{O::Block, 3}, O{O::Cleanse}, O{O::DamageAll, 2}, O{O::Draw, 2},
                    O{O::Duality}, O{O::Energy, 1}, O{O::EnemyDamage, 1, 3}, O{O::PlayerBuff, int(PS::DEXTERITY), 1},
                    O{O::PlayerDamage, 2}, O{O::PlayerHpLoss, 1, 1}, O{O::PlayerRemove, int(PS::VIGOR)},
                    O{O::RandomDamage, 4}, O{O::TargetVulnerable, 1, 2}, O{O::TargetWeak, 0, 1, 1},
                    O{O::TempDraw, int(CardId::DAZED), 1, 1}, O{O::VoidEnergy}}) {
        const auto event = training_battle::decisionOpening(op.kind, op.a, op.b, op.c);
        const auto &a = event.op.args;
        if (event.op.id != -1 - int(op.kind) || a[0] != op.a || a[1] != op.b || a[2] != op.c ||
            event.clears != op.materialize().clearOnCombatVictory)
            throw std::runtime_error("player effect operands or victory lifetime differ from native rule");
    }
}
}
#endif

using Word = unsigned long long;
using Words = std::vector<Word>;
using Action = sts::search::Action;
using Type = sts::search::ActionType;
int cut, committed, completed, unsupported;
std::array<long long, 11> phases{};
static std::array<long long, 3> instructions{};
static std::array<long long, 4> cardPaths{};
static bool countActualRun = false;
static int plainDecisions = 0;
static int directTurns = 0, directDraws = 0;
static int completeEnemyTurns = 0, partialEnemyTurns = 0, declinedEnemyTurns = 0, valueContinuations = 0;
static std::array<int, 4> turnDepth{};
static int turnsAfterPlayer = 0, completedAfterPlayer = 0, successiveTurns = 0;
static std::map<int, int> pendingTurnEffects, pendingEnemyMoves;
static int pendingTurnCards = 0, otherTurnStops = 0;
static Words saved(sts::BattleContext &state);
#ifdef STS_FLAT_RULES
static int playerActionType = -1;
static bool tracingEndTurn = false;
static std::array<long long, 11> endTurnPhases{};
static std::map<int, long long> endTurnEffects;
static long long tracedIterations = 0, otherEndTurnIterations = 0;

static void recordEndPhase(training_battle::Phase phase) {
    ++endTurnPhases.at(static_cast<int>(phase));
    ++tracedIterations;
}

void recordEndTurnEffect(int code) {
    if (tracingEndTurn) {
        recordEndPhase(training_battle::Phase::effect);
        ++endTurnEffects[code];
    }
}

void recordEndTurnBoundary(sts::BattleContext &b) {
    if (!tracingEndTurn) return;
    if (b.actionQueue.isEmpty()) recordEndPhase(training_battle::Phase::card);
    else recordEndTurnEffect(b.actionQueue.head().id);
}

static std::map<int, int> playerTurnEntries, playerTurnCompletions;
static std::map<int, std::array<int, 5>> playerProgramStops;
static std::map<int, int> firstPlayerEffects, firstPlayerCards;
static int otherPlayerStops = 0;

static void runPlayerProgram(sts::BattleContext &b, Action a) {
    using namespace training_battle;
    auto &counts = playerProgramStops[int(a.getActionType())];
    if (!beginPolicyAction(a, b)) { ++counts[0]; return; }
    const auto stop = advancePlayerEvents(b);
    if (stop == PlayerStop::settled) { ++counts[1]; return; }
    if (stop == PlayerStop::native) {
        ++counts[2];
        if (!b.actionQueue.isEmpty()) ++firstPlayerEffects[b.actionQueue.head().id];
        else if (!b.cardQueue.isEmpty()) ++firstPlayerCards[int(b.cardQueue.front().card.id)];
        else ++otherPlayerStops;
        if (settleNativePlayer(b)) return;
        ++counts[3];
    } else ++counts[4];
    const auto turn = advanceTurnDecision(b);
    resumeTurnDecision(b, turn);
}
// A card choice can resume an interrupted enemy turn. Compare both executors
// from the exact next native iteration while the original action is still open.
void checkNativePlayerTurn(sts::BattleContext &b) {
    using namespace sts;
    if (tracingEndTurn) {
        const auto phase = training_battle::phase(b);
        if (phase != training_battle::Phase::effect) recordEndPhase(phase);
    }
    if (playerActionType < 0 || !countActualRun || b.inputState != InputState::EXECUTING_ACTIONS ||
        b.outcome != Outcome::UNDECIDED || b.loopCount >= 1000000 || b.turn > 500 ||
        b.monsters.monstersAlive < 0 || !b.actionQueue.isEmpty() || !b.cardQueue.isEmpty() ||
        b.monsters.areMonstersBasicallyDead() ||
        (b.monsterTurnIdx >= b.monsters.monsterCount && !b.turnHasEnded && !b.endTurnQueued)) return;
    const int type = playerActionType;
    playerActionType = -1;
    countActualRun = false;
    auto direct = b, reference = b;
    const auto stop = training_battle::advanceTurnDecision(direct);
    training_battle::resumeTurnDecision(direct, stop);
    reference.executeActions();
    g_debug_bc = &b;
    if (saved(direct) != saved(reference) || direct.loopCount != reference.loopCount)
        throw std::runtime_error("turn inside an existing player action changed RNG, state or its loop count");
    ++playerTurnEntries[type];
    playerTurnCompletions[type] += int(stop == training_battle::TurnStop::settled);
    countActualRun = true;
}
#endif
#ifdef STS_TRACK_PILES
struct PileSnapshot {
    unsigned long long revision;
    std::vector<std::pair<int, int>> cards;
};
static auto readPiles(const sts::CardManager& cards) {
    std::array<PileSnapshot, 3> result;
    int i = 0;
    for (const auto* pile : {&cards.drawPile, &cards.discardPile, &cards.exhaustPile}) {
        auto& snapshot = result[i++];
        snapshot.revision = pile->revision();
        for (const auto& card : *pile)
            snapshot.cards.emplace_back(int(card.id), card.getUpgradeCount());
    }
    return result;
}
// Unchanged without touching the pile, accessed for writing without changing
// its encoder inputs, or a real change (including card order).
static long long pileChanges[3][3]{};
#endif
void countTurnBoundary() { if (countActualRun) ++directTurns; }
void countPlainDraw() { if (countActualRun) ++directDraws; }
void countPlainDecision() {
    if (countActualRun) ++plainDecisions;
}
void countInstruction(int category) {
    if (countActualRun) ++instructions.at(category);
}
void countCardPath(int index) {
    if (countActualRun) ++cardPaths.at(index);
}

static Action forced(sts::BattleContext &b, int prefix) {
    const int group = split_target::pending(prefix);
    if (group < 0) return Action(Type::END_TURN);
    int target = -1;
    for (int i = 0; i < b.monsters.monsterCount; ++i) {
        if (!b.monsters.arr[i].isTargetable()) continue;
        if (target >= 0) throw std::runtime_error("ambiguous recorded forced target");
        target = i;
    }
    if (target < 0) throw std::runtime_error("missing forced target");
    return Action(group < 10 ? Type::CARD : Type::POTION, group < 10 ? group : group - 10, target);
}

struct ActionCost {
    std::int32_t iterations = 0;
    std::uint16_t source = 0;
    std::uint8_t type = 255, enemies = 0;
};
static_assert(sizeof(ActionCost) == 8);
using ActionCosts = std::array<ActionCost,4>;

static int replay(const unsigned *h, Words &pre, const Words &post, int stop, ActionCosts* costs = nullptr) {
    sts::BattleContext b{};
    device_state::Archive<true> input{pre.data(), int(pre.size())};
    input.field(b);
    if (input.at != int(pre.size())) throw std::runtime_error("incomplete restored state");
    cut = stop;
    countActualRun = stop == std::numeric_limits<int>::max();
    committed = 0;
    int prefix = int(h[4]);
#if defined(STS_FLAT_RULES) && defined(STS_PLAIN_DECISION)
    CheckPolicyTurn policy;
    policy.count = countActualRun;
    policy.settled(b,prefix,false);
#endif
    Action a(h[6]);
    Type previousType = a.getActionType();
    for (unsigned i = 0; i < h[3]; ++i) {
#ifdef STS_TRACK_PILES
        const auto before = readPiles(b.cards);
#endif
        if (i) a = forced(b, prefix);
        const int loop_before = b.loopCount;
        if (costs) {
            auto& item = costs->at(i);
            item.type = static_cast<std::uint8_t>(a.getActionType());
            item.enemies = static_cast<std::uint8_t>(b.monsters.monstersAlive);
            if (a.getActionType() == Type::CARD) item.source = static_cast<std::uint16_t>(b.cards.hand[a.getSourceIdx()].id);
            if (a.getActionType() == Type::POTION) item.source = static_cast<std::uint16_t>(b.potions[a.getSourceIdx()]);
        }
#if defined(STS_FLAT_RULES) && defined(STS_PLAIN_DECISION)
        policy.selected(b,a);
#endif
        if ((a.bits >> 29) == 7) prefix |= (int(a.bits & 0xffff) + 1) << 10;
        else if (a.getActionType() == sts::search::kSelectNext) prefix |= 1 << a.getSourceIdx();
        else {
#ifdef STS_FLAT_RULES
            const bool compare = countActualRun;
            std::unique_ptr<sts::BattleContext> eventResult;
            if (compare) {
                countActualRun = false;
                eventResult = std::make_unique<sts::BattleContext>(b);
                auto selected = a.getActionType() == sts::search::kSelectStop ?
                    Action(Type::MULTI_CARD_SELECT, prefix & split_target::hand_mask) : a;
                runPlayerProgram(*eventResult, selected);
                countActualRun = true;
                sts::g_debug_bc = &b;
            }
            playerActionType = countActualRun && a.getActionType() != Type::END_TURN ? int(a.getActionType()) : -1;
            if (a.getActionType() == Type::END_TURN && countActualRun) {
                auto direct = b;
                countActualRun = false;
                const bool accepted = training_battle::beginTurnDecision(direct);
                ++turnDepth.at(i);
                const bool afterPlayer = i && previousType != Type::END_TURN;
                turnsAfterPlayer += int(afterPlayer);
                successiveTurns += int(i && previousType == Type::END_TURN);
                if (accepted) {
                    const auto stop = training_battle::advanceTurnDecision(direct);
                    completedAfterPlayer += int(afterPlayer && stop == training_battle::TurnStop::settled);
                    if (stop == training_battle::TurnStop::settled) ++completeEnemyTurns;
                    else {
                        ++partialEnemyTurns;
                        valueContinuations += stop == training_battle::TurnStop::valueEffects;
                        if (!direct.actionQueue.isEmpty()) ++pendingTurnEffects[direct.actionQueue.head().id];
                        else if (!direct.cardQueue.isEmpty()) ++pendingTurnCards;
                        else if (direct.monsterTurnIdx < direct.monsters.monsterCount)
                            ++pendingEnemyMoves[int(direct.monsters.arr[direct.monsterTurnIdx].moveHistory[0])];
                        else ++otherTurnStops;
                        training_battle::resumeTurnDecision(direct, stop);
                    }
                } else {
                    ++declinedEnemyTurns;
                    if (saved(direct) != saved(b) || direct.loopCount != b.loopCount)
                        throw std::runtime_error("declined End Turn changed the branch");
                }
                countActualRun = true;
                const auto previousTrace = tracedIterations;
                tracingEndTurn = costs != nullptr;
                a.execute(b);
                tracingEndTurn = false;
                const auto unseen = b.loopCount - loop_before - (tracedIterations - previousTrace);
                if (costs && unseen < 0) throw std::runtime_error("end-turn phase counted twice");
                if (costs) otherEndTurnIterations += unseen;
                if (accepted && (saved(direct) != saved(b) || direct.loopCount != b.loopCount))
                    throw std::runtime_error("enemy continuation differs from the original decision");
            } else
#endif
            if (a.getActionType() == sts::search::kSelectStop)
                Action(Type::MULTI_CARD_SELECT, prefix & split_target::hand_mask).execute(b);
            else a.execute(b);
#ifdef STS_FLAT_RULES
            playerActionType = -1;
            if (compare && (saved(*eventResult) != saved(b) || eventResult->loopCount != b.loopCount))
                throw std::runtime_error("player program changed logical state, RNG or native iterations on action " +
                                         std::to_string(a.bits));
#endif
            prefix &= split_target::mode;
        }
        if (costs) {
            costs->at(i).iterations = b.loopCount - loop_before;
            if (costs->at(i).iterations < 0) throw std::runtime_error("native loop count decreased within an action");
        }
        previousType = a.getActionType();
#if defined(STS_FLAT_RULES) && defined(STS_PLAIN_DECISION)
        policy.settled(b,prefix,(a.bits >> 29) != 7 && a.getActionType() != sts::search::kSelectNext);
#endif
#ifdef STS_TRACK_PILES
        const auto after = readPiles(b.cards);
        for (int j = 0; j < 3; ++j) {
            bool touched = before[j].revision != after[j].revision;
            bool changed = before[j].cards != after[j].cards;
            if (changed && !touched) throw std::runtime_error("student pile changed without a rule write");
            if (countActualRun) ++pileChanges[j][changed ? 2 : int(touched)];
        }
#endif
    }
    Words actual(post.size());
    device_state::Archive<false> output{actual.data(), int(actual.size())};
    output.field(b);
    if (a.bits != h[7] || unsigned(prefix) != h[5] || output.at != int(post.size()) || post != actual)
        throw std::runtime_error("action, prefix or result differs from GPU");
    countActualRun = false;
    return committed;
}

// Interleave portable, numbered and opaque effects, crossing both the inline
// tape and the native deque capacity. Inspect, clone and compact while pending.
static void checkInstructionQueue() {
    using namespace sts;
    ActionQueue<3> queue;
    const PendingInstruction numbered{RuleOperands::make<7>(31), false};
    const PendingInstruction portable{{-1 - int(OpeningAction::Draw), {5}}, true};
    queue.pushBack(numbered);
    queue.pushFront(portable);
    if (queue.head().id != portable.op.id) throw std::runtime_error("instruction order");
    auto sibling = queue;
    queue.consume();
    queue.pushBack(portable);
    queue.pushFront(numbered); // wrapped tape
    queue.clearOnCombatVictory();
    if (queue.size != 2 || queue.head().args[0] != 31 || sibling.size != 2)
        throw std::runtime_error("wrapped victory compaction or clone");
    int calls = 0;
    queue.pushFront(sts::Action([&](BattleContext &) {
        ++calls;
        queue.clear();
        for (int i = 0; i < 9; ++i)
            queue.pushBack(PendingInstruction{RuleOperands::make<7>(i), i % 2 == 0});
    }, false));
    auto inspected = queue.pendingAt(0);
    if (inspected.clearOnCombatVictory || queue.head().id != 0)
        throw std::runtime_error("opaque promotion");
    auto clone = queue;
    BattleContext battle{};
    queue.runFront(battle);
    queue.clearOnCombatVictory();
    if (calls != 1 || queue.size != 4 || clone.size != 3) throw std::runtime_error("callback mutation");
    for (int i = 1; i < 9; i += 2) {
        if (!queue.programHead() || queue.programHead()->op.args[0] != i) throw std::runtime_error("spilled sequence order");
        queue.consume();
    }
    // Release a middle capture on victory, reuse it and grow the capture table.
    ActionQueue<12> mixed;
    auto owner = std::make_shared<int>(0);
    for (int i = 0; i < 4; ++i)
        mixed.pushBack(sts::Action([owner, i](BattleContext &) { *owner = *owner * 10 + i; }, i == 1));
    mixed.clearOnCombatVictory();
    mixed.pushFront(sts::Action([owner](BattleContext &) { *owner = *owner * 10 + 7; }, false));
    auto withCaptures = mixed;
    mixed.pushBack(sts::Action([owner](BattleContext &) { *owner = *owner * 10 + 9; }, false));
    while (!mixed.isEmpty()) mixed.runFront(battle);
    if (*owner != 70239 || withCaptures.size != 4) throw std::runtime_error("overflowed capture order");
    *owner = 0;
    while (!withCaptures.isEmpty()) withCaptures.runFront(battle);
    if (*owner != 7023 || owner.use_count() != 1) throw std::runtime_error("capture lifetime after clone");
    // Copy both operands before a numbered/opening handler mutates the tape.
    ActionQueue<1> chain;
    chain.pushBack(OpeningAction::create(OpeningAction::Energy, 3));
    chain.pushFront(Actions::GainEnergy(7));
    if (!chain.programHead() || chain.programHead()->op.id <= 0)
        throw std::runtime_error("grown tape changed the instruction kind");
    const int energy = battle.player.energy;
    chain.runFront(battle);
    if (battle.player.energy != energy + 7 || !chain.programHead() || chain.programHead()->op.id >= 0)
        throw std::runtime_error("numbered dispatch or opening order");
    chain.runFront(battle);
    if (battle.player.energy != energy + 10 || !chain.isEmpty()) throw std::runtime_error("opening dispatch");
    using O = OpeningAction;
    for (auto op : {O{O::Draw, 0}, O{O::Block, 3}, O{O::Energy, 1}, O{O::EnemyDamage, 0, 2},
                    O{O::PlayerHpLoss, 2, 1}, O{O::TempHand, int(CardId::DAZED), 0, 1},
                    O{O::TempDraw, int(CardId::DAZED), 1, 1}, O{O::AfterCardUsed},
                    O{O::PlayerBuff, int(PS::STRENGTH), 2}, O{O::PlayerRemove, int(PS::VIGOR)},
                    O{O::VoidEnergy}, O{O::RedSkull}}) {
        const auto event = O::create(op.kind, op.a, op.b, op.c);
        if (event.clearOnCombatVictory != op.materialize().clearOnCombatVictory)
            throw std::runtime_error("opening victory flag differs from snapshot rule");
    }
    BattleContext original{}, direct{};
    for (auto op : {O{O::TempHand, int(CardId::DAZED), 0, 2}, O{O::TempDraw, int(CardId::DAZED), 2, 1},
                    O{O::PlayerBuff, int(PS::STRENGTH), 2}, O{O::Energy, 4}, O{O::VoidEnergy}}) {
        op.materialize().actFunc(original);
        direct.actionQueue.pushBack(O::create(op.kind, op.a, op.b, op.c));
        direct.actionQueue.runFront(direct);
    }
    if (direct.player.energy != original.player.energy || direct.player.strength != original.player.strength ||
        direct.cards.cardsInHand != original.cards.cardsInHand || direct.cards.drawPile.size() != original.cards.drawPile.size() ||
        direct.cardRandomRng.counter != original.cardRandomRng.counter)
        throw std::runtime_error("opening capture, status, energy or draw RNG differs");
    const auto restored = sibling.pendingAt(0).actFunc;
    const auto *o = restored.target<OpeningAction>();
    if (!queue.isEmpty() || !o || o->kind != OpeningAction::Draw || o->a != 5)
        throw std::runtime_error("portable metadata after clone");
}

static void checkListenerChanges() {
    using namespace sts;
    using training_battle::hasCardListener;
    BattleContext b{};
    auto attack = [&] { return hasCardListener<CardType::ATTACK>(b); };
    auto skill = [&] { return hasCardListener<CardType::SKILL>(b); };
    if (attack() || skill()) throw std::runtime_error("unexpected listener on an empty battle");
    b.player.buff<PS::DOUBLE_TAP>(1);
    if (!attack() || skill()) throw std::runtime_error("new attack listener");
    b.player.decrementStatus<PS::DOUBLE_TAP>();
    if (attack()) throw std::runtime_error("consumed Double Tap still registered");
    b.monsters.monsterCount = 1;
    auto &monster = b.monsters.arr[0];
    monster.id = MonsterId::GREMLIN_NOB;
    monster.setHasStatus<MS::ENRAGE>(true);
    if (!skill() || attack()) throw std::runtime_error("new enemy skill listener");
    monster.setHasStatus<MS::ENRAGE>(false);
    if (skill()) throw std::runtime_error("removed enemy listener");

    b.onUseRelicOrder.push_back(R::SHURIKEN);
    b.onUseRelicOrder.push_back(R::KUNAI);
    BattleContext sibling = b;
    b.onUseRelicOrder = std::vector<RelicId>{R::MEDICAL_KIT};
    b.curCardQueueItem.card = CardInstance(CardId::DAZED);
    if (!hasCardListener<CardType::STATUS>(b) || attack() || !hasCardListener<CardType::ATTACK>(sibling))
        throw std::runtime_error("relic replacement or independent branch copy");
    b.curCardQueueItem.card = CardInstance(CardId::REGRET);
    if (hasCardListener<CardType::STATUS>(b)) throw std::runtime_error("curse used the status-card relic");

    std::array<Word, 32> words{};
    device_state::Archive<false> save{words.data(), int(words.size())};
    save.field(sibling.onUseRelicOrder);
    device_state::Archive<true> load{words.data(), save.at};
    load.field(b.onUseRelicOrder);
    if (load.at != save.at || !attack() || skill() || b.onUseRelicOrder.size() != 2 ||
        b.onUseRelicOrder[0] != R::SHURIKEN || b.onUseRelicOrder[1] != R::KUNAI)
        throw std::runtime_error("restored order or derived registration");
    b.onUseRelicOrder.clear();
    if (attack()) throw std::runtime_error("cleared relic order");
}

static Words saved(sts::BattleContext &state) {
    Words words(32768);
    device_state::Archive<false> writer{words.data(), int(words.size())};
    writer.field(state);
    words.resize(writer.at);
    return words;
}

static void checkTransmutation(Words &pre) {
    using namespace sts;
    for (int energy : {0, 1, 6, 129}) {
        BattleContext actual{};
        device_state::Archive<true> input{pre.data(), int(pre.size())};
        input.field(actual);
        actual.actionQueue.clear();
        BattleContext expected = actual;
        const bool upgraded = energy > 1;
        Actions::TransmutationAction(upgraded, energy, true).actFunc(actual);
        const int amount = energy + (expected.player.hasRelic<R::CHEMICAL_X>() ? 2 : 0);
        if (amount) {
            std::vector<CardInstance> cards;
            for (int i = 0; i < amount; ++i) {
                CardInstance card(getTrulyRandomColorlessCardInCombat(expected.cardRandomRng), upgraded);
                card.setCostForTurn(0);
                cards.push_back(card);
            }
            expected.addToBot(Actions::MakeTempCardsInHand(cards));
            expected.player.useEnergy(expected.player.energy);
        }
        if (saved(actual) != saved(expected)) throw std::runtime_error("Transmutation generation");
        BattleContext branch = actual;
        actual.actionQueue.clear();
        while (!expected.actionQueue.isEmpty()) expected.actionQueue.popFront()(expected);
        while (!branch.actionQueue.isEmpty()) branch.actionQueue.popFront()(branch);
        if (saved(branch) != saved(expected)) throw std::runtime_error("Transmutation continuation");
    }
}

#ifdef STS_FLAT_RULES
static void checkPartialPlayerChoice(Words &pre) {
    using namespace sts;
    BattleContext events{};
    device_state::Archive<true> reader{pre.data(), int(pre.size())};
    reader.field(events);
    events.cardQueue.clear();
    events.actionQueue.clear();
    events.actionQueue.pushBack(OpeningAction::create(OpeningAction::Energy, 1));
    const int first = int(events.cards.discardPile.size());
    for (auto id : {CardId::STRIKE_RED, CardId::DEFEND_RED, CardId::SHRUG_IT_OFF})
        events.cards.createTempCardInDiscard(CardInstance(id));
    events.openSimpleCardSelectScreen(CardSelectTask::LIQUID_MEMORIES_POTION, 2);
    events.cardSelectInfo.setOrigin(SelectOrigin::Potion, int(Potion::LIQUID_MEMORIES));
    auto native = events;
    for (int pick = 0; pick < 2; ++pick) {
        const ::Action choice(Type::SINGLE_CARD_SELECT, first + pick);
        choice.execute(native);
        const bool opened = training_battle::beginPolicyAction(choice, events);
        if (opened != bool(pick) || opened != (events.inputState == InputState::EXECUTING_ACTIONS))
            throw std::runtime_error("partial GRID selection opened the rule queue at the wrong pick");
        if (opened) {
            const auto stop = training_battle::advancePlayerEvents(events);
            if (stop == training_battle::PlayerStop::turn ||
                (stop == training_battle::PlayerStop::native && !training_battle::settleNativePlayer(events))) {
                const auto turn = training_battle::advanceTurnDecision(events);
                training_battle::resumeTurnDecision(events, turn);
            }
        }
        if (saved(native) != saved(events) || native.loopCount != events.loopCount)
            throw std::runtime_error("partial GRID choice changed state, queued work or search depth");
    }
}

static void checkEnemyBoundary(Words &pre) {
    using namespace sts;
    BattleContext root{};
    device_state::Archive<true> input{pre.data(), int(pre.size())};
    input.field(root);
    root.inputState = InputState::EXECUTING_ACTIONS;
    root.turnHasEnded = true;
    root.endTurnQueued = false;
    root.monsterTurnIdx = root.monsters.monsterCount;
    root.actionQueue.clear();
    root.cardQueue.clear();
    auto enemy = root;
    enemy.monsters.monsterCount = enemy.monsters.monstersAlive = 1;
    enemy.monsterTurnIdx = 0;
    enemy.stopAfterEnemyTurn = true;
    auto &m = enemy.monsters.arr[0];
    m = Monster{};
    m.id = MonsterId::ACID_SLIME_L;
    m.idx = 0;
    m.curHp = m.maxHp = 65;
    m.isDyingB = false;
    m.setMove(MMID::ACID_SLIME_L_SPLIT);
    enemy.monsters.skipTurn.reset();
    enemy.monsters.extraRollMoveOnTurn.reset();
    const auto before = saved(enemy);
    const int loops = enemy.loopCount;
    if (training_battle::advanceTurnDecision(enemy) != training_battle::TurnStop::rules ||
        saved(enemy) != before || enemy.loopCount != loops)
        throw std::runtime_error("unsupported move consumed RNG, state or its loop iteration");
    m.setMove(MMID::ACID_SLIME_L_TACKLE);
    for (bool skip : {false, true}) {
        for (bool extra : {false, true}) {
            auto actual = enemy;
            actual.monsters.skipTurn.set(0, skip);
            actual.monsters.extraRollMoveOnTurn.set(0, extra);
            auto expected = actual;
            training_battle::resumeTurnDecision(actual, training_battle::advanceTurnDecision(actual));
            expected.executeActions();
            if (saved(actual) != saved(expected) || actual.loopCount != expected.loopCount)
                throw std::runtime_error("skipped attack or extra intent roll crossed a queued effect");
        }
    }
    for (bool valueLeaf : {false, true}) {
        auto direct = root;
        direct.stopAfterEnemyTurn = valueLeaf;
        direct.turn = 19;
        direct.player.curHp = 1;
        direct.player.setHasRelic<R::MARK_OF_THE_BLOOM>(true);
        direct.setHeavenlyPunishment(true);
        auto original = direct;
        training_battle::resumeTurnDecision(direct, training_battle::advanceTurnDecision(direct));
        original.executeActions();
        if ((!valueLeaf && direct.outcome != Outcome::PLAYER_LOSS) ||
            saved(direct) != saved(original) || direct.loopCount != original.loopCount)
            throw std::runtime_error("terminal or value-only turn continuation differs");
    }
    for (bool leaf : {false, true}) {
        auto ordered = root;
        ordered.stopAfterEnemyTurn = leaf;
        ordered.turnHasEnded = false;
        ordered.inputState = InputState::PLAYER_NORMAL;
        ordered.onEndTurnRelicOrder.clear();
        ordered.onEndTurnRelicOrder.push_back(R::CLOAK_CLASP);
        ordered.onEndTurnRelicOrder.push_back(R::ORICHALCUM);
        ordered.player.block = 0;
        ordered.player.buff<PS::METALLICIZE>(3);
        ordered.player.buff<PS::RITUAL>(2);
        auto original = ordered;
        if (!training_battle::beginTurnDecision(ordered)) throw std::runtime_error("ordered End Turn rejected");
        training_battle::resumeTurnDecision(ordered, training_battle::advanceTurnDecision(ordered));
        sts::search::Action(Type::END_TURN).execute(original);
        if (saved(ordered) != saved(original) || ordered.loopCount != original.loopCount)
            throw std::runtime_error("ordered relic and power phases differ");
    }
    // An opaque callback can interrupt the value-only drain for a choice.
    // Resuming it must not emit end-of-round powers again or draw a hand.
    auto value = root;
    value.stopAfterEnemyTurn = true;
    value.addToBot(sts::Action([](BattleContext &b) { b.setState(InputState::CARD_SELECT); }, false));
    auto original = value;
    auto stop = training_battle::settleTurnBoundary(value);
    if (stop != training_battle::TurnStop::valueEffects) throw std::runtime_error("opaque value drain lost its owner");
    training_battle::resumeTurnDecision(value, stop);
    original.enterPostEnemyTurnBoundary();
    if (saved(original) != saved(value) || original.loopCount != value.loopCount || value.postEnemyTurnBoundary)
        throw std::runtime_error("value drain resumed across an input");
}
static void checkDirectTurns(Words &pre) {
#ifdef STS_DIRECT_TURNS
    using namespace sts;
    BattleContext root{};
    device_state::Archive<true> reader{pre.data(), int(pre.size())};
    reader.field(root);
    root.inputState = InputState::EXECUTING_ACTIONS;
    root.actionQueue.clear();
    root.cardQueue.clear();
    root.endTurnQueued = false;
    root.stopAfterEnemyTurn = true;
    for (int i = 0; i < 7; ++i) {
        auto direct = root;
        if (i == 1) direct.skipMonsterTurn = true;
        if (i == 2) direct.player.setHasRelic<R::RUNIC_PYRAMID>(true);
        if (i == 3) direct.cards.moveToHand(CardInstance(CardId::DAZED));
        if (i == 4 && direct.cards.cardsInHand) direct.cards.hand[0].retain = true;
        if (i == 5) direct.player.buff<PS::CORRUPTION>(1);
        if (i == 6) direct.addToBot(Actions::DrawCards(1));
        auto queued = direct;
        queued.onTurnEnding(false);
        direct.onTurnEnding(true);
        queued.executeActions();
        direct.executeActions();
        if (saved(direct) != saved(queued) || direct.loopCount != queued.loopCount)
            throw std::runtime_error("end-turn boundary differs from ordered phase execution");
    }
    for (int i = 0; i < 4; ++i) {
        auto direct = root;
        while (direct.cards.cardsInHand) direct.cards.removeFromHandAtIdx(direct.cards.cardsInHand - 1);
        direct.cards.moveToHand(CardInstance(CardId::MIND_BLAST));
        if (i == 1)
            while (direct.cards.cardsInHand < CardManager::MAX_HAND_SIZE)
                direct.cards.moveToHand(CardInstance(CardId::STRIKE_RED));
        if (i == 2) direct.player.buff<PS::CONFUSED>(1);
        if (i == 3) direct.player.buff<PS::CORRUPTION>(1);
        for (const auto id : {CardId::DEFEND_RED, CardId::VOID, CardId::MIND_BLAST})
            direct.cards.moveToDrawPileTop(CardInstance(id));
        auto queued = direct;
        queued.cards.drawWithTriggers(queued, 3);
        direct.cards.draw(direct, 3);
        if (saved(direct) != saved(queued))
            throw std::runtime_error("bulk draw changed cards, queued effects or RNG");
    }
#endif
}

static void checkSingleEffectCards(Words &pre) {
    using namespace sts;
    BattleContext root{};
    device_state::Archive<true> reader{pre.data(), int(pre.size())};
    reader.field(root);
    root.actionQueue.clear();
    root.cardQueue.clear();
    root.inputState = InputState::EXECUTING_ACTIONS;
    root.onUseRelicOrder.clear();
    root.player.energy = 3;
    while (root.cards.cardsInHand) root.cards.removeFromHandAtIdx(root.cards.cardsInHand - 1);
    int target = 0;
    while (target < root.monsters.monsterCount && !root.monsters.arr[target].isTargetable()) ++target;
    if (target == root.monsters.monsterCount) throw std::runtime_error("missing card-test target");
#ifdef STS_PLAIN_DECISION
    {
        auto b = root;
        b.player = Player{};
        b.player.energy = 1;
        b.turnHasEnded = false;
        b.inputState = InputState::PLAYER_NORMAL;
        for (auto id : {CardId::DEFEND_RED, CardId::CLASH, CardId::STRIKE_RED})
            b.cards.moveToHand(CardInstance(id));
        CheckPolicyTurn check;
        check.settled(b, split_target::mode, false);
        if ((check.turn.normal.playable() & 7) != 5)
            throw std::runtime_error("expected Clash to be blocked by the last skill");
        b.cards.removeFromHandAtIdx(0);
        b.player.useEnergy(1);
        check.turn.after_quiet_card(b, 0);
        check.settled(b, split_target::mode, false);
        if ((check.turn.normal.playable() & 3) != 1 || !(check.turn.normal.targeted() & 1))
            throw std::runtime_error("zero-energy hand must admit Clash and exclude Strike");
        check.settled(b, split_target::mode | (1 << 10), false);
    }
#endif
    for (auto id : {CardId::STRIKE_RED, CardId::DEFEND_RED, CardId::CLEAVE, CardId::HAVOC, CardId::PURITY,
                    CardId::BASH, CardId::TWIN_STRIKE, CardId::SHRUG_IT_OFF}) {
        for (int condition = 0; condition < 9; ++condition) {
            auto actual = root;
            auto &monster = actual.monsters.arr[target];
            CardInstance c(id);
            actual.cards.moveToHand(c);
            if (condition == 1) monster.curHp = 1;
            if (condition == 2) monster.setStatus<MS::THORNS>(3);
            if (condition == 3) actual.player.buff<PS::JUGGERNAUT>(2);
            if (condition == 4) { monster.block = 2; actual.player.setHasRelic<R::HAND_DRILL>(true); }
            if (condition == 5) { monster.block = 5; actual.player.setHasRelic<R::THE_BOOT>(true); }
            if (condition == 6) actual.player.buff<PS::CORRUPTION>(1);
            if (condition == 7) actual.player.buff<PS::DOUBLE_TAP>(1);
            if (condition == 8) {
                actual.onUseRelicOrder.push_back(R::INK_BOTTLE);
                actual.player.inkBottleCounter = 9;
            }
            CardQueueItem item(c, target, actual.player.energy);
            auto events = actual;
            events.cardQueue.pushBack(item);
            auto native = events;
            native.executeActions();
            const auto stop = training_battle::advancePlayerEvents(events);
            if (stop == training_battle::PlayerStop::turn ||
                (stop == training_battle::PlayerStop::native && !training_battle::settleNativePlayer(events))) {
                const auto turn = training_battle::advanceTurnDecision(events);
                training_battle::resumeTurnDecision(events, turn);
            }
            if (saved(events) != saved(native) || events.loopCount != native.loopCount)
                throw std::runtime_error("multi-effect card, relic trigger or partial player continuation differs");
#ifdef STS_PLAIN_DECISION
            auto batch = actual;
#endif
            auto queued = actual;
            queued.playCardQueueItem(item, false);
            queued.executeActions();
            actual.playCardQueueItem(item, true);
            actual.executeActions();
            if (saved(queued) != saved(actual) || queued.loopCount != actual.loopCount)
                throw std::runtime_error("single-effect card differs from original queued order");
#ifdef STS_PLAIN_DECISION
            batch.cardQueue.pushBack(item);
            const auto original = saved(batch);
            auto slow = batch;
            if (batch.tryPlainPlayerCard()) {
                ++slow.loopCount;
                slow.playCardQueueItem(slow.cardQueue.popFront(), false);
                slow.executeActions();
                if (saved(slow) != saved(batch) || slow.loopCount != batch.loopCount)
                    throw std::runtime_error("plain player decision differs from native queue");
            } else if (saved(batch) != original) {
                throw std::runtime_error("declined plain decision mutated its input");
            }
#endif
        }
    }
}

static void checkFlatInterruptions() {
    using namespace sts;
    BattleContext b{};
    int ran = 0;
    b.loopCount = 0;
    b.outcome = Outcome::UNDECIDED;
    b.inputState = InputState::EXECUTING_ACTIONS;
    b.actionQueue.pushBack(sts::Action([&ran](BattleContext &s) {
        ++ran;
        s.inputState = InputState::PLAYER_NORMAL;
    }));
    b.actionQueue.pushBack(sts::Action([&ran](BattleContext &s) {
        ++ran;
        s.outcome = Outcome::PLAYER_LOSS;
    }));
    if (training_battle::advancePlayerEvents(b) != training_battle::PlayerStop::native ||
        ran || b.loopCount || b.actionQueue.size != 2)
        throw std::runtime_error("unsupported player event consumed before native continuation");
    b.executeActions();
    if (ran != 1 || b.actionQueue.size != 1 || b.loopCount != 2)
        throw std::runtime_error("drained across a decision");
    b.inputState = InputState::EXECUTING_ACTIONS;
    b.executeActions();
    if (ran != 2 || !b.actionQueue.isEmpty() || b.loopCount != 4)
        throw std::runtime_error("incorrect resume after a decision");
}
#endif

int main(int argc, char **argv) {
#ifdef _WIN32
    if (_setmode(_fileno(stdin), _O_BINARY) == -1) return 1;
#endif
    std::ofstream groups, action_costs;
    const bool selfTest = argc == 2 && std::string(argv[1]) == "--self-test";
    if (argc == 2 && !selfTest) {
        groups.open(argv[1], std::ios::binary);
        if (!groups) return 2;
    } else if (argc == 3 && std::string(argv[1]) == "--action-costs") {
        action_costs.open(argv[2], std::ios::binary);
        if (!action_costs) return 2;
    } else if (argc != 1 && !selfTest) return 2;
    unsigned h[10];
    int frames = 0;
    long long boundaries = 0;
    try {
        checkInstructionQueue();
        checkListenerChanges();
#ifdef STS_FLAT_RULES
        player_program_test::checkOpeningInstructions();
        checkFlatInterruptions();
#endif
        if (selfTest) return 0;
        while (auto got = std::fread(h, 1, sizeof(h), stdin)) {
            if (got != sizeof(h) || h[3] < 1 || h[3] > 4 || !h[8] || h[8] > 8192 ||
                !h[9] || h[9] > 8192) throw std::runtime_error("invalid frame header");
            Words pre(h[8]), post(h[9]);
            if (std::fread(pre.data(), sizeof(Word), pre.size(), stdin) != pre.size() ||
                std::fread(post.data(), sizeof(Word), post.size(), stdin) != post.size())
                throw std::runtime_error("incomplete frame");
            if (frames == 0) {
                checkTransmutation(pre);
#ifdef STS_FLAT_RULES
                checkPartialPlayerChoice(pre);
                checkSingleEffectCards(pre);
                checkDirectTurns(pre);
                checkEnemyBoundary(pre);
#endif
            }
            const auto before = cardPaths;
            ActionCosts costs{};
            const int length = replay(h, pre, post, std::numeric_limits<int>::max(), action_costs.is_open() ? &costs : nullptr);
            if (action_costs.is_open() && !action_costs.write(reinterpret_cast<const char*>(costs.data()), sizeof(costs)))
                return 2;
            if (groups.is_open()) {
                // One byte per verified frame. Bit 0 means an in-place block/hit
                // occurred, bit 1 means another card required ordered effects.
                const bool quiet = cardPaths[2] != before[2] || cardPaths[3] != before[3];
                const bool ordered = cardPaths[0] != before[0] || cardPaths[1] != before[1];
                if (!groups.put(char(int(quiet) | (int(ordered) << 1)))) return 2;
            }
            for (int i = 0; i < length; ++i) {
                if (replay(h, pre, post, i) != i) throw std::runtime_error("missed requested cut");
                ++boundaries;
            }
            ++frames;
        }
        if (std::ferror(stdin) || !frames) throw std::runtime_error("missing frames");
#ifndef STS_FLAT_RULES
        if (!boundaries) throw std::runtime_error("no split-program resume boundaries");
#endif
    } catch (const std::exception &e) {
        std::fprintf(stderr, "frame %d cut %d committed %d: %s\n", frames, cut, committed, e.what());
        return 1;
    }
    std::printf("frames=%d cuts=%lld complete=%d fallback=%d phases=", frames, boundaries, completed, unsupported);
#if defined(STS_FLAT_RULES) && defined(STS_PLAIN_DECISION)
    std::fprintf(stderr,"policy_paid=%lld policy_rebuilt=%lld policy_prefix=%lld\n",
                 CheckPolicyTurn::paid,CheckPolicyTurn::rebuilt,CheckPolicyTurn::prefixes);
    for (size_t i = 0; i < CheckPolicyTurn::by_action.size(); ++i) {
        const auto& row = CheckPolicyTurn::by_action[i];
        if (row[0] || row[1] || row[2])
            std::fprintf(stderr, "post_action_%zu=%lld,%lld,%lld\n", i, row[0], row[1], row[2]);
    }
#endif
    for (auto n : phases) std::printf(" %lld", n);
    std::printf(" native_actions=%lld direct_instructions=%lld tape_growths=%lld\n",
                instructions[0], instructions[1], instructions[2]);
#ifdef STS_FLAT_RULES
    if (action_costs.is_open()) {
        std::printf("end_turn_phases=");
        for (size_t i = 0; i < endTurnPhases.size(); ++i) std::printf("%s%lld", i ? "," : "", endTurnPhases[i]);
        std::printf(" end_turn_unclassified=%lld\n", otherEndTurnIterations);
        for (const auto& [op, count] : endTurnEffects) std::printf(" end_turn_effect_%d=%lld", op, count);
        std::putchar('\n');
    }
    std::printf("complete_enemy_turns=%d partial_enemy_turns=%d declined_enemy_turns=%d value_continuations=%d\n",
                completeEnemyTurns, partialEnemyTurns, declinedEnemyTurns, valueContinuations);
    std::printf("turn_depth=%d,%d,%d,%d after_player=%d completed_after_player=%d consecutive=%d\n",
                turnDepth[0], turnDepth[1], turnDepth[2], turnDepth[3], turnsAfterPlayer, completedAfterPlayer, successiveTurns);
    for (auto [id, n] : pendingTurnEffects) std::printf(" effect_%d=%d", id, n);
    for (auto [id, n] : pendingEnemyMoves) std::printf(" move_%d=%d", id, n);
    std::printf(" pending_card=%d other_stop=%d\n", pendingTurnCards, otherTurnStops);
    for (auto [type, n] : playerTurnEntries)
        std::printf(" internal_turn_action_%d=%d internal_turn_completed_%d=%d", type, n, type, playerTurnCompletions[type]);
    std::putchar('\n');
    for (const auto &[type, n] : playerProgramStops)
        std::printf("player_program_%d=%d,%d,%d,%d,%d\n", type, n[0], n[1], n[2], n[3], n[4]);
    for (auto [id, n] : firstPlayerEffects) std::printf(" player_effect_%d=%d", id, n);
    for (auto [id, n] : firstPlayerCards) std::printf(" player_card_%d=%d", id, n);
    std::printf(" other_player_stop=%d\n", otherPlayerStops);
    std::printf("queued_cards=%lld single_with_pending_after=%lld direct_block=%lld direct_hit=%lld\n",
                cardPaths[0], cardPaths[1], cardPaths[2], cardPaths[3]);
#endif
#ifdef STS_PLAIN_DECISION
    std::printf("plain_decisions=%d\n", plainDecisions);
    if (!plainDecisions) return 1;
#endif
#ifdef STS_DIRECT_TURNS
    std::printf("direct_turns=%d direct_draws=%d\n", directTurns, directDraws);
    if (!directTurns || !directDraws) return 1;
#endif
#ifdef STS_TRACK_PILES
    for (int j = 0; j < 3; ++j)
        std::printf("pile=%d untouched=%lld touched_same=%lld changed=%lld\n",
            j, pileChanges[j][0], pileChanges[j][1], pileChanges[j][2]);
#endif
}
