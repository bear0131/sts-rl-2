// Feed the chosen action, all forced continuations and the logical states saved
// from packed_apply_selected. Repeat each frame with a cut before every phase.
#include "combat/BattleContext.h"
#include "game/Game.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "state_codec.h"
#include "split_targets.cuh"
#include "training/card_hooks.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using Word = unsigned long long;
using Words = std::vector<Word>;
using Action = sts::search::Action;
using Type = sts::search::ActionType;
int cut, committed, completed, unsupported;
std::array<long long, 11> phases{};
static std::array<long long, 3> instructions{};
static bool countActualRun = false;
void countInstruction(int category) {
    if (countActualRun) ++instructions.at(category);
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

static int replay(const unsigned *h, Words &pre, const Words &post, int stop) {
    sts::BattleContext b{};
    device_state::Archive<true> input{pre.data(), int(pre.size())};
    input.field(b);
    if (input.at != int(pre.size())) throw std::runtime_error("incomplete restored state");
    cut = stop;
    countActualRun = stop == std::numeric_limits<int>::max();
    committed = 0;
    int prefix = int(h[4]);
    Action a(h[6]);
    for (unsigned i = 0; i < h[3]; ++i) {
        if (i) a = forced(b, prefix);
        if ((a.bits >> 29) == 7) prefix |= (int(a.bits & 0xffff) + 1) << 10;
        else if (a.getActionType() == sts::search::kSelectNext) prefix |= 1 << a.getSourceIdx();
        else {
            if (a.getActionType() == sts::search::kSelectStop)
                Action(Type::MULTI_CARD_SELECT, prefix & split_target::hand_mask).execute(b);
            else a.execute(b);
            prefix &= split_target::mode;
        }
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
    queue.popFront()(battle);
    queue.clearOnCombatVictory();
    if (calls != 1 || queue.size != 4 || clone.size != 3) throw std::runtime_error("callback mutation");
    for (int i = 1; i < 9; i += 2) {
        if (queue.head().args[0] != i) throw std::runtime_error("spilled sequence order");
        queue.consume();
    }
    // Store multiple live captures inline, release a middle one on victory,
    // reuse that slot, and then spill because all four captures are occupied.
    ActionQueue<12> mixed;
    auto owner = std::make_shared<int>(0);
    for (int i = 0; i < 4; ++i)
        mixed.pushBack(sts::Action([owner, i](BattleContext &) { *owner = *owner * 10 + i; }, i == 1));
    mixed.clearOnCombatVictory();
    mixed.pushFront(sts::Action([owner](BattleContext &) { *owner = *owner * 10 + 7; }, false));
    auto withCaptures = mixed;
    mixed.pushBack(sts::Action([owner](BattleContext &) { *owner = *owner * 10 + 9; }, false));
    while (!mixed.isEmpty()) mixed.popFront()(battle);
    if (*owner != 70239 || withCaptures.size != 4) throw std::runtime_error("overflowed capture order");
    *owner = 0;
    while (!withCaptures.isEmpty()) withCaptures.popFront()(battle);
    if (*owner != 7023 || owner.use_count() != 1) throw std::runtime_error("capture lifetime after clone");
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
    b.executeActions();
    if (ran != 1 || b.actionQueue.size != 1 || b.loopCount != 2)
        throw std::runtime_error("drained across a decision");
    b.inputState = InputState::EXECUTING_ACTIONS;
    b.executeActions();
    if (ran != 2 || !b.actionQueue.isEmpty() || b.loopCount != 4)
        throw std::runtime_error("incorrect resume after a decision");
}
#endif

int main() {
    unsigned h[10];
    int frames = 0;
    long long boundaries = 0;
    try {
        checkInstructionQueue();
        checkListenerChanges();
#ifdef STS_FLAT_RULES
        checkFlatInterruptions();
#endif
        while (auto got = std::fread(h, 1, sizeof(h), stdin)) {
            if (got != sizeof(h) || h[3] < 1 || h[3] > 4 || !h[8] || h[8] > 8192 ||
                !h[9] || h[9] > 8192) throw std::runtime_error("invalid frame header");
            Words pre(h[8]), post(h[9]);
            if (std::fread(pre.data(), sizeof(Word), pre.size(), stdin) != pre.size() ||
                std::fread(post.data(), sizeof(Word), post.size(), stdin) != post.size())
                throw std::runtime_error("incomplete frame");
            if (frames == 0) checkTransmutation(pre);
            const int length = replay(h, pre, post, std::numeric_limits<int>::max());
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
    for (auto n : phases) std::printf(" %lld", n);
    std::printf(" native_actions=%lld direct_instructions=%lld promotions=%lld\n",
                instructions[0], instructions[1], instructions[2]);
}
