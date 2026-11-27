// Feed the chosen action, all forced continuations and the logical states saved
// from packed_apply_selected. Repeat each frame with a cut before every phase.
#include "combat/BattleContext.h"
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
#include <stdexcept>
#include <vector>

using Word = unsigned long long;
using Words = std::vector<Word>;
using Action = sts::search::Action;
using Type = sts::search::ActionType;
int cut, committed, completed, unsupported;
std::array<long long, 11> phases{};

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
    return committed;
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

int main() {
    unsigned h[10];
    int frames = 0;
    long long boundaries = 0;
    try {
        checkListenerChanges();
        while (auto got = std::fread(h, 1, sizeof(h), stdin)) {
            if (got != sizeof(h) || h[3] < 1 || h[3] > 4 || !h[8] || h[8] > 8192 ||
                !h[9] || h[9] > 8192) throw std::runtime_error("invalid frame header");
            Words pre(h[8]), post(h[9]);
            if (std::fread(pre.data(), sizeof(Word), pre.size(), stdin) != pre.size() ||
                std::fread(post.data(), sizeof(Word), post.size(), stdin) != post.size())
                throw std::runtime_error("incomplete frame");
            const int length = replay(h, pre, post, std::numeric_limits<int>::max());
            for (int i = 0; i < length; ++i) {
                if (replay(h, pre, post, i) != i) throw std::runtime_error("missed requested cut");
                ++boundaries;
            }
            ++frames;
        }
        if (std::ferror(stdin) || !frames || !boundaries) throw std::runtime_error("missing frames");
    } catch (const std::exception &e) {
        std::fprintf(stderr, "frame %d cut %d committed %d: %s\n", frames, cut, committed, e.what());
        return 1;
    }
    std::printf("frames=%d cuts=%lld complete=%d fallback=%d phases=", frames, boundaries, completed, unsupported);
    for (auto n : phases) std::printf(" %lld", n);
    std::puts("");
}
