// A real fight stays in the rule arena. One row returns the public decision
// and the native bits that will execute it, without touching hidden RNG.
#pragma once
#include "native/include/state_codec.h"
#include "sim/search/CombatChoices.h"
#include "bridge_common.h"
#include "public_action.h"
#include "compact-observation-device.h"
#include "split_targets.cuh"
#include "training/permanent_state.cuh"
#include "training/combat_choice.cuh"
#include "rollout/policy.cuh"

// A finished battle cannot run another queued combat effect. exitBattle reads
// its final fields and run RNGs. Live checkpoints retain every pending effect.
extern "C" __global__ void live_export_battles(sts::BattleContext* states, const int* slots,
                                               unsigned long long* words, int* headers, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    auto& state = states[slots[row]];
    device_state::Archive<false> output{words + row * 8192, 8192};
    output.settled_battle = state.outcome != sts::Outcome::UNDECIDED;
    output.field(state);
    int* header = headers + row * 5;
    header[0] = output.at;
    header[1] = state.actionQueue.size;
    header[2] = int(state.inputState);
    header[3] = int(state.outcome);
    header[4] = int(output.portable);
}

// One warp exponentiates a public distribution. Its ordered FP64 sum follows
// the rollout's button order, including holes and the partial trailing sum.
extern "C" __global__ void live_sample_button(const float* logp, const unsigned long long* random,
                                              const int* slots, int* chosen, int rows) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int slot = slots[row];
    __shared__ double cdf[sts::rollout::public_buttons];
    const int button = sts::rollout::chooseButton(logp + 198 * slot, random[slot], cdf);
    if (threadIdx.x == 0) chosen[row] = button;
}

__device__ inline bool apply_live_choice(sts::BattleContext& state, int& prefix, unsigned bits) {
    device_state::require(bits != 0xffffffffu && state.outcome == sts::Outcome::UNDECIDED);
    if (deck_chain::select_source(bits, prefix)) return false;
    deck_chain::resolve_choice(sts::search::Action(bits), prefix).execute(state);
    prefix &= split_target::mode;
    return true;
}

// Each admitted row names one exclusive, constructed real fight. The public
// map and prefix come from that same fight on the current stream.
extern "C" __global__ void live_apply_button(sts::BattleContext* states, const int* slots, int* prefixes,
                                             const int* actionBits, const int* chosen, int* transitions,
                                             unsigned long long* revisions, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int slot = slots[row], button = chosen[row];
    device_state::require(button >= 0 && button < 198);
    const unsigned bits = unsigned(actionBits[198 * row + button]);
    transitions[row] = apply_live_choice(states[slot], prefixes[row], bits);
    revisions[slot] += transitions[row];
}

// The policy packet owns the named games. Input rows can be in any model order
// or at different trajectory positions. Every public button advances ordinal,
// including target prefixes which leave the simulator revision unchanged.
extern "C" __global__ void rollout_commit_combat(const sts::rollout::ReadyPolicy* ready, const int* count,
                                                 sts::BattleContext* games, sts::rollout::Decision* cursors,
                                                 int* prefixes, const int* bitsByGame, const int* chosen,
                                                 unsigned long long* revisions, int* transitions, int* outcomes,
                                                 unsigned long long* mailboxes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *count) return;
    const auto job = ready[i];
    if (!sts::rollout::claim(mailboxes + job.game, job.ordinal, sts::rollout::Stage::Chosen,
                             sts::rollout::Stage::Applying)) return;
    auto& cursor = cursors[job.game];
    const int button = chosen[job.game];
    device_state::require(cursor.ordinal == job.ordinal && button >= 0 && button < sts::rollout::public_buttons);
    const unsigned bits = unsigned(bitsByGame[job.game * sts::rollout::public_buttons + button]);
    const bool moved = apply_live_choice(games[job.game], prefixes[job.game], bits);
    revisions[job.game] += moved;
    transitions[job.game] = moved;
    outcomes[job.game] = int(games[job.game].outcome);
    ++cursor.ordinal;
    const auto next = games[job.game].outcome == sts::Outcome::UNDECIDED
        ? sts::rollout::Stage::ObserveCombat : sts::rollout::Stage::SettleCombat;
    sts::rollout::publish(mailboxes + job.game, cursor.ordinal, next);
}

extern "C" __global__ void live_public_layout(int* out) {
    out[0] = sizeof(sts::BattleContext);
    out[1] = sizeof(sts::Action);
    out[2] = compact_leaf::kCatSize;
    out[3] = compact_leaf::kFloatSize;
    out[4] = compact_leaf::kCardIds;
    out[5] = sts::Deck::MAX_SIZE;
}

template<class Pile>
inline void publish_live_pile(const Pile& pile, const int* cardIds, float* counts, float* levels,
                              int size, int scale) {
    for (const auto& card : pile) {
        int up = card.getUpgradeCount();
        if (!up) continue;
        int id = cardIds[int(card.id)];
        device_state::require(id >= 0 && id < size);
        counts[id] += 1.f;
        levels[id] += float(up) / float(scale);
    }
}

extern "C" __global__ void live_public_rows(sts::BattleContext* states, const int* slots, const int* prefixes,
                                            const int* cardIds, int* categorical, float* scalars, float* piles,
                                            unsigned long long* misc, int* actionBits, int* outcome,
                                            int cards, int scale, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    auto& battle = states[slots[row]];
    outcome[row] = int(battle.outcome);
    int* bits = actionBits + row * 198;
    for (int i = 0; i < 198; ++i) bits[i] = -1;
    if (battle.outcome != sts::Outcome::UNDECIDED) return;
    const int prefix = prefixes[row];
    auto choices = sts::search::autoregressiveActions(battle, prefix & split_target::hand_mask);
    device_state::require(choices.size() > 0);
    for (const auto& action : choices) {
        int id = sts::search::jointActionId(action, battle) - sts::search::kJointEnd;
        unsigned native = action.bits;
        id = split_target::project(id, prefix, native);
        if (id >= 0) {
            device_state::require(id < 198);
            bits[id] = int(native);
        }
    }
    struct Output { int* categorical; float* scalars; int selectionCount; };
    Output out{categorical + row * compact_leaf::kCatSize, scalars + row * compact_leaf::kFloatSize, 0};
    for (int i = 0; i < compact_leaf::kCatSize; ++i) out.categorical[i] = 0;
    for (int i = 0; i < compact_leaf::kFloatSize; ++i) out.scalars[i] = 0.f;
    compact_leaf::packInto<true>(battle, out);
    float* zones = piles + row * 6 * cards;
    for (int i = 0; i < 6 * cards; ++i) zones[i] = 0.f;
    publish_live_pile(battle.cards.drawPile, cardIds, zones, zones + 3 * cards, cards, scale);
    publish_live_pile(battle.cards.discardPile, cardIds, zones + cards, zones + 4 * cards, cards, scale);
    publish_live_pile(battle.cards.exhaustPile, cardIds, zones + 2 * cards, zones + 5 * cards, cards, scale);
    deck_chain::permanent_state(battle, misc + row * sts::Deck::MAX_SIZE);
}

// Match the native root planner's semantic key for each actual native action.
// Synthetic source or selection buttons keep key zero when absent from that list.
extern "C" __global__ void live_root_choices(sts::BattleContext* states, const int* slots,
                                              const unsigned* bits, unsigned long long* semantic,
                                              int* meta, int rows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    auto& battle = states[slots[row]];
    auto* keys = semantic + row * 198;
    for (int button = 0; button < 198; ++button) keys[button] = 0;
    meta[3 * row] = int(battle.inputState);
    meta[3 * row + 1] = int(battle.outcome);
    meta[3 * row + 2] = battle.player.maxHp;
    if (battle.outcome != sts::Outcome::UNDECIDED) return;
    const auto actions = device_state::legal_actions(battle);
    for (const auto& action : actions) {
        for (int button = 0; button < 198; ++button) {
            if (bits[198 * row + button] == action.bits)
                keys[button] = mirror_semantics::publicActionKey<mirror_semantics::StrongPublicHash>(battle, action);
        }
    }
}
