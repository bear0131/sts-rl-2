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

// One warp exponentiates a public distribution. Its ordered FP64 sum follows
// the rollout's button order, including holes and the partial trailing sum.
extern "C" __global__ void live_sample_button(const float* logp, const unsigned long long* random,
                                              const int* slots, int* chosen, int rows) {
    const int row = blockIdx.x, lane = threadIdx.x;
    if (row >= rows) return;
    const int slot = slots[row];
    __shared__ double cdf[198];
    for (int button = lane; button < 198; button += 32)
        cdf[button] = exp(double(logp[198 * slot + button]));
    __syncwarp();
    if (lane != 0) return;
    double sum = 0.;
    for (int button = 0; button < 198; ++button) {
        sum += cdf[button];
        cdf[button] = sum;
    }
    const double ticket = (double(random[slot] >> 11) * 0x1.0p-53) * sum;
    int button = 0;
    while (button < 198 && cdf[button] <= ticket) ++button;
    device_state::require(button < 198);
    chosen[row] = button;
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
    device_state::require(bits != 0xffffffffu && states[slot].outcome == sts::Outcome::UNDECIDED);
    int& prefix = prefixes[row];
    if (deck_chain::select_source(bits, prefix)) {
        transitions[row] = 0;
        return;
    }
    deck_chain::resolve_choice(sts::search::Action(bits), prefix).execute(states[slot]);
    prefix &= split_target::mode;
    transitions[row] = 1;
    ++revisions[slot];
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
