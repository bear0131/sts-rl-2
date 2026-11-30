#pragma once
#include "training/branch_inputs.cuh"
namespace training_battle {
struct LiveInputs {
    BranchInputs row;
    unsigned long long generation, simulated;
    int root, initialized, prefix, native, value_mode;
    struct HandCard { int id, upgrade, cost; } hand[10];
    int potions[5];
    RelicCounters relic[2];
};
inline void follow_rules(LiveInputs& branch, const sts::BattleContext& b, int root,
                         unsigned long long generation, unsigned long long simulated,
                         int prefix, int mode) {
    const bool native = deck_input::native_turn(b, prefix, mode != 0);
    const bool same = branch.initialized && branch.root == root && branch.generation == generation;
    const bool compare = same && native && branch.native && mode == branch.value_mode;
    auto& row = branch.row;
#ifdef STS_TRACK_PILES
    const unsigned previous_piles = same ? row.valid[0] : 0;
#endif
    unsigned previous = 0;
    if (!same) row.admit();
    else if (branch.simulated != simulated || mode != branch.value_mode || native != branch.native) {
        previous = compare ? row.valid[0] : 0;
        row.discard_vectors();
    } else {
        row.select(branch.prefix, prefix);
    }
    // The outer context can be refreshed after a permanent deck modification.
    // Its embedding belongs to the player slot only.
    row.valid[0] &= ~1u;
    if (native) {
        for (int i = 0; i < 10; ++i) {
            LiveInputs::HandCard card{};
            if (i < b.cards.cardsInHand) {
                const auto& v = b.cards.hand[i];
                card = {int(v.getId()), v.getUpgradeCount(), v.freeToPlayOnce ? 0 : int(v.costForTurn)};
            }
            const unsigned bit = 1u << (i + 1);
            auto& old = branch.hand[i];
            if ((previous & bit) && card.id == old.id && card.upgrade == old.upgrade && card.cost == old.cost)
                row.valid[0] |= bit;
            old = card;
        }
        for (int i = 0; i < 5; ++i) {
            const int potion = i < b.potionCapacity ? int(b.potions[i]) : 0;
            const unsigned bit = 1u << (i + 16);
            if ((previous & bit) && potion == branch.potions[i]) row.valid[0] |= bit;
            branch.potions[i] = potion;
        }
    }
#ifdef STS_TRACK_PILES
    row.follow_piles(b, previous_piles);
#endif
    branch.initialized = 1;
    branch.root = root;
    branch.generation = generation;
    branch.simulated = simulated;
    branch.prefix = prefix;
    branch.native = native;
    branch.value_mode = mode;
}

template<class Cache> struct PageVectors : BranchVectors {
    long long base_words;
    Cache* branch;
    long long offset(int slot) const { return base_words + BranchVectors::offset(slot); }
    template<class Scalars, class Categories>
    void update(const sts::BattleContext& battle, const unsigned long long* weights, Scalars s, Categories c,
                const float* context, const int* ids, const float* counters, int prefix, int slot, int dim) const {
        if (slot != 21) {
            BranchVectors::update(battle, weights, s, c, context, ids, counters, prefix, slot, dim);
            return;
        }
        if (state->valid[0] & (1u << 21)) return;
        const int half = dim / 32;
        ChainRelics::update(branch->relic[half], state->vectors[21] + half*32,
                            branch->generation, branch->root, battle, weights, s, c, context, ids, counters,
                            prefix, dim);
    }
};
using LiveVectors = PageVectors<LiveInputs>;
struct LiveActions : BranchActions { static constexpr bool write_frame_mask = false; };
} // namespace training_battle
