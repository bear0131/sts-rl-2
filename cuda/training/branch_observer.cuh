// Adapter for the existing live scheduler. The simulator publishes one count
// for all decisions and one for decisions which changed only the prefix.
#pragma once
#include "training/branch_inputs.cuh"
namespace training_battle {
struct LiveInputs {
    BranchInputs row;
    unsigned long long generation, simulated;
    int root, initialized, prefix, native, value_mode;
    struct HandCard { int id, upgrade, cost; } hand[10];
    int potions[5];
};
inline void follow_rules(LiveInputs& branch, const sts::BattleContext& b, int root,
                         unsigned long long generation, unsigned long long simulated,
                         int prefix, int mode) {
    const bool native = deck_input::native_turn(b, prefix, mode != 0);
    const bool same = branch.initialized && branch.root == root && branch.generation == generation;
    const bool compare = same && native && branch.native && mode == branch.value_mode;
    auto& row = branch.row;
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
    branch.initialized = 1;
    branch.root = root;
    branch.generation = generation;
    branch.simulated = simulated;
    branch.prefix = prefix;
    branch.native = native;
    branch.value_mode = mode;
}

struct LiveVectors : BranchVectors {
    long long base_words;
    long long offset(int slot) const { return base_words + BranchVectors::offset(slot); }
};
} // namespace training_battle

extern "C" __global__ void branch_live_size(int* size) { *size = sizeof(training_battle::LiveInputs); }

extern "C" __global__ void branch_live_decision(unsigned char* arena, const int* live, const int* prefixes,
    const unsigned long long* weights, unsigned* bits, int* keys, int* sources, int* targets, int* meta,
    int* allocator, float* raw, int* cat, int* legal, float* selected, int* remaining, const int* count,
    const int* mode, unsigned* slots, training_battle::LiveInputs* states, const int* roots,
    const unsigned long long* generations, const unsigned long long* stats, int capacity, int stat_width) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row >= *count) return;
    const int lane = live[row], root = roots[lane];
    const auto& b = *reinterpret_cast<const sts::BattleContext*>(packed_address(arena,lane));
    const auto* step = stats + static_cast<long long>(lane)*stat_width;
    auto& state = states[lane];
    training_battle::follow_rules(state, b, root, generations[root], step[0]-step[11], prefixes[lane], *mode);
    training_battle::prepare_row(b,row,prefixes[lane],*mode != 0,weights,bits,keys,sources,targets,
        meta,allocator,raw,cat,legal,selected,remaining,slots,capacity,training_battle::BranchActions{&state.row});
}

extern "C" __global__ void branch_live_vectors(unsigned char* arena, const int* live, const int* worlds,
    const int* prefixes, const unsigned long long* weights, const int* meta, int* allocator, const float* raw,
    const int* cat, int* legal, const int* relics, const float* counters, const float* inputs, const int* count,
    const int* mode, const unsigned* masks, float* features, long long* offsets, long long* slots, bool* present,
    long long* queries, int* blocks1, int* blocks2, int* owners, long long* starts, long long* lengths,
    int* query_map, float* scores, int* totals, training_battle::LiveInputs* states, int roots,
    int tokens, int query_capacity, int first_blocks, int second_blocks) {
    if (allocator[2] & 3) return;
    __shared__ training_battle::RowScratch scratch;
    for (int row = blockIdx.x; row < *count; row += gridDim.x) {
        const int lane = live[row], root = worlds[row] % roots, tid = threadIdx.x;
        auto& state = states[lane].row;
        const auto& b = *reinterpret_cast<const sts::BattleContext*>(packed_address(arena,lane));
        const long long base = static_cast<long long>(lane)*sizeof(training_battle::LiveInputs)/sizeof(float);
        training_battle::write_row(training_battle::Block{},scratch,b,row,prefixes[lane],*mode != 0,weights,
            meta,allocator,raw,cat,legal,relics+root*deck_input::RELIC_WIDTH,counters+root*deck_input::RELIC_WIDTH,
            inputs+lane*68,masks,features,offsets,slots,present,queries,blocks1,blocks2,owners,starts,lengths,
            query_map,scores,totals,tokens,query_capacity,first_blocks,second_blocks,
            training_battle::LiveVectors{{&state,0},base});
        __syncthreads();
        if ((meta[row*4] != 1 || *mode) && !scratch.overflow && tid < 4)
            state.valid[tid] |= masks[row*8+tid] | masks[row*8+4+tid];
        __syncthreads();
    }
}
