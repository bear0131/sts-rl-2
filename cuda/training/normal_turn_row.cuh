// Expand a rule's settled decision in the public button order consumed by both
// the student and its selection RNG. Special selections use the full codec.
#pragma once
#include "training/normal_turn.cuh"
#ifdef STS_POLICY_TURNS
#include "training/policy_turn.cuh"
#endif
namespace training_battle {
inline void write_normal_turn(const sts::BattleContext& battle, const NormalTurn& turn, int prefix,
        const unsigned long long* weights, unsigned* bits, int* buttons, int* meta, int* allocator,
        int* legal, float* selected, int* remaining, unsigned* slots, int capacity) {
    using sts::search::ActionType;
    const int count = turn.action_count(prefix);
    device_state::require(count > 0);
    const int start = atomicAdd(allocator, count);
    meta[0] = count;
    meta[1] = 0;
    meta[2] = start;
    meta[3] = 0;
    atomicMax(allocator + 4, count);
    if (start > capacity - count) {
        atomicOr(allocator + 2, 1);
        return;
    }

    unsigned mask[3]{}, requested = 1;
    int at = start;
    const int pending = split_target::pending(prefix);
    auto append = [&](int joint_button, unsigned action) {
        const int button = split_target::project(joint_button, prefix, action);
        device_state::require(button >= 0 && button <= 90);
        mask[button / 32] |= 1u << (button % 32);
        if (pending >= 0) requested |= 1u << (10 + button);
        else if (button) {
            requested |= 1u << split_target::source((button - 1) / 6);
            const int target = (button - 1) % 6;
            if (target < 5) requested |= 1u << (11 + target);
        }
        bits[at] = action;
        buttons[at++] = button;
    };
    if (pending < 0) append(0, sts::search::Action(ActionType::END_TURN).bits);
    unsigned groups = pending < 0 ? turn.playable() : turn.targeted() & (1u << pending);
    while (groups) {
        const int group = __ffs(groups) - 1;
        groups &= groups - 1;
        const auto type = group < 10 ? ActionType::CARD : ActionType::POTION;
        const int index = group < 10 ? group : group - 10;
        const bool targetable = (turn.targeted() >> group) & 1u;
        if (!targetable) {
            append(6 * (group + 1), sts::search::Action(type, index).bits);
        } else {
            unsigned enemies = turn.enemies;
            if (pending < 0 && (prefix & split_target::mode)) enemies &= -enemies;
            while (enemies) {
                const int target = __ffs(enemies) - 1;
                enemies &= enemies - 1;
                append(6 * group + 1 + target, sts::search::Action(type, index, target).bits);
            }
        }
    }
    device_state::require(at == start + count);
    for (int i = 0; i < 7; ++i) legal[i] = i < 3 ? int(mask[i]) : 0;
    if (count == 1) {
        meta[3] = 1;
        return;
    }
    deck_input::validate_native_turn(battle);
    if (turn.upgrade_levels > deck_input::upgrade_levels(weights)[0]) {
        atomicMax(allocator + 3, turn.upgrade_levels);
        atomicOr(allocator + 2, 66);
        return;
    }
    for (int i = 0; i < 10; ++i) selected[i] = 0;
    *remaining = 0;
    const unsigned visible = turn.visible | (pending < 0 ? 0u : 1u << 25);
    for (int i = 0; i < 4; ++i) {
        slots[i] = i ? 0 : visible;
        slots[i + 4] = i ? 0 : requested;
    }
    meta[1] = __popc(visible | requested);
    atomicMax(allocator + 3, meta[1]);
    meta[3] = 1;
}
} // namespace training_battle

extern "C" __global__ void branch_turn_decision(unsigned char* arena, const int* live,
        const int* prefixes, const unsigned long long* weights, unsigned* bits, int* buttons,
        int*, int*, int* meta, int* allocator, float* raw, int* cat, int* legal,
        float* selected, int* remaining, const int* count, const int* mode, unsigned* slots,
        int capacity) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= *count) return;
    const int lane = live[row], prefix = prefixes[lane];
    const auto& battle = *reinterpret_cast<const sts::BattleContext*>(packed_address(arena, lane));
    const auto& turn = training_battle::settled_turn(battle);
    if (!*mode && turn.upgrade_levels) {
        training_battle::write_normal_turn(battle, turn, prefix, weights, bits, buttons, meta + row * 4,
                allocator, legal + row * 198, selected + row * 10, remaining + row,
                slots + row * 8, capacity);
    } else {
        training_battle::prepare_row<true>(battle, row, prefix, *mode != 0, weights,
                bits, buttons, nullptr, nullptr, meta, allocator, raw, cat, legal,
                selected, remaining, slots, capacity);
    }
}

#ifdef STS_POLICY_TURNS
namespace training_battle {
struct PolicySources {
    static constexpr bool active = true, indexed = false;
    const PolicyTurn& turn;
    bool normal;
    int pending;

    bool owns(int slot) const {
        return normal && ((slot >= 1 && slot <= 10) || (slot >= 16 && slot <= 20) ||
                          (slot == 25 && pending >= 0));
    }
    template<class Scalars, class Categories>
    float channel(const sts::BattleContext&, const unsigned long long* w, Scalars, Categories,
                  const float*, const int*, const float*, int prefix, int slot, int dim) const {
        const int source = slot == 25 ? split_target::source(pending) : slot;
        const int role = slot == 25 ? 9 : source <= 10 ? 1 : 3;
        const float value = deck_input::roles(w)[role*64+dim];
        if (source <= 10) {
            const PolicyCard c = turn.hand[source-1];
            return deck_input::hand_input(w,value,deck_input::card(w)[c.id],c.upgrade,
                float(c.upgrade)/deck_input::UPGRADE_SCALE,deck_input::scaled_cost(c.cost),
                (prefix>>(source-1))&1,dim);
        }
        const int id = deck_input::potion(w)[turn.potions[source-16]];
        return value+deck_input::potion_token(w)[id*64+dim];
    }
};
}

extern "C" __global__ void branch_policy_vectors(unsigned char* arena, const int* live, const int* worlds,
        const int* prefixes, const unsigned long long* weights, const int* meta, int* allocator,
        const float* raw, const int* cat, int* legal, const int* relics, const float* counters,
        const float* inputs, const int* count, const int* mode, const unsigned* masks, float* features,
        long long* symbols, long long* slots, bool* present, long long* queries, int* blocks1, int* blocks2,
        int* owners, long long* starts, long long* lengths, int* query_map, float* scores, int* totals,
        int roots, int tokens, int query_capacity, int first_blocks, int second_blocks) {
    if (allocator[2] & 3) return;
    __shared__ training_battle::RowScratch scratch;
    for (int row = blockIdx.x; row < *count; row += gridDim.x) {
        const int lane = live[row], root = worlds[row] % roots, prefix = prefixes[lane];
        const auto& b = *reinterpret_cast<const sts::BattleContext*>(packed_address(arena,lane));
        const auto& turn = training_battle::policy_turn(b);
        training_battle::PolicySources sources{turn,!*mode && turn.normal.upgrade_levels != 0,
                                               split_target::pending(prefix)};
        training_battle::write_row(training_battle::Block{},scratch,b,row,prefix,*mode!=0,weights,
            meta,allocator,raw,cat,legal,relics+root*deck_input::RELIC_WIDTH,counters+root*deck_input::RELIC_WIDTH,
            inputs+lane*68,masks,features,symbols,slots,present,queries,blocks1,blocks2,owners,starts,lengths,
            query_map,scores,totals,tokens,query_capacity,first_blocks,second_blocks,sources);
        __syncthreads();
    }
}
#endif
