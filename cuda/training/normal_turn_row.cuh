// Expand a rule's settled decision in the public button order consumed by both
// the student and its selection RNG. Special selections use the full codec.
#pragma once
#include "training/normal_turn.cuh"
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
