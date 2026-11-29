#pragma once
#include "training/paired_first.cuh"
#include "rollout/policy.cuh"
#include "training/branch_step.cuh"

namespace successor_branches {
using namespace sts::rollout;
struct ActionOrder {
    int count;
    unsigned bits[public_buttons];
    U64 semantic[public_buttons];
};
struct FirstAction {
    unsigned executed;
    int prefix;
    int moved;
};
struct LaneOrder {
    __device__ void operator()(Decision decision, int, int *ids, int n) const {
        shuffleButtons(decision, ids, n);
    }
};
struct LaneSeeds {
    const Decision *cursors;
    __device__ U64 operator()(int game, int world, int) const {
        const auto w = randomBlock(cursors[game], Draw::PairedWorld, world, 0);
        return join(w.x, w.y) >> 1;
    }
};

template <class Order>
__device__ void admit(const ReadyPolicy *jobs, const int *count, const Decision *cursors,
                      sts::BattleContext *states, const int *prefixes, const int *budgets, ActionOrder *input,
                      int *worldCount, U64 *owner, Order order) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= *count)
        return;
    const int g = jobs[row].game;
    device_state::require(!owner[g] && !worldCount[g]);
    auto &state = states[g];
    if (state.outcome != sts::Outcome::UNDECIDED)
        return;
    unsigned bits[public_buttons];
    for (int i = 0; i < public_buttons; ++i)
        bits[i] = ~0u;
    const int prefix = prefixes[g];
    {
        const auto legal = sts::search::autoregressiveActions(state, prefix & split_target::hand_mask);
        for (const auto &action : legal) {
            unsigned native = action.bits;
            int id = sts::search::jointActionId(action, state) - sts::search::kJointEnd;
            id = split_target::project(id, prefix, native);
            if (id >= 0) {
                device_state::require(id < public_buttons);
                bits[id] = native;
            }
        }
    }
    int ids[public_buttons], n = 0;
    for (int i = 0; i < public_buttons; ++i)
        if (bits[i] != ~0u)
            ids[n++] = i;
    if (n < 2)
        return;
    order(cursors[g], g, ids, n);
    auto &root = input[g];
    root.count = n;
    for (int a = 0; a < n; ++a) {
        root.bits[a] = bits[ids[a]];
        root.semantic[a] = 0;
    }
    for (const auto &action : device_state::legal_actions(state)) {
        for (int a = 0; a < n; ++a)
            if (root.bits[a] == action.bits)
                root.semantic[a] =
                    mirror_semantics::publicActionKey<mirror_semantics::StrongPublicHash>(state, action);
    }
    device_state::require(budgets[g] > 0);
    worldCount[g] = (budgets[g] + n - 1) / n;
    owner[g] = cursors[g].ordinal + 1;
}

// Each block works on a single game. An isolated boss root can use the whole
// grid, and ready games share blocks as the packet grows. Neither the search
// arena's slot numbers nor the current step's other roots enter this mapping.
template <class Seeds>
__device__ void play(const ReadyPolicy *jobs, const int *count, const Decision *cursors,
                     const sts::BattleContext *states, const int *prefixes, const int *budgets,
                     const ActionOrder *input, const int *worldCount, const U64 *owner, const U64 *pages,
                     int *ownership, FirstAction *first, int cap, Seeds seeds) {
    const int rows = *count;
    if (!rows)
        return;
    const int groups = min(rows, int(gridDim.x)), group = blockIdx.x % groups;
    const int blocks = 1 + (int(gridDim.x) - 1 - group) / groups;
    for (int row = group; row < rows; row += groups) {
        const int g = jobs[row].game;
        if (!worldCount[g])
            continue;
        const U64 ordinal = cursors[g].ordinal;
        const int budget = budgets[g], n = input[g].count;
        device_state::require(owner[g] == ordinal + 1 && budget <= cap && pages[g]);
        const int bank = ordinal & 1;
        auto *base = reinterpret_cast<sts::BattleContext *>(pages[g]) + bank * cap;
        for (int j = (blockIdx.x / groups) * blockDim.x + threadIdx.x; j < budget; j += blocks * blockDim.x) {
            const int lease = (2 * g + bank) * cap + j;
            device_state::require(changeOwner(ownership + lease, 0, -1));
            auto &battle = *new (base + j) sts::BattleContext(states[g]);
            sts::search::noslRedeterminize(battle, seeds(g, j / n, worldCount[g]));
            unsigned bits = input[g].bits[j % n];
            int prefix = prefixes[g];
            if ((bits >> 29) == 7)
                device_state::require(prefix == split_target::mode && (bits & 0xffff) < 15);
            else if ((bits >> 29) >= 5)
                device_state::require(sts::search::validAutoregressiveAction(sts::search::Action(bits), battle,
                                                                             prefix & split_target::hand_mask));
            else
                bits = battle_actions::resolve(battle, bits, input[g].semantic[j % n]);
            const bool moved = !deck_chain::select_source(bits, prefix);
            first[g * cap + j] = {bits, prefix, int(moved)};
            if (!moved)
                device_state::require(changeOwner(ownership + lease, -1, 1));
        }
    }
}
} // namespace successor_branches

extern "C" __global__ void rollout_successor_layout(int *sizes) {
    sizes[0] = sizeof(successor_branches::ActionOrder);
    sizes[1] = sizeof(successor_branches::FirstAction);
    sizes[2] = sizeof(sts::BattleContext);
}
extern "C" __global__ void rollout_admit_first_actions(const sts::rollout::ReadyPolicy *jobs, const int *count,
                                                       const sts::rollout::Decision *cursors,
                                                       sts::BattleContext *states, const int *prefixes,
                                                       const int *budgets,
                                                       successor_branches::ActionOrder *input, int *worlds,
                                                       unsigned long long *owner) {
    successor_branches::admit(jobs, count, cursors, states, prefixes, budgets, input, worlds, owner,
                              successor_branches::LaneOrder{});
}
extern "C" __global__ void rollout_prepare_first_actions(
    const sts::rollout::ReadyPolicy *jobs, const int *count, const sts::rollout::Decision *cursors,
    const sts::BattleContext *states, const int *prefixes, const int *budgets,
    const successor_branches::ActionOrder *input, const int *worlds, const unsigned long long *owner,
    const unsigned long long *pages, int *ownership, successor_branches::FirstAction *first, int cap) {
    successor_branches::play(jobs, count, cursors, states, prefixes, budgets, input, worlds, owner, pages,
                             ownership, first, cap, successor_branches::LaneSeeds{cursors});
}

// Spend a bounded quantum on each ready branch and return long continuations
// to the device list. A worker that cannot find an item may retire. Any
// worker that can create more work keeps running after publication.
extern "C" __global__ void
rollout_advance_first_actions(const sts::rollout::ReadyPolicy *jobs, const int *count,
                              const sts::rollout::Decision *cursors, const int *budgets, const int *worlds,
                              const unsigned long long *pages, int *ownership,
                              successor_branches::FirstAction *first, int *fresh, unsigned long long *heads,
                              int *next, int shards, int cap) {
    using namespace successor_branches;
    const int total = *count * cap;
    const int shard = blockIdx.x % shards;
    for (;;) {
        int task = -1;
        bool initial = false;
        if (atomicAdd(fresh, 0) < total) {
            task = atomicAdd(fresh, 1);
            initial = task < total;
        }
        if (!initial) {
            for (int offset = 0; offset < shards; ++offset) {
                task = popTask(heads + (shard + offset) % shards, next);
                if (task >= 0)
                    break;
            }
            if (task < 0)
                return;
        }
        const int g = jobs[task / cap].game, j = task % cap;
        if (!worlds[g] || j >= budgets[g])
            continue;
        auto &result = first[g * cap + j];
        if (!result.moved)
            continue;
        const int bank = cursors[g].ordinal & 1;
        auto &b = *(reinterpret_cast<sts::BattleContext *>(pages[g]) + bank * cap + j);
        bool again = true;
        if (initial) {
            const auto action = deck_chain::resolve_choice(sts::search::Action(result.executed), result.prefix);
            again = begin(b, action);
            result.prefix &= split_target::mode;
        }
        for (int n = 0; n < 4 && again; ++n)
            again = step(b);
        if (again)
            pushTask(heads + shard, next, task);
        else
            device_state::require(changeOwner(ownership + (2 * g + bank) * cap + j, -1, 1));
    }
}
