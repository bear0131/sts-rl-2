#pragma once
#include "training/paired_first.cuh"
#include "rollout/policy.cuh"
#include "training/branch_step.cuh"
#include "training/exit_row.h"
#include "training/student_frame.h"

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
__device__ __noinline__ void admit(int g, const Decision *cursors, sts::BattleContext *states,
                                   const int *prefixes, const int *budgets, ActionOrder *input,
                                   int *worldCount, sts::train::RealReceipt &choice) {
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
    device_state::require(n > 0);
    if (n == 1) {
        input[g].count = 1;
        choice.button = ids[0];
        choice.bits = bits[ids[0]];
        return;
    }
    shuffleButtons(cursors[g], ids, n);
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
}

__device__ inline U64 worldSeed(Decision cursor, int world) {
    const auto w = randomBlock(cursor, Draw::PairedWorld, world, 0);
    return join(w.x, w.y) >> 1;
}

// Return from world construction before entering a rule handler. These call
// frames contain unrelated large temporaries and must not nest on the GPU.
__device__ __noinline__ void prepare(sts::BattleContext *dest, const sts::BattleContext &state, int j,
                                     const ActionOrder &order, Decision cursor, int prefix,
                                     FirstAction &result) {
    auto &battle = *new (dest) sts::BattleContext(state);
    sts::search::noslRedeterminize(battle, worldSeed(cursor, j / order.count));
    unsigned bits = order.bits[j % order.count];
    if ((bits >> 29) == 7)
        device_state::require(prefix == split_target::mode && (bits & 0xffff) < 15);
    else if ((bits >> 29) >= 5)
        device_state::require(sts::search::validAutoregressiveAction(sts::search::Action(bits), battle,
                                                                     prefix & split_target::hand_mask));
    else
        bits = battle_actions::resolve(battle, bits, order.semantic[j % order.count]);
    const bool moved = !deck_chain::select_source(bits, prefix);
    result = {bits, prefix, int(moved)};
}
} // namespace successor_branches

extern "C" __global__ void rollout_successor_layout(int *sizes) {
    sizes[0] = sizeof(successor_branches::ActionOrder);
    sizes[1] = sizeof(successor_branches::FirstAction);
    sizes[2] = sizeof(sts::BattleContext);
    sizes[3] = sizeof(sts::train::RunInventory);
    sizes[4] = sizeof(sts::train::ExitRow);
}

// A root publishes its own leaves as soon as its legal choices are ready.
// remaining counts unadmitted roots and unfinished leaves, including items
// currently owned by another lane. Empty queues alone cannot end the phase.
extern "C" __global__ void
rollout_run_first_actions(int count, const sts::rollout::Decision *cursors, sts::BattleContext *states,
                          const int *prefixes, const int *budgets, successor_branches::ActionOrder *order,
                          int *worlds, sts::BattleContext *storage, int *ownership,
                          successor_branches::FirstAction *first, int *nextRoot, int *remaining,
                          unsigned long long *heads, int *next, int shards, int cap,
                          const sts::train::RunInventory *inventory, sts::train::ExitRow *exits, int *exitCount,
                          sts::train::SearchLeaf *progress, sts::train::SearchQueues queues,
                          sts::train::RealWork real) {
    using namespace successor_branches;
    const int shard = blockIdx.x % shards;
    // Return idle workers to the SM. A subsequent bounded launch handles
    // newly returned inference work. Never spin on a model using this GPU.
    for (int dispatch = 0; dispatch < 16; ++dispatch) {
        if (atomicAdd(nextRoot, 0) < count) {
            const int g = atomicAdd(nextRoot, 1);
            if (g < count) {
                admit(g, cursors, states, prefixes, budgets, order, worlds, real.rows[g]);
                if (order[g].count == 1) {
                    // Transfer the root's outstanding ticket to the real rule worker.
                    pushRange(real.head, real.next, g, g);
                    continue;
                }
                if (worlds[g]) {
                    const int budget = budgets[g];
                    device_state::require(budget > 0 && budget <= cap);
                    atomicAdd(remaining, budget);
                    pushRange(heads + g % shards, next, g * cap, g * cap + budget - 1);
                }
                atomicSub(remaining, 1);
                continue;
            }
        }

        int task = -1;
        for (int offset = 0; offset < shards && task < 0; ++offset)
            task = popTask(heads + (shard + offset) % shards, next);
        if (task < 0)
            return;
        const int g = task / cap, j = task % cap;
        const int page = (2 * g + int(cursors[g].ordinal & 1)) * cap + j;
        auto &b = storage[page];
        auto &result = first[task];
        auto &leaf = progress[task];
        bool again = true;
        if (!leaf.depth) {
            device_state::require(changeOwner(ownership + page, 0, -1));
            prepare(&b, states[g], j, order[g], cursors[g], prefixes[g], result);
            U64 world[5];
            writeWorld(cursors[g], j / order[g].count, world);
            for (int k = 0; k < 4; ++k) leaf.rng[k] = world[k + 1];
            leaf.depth = 1;
            leaf.transitions = result.moved;
            again = result.moved;
            if (again) {
                const auto action =
                    deck_chain::resolve_choice(sts::search::Action(result.executed), result.prefix);
                again = begin(b, action);
                result.prefix &= split_target::mode;
            }
            leaf.prefix = result.prefix;
        } else if (leaf.stage == 1) {
            leaf.stage = 0;
            ++leaf.depth;
            again = !deck_chain::select_source(leaf.chosen, leaf.prefix);
            if (again) {
                ++leaf.transitions;
                again = begin(b, deck_chain::resolve_choice(sts::search::Action(leaf.chosen), leaf.prefix));
                leaf.prefix &= split_target::mode;
            }
        }
        for (int n = 0; n < 4 && again; ++n)
            again = step(b);
        if (again)
            pushRange(heads + shard, next, task, task);
        else if (b.outcome == sts::Outcome::UNDECIDED && leaf.depth < 200) {
            pushRange(queues.student + shard, queues.studentNext, task, task);
        } else {
            leaf.outcome = int(b.outcome);
            if (b.outcome == sts::Outcome::PLAYER_VICTORY || b.outcome == sts::Outcome::PLAYER_ESCAPE)
                sts::train::writeExit(b, inventory[g], g, task, exits[atomicAdd(exitCount,1)]);
            device_state::require(changeOwner(ownership + page, -1, 1));
            atomicSub(remaining, 1);
        }
    }
}
