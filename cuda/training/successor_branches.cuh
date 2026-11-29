#pragma once
#include "training/paired_first.cuh"
#include "rollout/policy.cuh"
#include "training/branch_step.cuh"
#include "training/exit_row.h"
#include "training/student_frame.h"
#include "training/ready_pages.cuh"
#include "rollout/root_results.cuh"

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
                                   int *worldCount, sts::train::RealReceipt &choice, int *publicOrder) {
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
        input[g].bits[0] = bits[ids[0]];
        publicOrder[g * public_buttons] = ids[0];
        choice.button = ids[0];
        choice.bits = bits[ids[0]];
        return;
    }
    if (state.player.hasRelicRuntime(sts::RelicId::RUNIC_DOME)) {
        input[g].count = n;
        return;
    }
    shuffleButtons(cursors[g], ids, n);
    auto &root = input[g];
    root.count = n;
    for (int a = 0; a < n; ++a) {
        publicOrder[g * public_buttons + a] = ids[a];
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

__device__ inline void release_battle_page(sts::train::BattlePages pool, sts::BattleContext *storage,
                                          sts::train::SearchLeaf &leaf) {
    const int page=leaf.page;
    device_state::require(unsigned(page)<unsigned(pool.count));
    storage[page].~BattleContext();
    leaf.page=-1;
    successor_branches::pushRange(pool.freeHeads+page%pool.shards,pool.freeNext,page,page);
}
extern "C" __global__ void rollout_open_pages(sts::train::BattlePages pool) {
    const int page=blockIdx.x*blockDim.x+threadIdx.x;
    if(page>=pool.count)return;
    const int next=page+pool.shards;
    pool.freeNext[page]=next<pool.count ? next+1 : 0;
    if(page<pool.shards)pool.freeHeads[page]=page+1;
}

// Policy output and real transition each release their own reference.
// The last one hands all fields of this decision to the trajectory writer.
__device__ inline void release_decision(sts::train::CombatWindow window,int game,int *remaining) {
    int prior;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                 : "=r"(prior) : "l"(window.arrivals+game) : "memory");
    if (prior==0) atomicSub(remaining,1);
    else {
        device_state::require(prior==1);
        successor_branches::pushRange(window.retire,window.retireNext,game,game);
    }
}
extern "C" __global__ void rollout_open_games(sts::train::CombatWindow window,int initial) {
    *window.initialPending=window.games;
    if(initial) successor_branches::pushRange(window.open,window.openNext,0,initial-1);
}

// A leaf keeps its outstanding ticket through value inference. The last
// scored leaf transfers its ticket to the reduction for its own real game.
__device__ inline void accept_leaf_value(sts::train::ScoreWork work, int game, int task, int budget,
                                         float value, int *remaining) {
    device_state::require(isfinite(value));
    work.values[task] = value;
    int before;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                 : "=r"(before) : "l"(work.received + game) : "memory");
    device_state::require(before >= 0 && before < budget);
    if (before + 1 == budget)
        successor_branches::pushRange(work.rootHead, work.rootNext, game, game);
    else
        atomicSub(remaining, 1);
}

extern "C" __global__ void rollout_successor_layout(int *sizes) {
    sizes[0] = sizeof(successor_branches::ActionOrder);
    sizes[1] = sizeof(successor_branches::FirstAction);
    sizes[2] = sizeof(sts::BattleContext);
    sizes[3] = sizeof(sts::train::RunInventory);
    sizes[4] = sizeof(sts::train::ExitRow);
    sizes[5] = sizeof(sts::train::RoomResult);
    sizes[6] = sizeof(sts::train::RoomNotice);
    sizes[7] = sizeof(sts::train::RoomFlow);
}

// Produce the public choices once, including targets and aliased native moves.
__device__ __noinline__ unsigned search_buttons(const sts::BattleContext &b, int prefix,
                                                 deck_input::ProjectedButtons &out) {
    const auto moves = sts::search::autoregressiveActions(b, prefix & split_target::hand_mask);
    deck_input::Slots<198> mask{};
    int count;
    deck_input::project_buttons(b, moves, prefix, out.by_id, mask, count, out.sourceTargets);
    device_state::require(count > 0);
    out.count = count;
    if (count == 1)
        for (int i = 0; i < 7; ++i)
            if (mask.words[i]) return out.by_id[i * 32 + __ffs(mask.words[i]) - 1];
    out.mask = mask;
    return ~0u;
}

// A root publishes its own leaves as soon as its legal choices are ready.
// remaining counts unadmitted roots and unfinished leaves, including items
// currently owned by another lane. Empty queues alone cannot end the phase.
extern "C" __global__ void
rollout_run_first_actions(int count, const sts::rollout::Decision *cursors, sts::BattleContext *states,
                          const int *prefixes, const int *budgets, successor_branches::ActionOrder *order,
                          int *worlds, sts::BattleContext *storage, int *ownership,
                          successor_branches::FirstAction *first, int *remaining,
                          sts::train::RuleBatch runnable, int *next, int shards, int cap,
                          const sts::train::RunInventory *inventory, sts::train::ExitRow *exits, int *exitCount,
                          sts::train::SearchLeaf *progress, sts::train::SearchQueues queues,
                          sts::train::RealWork real, sts::train::ScoreWork scores,
                          deck_input::ProjectedButtons *buttons) {
    using namespace successor_branches;
    const int lane = blockIdx.x * blockDim.x + threadIdx.x;
    const int shard = lane % shards;
    const int ready = *runnable.count;
    // All resident rows have already been claimed. Index straight into them;
    // only newly admitted leaves need a lease from the physical page pool.
    for (int row = lane, fresh = 0; row < ready || fresh < 16; row += gridDim.x * blockDim.x) {
        int task = -1;
        if (row < ready) {
            task = runnable.tasks[row];
        } else {
            ++fresh;
            const int g = popTask(real.window.open, real.window.openNext);
            if (g >= 0) {
                admit(g, cursors, states, prefixes, budgets, order, worlds, real.rows[g], scores.publicOrder);
                if (!worlds[g]) {
                    pushRange(scores.policyHead, scores.policyNext, g, g);
                    continue;
                }
                const int budget = budgets[g];
                device_state::require(budget > 0 && budget <= cap);
                atomicAdd(remaining, budget);
                pushRange(queues.pages.newHeads + g % shards, next, g * cap, g * cap + budget - 1);
                atomicSub(remaining, 1);
                continue;
            }
            for (int k = 0; k < shards && task < 0; ++k) {
                auto *waiting = queues.pages.newHeads + (shard + k) % shards;
                if (!unsigned(loadEpoch(waiting))) continue;
                int page = -1;
                for (int i = 0; i < shards && page < 0; ++i)
                    page = popTask(queues.pages.freeHeads + (shard + i) % shards, queues.pages.freeNext);
                if (page < 0) return;
                task = popTask(waiting, next);
                if (task >= 0) {
                    progress[task].page = page;
                    queues.rules.tasks[page] = task;
                } else {
                    pushRange(queues.pages.freeHeads + page % shards, queues.pages.freeNext, page, page);
                }
            }
            if (task < 0) return;
        }
        const int g = task / cap, j = task % cap;
        const int page = progress[task].page;
        auto &b = storage[page];
        auto &result = first[task];
        auto &leaf = progress[task];
        bool again = true;
        if (!leaf.depth) {
            device_state::require(changeOwner(ownership + task, 0, -1));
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
        }
        int effects = 4, choices = 4;
        for (;;) {
            if (leaf.stage == 1) {
                leaf.stage = 0;
                ++leaf.depth;
                again = !deck_chain::select_source(leaf.chosen, leaf.prefix);
                if (again) {
                    ++leaf.transitions;
                    again = begin(b, deck_chain::resolve_choice(sts::search::Action(leaf.chosen), leaf.prefix));
                    leaf.prefix &= split_target::mode;
                }
            }
            while (effects && again) {
                --effects;
                again = step(b);
            }
            if (again || b.outcome != sts::Outcome::UNDECIDED || leaf.depth == 200) break;
            const unsigned forced = search_buttons(b, leaf.prefix, buttons[page]);
            if (buttons[page].count > 1) break;
            leaf.chosen = forced;
            ++leaf.forced;
            leaf.stage = 1;
            if (!--choices) break;
        }
        if (again || leaf.stage == 1)
            sts::train::publishPage(queues.rules, page);
        else if (b.outcome == sts::Outcome::UNDECIDED && leaf.depth < 200) {
            sts::train::publishPage(queues.student.pages, page);
        } else {
            leaf.outcome = int(b.outcome);
            device_state::require(changeOwner(ownership + task, -1, 1));
            if (b.outcome == sts::Outcome::PLAYER_VICTORY || b.outcome == sts::Outcome::PLAYER_ESCAPE) {
                atomicAdd(exitCount,1);
                const int index = real.window.anchorCount + task;
                sts::train::writeExit(b, inventory[g], g, task, exits[index]);
                release_battle_page(queues.pages,storage,leaf);
                pushRange(scores.exitHeads + shard, scores.exitNext, index, index);
            } else if (b.outcome == sts::Outcome::PLAYER_LOSS) {
                release_battle_page(queues.pages,storage,leaf);
                accept_leaf_value(scores, g, task, budgets[g], 0.f, remaining);
            } else {
                device_state::require(b.outcome == sts::Outcome::UNDECIDED && leaf.depth == 200);
                pushRange(scores.cutHead, scores.cutNext, task, task);
            }
        }
    }
}

extern "C" __global__ void rollout_ready_exits(sts::train::ScoreWork work, const sts::train::ExitRow *exits,
                                               int shards, sts::train::ExitRow *rows, int *size) {
    __shared__ int source, target;
    if (!threadIdx.x) {
        source = -1;
        for (int k = 0; k < shards && source < 0; ++k)
            source = successor_branches::popTask(work.exitHeads + (blockIdx.x + k) % shards, work.exitNext);
        if (source >= 0)
            target = atomicAdd(size, 1);
    }
    __syncthreads();
    if (source < 0) return;
    const auto *src = reinterpret_cast<const unsigned char *>(exits + source);
    auto *dst = reinterpret_cast<unsigned char *>(rows + target);
    for (int i = threadIdx.x; i < int(sizeof(sts::train::ExitRow)); i += blockDim.x)
        dst[i] = src[i];
}

__device__ inline void deliver_exit_value(sts::train::ScoreWork work, const int *budgets,
        const sts::train::ExitRow &row, float value, int *remaining, sts::train::RoomFlow rooms) {
    if (row.leaf < 0) {
        auto &notice = rooms.notice[row.owner];
        device_state::require(notice.anchor && !notice.ready && isfinite(value));
        notice.value = value;
        rooms.publish(row.owner);
    } else {
        accept_leaf_value(work, row.owner, row.leaf, budgets[row.owner], value, remaining);
    }
}
#include "training/exit_memo.cuh"

extern "C" __global__ void rollout_reduce_ready(sts::train::ScoreWork work, int cap, const int *budgets,
                                                const successor_branches::ActionOrder *orders, int *remaining) {
    using namespace sts::rollout;
    __shared__ int root;
    if (!threadIdx.x) root = successor_branches::popTask(work.rootHead, work.rootNext);
    __syncthreads();
    if (root < 0) return;
    const int n = orders[root].count, budget = budgets[root];
    for (int i = threadIdx.x / 32; i < min(n, budget); i += blockDim.x / 32) {
        const int visits = 1 + (budget - 1 - i) / n;
        const float mean = meanWorlds(work.values + root * cap + i, n, visits);
        if (!(threadIdx.x & 31)) {
            const int dst = root * public_buttons + work.publicOrder[root * public_buttons + i];
            work.visits[dst] = visits;
            work.means[dst] = mean;
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        // Keep a device-visible ready flag. Its positive value also records
        // the amount of unfinished packet work (including this reduction).
        const int outstanding = atomicAdd(remaining, 0);
        device_state::require(successor_branches::changeOwner(work.published + root, 0, outstanding));
        successor_branches::pushRange(work.policyHead, work.policyNext, root, root);
    }
}
