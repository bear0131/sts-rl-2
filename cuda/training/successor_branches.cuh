#pragma once
#include "training/paired_first.cuh"
#include "rollout/policy.cuh"
#include "training/branch_step.cuh"
#include "training/exit_row.h"
#include "training/leaf_exit.cuh"
#include "training/student_frame.h"
#include "training/effect_refill.cuh"
#include "training/normal_projection.h"
#include "training/selection_projection.h"
#include "rollout/root_results.cuh"

namespace successor_branches {
using namespace sts::rollout;
struct ActionOrder {
    int count;
    unsigned bits[public_buttons];
    U64 semantic[public_buttons];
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
__device__ __noinline__ unsigned prepare(sts::BattleContext *dest, const sts::BattleContext &state, int j,
                                         const ActionOrder &order, Decision cursor, int prefix) {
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
    return bits;
}
} // namespace successor_branches

__device__ inline void release_battle_page(sts::train::BattlePages pool, sts::BattleContext *storage,
                                          sts::train::SearchLeaf &leaf) {
    const int page=leaf.page;
    device_state::require(unsigned(page)<unsigned(pool.count));
    storage[page].~BattleContext();
    leaf.page=-1;
    sts::train::publishBits(pool.freeWords + page / 32, 1u << (page % 32));
}
extern "C" __global__ void rollout_open_pages(sts::train::BattlePages pool) {
    const int word = blockIdx.x * blockDim.x + threadIdx.x;
    const int left = pool.count - 32 * word;
    if (left > 0) pool.freeWords[word] = left >= 32 ? ~0u : (1u << left) - 1;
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
    sizes[1] = sizeof(int);
    sizes[2] = sizeof(sts::BattleContext);
    sizes[3] = sizeof(sts::train::RunInventory);
    sizes[4] = sizeof(sts::train::ExitRow);
    sizes[5] = sizeof(sts::train::RoomResult);
    sizes[6] = sizeof(sts::train::RoomNotice);
    sizes[7] = sizeof(sts::train::RoomFlow);
}

// The root keeps its outstanding ticket until its leaves or policy have taken ownership.
extern "C" __global__ void rollout_open_search_roots(const sts::rollout::Decision *cursors,
        sts::BattleContext *states, const int *prefixes, const int *budgets,
        successor_branches::ActionOrder *order, int *worlds, int cap, int *remaining,
        sts::train::BattlePages pool, sts::train::RealWork real, sts::train::ScoreWork scores) {
    using namespace successor_branches;
    const int g = popTask(real.window.open, real.window.openNext);
    if (g < 0) return;
    admit(g, cursors, states, prefixes, budgets, order, worlds, real.rows[g], scores.publicOrder);
    if (!worlds[g]) {
        pushRange(scores.policyHead, scores.policyNext, g, g);
        return;
    }
    const int budget = budgets[g];
    device_state::require(budget > 0 && budget <= cap);
    atomicAdd(remaining, budget);
    sts::train::publishWorlds(pool, g, budget);
    atomicSub(remaining, 1);
}

// Only the first visit to a leaf constructs a battle and redeterminizes its world.
extern "C" __global__ void rollout_seed_worlds(const sts::rollout::Decision *cursors,
        const sts::BattleContext *states, const int *prefixes, const successor_branches::ActionOrder *order,
        int cap, sts::BattleContext *storage, int *ownership, sts::train::SearchLeaf *progress,
        sts::train::SearchQueues queues) {
    using namespace successor_branches;
    const auto pool = queues.pages;
    const int page = blockIdx.x * blockDim.x + threadIdx.x;
    const int task = sts::train::assignWorld(pool, page, cap);
    if (task < 0) return;
    const int g = task / cap, j = task % cap;
    auto &leaf = progress[task];
    device_state::require(!leaf.depth && changeOwner(ownership + task, 0, -1));
    leaf.page = page;
    queues.rules.tasks[page] = task;
    leaf.prefix = prefixes[g];
    leaf.chosen = prepare(storage + page, states[g], j, order[g], cursors[g], leaf.prefix);
    U64 world[5];
    writeWorld(cursors[g], j / order[g].count, world);
    for (int i = 0; i < 4; ++i) leaf.rng[i] = world[i + 1];
    sts::train::publishPage(queues.rules, page);
}

__device__ inline void publishSettledDecision(sts::train::SearchQueues queues,
        const sts::train::SearchLeaf &leaf, const sts::BattleContext &battle) {
    const bool needsButtons = leaf.depth < 200 && battle.outcome == sts::Outcome::UNDECIDED;
    publishPage(needsButtons ? queues.normal : queues.decisions, leaf.page);
}
// Every selected button, including the first button of a new world, enters here once.
// Complex cards retain their enqueued item. Only their outstanding effects transfer.
extern "C" __global__ void rollout_start_search_actions(sts::train::RuleBatch batch,
        sts::BattleContext *storage, sts::train::SearchLeaf *progress, int *firstMoves,
        sts::train::SearchQueues queues) {
    using namespace successor_branches;
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= *batch.count) return;
    const int task = batch.tasks[row];
    auto &leaf = progress[task];
    const bool moved = !deck_chain::select_source(leaf.chosen, leaf.prefix);
    if (!leaf.depth) firstMoves[task] = moved;
    ++leaf.depth;
    auto &battle = storage[leaf.page];
    if (!moved) {
        publishSettledDecision(queues, leaf, battle);
        return;
    }
    ++leaf.transitions;
    const auto native = deck_chain::resolve_choice(sts::search::Action(leaf.chosen), leaf.prefix);
    leaf.prefix &= split_target::mode;
    if (native.getActionType() == sts::search::ActionType::CARD) {
        enqueuePlayerCard(battle, native);
        if (battle.tryPlainPlayerCard()) {
            publishSettledDecision(queues, leaf, battle);
            return;
        }
        leaf.beginEffect = false;
    } else {
        leaf.chosen = native.bits;
        leaf.beginEffect = true;
    }
    publishPage(queues.effects, leaf.page);
}

extern "C" __global__ void rollout_continue_effects(sts::train::RuleBatch batch,
        sts::BattleContext *storage, sts::train::SearchLeaf *progress, sts::train::SearchQueues queues) {
    using namespace successor_branches;
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    int task = row < *batch.count ? batch.tasks[row] : -1;
    const unsigned tiles = (queues.effects.count + 1023u) / 1024u;
    unsigned tile = ((row / 32) % tiles) * 32;
    for (;;) {
        task = sts::train::refillEffect(queues.effects, tile, task);
        if (!__any_sync(0xffffffffu, task >= 0)) return;
        if (task >= 0) {
            auto &leaf = progress[task];
            auto &battle = storage[leaf.page];
            bool pending = true;
            if (leaf.beginEffect) {
                leaf.beginEffect = false;
                pending = begin(battle, sts::search::Action(leaf.chosen));
            }
            for (int i = 0; i < 4 && pending; ++i) pending = step(battle);
            if (!pending) {
                publishSettledDecision(queues, leaf, battle);
                task = -1;
            }
        }
    }
}

// One warp owns one settled hand. Lanes enumerate card and potion sources in
// parallel and ballot directly into the mask consumed by the student.
extern "C" __global__ void rollout_normal_search_decisions(sts::train::RuleBatch batch,
        const sts::BattleContext *storage, sts::train::SearchLeaf *progress,
        deck_input::ProjectedButtons *buttons, sts::train::SearchQueues queues) {
    const unsigned lane = threadIdx.x & 31, first = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned count = *batch.count;
    for (unsigned row = first; row < count; row += gridDim.x * (blockDim.x / 32)) {
        auto &leaf = progress[batch.tasks[row]];
        const int page = leaf.page, prefix = leaf.prefix, pending = split_target::pending(prefix);
        const auto &battle = storage[page];
        auto &out = buttons[page];
        if (battle.inputState == sts::InputState::CARD_SELECT) {
            if (!lane) {
                sts::train::projectSelection(battle, prefix, out);
                if (out.count == 1) {
                    for (int word = 0; word < 7; ++word) {
                        if (!out.mask.words[word]) continue;
                        leaf.chosen = out.by_id[32 * word + __ffs(out.mask.words[word]) - 1];
                        break;
                    }
                    ++leaf.forced;
                    publishPage(queues.rules, page);
                } else {
                    leaf.selectionScreen = true;
                    publishPage(queues.student.pages, page);
                }
            }
            continue;
        }
        device_state::require(battle.inputState == sts::InputState::PLAYER_NORMAL);
        device_state::require(!(prefix & split_target::hand_mask) && unsigned(battle.monsters.monsterCount) <= 5
                              && unsigned(battle.potionCapacity) <= 5 && unsigned(battle.cards.cardsInHand) <= 10);
        const unsigned enemies = __ballot_sync(~0u, lane < unsigned(battle.monsters.monsterCount)
                                                    && battle.monsters.arr[lane].isTargetable());
        const unsigned group = lane < 15 ? sts::train::normalGroup(battle, lane, enemies, prefix, out) : 0;
        if (!lane && pending < 0) out.by_id[0] = sts::search::Action(sts::search::ActionType::END_TURN).bits;
        const int n = int(pending < 0) + __reduce_add_sync(~0u, __popc(group));
        for (int word = 0; word < 3; ++word) {
            const int id = 32 * word + lane;
            const int owner = pending >= 0 ? pending : (id ? (id - 1) / 6 : 0);
            const unsigned choices = __shfl_sync(~0u, group, owner);
            const bool legal = !id ? pending < 0 :
                id <= (pending >= 0 ? 5 : 90) && (choices & (1u << ((id - 1) % 6)));
            const unsigned bits = __ballot_sync(~0u, legal);
            if (lane == unsigned(word)) out.mask.words[word] = bits;
        }
        if (lane >= 3 && lane < 7) out.mask.words[lane] = 0;
        __syncwarp();
        if (!lane) {
            device_state::require(n > 0);
            out.count = n;
            if (n == 1) {
                // End Turn is always available until a target is pending.
                leaf.chosen = out.by_id[__ffs(out.mask.words[0]) - 1];
                ++leaf.forced;
                publishPage(queues.rules, page);
            } else {
                leaf.selectionScreen = false;
                publishPage(queues.student.pages, page);
            }
        }
    }
}

// Only terminal and depth-cutoff leaves enter this kernel. No policy inputs
// are read or written after the last transition. Keep the module ABI stable.
extern "C" __global__ void rollout_search_decisions(sts::train::RuleBatch batch,
        sts::BattleContext *storage, sts::train::SearchLeaf *progress, int *ownership,
        deck_input::ProjectedButtons *, const sts::train::RunInventory *inventory,
        sts::train::ExitRow *exits, int *exitCount, int anchorCount, int cap, const int *budgets,
        int *remaining, sts::train::SearchQueues queues, sts::train::ScoreWork scores) {
    using namespace successor_branches;
    const int lane = threadIdx.x & 31;
    const unsigned first = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const unsigned n = *batch.count;
    for (unsigned row = first; row < n; row += gridDim.x * (blockDim.x / 32)) {
        const int task = batch.tasks[row], g = task / cap;
        auto &leaf = progress[task];
        const auto &battle = storage[leaf.page];
        const auto outcome = battle.outcome;
        const bool exit = outcome == sts::Outcome::PLAYER_VICTORY || outcome == sts::Outcome::PLAYER_ESCAPE;
        const int index = anchorCount + task;
        if (exit) sts::train::writeLeafExit(battle, inventory[g], g, task, exits[index], lane);
        __syncwarp(); // All readers have finished with the page before its owner releases it.
        if (!lane) {
            leaf.outcome = int(outcome);
            device_state::require(changeOwner(ownership + task, -1, 1));
            if (exit) {
                atomicAdd(exitCount, 1);
                release_battle_page(queues.pages, storage, leaf);
                pushRange(scores.exitHeads + task % queues.shards, scores.exitNext, index, index);
            } else if (outcome == sts::Outcome::PLAYER_LOSS) {
                release_battle_page(queues.pages, storage, leaf);
                accept_leaf_value(scores, g, task, budgets[g], 0.f, remaining);
            } else {
                device_state::require(outcome == sts::Outcome::UNDECIDED && leaf.depth == 200);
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
