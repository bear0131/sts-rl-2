#pragma once
#include "training/paired_battle.h"
#include "rollout/policy.cuh"
#include "training/branch_step.cuh"
#include "training/exit_row.h"
#include "training/student_frame.h"
#include "training/ready_pages.cuh"
#include "training/normal_projection.h"
#include "rollout/root_results.cuh"

namespace successor_branches {
using namespace sts::rollout;
struct ActionOrder {
    int count, budget;
    training_battle::HiddenWorlds hidden;
    unsigned bits[public_buttons];
    U64 *drawKeys;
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
    }
    // Only draw-pile prompts reference a collection reordered by the deal.
    // All hand, target, potion, discard, exhaust and prefix handles were
    // already admitted on this same public root.
    root.drawKeys = nullptr;
    if (state.inputState == sts::InputState::CARD_SELECT &&
        mirror_semantics::cardSelectionCollection(state.cardSelectInfo.cardSelectTask) ==
            int(mirror_semantics::ActionCardCollection::DRAW)) {
        const int nCards = int(state.cards.drawPile.size());
        root.drawKeys = new U64[nCards];
        device_state::require(root.drawKeys != nullptr);
        for (int i = 0; i < nCards; ++i) {
            const sts::search::Action pick(sts::search::ActionType::SINGLE_CARD_SELECT, i);
            root.drawKeys[i] = mirror_semantics::publicActionKey<mirror_semantics::StrongPublicHash>(state, pick);
        }
    }
    device_state::require(budgets[g] > 0);
    worldCount[g] = (budgets[g] + n - 1) / n;
}

// Construct the mutable page from the immutable root and its paired world.
__device__ __noinline__ unsigned prepare(sts::BattleContext *dest, const sts::BattleContext &state, int j,
                                         const ActionOrder &order, U64 *policy) {
    auto &battle = *new (dest) sts::BattleContext(state);
    const int world = j / order.count;
    order.hidden.deal(battle, state, world, policy);
    const unsigned bits = order.bits[j % order.count];
    if (!order.drawKeys) {
        if (state.inputState == sts::InputState::PLAYER_NORMAL && (bits >> 29) < 5 &&
            state.player.cardsPlayedThisTurn >= device_state::TURN_CARD_LIMIT)
            device_state::require(sts::search::Action(bits).getActionType() == sts::search::ActionType::END_TURN);
        return bits;
    }
    const sts::search::Action selected(bits);
    device_state::require(selected.getActionType() == sts::search::ActionType::SINGLE_CARD_SELECT);
    const int index = order.hidden.drawHandle(world, selected.getSelectIdx(), order.drawKeys);
    return sts::search::Action(sts::search::ActionType::SINGLE_CARD_SELECT, index).bits;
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
    order[g].budget = budget;
    sts::train::publishWorlds(pool, g, sts::train::prepareWorlds);
    atomicSub(remaining, 1);
}

// One warp can prepare a root independently of free battle pages. Siblings
// materialize from the read-only table in any order, across both rule streams.
extern "C" __global__ void rollout_seed_worlds(const sts::rollout::Decision *cursors,
        const sts::BattleContext *states, const int *prefixes, successor_branches::ActionOrder *order,
        int cap, sts::BattleContext *storage, int *ownership, sts::train::SearchLeaf *progress,
        sts::train::SearchQueues queues) {
    using namespace successor_branches;
    const auto pool = queues.pages;
    const int page = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = threadIdx.x & 31;
    for (int g = page / 32; g < pool.games; g += (gridDim.x * blockDim.x) / 32) {
        const int claimed = !lane && sts::train::takePreparation(pool.unseeded + g);
        if (!__shfl_sync(~0u, claimed, 0)) continue;
        auto &root = order[g];
        const int count = 1 + (root.budget - 1) / root.count;
        if (!lane) root.hidden.open(states[g].cards.drawPile, count);
        __syncwarp();
        for (int w = lane; w < count; w += 32) root.hidden.generate(cursors[g], w);
        __syncwarp();
        if (!lane) sts::train::publishWorlds(pool, g, root.budget);
    }
    const int task = sts::train::assignWorld(pool, page, cap);
    if (task < 0) return;
    const int g = task / cap, j = task % cap;
    auto &leaf = progress[task];
    device_state::require(!leaf.depth && changeOwner(ownership + task, 0, -1));
    leaf.page = page;
    queues.rules.tasks[page] = task;
    leaf.prefix = prefixes[g];
    leaf.chosen = prepare(storage + page, states[g], j, order[g], leaf.rng);
    sts::train::publishPage(queues.rules, page);
}

__device__ inline void publishSettledDecision(sts::train::SearchQueues queues,
        const sts::train::SearchLeaf &leaf, const sts::BattleContext &battle) {
    const bool normal = leaf.depth < 200 && battle.outcome == sts::Outcome::UNDECIDED
                        && battle.inputState == sts::InputState::PLAYER_NORMAL;
    publishPage(normal ? queues.normal : queues.decisions, leaf.page);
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
    if (row >= *batch.count) return;
    auto &leaf = progress[batch.tasks[row]];
    auto &battle = storage[leaf.page];
    bool pending = true;
    if (leaf.beginEffect) {
        leaf.beginEffect = false;
        pending = begin(battle, sts::search::Action(leaf.chosen));
    }
    for (int i = 0; i < 4 && pending; ++i) pending = step(battle);
    if (pending) publishPage(queues.effects, leaf.page);
    else publishSettledDecision(queues, leaf, battle);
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

// Enumeration and terminal capture operate on settled states. Neither the common
// card kernel nor the effect worker carries the legal-action enumerator's frame.
extern "C" __global__ void rollout_search_decisions(sts::train::RuleBatch batch,
        sts::BattleContext *storage, sts::train::SearchLeaf *progress, int *ownership,
        deck_input::ProjectedButtons *buttons, const sts::train::RunInventory *inventory,
        sts::train::ExitRow *exits, int *exitCount, int anchorCount, int cap, const int *budgets,
        int *remaining, sts::train::SearchQueues queues, sts::train::ScoreWork scores) {
    using namespace successor_branches;
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= *batch.count) return;
    const int task = batch.tasks[row], g = task / cap;
    auto &leaf = progress[task];
    const int page = leaf.page;
    auto &battle = storage[page];
    if (battle.outcome == sts::Outcome::UNDECIDED && leaf.depth < 200) {
        const unsigned forced = search_buttons(battle, leaf.prefix, buttons[page]);
        if (buttons[page].count == 1) {
            leaf.chosen = forced;
            ++leaf.forced;
            publishPage(queues.rules, page);
        } else {
            leaf.selectionScreen = true;
            publishPage(queues.student.pages, page);
        }
        return;
    }
    leaf.outcome = int(battle.outcome);
    device_state::require(changeOwner(ownership + task, -1, 1));
    if (battle.outcome == sts::Outcome::PLAYER_VICTORY || battle.outcome == sts::Outcome::PLAYER_ESCAPE) {
        atomicAdd(exitCount, 1);
        const int index = anchorCount + task;
        sts::train::writeExit(battle, inventory[g], g, task, exits[index]);
        release_battle_page(queues.pages, storage, leaf);
        pushRange(scores.exitHeads + task % queues.shards, scores.exitNext, index, index);
    } else if (battle.outcome == sts::Outcome::PLAYER_LOSS) {
        release_battle_page(queues.pages, storage, leaf);
        accept_leaf_value(scores, g, task, budgets[g], 0.f, remaining);
    } else {
        device_state::require(battle.outcome == sts::Outcome::UNDECIDED && leaf.depth == 200);
        pushRange(scores.cutHead, scores.cutNext, task, task);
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
                                                successor_branches::ActionOrder *orders, int *remaining) {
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
        orders[root].hidden.close();
        delete[] orders[root].drawKeys;
        orders[root].drawKeys = nullptr;
        // Keep a device-visible ready flag. Its positive value also records
        // the amount of unfinished packet work (including this reduction).
        const int outstanding = atomicAdd(remaining, 0);
        device_state::require(successor_branches::changeOwner(work.published + root, 0, outstanding));
        successor_branches::pushRange(work.policyHead, work.policyNext, root, root);
    }
}
