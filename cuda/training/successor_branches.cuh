#pragma once
#include "training/paired_first.cuh"
#include "rollout/policy.cuh"
#include "training/branch_step.cuh"
#include "training/exit_row.h"
#include "training/leaf_exit.cuh"
#include "training/student_frame.h"
#include "training/ready_pages.cuh"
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
__device__ __noinline__ unsigned prepare(sts::BattleContext *dest, sts::BattleBranchData *data, const sts::BattleContext &state,
                                         int worldIdx, int actionIdx, const ActionOrder &order, Decision cursor, int prefix) {
    auto &battle = *new (dest) sts::BattleContext(data, state);
    sts::search::noslRedeterminize(battle, worldSeed(cursor, worldIdx));
    unsigned bits = order.bits[actionIdx];
    if ((bits >> 29) == 7)
        device_state::require(prefix == split_target::mode && (bits & 0xffff) < 15);
    else if ((bits >> 29) >= 5)
        device_state::require(sts::search::validAutoregressiveAction(sts::search::Action(bits), battle,
                                                                     prefix & split_target::hand_mask));
    else
        bits = battle_actions::resolve(battle, bits, order.semantic[actionIdx]);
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

// A room transition can replace the room prefix used by its outstanding teacher.
enum DecisionReceipt : unsigned { teacherWritten = 1, atRoomBoundary = 2 };
__device__ inline void publishReceipt(sts::train::CombatWindow window, int game,
                                     sts::train::CombatStep &step, DecisionReceipt receipt) {
    unsigned prior;
    asm volatile("atom.acq_rel.gpu.global.or.b32 %0, [%1], %2;"
                 : "=r"(prior) : "l"(&step.receipts), "r"(unsigned(receipt)) : "memory");
    device_state::require(!(prior & receipt));
    if ((prior | receipt) == (teacherWritten | atRoomBoundary))
        successor_branches::pushRange(window.retire, window.retireNext, game, game);
}
__device__ inline unsigned decisionReceipts(const sts::train::CombatStep &step) {
    unsigned flags;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(flags) : "l"(&step.receipts) : "memory");
    return flags;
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
    const int target = work.waveEnd ? work.waveEnd[game] : budget;
    int before;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;"
                 : "=r"(before) : "l"(work.received + game) : "memory");
    device_state::require(before >= 0 && before < target);
    if (before + 1 == target)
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
        sts::train::BattlePages pool, sts::train::RealWork real, sts::train::ScoreWork scores,
        const int *boss, sts::train::SearchRaceConfig race) {
    using namespace successor_branches;
    const int g = popTask(real.window.open, real.window.openNext);
    if (g < 0) return;
    admit(g, cursors, states, prefixes, budgets, order, worlds, real.rows[g], scores.publicOrder);
    if (!worlds[g]) {
        if (scores.waveEnd) scores.waveEnd[g] = 0;
        pushRange(scores.policyHead, scores.policyNext, g, g);
        return;
    }
    const int budget = budgets[g];
    const int n = order[g].count;
    device_state::require(budget > 0 && budget <= cap && n >= 2);
    if (!race.enabled || race.enabled == sts::train::SearchRaceConfig::pairedPrecision) {
        const int leaves = race.enabled ? min(budget, n * sts::train::SearchRaceConfig::pilotWorlds) : budget;
        if (scores.waveEnd) scores.waveEnd[g] = leaves;
        atomicAdd(remaining, leaves);
        sts::train::publishWorlds(pool, g, leaves);
        atomicSub(remaining, 1);
        return;
    }
    const int targetW0 = boss[g] ? race.w0Boss : race.w0Normal;
    const int maxW = boss[g] ? race.maxWorldsBoss : race.maxWorldsNormal;
    const int w0 = min(targetW0, min(maxW, budget / n));
    unsigned *spec = scores.slotSpec + g * cap;
    auto &rs = scores.race[g];
    int waveLeaves = 0;
    if (w0 <= 0) {
        waveLeaves = budget;
        for (int j = 0; j < budget; ++j)
            spec[j] = (unsigned(j / n) << 8) | unsigned(j % n);
        rs.usedLeaves = budget;
        rs.waveWorlds = 0;
    } else {
        waveLeaves = w0 * n;
        for (int w = 0; w < w0; ++w)
            for (int a = 0; a < n; ++a)
                spec[w * n + a] = (unsigned(w) << 8) | unsigned(a);
        rs.usedLeaves = waveLeaves;
        rs.waveWorlds = w0;
    }
    rs.survivorCount = n;
    rs.waveIndex = 0;
    for (int a = 0; a < n; ++a) rs.survivors[a] = static_cast<unsigned char>(a);
    scores.waveEnd[g] = waveLeaves;
    atomicAdd(remaining, waveLeaves);
    sts::train::publishWorldRange(pool, g, 0u, unsigned(waveLeaves));
    atomicSub(remaining, 1);
}

// Only the first visit to a leaf constructs a battle and redeterminizes its world.
extern "C" __global__ void rollout_seed_worlds(const sts::rollout::Decision *cursors,
        const sts::BattleContext *states, const int *prefixes, const successor_branches::ActionOrder *order,
        int cap, sts::BattleContext *storage, int *ownership, sts::train::SearchLeaf *progress,
        sts::train::SearchQueues queues, sts::BattleBranchData *data, const unsigned *slotSpec, int raceEnabled) {
    using namespace successor_branches;
    const auto pool = queues.pages;
    const int page = blockIdx.x * blockDim.x + threadIdx.x;
    const int task = sts::train::assignWorld(pool, page, cap);
    if (task < 0) return;
    const int g = task / cap, j = task % cap;
    auto &leaf = progress[task];
    device_state::require(!leaf.depth && changeOwner(ownership + task, 0, -1));
    leaf.page = page;
    leaf.rootTurn = states[g].turn;
    leaf.cut = false;
    queues.rules.tasks[page] = task;
    leaf.prefix = prefixes[g];
    const int actionIdx = raceEnabled ? int(slotSpec[task] & 0xffu) : (j % order[g].count);
    const int worldIdx = raceEnabled ? int(slotSpec[task] >> 8) : (j / order[g].count);
    leaf.chosen = prepare(storage + page, data + page, states[g], worldIdx, actionIdx, order[g], cursors[g], leaf.prefix);
    U64 world[5];
    writeWorld(cursors[g], worldIdx, world);
    for (int i = 0; i < 4; ++i) leaf.rng[i] = world[i + 1];
    sts::train::publishPage(queues.rules, page);
}

__device__ inline bool leafCutoff(const sts::train::SearchLeaf &leaf, const sts::BattleContext &battle,
                                  int maxDepth, int maxTurns) {
    return leaf.depth >= maxDepth || (maxTurns > 0 && battle.turn - leaf.rootTurn >= maxTurns);
}
__device__ inline void publishSettledDecision(sts::train::SearchQueues queues,
        const sts::train::SearchLeaf &leaf, const sts::BattleContext &battle,
        int maxDepth, int maxTurns) {
    const bool needsButtons = battle.outcome == sts::Outcome::UNDECIDED && !leafCutoff(leaf, battle, maxDepth, maxTurns);
    publishPage(needsButtons ? queues.normal : queues.decisions, leaf.page);
}
// Every selected button, including the first button of a new world, enters here once.
// Complex cards retain their enqueued item. Only their outstanding effects transfer.
extern "C" __global__ void rollout_start_search_actions(sts::train::RuleBatch batch,
        sts::BattleContext *storage, sts::train::SearchLeaf *progress, int *firstMoves,
        sts::train::SearchQueues queues, int maxDepth, int maxTurns) {
    using namespace successor_branches;
    const unsigned count = *batch.count;
    const unsigned stride = gridDim.x * blockDim.x;
    for (unsigned row = blockIdx.x * blockDim.x + threadIdx.x; row < count; row += stride) {
        const int task = batch.tasks[row];
        auto &leaf = progress[task];
        const bool moved = !deck_chain::select_source(leaf.chosen, leaf.prefix);
        if (!leaf.depth) firstMoves[task] = moved;
        ++leaf.depth;
        auto &battle = storage[leaf.page];
        if (!moved) {
            publishSettledDecision(queues, leaf, battle, maxDepth, maxTurns);
            continue;
        }
        ++leaf.transitions;
        const auto native = deck_chain::resolve_choice(sts::search::Action(leaf.chosen), leaf.prefix);
        leaf.prefix &= split_target::mode;
        if (native.getActionType() == sts::search::ActionType::CARD) {
            enqueuePlayerCard(battle, native);
            if (battle.tryPlainPlayerCard()) {
                publishSettledDecision(queues, leaf, battle, maxDepth, maxTurns);
                continue;
            }
            leaf.beginEffect = false;
        } else {
            leaf.chosen = native.bits;
            leaf.beginEffect = true;
        }
        publishPage(queues.effects, leaf.page);
    }
}

extern "C" __global__ void rollout_continue_effects(sts::train::RuleBatch batch,
        sts::BattleContext *storage, sts::train::SearchLeaf *progress, sts::train::SearchQueues queues,
        int maxDepth, int maxTurns) {
    using namespace successor_branches;
    const unsigned count = *batch.count;
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    if (tid >= count) return;
    unsigned row = tid;
    for (;;) {
        auto &leaf = progress[batch.tasks[row]];
        auto &battle = storage[leaf.page];
        bool pending = true;
        if (leaf.beginEffect) {
            leaf.beginEffect = false;
            pending = begin(battle, sts::search::Action(leaf.chosen));
        }
        if (pending) battle.resolveDecision();
        publishSettledDecision(queues, leaf, battle, maxDepth, maxTurns);
        if (count <= stride) return;
        row = stride + atomicAdd(batch.cursor, 1u);
        if (row >= count) return;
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
        int *remaining, sts::train::SearchQueues queues, sts::train::ScoreWork scores,
        int maxDepth, int maxTurns) {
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
                device_state::require(outcome == sts::Outcome::UNDECIDED && leafCutoff(leaf, battle, maxDepth, maxTurns));
                leaf.cut = true;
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

__device__ inline void publishUniformMeans(sts::train::ScoreWork work, int root, int cap,
                                            int n, int budget, int *remaining) {
    using namespace sts::rollout;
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
        const int outstanding = atomicAdd(remaining, 0);
        device_state::require(successor_branches::changeOwner(work.published + root, 0, outstanding));
        successor_branches::pushRange(work.policyHead, work.policyNext, root, root);
    }
}

#include "training/paired_precision.cuh"

extern "C" __global__ void rollout_reduce_ready(sts::train::ScoreWork work, int cap, const int *budgets,
                                                const successor_branches::ActionOrder *orders, int *remaining,
                                                const int *boss, sts::train::BattlePages pool,
                                                sts::train::SearchRaceConfig race) {
    using namespace sts::rollout;
    __shared__ int root;
    if (!threadIdx.x) root = successor_branches::popTask(work.rootHead, work.rootNext);
    __syncthreads();
    if (root < 0) return;
    const int n = orders[root].count, budget = budgets[root];
    if (!race.enabled) {
        publishUniformMeans(work, root, cap, n, budget, remaining);
        return;
    }

    __shared__ float actionSum[public_buttons];
    __shared__ int actionCnt[public_buttons];
    __shared__ float bestVals[1024];
    __shared__ float diffSum[public_buttons];
    __shared__ float diffSqSum[public_buttons];
    __shared__ int bestAction, nextAddLeaves, nextOldUsed, nextNewS, nextAddW, nextOldW;
    __shared__ unsigned char nextSurv[public_buttons];

    auto &rs = work.race[root];
    const int used = rs.usedLeaves;
    const int base = root * cap;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        actionSum[i] = 0.f;
        actionCnt[i] = 0;
        diffSum[i] = 0.f;
        diffSqSum[i] = 0.f;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < used; j += blockDim.x) {
        const unsigned spec = work.slotSpec[base + j];
        const int a = int(spec & 0xffu);
        atomicAdd(actionSum + a, work.values[base + j]);
        atomicAdd(actionCnt + a, 1);
    }
    __syncthreads();
    if (!threadIdx.x) {
        int best = int(rs.survivors[0]);
        float bestM = actionCnt[best] > 0 ? actionSum[best] / float(actionCnt[best]) : -1e30f;
        for (int k = 1; k < rs.survivorCount; ++k) {
            const int a = int(rs.survivors[k]);
            if (actionCnt[a] <= 0) continue;
            const float m = actionSum[a] / float(actionCnt[a]);
            if (m > bestM) {
                bestM = m;
                best = a;
            }
        }
        bestAction = best;
    }
    __syncthreads();
    const int best = bestAction;
    const int waveW = rs.waveWorlds;
    for (int j = threadIdx.x; j < used; j += blockDim.x) {
        const unsigned spec = work.slotSpec[base + j];
        if (int(spec & 0xffu) == best) {
            const int w = int(spec >> 8);
            if (w < waveW && w < 1024) bestVals[w] = work.values[base + j];
        }
    }
    __syncthreads();
    for (int j = threadIdx.x; j < used; j += blockDim.x) {
        const unsigned spec = work.slotSpec[base + j];
        const int a = int(spec & 0xffu), w = int(spec >> 8);
        if (w < waveW && w < 1024) {
            const float d = bestVals[w] - work.values[base + j];
            atomicAdd(diffSum + a, d);
            atomicAdd(diffSqSum + a, d * d);
        }
    }
    __syncthreads();
    if (!threadIdx.x) {
        const int W = rs.waveWorlds;
        int newS = 0;
        nextSurv[newS++] = static_cast<unsigned char>(best);
        float maxPairVar = 0.f, maxUpperGap = 0.f;
        const float bestMean = actionCnt[best] > 0 ? actionSum[best] / float(actionCnt[best]) : 0.f;
        const bool allZero = bestMean <= 1e-4f;
        float bestSpread = 0.f;
        for (int w = 0; w < W && w < 1024; ++w)
            bestSpread = fmaxf(bestSpread, fabsf(bestVals[w] - bestMean));
        const float tMult = W <= 4 ? 1.6f : (W <= 6 ? 1.25f : (W <= 10 ? 1.12f : 1.0f));
        for (int k = 0; k < rs.survivorCount; ++k) {
            const int a = int(rs.survivors[k]);
            if (a == best) continue;
            if (W >= 2 && actionCnt[a] == W) {
                const float meanDiff = diffSum[a] / float(W);
                const float varDiff = fmaxf(0.f, (diffSqSum[a] - float(W) * meanDiff * meanDiff) / float(W - 1));
                const float se = sqrtf(varDiff / float(W));
                const bool detLoss = !allZero && varDiff <= 1e-10f && meanDiff > race.elimMargin;
                const bool statLoss = meanDiff > fmaxf(race.elimMargin, race.zElim * tMult * se);
                if (detLoss || statLoss) continue;
                maxPairVar = fmaxf(maxPairVar, varDiff);
                maxUpperGap = fmaxf(maxUpperGap, meanDiff + race.zElim * tMult * se);
            }
            nextSurv[newS++] = static_cast<unsigned char>(a);
        }
        if (rs.waveIndex == 0 && race.maxSurvivorsWave1 > 0 && newS > race.maxSurvivorsWave1) {
            const int keep = race.maxSurvivorsWave1;
            for (int i = 1; i < keep; ++i) {
                int top = i;
                float topM = actionSum[nextSurv[i]] / float(max(1, actionCnt[nextSurv[i]]));
                for (int j = i + 1; j < newS; ++j) {
                    const float m = actionSum[nextSurv[j]] / float(max(1, actionCnt[nextSurv[j]]));
                    if (m > topM) { topM = m; top = j; }
                }
                if (top != i) {
                    const unsigned char tmp = nextSurv[i];
                    nextSurv[i] = nextSurv[top];
                    nextSurv[top] = tmp;
                }
            }
            newS = keep;
        }
        const bool stop = (W <= 0) || (newS <= 1) ||
                          (!allZero && W >= 2 && maxPairVar <= 1e-10f && bestSpread <= 1e-5f) ||
                          (!allZero && W >= 2 && maxUpperGap <= race.tieMargin);
        const int maxW = boss[root] ? race.maxWorldsBoss : race.maxWorldsNormal;
        const int stepW = boss[root] ? race.stepBoss : race.stepNormal;
        const int addW = stop ? 0 : min(stepW, min(max(0, maxW - W), (budget - used) / newS));
        nextAddW = addW;
        nextNewS = newS;
        nextOldUsed = used;
        nextOldW = W;
        nextAddLeaves = addW * newS;
    }
    __syncthreads();
    if (nextAddLeaves > 0) {
        for (int k = threadIdx.x; k < nextAddLeaves; k += blockDim.x) {
            const int dw = k / nextNewS, si = k % nextNewS;
            work.slotSpec[base + nextOldUsed + k] = (unsigned(nextOldW + dw) << 8) | unsigned(nextSurv[si]);
        }
        __syncthreads();
        if (!threadIdx.x) {
            rs.usedLeaves = nextOldUsed + nextAddLeaves;
            rs.waveWorlds = nextOldW + nextAddW;
            rs.survivorCount = nextNewS;
            ++rs.waveIndex;
            for (int k = 0; k < nextNewS; ++k) rs.survivors[k] = nextSurv[k];
            work.waveEnd[root] = rs.usedLeaves;
            atomicAdd(remaining, nextAddLeaves);
            sts::train::publishWorldRange(pool, root, unsigned(nextOldUsed), unsigned(nextAddLeaves));
            atomicSub(remaining, 1);
        }
        return;
    }
    const float bestMean = actionCnt[best] > 0 ? actionSum[best] / float(actionCnt[best]) : 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int cnt = actionCnt[i];
        float mean = 0.f;
        if (cnt > 0) {
            if (cnt == rs.waveWorlds || rs.waveWorlds <= 0) {
                mean = actionSum[i] / float(cnt);
            } else {
                const float gap = diffSum[i] / float(cnt);
                mean = bestMean - fmaxf(0.f, gap);
            }
        }
        const int dst = root * public_buttons + work.publicOrder[root * public_buttons + i];
        work.visits[dst] = cnt;
        work.means[dst] = mean;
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
