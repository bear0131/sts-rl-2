// Queue independent search branches by the next phase they actually reach.
// Decisions, deaths, and input interrupts finish in the lane that observes them.
#pragma once
#include "training/advance.h"

namespace training_battle {
enum class WorkGroup { effects, cards, enemies, turns };

inline WorkGroup groupFor(Phase p) {
    switch (p) {
    case Phase::effect: return WorkGroup::effects;
    case Phase::card: return WorkGroup::cards;
    case Phase::enemy: return WorkGroup::enemies;
    default: return WorkGroup::turns;
    }
}

template<WorkGroup group>
struct StageRules {
    bool accepts(Phase p, Battle &) const {
        return p == Phase::decision || p == Phase::finished || p == Phase::victory || groupFor(p) == group;
    }
    bool effect(Battle &b) const {
        ++b.loopCount;
        if (!runQueuedEffect(b)) b.actionQueue.popFront()(b);
        return true;
    }
    void card(Battle &b) const { b.playCardQueueItem(b.cardQueue.popFront(), true); }
    void enemy(Battle &b) const { b.monsters.doMonsterTurn(b); }
    void enemyBoundary(Battle &b) const { b.enterPostEnemyTurnBoundary(); }
    void nextTurn(Battle &b) const { b.afterMonsterTurns(); }
    void endTurn(Battle &b) const { b.onTurnEnding(); }
    void drawOne(Battle &b) const { b.drawCards(1); }
};

// Run a whole player decision, including triggered cards and successive effects,
// in the owning branch. The second kernel enters the original interpreter once,
// at the first turn boundary or opaque effect this program cannot execute.
struct PlayerSequence : StageRules<WorkGroup::cards> {
    bool accepts(Phase p, Battle &b) const {
        if (p == Phase::card) return !b.cardQueue.front().isEndTurn;
        return p == Phase::effect || p == Phase::decision || p == Phase::finished || p == Phase::victory;
    }
    bool effect(Battle &b) const {
        ++b.loopCount;
        if (runQueuedEffect(b)) return true;
        // The full interpreter consumes this instruction and its loop iteration.
        --b.loopCount;
        return false;
    }
};

inline void enqueuePhase(Battle &b, int row, int *slots, int *counts, int n) {
    const int group = int(groupFor(phase(b)));
    slots[group*n + atomicAdd(counts+group, 1)] = row;
}

template<WorkGroup group>
inline bool finishedStage(Battle &b) {
    StageRules<group> rules;
    if (advance(b, rules)) return true;
    if (!atLimit(b)) return false;
    b.executeActions();
    return true;
}

template<WorkGroup group>
inline void runPhase(Battle *states, int *live, const int *slots, const int *counts,
                     int *next, int *nextCounts, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= counts[int(group)]) return;
    const int row = slots[int(group)*n + i];
    if (finishedStage<group>(states[row])) live[row] = 0;
    else enqueuePhase(states[row], row, next, nextCounts, n);
}
} // namespace training_battle

extern "C" __global__ void corpus_player_sequence(Battle *states, int *live, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && live[row]) {
        training_battle::PlayerSequence rules;
        if (training_battle::advance(states[row], rules)) live[row] = 0;
    }
}

extern "C" __global__ void corpus_classify(Battle *b, const int *live, int *slots, int *counts, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && live[row]) training_battle::enqueuePhase(b[row], row, slots, counts, n);
}
#define CORPUS_STAGE(name) \
extern "C" __global__ void corpus_stage_##name(Battle *states, int *live, const int *slots, \
    const int *counts, int *next, int *nextCounts, int n) { \
    training_battle::runPhase<training_battle::WorkGroup::name>(states, live, slots, counts, next, nextCounts, n); \
}
CORPUS_STAGE(effects)
CORPUS_STAGE(cards)
CORPUS_STAGE(enemies)
CORPUS_STAGE(turns)
#undef CORPUS_STAGE

// Keep an entire group of branches on one block until every branch reaches a
// decision. Four warps consume disjoint phase queues; no kernel relaunch or
// global work list is needed when a card or enemy produces more effects.
extern "C" __global__ void corpus_phase_tile(Battle *states, int *live, int n) {
    using namespace training_battle;
    constexpr int width = 64;
    __shared__ int slots[2][4][width];
    __shared__ int counts[2][4];
    const int thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
    if (thread < 8) counts[thread / 4][thread % 4] = 0;
    __syncthreads();
    const int first = blockIdx.x * width;
    if (thread < width && first + thread < n && live[first + thread]) {
        const int group = int(groupFor(phase(states[first + thread])));
        slots[0][group][atomicAdd(&counts[0][group], 1)] = first + thread;
    }
    __syncthreads();
    for (int src = 0; ; src ^= 1) {
        if (!counts[src][0] && !counts[src][1] && !counts[src][2] && !counts[src][3]) break;
        const int dst = src ^ 1;
        const int length = counts[src][warp];
        for (int i = lane; i < length; i += 32) {
            const int row = slots[src][warp][i];
            Battle &b = states[row];
            bool done;
            switch (WorkGroup(warp)) {
            case WorkGroup::effects: done = finishedStage<WorkGroup::effects>(b); break;
            case WorkGroup::cards: done = finishedStage<WorkGroup::cards>(b); break;
            case WorkGroup::enemies: done = finishedStage<WorkGroup::enemies>(b); break;
            default: done = finishedStage<WorkGroup::turns>(b); break;
            }
            if (done) live[row] = 0;
            else {
                const int group = int(groupFor(phase(b)));
                slots[dst][group][atomicAdd(&counts[dst][group], 1)] = row;
            }
        }
        __syncthreads();
        if (thread < 4) counts[src][thread] = 0;
        __syncthreads();
    }
}
