// Captured scores are private to one fixed-action diagnostic, never to training.
#include "device_std.h"
#include "combat/BattleContext.h"
#include "training/task_queue.cuh"
#include "training/student_frame.h"
#include "training/exit_memo.h"
#include "training/ready_pages.cuh"
#include "rollout/paired_pcg.cuh"

using namespace sts::train;
using namespace successor_branches;
using U64 = unsigned long long;
struct LeafResult {
    float value;
    unsigned char depth, moves, draws, flags;
};
static_assert(sizeof(LeafResult) == 8);

__device__ void submitValue(ScoreWork scores, const int *budgets, int g, int task, float value, int *remaining) {
    scores.values[task] = value;
    int before;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(before)
                 : "l"(scores.received + g) : "memory");
    if (unsigned(before) >= unsigned(budgets[g])) asm("trap;");
    if (before + 1 == budgets[g]) pushRange(scores.rootHead, scores.rootNext, g, g);
    else atomicSub(remaining, 1);
}

extern "C" __global__ void record_complete_root(ScoreWork work, ScoreWork destination,
        const SearchLeaf *leaves, const int *firstMoves, const int *budgets, const int *position,
        LeafResult *archive, int cap, int games) {
    __shared__ int g;
    if (!threadIdx.x) g = popTask(work.rootHead, work.rootNext);
    __syncthreads();
    if (g < 0) return;
    for (int j = threadIdx.x; j < budgets[g]; j += blockDim.x) {
        const int task = g * cap + j;
        auto &save = archive[(U64(position[g]) * games + g) * cap + j];
        const auto &leaf = leaves[task];
        if (save.depth || leaf.depth != 1 + leaf.forced + leaf.draws ||
            !leaf.depth || leaf.depth > 200 || leaf.page != -1 ||
            !isfinite(work.values[task]) || leaf.outcome < 1 || leaf.outcome > 3) asm("trap;");
        save = {work.values[task], (unsigned char)leaf.depth, (unsigned char)leaf.transitions,
                (unsigned char)leaf.draws, (unsigned char)(2 * leaf.outcome + firstMoves[task])};
    }
    __syncthreads();
    if (!threadIdx.x) pushRange(destination.rootHead, destination.rootNext, g, g);
}

extern "C" __global__ void use_exit_scores(ExitMemo memo, const ExitRow *raw, const int *count,
        ScoreWork scores, const int *budgets, const int *position, const LeafResult *archive,
        int cap, int games, int *remaining, U64 *bypassed) {
    const int row = blockIdx.x;
    if (row >= *count) return;
    const auto &source = raw[row];
    const int g = source.owner, task = source.leaf;
    if (task < 0) {
        __shared__ int index;
        if (!threadIdx.x) index = atomicAdd(memo.rawCount, 1);
        __syncthreads();
        for (int i = threadIdx.x; i < sizeof(ExitRow); i += blockDim.x)
            reinterpret_cast<char *>(memo.raw + index)[i] = reinterpret_cast<const char *>(&source)[i];
    } else if (!threadIdx.x) {
        const auto &saved = archive[U64(position[g]) * games * cap + task];
        if (task / cap != g || !saved.depth || (saved.flags >> 1) == 2) asm("trap;");
        submitValue(scores, budgets, g, task, saved.value, remaining);
        atomicAdd(memo.delivered, 1ull);
        atomicAdd(bypassed, 1ull);
    }
}

struct RuleRoute {
    unsigned button;
    unsigned char effect, selection, occupied, padding;
};
static_assert(sizeof(RuleRoute) == 8);
struct RouteTable {
    const unsigned *first;
    RuleRoute *steps;
    const LeafResult *results;
    const int *position;
    int cap, games;
    __device__ int index(int task) const {return position[task/cap]*games*cap + task;}
    __device__ RuleRoute &at(int index, int depth) const {
        if (unsigned(depth) >= results[index].depth) asm("trap;");
        return steps[first[index]+depth];
    }
};
extern "C" __global__ void record_rule_route(RuleBatch batch, SearchLeaf *leaves, RouteTable trace, int effects) {
    const unsigned i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= *batch.count) return;
    int task = batch.tasks[i];
    auto &leaf = leaves[task];
    auto &row = trace.at(trace.index(task), leaf.depth-effects);
    if (effects) {
        if (!row.occupied || row.effect) asm("trap;");
        row.effect=1;
    } else {
        if (row.occupied) asm("trap;");
        row={leaf.chosen,0,(unsigned char)leaf.selectionScreen,1,0};
    }
}
extern "C" __global__ void archived_normal_decision(RuleBatch batch, SearchLeaf *leaves,
        SearchQueues queues, RouteTable trace, const unsigned char *tape) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= *batch.count) return;
    const int task=batch.tasks[i], index=trace.index(task);
    auto &leaf=leaves[task];
    const auto &row=trace.at(index,leaf.depth);
    if (!row.occupied) asm("trap;");
    leaf.selectionScreen=row.selection;
    if (tape[U64(index)*200+leaf.depth]) {
        publishPage(queues.student.pages,leaf.page);
    } else {
        leaf.chosen=row.button;
        ++leaf.forced;
        publishPage(queues.rules,leaf.page);
    }
}
extern "C" __global__ void archived_packet_choice(StudentReady ready, ReadyPages rules, SearchLeaf *leaves,
        RouteTable trace, unsigned char *tape, const int *admitted) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=*admitted) return;
    const int task=studentTask(ready,i), index=trace.index(task);
    auto &leaf=leaves[task];
    auto &entry=tape[U64(index)*200+leaf.depth];
    if (!entry) asm("trap;");
    entry=0;
    const auto &row=trace.at(index,leaf.depth);
    if (!row.occupied) asm("trap;");
    leaf.chosen=row.button;
    ++leaf.draws;
    paired_pcg::uniform(leaf.rng);
    publishPage(rules,leaf.page);
}
extern "C" __global__ void archived_rule_step(RuleBatch batch, SearchLeaf *leaves,
        SearchQueues queues, int *firstMoves, RouteTable trace, int effect) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=*batch.count) return;
    const int task=batch.tasks[i], index=trace.index(task);
    auto &leaf=leaves[task];
    const auto &row=trace.at(index,leaf.depth-effect);
    if (!row.occupied || row.button!=leaf.chosen || (effect&&!row.effect)) asm("trap;");
    if (!effect) {
        const auto kind=leaf.chosen>>29;
        const bool moved=kind!=7 && kind!=5;
        if (!leaf.depth) firstMoves[task]=moved;
        ++leaf.depth;
        leaf.transitions+=moved;
        if (row.effect) {publishPage(queues.effects,leaf.page);return;}
    }
    publishPage(leaf.depth==trace.results[index].depth ? queues.decisions : queues.normal,leaf.page);
}
extern "C" __global__ void archived_terminal(RuleBatch batch, sts::BattleContext *battles, SearchLeaf *leaves,
        int *ownership, SearchQueues queues, ScoreWork scores, const int *budgets, int *remaining,
        int *exitCount, U64 *delivered, RouteTable trace, int shadow) {
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=*batch.count) return;
    const int task=batch.tasks[i],g=task/trace.cap;
    auto &leaf=leaves[task];
    const auto &expected=trace.results[trace.index(task)];
    const int outcome=expected.flags>>1;
    if (leaf.depth!=expected.depth || leaf.draws!=expected.draws || leaf.transitions!=expected.moves ||
        (!shadow && int(battles[leaf.page].outcome)!=outcome) || atomicCAS(ownership+task,-1,1)!=-1) asm("trap;");
    const int page=leaf.page;
    battles[page].~BattleContext();
    leaf.page=-1;
    leaf.outcome=outcome;
    publishBits(queues.pages.freeWords+page/32,1u<<(page%32));
    if (outcome!=int(sts::Outcome::PLAYER_LOSS)) {
        atomicAdd(exitCount,1);
        atomicAdd(delivered,1ull);
    }
    submitValue(scores,budgets,g,task,expected.value,remaining);
}

extern "C" __global__ void use_complete_roots(BattlePages pool, const int *budgets,
        const int *position, const LeafResult *archive, int cap, int games, bool half, ScoreWork scores,
        SearchLeaf *leaves, int *firstMoves, int *ownership, int *remaining, int *exitCount,
        U64 *delivered, U64 *counts) {
    const int g = blockIdx.x;
    __shared__ int n;
    if (!threadIdx.x) {
        // Read the owner position only after acquiring a published non-empty root.
        unsigned active;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(active) : "l"(pool.unseeded + g) : "memory");
        n = 0;
        if (active && (!half || !((g + position[g]) & 1))) {
            const int budget = budgets[g];
            if (active == budget && atomicCAS(pool.unseeded + g, active, 0u) == active) n = budget;
        }
    }
    __syncthreads();
    if (!n) return;
    unsigned draws = 0, exits = 0;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const int task = g * cap + j;
        auto &leaf = leaves[task];
        const auto &saved = archive[(U64(position[g]) * games + g) * cap + j];
        if (!saved.depth || ownership[task] != 0 || leaf.depth) asm("trap;");
        ownership[task] = 1;
        leaf.depth = saved.depth;
        leaf.draws = saved.draws;
        leaf.forced = saved.depth - 1 - saved.draws;
        leaf.transitions = saved.moves;
        leaf.outcome = saved.flags >> 1;
        leaf.page = -1;
        firstMoves[task] = saved.flags & 1;
        scores.values[task] = saved.value;
        exits += leaf.outcome != 2;
        draws += leaf.draws;
    }
    const int dx = __reduce_add_sync(~0u, exits), dd = __reduce_add_sync(~0u, draws);
    if (!(threadIdx.x & 31)) {
        atomicAdd(exitCount, dx);
        atomicAdd(delivered, (U64)dx);
        atomicAdd(counts + 1, (U64)dd);
    }
    __syncthreads();
    if (!threadIdx.x) {
        if (atomicExch(scores.received + g, n) != 0) asm("trap;");
        atomicAdd(counts + 2, (U64)n);
        atomicAdd(counts + 3, 1ull);
        atomicSub(remaining, n - 1);
        pushRange(scores.rootHead, scores.rootNext, g, g);
    }
}
