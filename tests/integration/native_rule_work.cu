// Diagnostic companion to the native fixed-window sampler. Each action owns its
// battle page from rule entry until the normal-decision or terminal consumer.
#include "device_std.h"
#include "combat/BattleContext.h"
#include "training/ready_pages.h"
#include "training/search_leaf.h"

using namespace sts;
using namespace sts::train;

struct BeforeAction {
    unsigned long long seeds[12], drawn;
    int loops, task, depth;
    unsigned action;
};

extern "C" __global__ void work_layout(unsigned *out) {
    out[0] = sizeof(BeforeAction);
    out[1] = sizeof(BattleContext);
    out[2] = sizeof(SearchLeaf);
}

__device__ void battleSeeds(const BattleContext &b, unsigned long long *dst) {
    const Random *streams[] = {&b.aiRng, &b.cardRandomRng, &b.miscRng,
                               &b.monsterHpRng, &b.potionRng, &b.shuffleRng};
    for (int i = 0; i < 6; ++i) {
        dst[2*i] = streams[i]->seed0;
        dst[2*i+1] = streams[i]->seed1;
    }
}

extern "C" __global__ void work_begin(RuleBatch batch, const BattleContext *battles,
        const SearchLeaf *leaves, BeforeAction *before) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= *batch.count) return;
    const int task = batch.tasks[row];
    const auto &leaf = leaves[task];
    const auto &b = battles[leaf.page];
    auto &state = before[leaf.page];
    state.task = task;
    state.depth = leaf.depth;
    state.loops = b.loopCount;
    state.drawn = b.cards.drawEvents;
    state.action = leaf.chosen;
    battleSeeds(b, state.seeds);
}

extern "C" __global__ void work_end(RuleBatch batch, const BattleContext *battles,
        const SearchLeaf *leaves, const BeforeAction *before, const int *position,
        unsigned long long *records, int cap, int tasks, int horizon) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= *batch.count) return;
    const int task = batch.tasks[row];
    const auto &leaf = leaves[task];
    const auto &b = battles[leaf.page];
    const auto &state = before[leaf.page];
    const int step = position[task / cap];
    const int loops = b.loopCount - state.loops;
    if (state.task != task || state.depth+1 != leaf.depth || state.depth < 0 || state.depth >= 200 ||
        step < 0 || step >= horizon || loops < 0 || loops >= (1 << 22)) asm("trap;");
    unsigned long long now[12];
    battleSeeds(b, now);
    unsigned random = 0;
    for (int i = 0; i < 6; ++i)
        if (now[2*i] != state.seeds[2*i] || now[2*i+1] != state.seeds[2*i+1]) random |= 1u << i;
    const unsigned work = 0x80000000u | (unsigned(b.cards.drawEvents != state.drawn) << 28) |
                          (random << 22) | unsigned(loops);
    const auto index = (static_cast<unsigned long long>(step) * tasks + task) * 200 + state.depth;
    if (records[index]) asm("trap;");
    records[index] = (static_cast<unsigned long long>(work) << 32) | state.action;
}
