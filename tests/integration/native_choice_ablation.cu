// Benchmark only. Restore the next native search button at a decision boundary.
#include "rollout/paired_pcg.cuh"
#include "training/ready_pages.cuh"
#include "training/search_leaf.h"

extern "C" __global__ void archived_native_choices(sts::train::RuleBatch batch,
        sts::train::SearchLeaf *progress, sts::train::ReadyPages rules, const int *position,
        const unsigned long long *records, unsigned char *student, int cap, int leaves, int horizon) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= *batch.count) return;
    const int task = batch.tasks[row];
    if (unsigned(task) >= unsigned(leaves)) asm("trap;");
    auto &leaf = progress[task];
    const int step = position[task / cap];
    if (unsigned(step) >= unsigned(horizon) || leaf.depth <= 0 || leaf.depth >= 200) asm("trap;");
    const auto index = (static_cast<unsigned long long>(step) * leaves + task) * 200 + leaf.depth;
    const auto recorded = records[index];
    const int pick = int(student[index]) - 1;
    if (recorded >> 63) {
        leaf.chosen = unsigned(recorded);
    } else {
        // The ordinary student kernel can consume a source before its target
        // without sending the source through the rule queue.
        if (recorded || pick < 6 || pick > 90 || pick % 6) asm("trap;");
        leaf.chosen = (7u << 29) | unsigned(pick / 6 - 1);
    }
    if (pick >= 0) {
        if (pick >= 198) asm("trap;");
        student[index] = 0;
        paired_pcg::uniform(leaf.rng);
        ++leaf.draws;
    } else {
        ++leaf.forced;
    }
    sts::train::publishPage(rules, leaf.page);
}
