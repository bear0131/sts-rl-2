// Diagnostic module only. The training sampler never loads this module.
#include "rollout/paired_pcg.cuh"
#include "training/task_queue.cuh"
#include "training/search_leaf.h"
#include "projected_buttons.h"

// Counterfactual: deliver the recorded button from the published legal set.
// This excludes observation encoding, shape grouping, model tiles and sampling math.
extern "C" __global__ void fixed_ready_choices(unsigned long long *student, int *studentNext,
        unsigned long long *rules, int *ruleNext, int shards, sts::train::SearchLeaf *progress,
        const deck_input::ProjectedButtons *buttons, const int *position, unsigned char *tape,
        int cap, int leaves, int horizon, int *counts, int batch) {
    if (threadIdx.x % 32) return;
    int index = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (index >= batch) return;
    int task = -1;
    for (int k = 0; k < shards && task < 0; ++k)
        task = successor_branches::popTask(student + (index + k) % shards, studentNext);
    if (task < 0) return;
    auto &leaf = progress[task];
    const int step = position[task / cap];
    if (step < 0 || step >= horizon || leaf.depth <= 0 || leaf.depth >= 200) asm("trap;");
    auto *entry = tape + (static_cast<unsigned long long>(step) * leaves + task) * 200 + leaf.depth;
    const int pick = int(*entry) - 1;
    const auto &publicMoves = buttons[leaf.page];
    if (pick < 0 || pick >= 198 || !publicMoves.mask.has(pick) || publicMoves.count <= 1) asm("trap;");
    *entry = 0;
    paired_pcg::uniform(leaf.rng);
    leaf.chosen = publicMoves.by_id[pick];
    ++leaf.draws;
    leaf.stage = 1;
    atomicAdd(counts, 1);
    successor_branches::pushRange(rules + task % shards, ruleNext, task, task);
}
extern "C" __global__ void fixed_student_choices(const char *rows, float *scores, const char *leaves,
        const int *position, unsigned char *tape, int record, int tasks, int horizon,
        int rowBytes, int taskOffset, int ownerOffset, int legalOffset, int leafBytes, int depthOffset,
        int buttons) {
    const int i = blockIdx.x;
    const char *row = rows + i * rowBytes;
    const int task = *reinterpret_cast<const int *>(row + taskOffset);
    if (task < 0) return;
    if (task >= tasks) asm("trap;");
    const int owner = *reinterpret_cast<const int *>(row + ownerOffset);
    const int *legal = reinterpret_cast<const int *>(row + legalOffset);
    const char *leaf = leaves + task * leafBytes;
    const int depth = *reinterpret_cast<const int *>(leaf + depthOffset);
    const int step = position[owner];
    if (step < 0 || step >= horizon || depth < 1 || depth >= 200) asm("trap;");
    auto *entry = tape + ((static_cast<unsigned long long>(step) * tasks + task) * 200 + depth);
    auto *x = scores + i * buttons;
    if (record) {
        if (threadIdx.x) return;
        unsigned long long rng[4];
        for (int j = 0; j < 4; ++j) rng[j] = reinterpret_cast<const unsigned long long *>(leaf)[j];
        double sum = 0;
        float high = -__int_as_float(0x7f800000);
        for (int j = 0; j < buttons; ++j) if (legal[j]) high = fmaxf(high, x[j]);
        for (int j = 0; j < buttons; ++j) if (legal[j]) sum += exp(double(x[j]) - double(high));
        const double threshold = paired_pcg::uniform(rng) * sum;
        double scanned = 0;
        int pick = -1;
        for (int j = 0; j < buttons; ++j) if (legal[j]) {
            pick = j;
            scanned += exp(double(x[j]) - double(high));
            if (scanned > threshold) break;
        }
        if (pick < 0 || *entry) asm("trap;");
        *entry = static_cast<unsigned char>(pick + 1);
    } else {
        __shared__ int chosen;
        if (!threadIdx.x) {
            chosen = int(*entry) - 1;
            if (chosen < 0 || chosen >= buttons || !legal[chosen]) asm("trap;");
            *entry = 0;
        }
        __syncthreads();
        for (int j = threadIdx.x; j < buttons; j += blockDim.x)
            x[j] = (j == chosen) ? 0.f : -__int_as_float(0x7f800000);
    }
}
