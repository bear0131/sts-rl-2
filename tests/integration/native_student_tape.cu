// Diagnostic module only. The training sampler never loads this module.
#include "rollout/paired_pcg.cuh"
#include "training/task_queue.cuh"
#include "training/ready_pages.cuh"
#include "training/search_leaf.h"
#include "projected_buttons.h"
#ifdef STS_AUDIT_DRAWS
#include "student_draw_audit.cuh"
#endif

// Counterfactual: deliver the recorded button from the published legal set.
// This excludes observation encoding, shape grouping, model tiles and sampling math.
extern "C" __global__ void fixed_ready_choices(sts::train::StudentReady ready,
        sts::train::ReadyPages rules, sts::train::SearchLeaf *progress,
        const deck_input::ProjectedButtons *buttons, const int *position, unsigned char *tape,
        int cap, int leaves, int horizon, const int *admitted) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= *admitted) return;
    const int task = sts::train::studentTask(ready, index);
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
    sts::train::publishPage(rules, leaf.page);
}
extern "C" __global__ void fixed_retire_choices(sts::train::StudentReady ready, const int *counts) {
    ready.cursor->head += counts[0];
}
extern "C" __global__ void count_target_choices(const int *tasks, const int *counts,
        const sts::train::SearchLeaf *leaves, const int *position, const unsigned char *tape,
        int stride, int nTasks, int horizon, const deck_input::ProjectedButtons *buttons,
        unsigned long long *targetCounts) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= counts[4]) return;
    const int task = tasks[row];
    if (task < 0 || task >= nTasks) asm("trap;");
    const auto &leaf = leaves[task];
    const int step = position[task / stride];
    if (step < 0 || step >= horizon || leaf.depth <= 0 || leaf.depth >= 200) asm("trap;");
    const int pick = int(tape[(static_cast<unsigned long long>(step) * nTasks + task) * 200 + leaf.depth]) - 1;
    const auto &moves = buttons[leaf.page];
    if (pick < 0 || pick >= 198 || !moves.mask.has(pick)) asm("trap;");
    const unsigned bits = moves.by_id[pick];
    int bucket = 3;
    if ((bits >> 29) == 7) {
        const int group = int(bits & 0xffffu);
        if (group >= 15 || !moves.sourceTargets[group]) asm("trap;");
        bucket = leaf.depth + 1 == 200 ? 2 : int(__popc(unsigned(moves.sourceTargets[group])) > 1);
    }
    atomicAdd(targetCounts + bucket, 1ull);
}

extern "C" __global__ void fixed_packed_choices(const int *tasks, const int *meta, const int *keys,
        const int *counts, float *scores, const sts::train::SearchLeaf *leaves, const int *position,
        unsigned char *tape, int record, int stride, int nTasks, int horizon) {
    const int i = blockIdx.x;
    if (i >= counts[4]) return;
    const int task = tasks[i];
    if (task < 0 || task >= nTasks) asm("trap;");
    const int step = position[task / stride], depth = leaves[task].depth;
    if (step < 0 || step >= horizon || depth <= 0 || depth >= 200) asm("trap;");
    auto *entry = tape + (static_cast<unsigned long long>(step) * nTasks + task) * 200 + depth;
    const int n = meta[4 * i], start = meta[4 * i + 2];
    auto *x = scores + start;
    if (record) {
        if (threadIdx.x) return;
        unsigned long long rng[4];
        for (int j = 0; j < 4; ++j) rng[j] = leaves[task].rng[j];
        double sum = 0;
        float high = -__int_as_float(0x7f800000);
        for (int j = 0; j < n; ++j) high = fmaxf(high, x[j]);
        for (int j = 0; j < n; ++j) sum += exp(double(x[j]) - double(high));
        const double threshold = paired_pcg::uniform(rng) * sum;
        double scanned = 0;
        int j = 0;
        for (; j < n - 1; ++j) {
            scanned += exp(double(x[j]) - double(high));
            if (scanned > threshold) break;
        }
        if (*entry) asm("trap;");
        *entry = static_cast<unsigned char>(keys[start + j] + 1);
        return;
    }
#ifdef STS_AUDIT_DRAWS
    if (!threadIdx.x)
        auditDraw(static_cast<unsigned long long>(entry - tape), int(*entry) - 1, n, leaves[task].rng,
                  x, [&](int k) { return keys[start + k]; }, [](int) { return true; });
    __syncthreads();
#endif
    __shared__ int chosen, found;
    if (!threadIdx.x) {
        chosen = int(*entry) - 1;
        found = 0;
        *entry = 0;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        const bool match = keys[start + j] == chosen;
        x[j] = match ? 0.f : -__int_as_float(0x7f800000);
        if (match) atomicAdd(&found, 1);
    }
    __syncthreads();
    if (!threadIdx.x && found != 1) asm("trap;");
}

// Count useful rows, including all continued visits to the same leaf. These
// counters are optional and belong only to the archived-action experiment.
extern "C" __global__ void count_rule_batches(sts::train::RuleBatches batches, unsigned long long *stats) {
    const int phase = threadIdx.x;
    const unsigned *counts[] = {batches.actions.count, batches.effects.count, batches.normal.count, batches.decisions.count};
    const unsigned n = *counts[phase];
    if (!n) return;
    auto *out = stats + phase * 7;
    atomicAdd(out, 1ull);
    atomicAdd(out + 1, static_cast<unsigned long long>(n));
    const int bucket = n < 32 ? 0 : n < 128 ? 1 : n < 512 ? 2 : n < 2048 ? 3 : 4;
    atomicAdd(out + 2 + bucket, 1ull);
}
