#pragma once
#include "training/ready_pages.cuh"
#include "training/student_admission.h"

// Inclusive scan across one warp. The first warp also scans the warp totals.
__device__ inline int studentWarpSum(int n) {
    for (int step = 1; step < 32; step *= 2) {
        const int other = __shfl_up_sync(~0u, n, step);
        if ((threadIdx.x & 31) >= step) n += other;
    }
    return n;
}
extern "C" __global__ void rollout_admit_student_packet(sts::train::StudentReady queue,
        const sts::train::StudentCharges *charges, int rowLimit, int tokenLimit, int variantLimit, int *admitted) {
    using namespace sts::train;
    __shared__ int tokensByWarp[32], variantsByWarp[32];
    const int n = studentCount(queue, rowLimit), word = threadIdx.x, lane = word & 31, warp = word / 32;
    const int rows = min(32, max(0, n - 32 * word));
    const StudentCharges masks = rows ? charges[word] : StudentCharges{};
    const int tokens = rows * normalStudentTokens + __popc(masks.selections) * (selectionStudentTokens - normalStudentTokens);
    const int variants = __popc(masks.growing);
    int endTokens = studentWarpSum(tokens), endVariants = studentWarpSum(variants);
    if (lane == 31) { tokensByWarp[warp] = endTokens; variantsByWarp[warp] = endVariants; }
    if (!word) *admitted = n;
    __syncthreads();
    if (!warp) {
        const int t = studentWarpSum(lane < blockDim.x / 32 ? tokensByWarp[lane] : 0);
        const int v = studentWarpSum(lane < blockDim.x / 32 ? variantsByWarp[lane] : 0);
        tokensByWarp[lane] = t;
        variantsByWarp[lane] = v;
    }
    __syncthreads();
    if (warp) { endTokens += tokensByWarp[warp - 1]; endVariants += variantsByWarp[warp - 1]; }
    if (endTokens <= tokenLimit && endVariants <= variantLimit) return;
    int t = endTokens - tokens, v = endVariants - variants;
    if (t > tokenLimit || v > variantLimit) return;
    // Only the word containing the first row that cannot fit enters this loop.
    for (int i = 0; i < rows; ++i) {
        t += masks.selections & (1u << i) ? selectionStudentTokens : normalStudentTokens;
        v += (masks.growing >> i) & 1u;
        if (t > tokenLimit || v > variantLimit) { *admitted = 32 * word + i; return; }
    }
}
