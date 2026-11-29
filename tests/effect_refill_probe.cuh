#pragma once
#include "training/effect_refill.cuh"

struct RefillCheck {
    unsigned words[3];
    int tasks[67], visits[67], errors;
};

extern "C" __global__ void test_live_refill(RefillCheck *f) {
    using namespace sts::train;
    const int t = threadIdx.x;
    const bool free = t % 4 == 0;
    const int held = free ? -1 : 200 + t;
    ReadyPages pages{f->words, f->tasks, 67};
    if (!t) f->errors = 0;
    if (t < 3) f->words[t] = 0;
    __syncthreads();
    unsigned tile = 0;
    if (refillEffect(pages, tile, held) != held) atomicAdd(&f->errors, 1);
    __syncthreads();
    for (int generation = 0; generation < 2; ++generation) {
        if (t < 67) {
            f->visits[t] = 0;
            f->tasks[t] = 67 * generation + t;
            if (!generation || t % 3 == 0) publishPage(pages, t);
        }
        __syncthreads();
        // In every warp 24 slow lanes remain busy across all refills.
        for (int attempt = 0; attempt < 16; ++attempt) {
            int job = refillEffect(pages, tile, held);
            if (!free && job != held) atomicAdd(&f->errors, 1);
            if (free && job >= 0) {
                const int page = job - 67 * generation;
                if (unsigned(page) < 67) atomicAdd(f->visits + page, 1);
                else atomicAdd(&f->errors, 1);
            }
        }
        __syncthreads();
        if (t < 67 && f->visits[t] != int(!generation || t % 3 == 0)) atomicAdd(&f->errors, 1);
        if (t < 3 && f->words[t]) atomicAdd(&f->errors, 1);
        __syncthreads();
    }
}
