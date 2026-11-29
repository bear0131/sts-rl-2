#pragma once
#include "training/ready_pages.h"

// Driver-loaded NVRTC modules use the compiler builtin declared by
// cuda_device_runtime_api.h. The room module supplies its own headers.
extern "C" __device__ __attribute__((cudart_builtin)) void cudaGraphSetConditional(unsigned long long, unsigned int);

namespace rule_conditions {
inline unsigned readyWord(const unsigned *address) {
    unsigned word;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(word) : "l"(address) : "memory");
    return word;
}
inline bool hasWords(const unsigned *words, int count) {
    bool work = false;
    for (int i = threadIdx.x; i < count; i += 32)
        if (readyWord(words + i)) { work = true; break; }
    return __any_sync(~0u, work);
}
inline bool openRoot(const unsigned long long *head) {
    unsigned long long value = 0;
    if (!threadIdx.x)
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(value) : "l"(head) : "memory");
    return __any_sync(~0u, unsigned(value) != 0);
}
}
extern "C" __global__ void room_rule_service_condition(unsigned long long flag, const unsigned long long *open,
        const unsigned *actions, const unsigned *effects, const unsigned *normal, const unsigned *decisions, int wordCount,
        sts::train::BattlePages pool) {
    using namespace rule_conditions;
    unsigned lane = threadIdx.x;
    // Low 32 bits hold the head index plus one. High bits are the ABA generation.
    bool work = openRoot(open);
    for (int i = lane; i < wordCount; i += 32) {
        if (readyWord(actions + i) || readyWord(effects + i) || readyWord(normal + i) || readyWord(decisions + i)) {
            work = true;
            break;
        }
    }
    const bool live = __any_sync(~0u, work);
    const bool canSeed = hasWords(pool.unseeded, pool.games) && hasWords(pool.freeWords, wordCount);
    if (!lane) cudaGraphSetConditional(flag, live || canSeed);
}

extern "C" __global__ void room_select_rule_stages(unsigned long long roots, unsigned long long seeds,
        unsigned long long actions, unsigned long long effects, unsigned long long normal, unsigned long long decisions,
        const unsigned long long *open, sts::train::BattlePages pool, sts::train::RuleBatches batches) {
    using namespace rule_conditions;
    const bool root = openRoot(open);
    const bool canSeed = hasWords(pool.unseeded, pool.games) && hasWords(pool.freeWords, (pool.count + 31) / 32);
    if (!threadIdx.x) {
        cudaGraphSetConditional(roots, root);
        cudaGraphSetConditional(seeds, canSeed);
        cudaGraphSetConditional(actions, *batches.actions.count != 0);
        cudaGraphSetConditional(effects, *batches.effects.count != 0);
        cudaGraphSetConditional(normal, *batches.normal.count != 0);
        cudaGraphSetConditional(decisions, *batches.decisions.count != 0);
    }
}

extern "C" __global__ void room_begin_student_drain(unsigned long long drain) {
    cudaGraphSetConditional(drain, 1);
}

extern "C" __global__ void room_packet_condition(unsigned long long flag, unsigned long long drain, const int *search,
        const sts::train::RoomBatch *rooms, int *previousDelivery) {
    const bool model = search[4] || search[5] || rooms->policy.count || rooms->battle.count;
    const bool delivery = search[11] != *previousDelivery;
    bool expired = false;
    for (int count : rooms->expired) expired |= count != 0;
    const bool retry = search[3] && !model && !delivery && !expired;
    if (!retry) {
        *previousDelivery = search[11];
        cudaGraphSetConditional(drain, 0);
    }
    cudaGraphSetConditional(flag, retry);
}
