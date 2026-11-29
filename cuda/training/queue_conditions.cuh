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
inline bool rulesReady(const unsigned long long *open, const sts::train::SearchQueues &queues) {
    const auto &pool = queues.pages;
    const int wordCount = (pool.count + 31) / 32;
    unsigned lane = threadIdx.x;
    // Low 32 bits hold the head index plus one. High bits are the ABA generation.
    bool work = openRoot(open);
    for (int i = lane; i < wordCount; i += 32) {
        if (readyWord(queues.rules.words + i) || readyWord(queues.effects.words + i) ||
            readyWord(queues.normal.words + i) || readyWord(queues.decisions.words + i)) {
            work = true;
            break;
        }
    }
    const bool live = __any_sync(~0u, work);
    const bool canSeed = hasWords(pool.unseeded, pool.games) && hasWords(pool.freeWords, wordCount);
    return live || canSeed;
}
inline void releaseWord(unsigned *address, unsigned value) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(address), "r"(value) : "memory");
}
}
extern "C" __global__ void room_rule_service_condition(unsigned long long flag, const unsigned long long *open,
        sts::train::SearchQueues queues, sts::train::SearchService *service) {
    const bool ready = rule_conditions::rulesReady(open, queues);
    if (!threadIdx.x) {
        rule_conditions::releaseWord(&service->independentRulesRunning, ready);
        cudaGraphSetConditional(flag, ready);
    }
}
extern "C" __global__ void room_begin_search_service(unsigned long long flag,
        const sts::train::SearchService *service, const int *counts) {
    cudaGraphSetConditional(flag, !service->teacherOwnsReceipt || counts[3] != 0);
}
extern "C" __global__ void room_return_teacher_receipt(sts::train::SearchService *service) {
    rule_conditions::releaseWord(&service->teacherFinished, 1);
}
// The two local producers have joined. Finish on quiescence even if the
// teacher stream hasn't run yet, so forward progress never requires overlap.
extern "C" __global__ void room_continue_search_service(unsigned long long flag, const unsigned long long *open,
        sts::train::SearchQueues queues, const sts::train::SearchService *service) {
    using namespace rule_conditions;
    if (!service->teacherOwnsReceipt) return;
    bool done = false;
    if (!threadIdx.x) done = readyWord(&service->teacherFinished) != 0;
    done = __shfl_sync(~0u, int(done), 0);
    bool ready = false;
    if (!done) {
        ready = rulesReady(open, queues) || queues.student.cursor->head != queues.student.cursor->tail ||
                hasWords(queues.student.pages.words, (queues.pages.count + 31) / 32);
    }
    if (!threadIdx.x) cudaGraphSetConditional(flag, ready);
}

struct CUgraphDeviceUpdatableNode_st;
extern "C" __device__ __attribute__((cudart_builtin)) int cudaGraphKernelNodeSetGridDim(CUgraphDeviceUpdatableNode_st *, dim3);
extern "C" __global__ void room_select_rule_stages(unsigned long long roots, unsigned long long seeds,
        unsigned long long actions, unsigned long long effects, unsigned long long normal, unsigned long long decisions,
        const unsigned long long *open, sts::train::BattlePages pool, sts::train::RuleBatches batches, CUgraphDeviceUpdatableNode_st *const *nodes, int normalBlocks) {
    using namespace rule_conditions;
    const bool root = openRoot(open);
    const bool canSeed = hasWords(pool.unseeded, pool.games) && hasWords(pool.freeWords, (pool.count + 31) / 32);
    if (!threadIdx.x) {
        // The claim snapshot is immutable until every selected consumer retires.
        const unsigned counts[] = {*batches.actions.count, *batches.effects.count,
                                   *batches.normal.count, *batches.decisions.count};
        const unsigned perBlock[] = {128, 32, 4, 32};
        for (int i = 0; i < 4; ++i) {
            if (!counts[i]) continue;
            unsigned blocks = (counts[i] + perBlock[i] - 1) / perBlock[i];
            if (i == 2) blocks = min(blocks, unsigned(normalBlocks));
            if (cudaGraphKernelNodeSetGridDim(nodes[i], dim3(blocks, 1, 1))) asm volatile("trap;");
        }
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
