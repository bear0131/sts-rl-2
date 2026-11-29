#pragma once

// Driver-loaded NVRTC modules use the compiler builtin declared by
// cuda_device_runtime_api.h. The room module supplies its own headers.
extern "C" __device__ __attribute__((cudart_builtin)) void cudaGraphSetConditional(unsigned long long, unsigned int);

extern "C" __global__ void room_rule_pages_condition(unsigned long long flag, const unsigned long long *open,
        const unsigned *running, int wordCount, const unsigned long long *fresh, const unsigned long long *freePages,
        int shards) {
    unsigned lane = threadIdx.x;
    // Low 32 bits hold the head index plus one. High bits are the ABA generation.
    bool work = lane == 0 && unsigned(atomicAdd(const_cast<unsigned long long *>(open), 0ull));
    for (int i = lane; i < wordCount; i += 32) {
        unsigned word;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(word) : "l"(running + i) : "memory");
        if (word) { work = true; break; }
    }
    bool waiting = false, page = false;
    for (int i = lane; i < shards; i += 32) {
        waiting |= unsigned(atomicAdd(const_cast<unsigned long long *>(fresh + i), 0ull)) != 0;
        page |= unsigned(atomicAdd(const_cast<unsigned long long *>(freePages + i), 0ull)) != 0;
    }
    const bool live = __any_sync(~0u, work);
    const bool freshWork = __any_sync(~0u, waiting);
    const bool freePage = __any_sync(~0u, page);
    if (!lane) cudaGraphSetConditional(flag, live || (freshWork && freePage));
}

extern "C" __global__ void room_packet_condition(unsigned long long flag, const int *search,
        const sts::train::RoomBatch *rooms, int *previousDelivery) {
    const bool model = search[4] || search[5] || rooms->policy.count || rooms->battle.count;
    const bool delivery = search[11] != *previousDelivery;
    bool expired = false;
    for (int count : rooms->expired) expired |= count != 0;
    const bool retry = search[3] && !model && !delivery && !expired;
    if (!retry) *previousDelivery = search[11];
    cudaGraphSetConditional(flag, retry);
}
