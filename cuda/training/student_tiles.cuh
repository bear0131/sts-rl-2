#pragma once
#include "training/student_tiles.h"
#include "training/student_admission.h"
#include "training/queue_conditions.cuh"
extern "C" __global__ void room_group_students(sts::train::StudentWork *work,
        const sts::train::StudentRow *rows, const int *prefixLengths, int *ids, int capacity) {
    using namespace sts::train;
    const int row = blockIdx.x;
    if (row >= work->counts[0]) return;
    const auto &r = rows[row];
    int last = 0;
    for (int i = threadIdx.x; i < studentSlots; i += 32)
        last = max(last, r.positions[i]);
    last = __reduce_max_sync(~0u, last);
    if (!threadIdx.x) {
        const int width = last + 1;
        const int group = r.changed ? 5 : prefixLengths[r.owner] > commonPrefix ? 4 :
                          width > 64 ? 3 : width > 32 ? 2 : width > 16 ? 1 : 0;
        ids[group * capacity + atomicAdd(work->sizes + group, 1)] = row;
    }
}
extern "C" __global__ void room_student_group_condition(unsigned long long flag,
        const sts::train::StudentWork *work, int group) {
    cudaGraphSetConditional(flag, work->offsets[group] < work->sizes[group]);
}
extern "C" __global__ void room_load_student_tile(const sts::train::StudentWork *work, int group, int capacity,
        const int *ids, const sts::train::StudentRow *src, const float *features, const bool *visible,
        sts::train::StudentRow *dst, float *tileFeatures, bool *tileVisible, int width) {
    using namespace sts::train;
    const int i = blockIdx.x, pos = work->offsets[group] + i;
    const bool active = pos < work->sizes[group];
    // Duplicate a valid row for padded tensor lanes. A negative task excludes them from sampling.
    const int row = ids[group * capacity + (active ? pos : work->offsets[group])];
    const auto *source = reinterpret_cast<const unsigned char *>(src + row);
    auto *target = reinterpret_cast<unsigned char *>(dst + i);
    for (int j = threadIdx.x; j < sizeof(StudentRow); j += blockDim.x) target[j] = source[j];
    for (int j = threadIdx.x; j < width * 64; j += blockDim.x)
        tileFeatures[i * width * 64 + j] = features[row * studentSlots * 64 + j];
    for (int j = threadIdx.x; j < width; j += blockDim.x)
        tileVisible[i * width + j] = visible[row * studentSlots + j];
    __syncthreads();
    if (!active && !threadIdx.x) dst[i].task = -1;
}
extern "C" __global__ void room_next_student_tile(unsigned long long flag, sts::train::StudentWork *work,
                                                   int group, int rows) {
    work->offsets[group] += rows;
    cudaGraphSetConditional(flag, work->offsets[group] < work->sizes[group]);
}
extern "C" __global__ void room_student_grid(unsigned long long tiny, unsigned long long small,
        unsigned long long medium, unsigned long long large, const int *totals) {
    using namespace sts::train;
    const int rows = totals[4];
    // All tiers share one packed frame. Wide selection rows can promote a packet.
    int demand = max(rows, (totals[0] + 23) / 24);
    demand = max(demand, (totals[1] + 7) / 8);
    demand = max(demand, (totals[5] + 7) / 8);
    cudaGraphSetConditional(tiny, rows && demand <= studentGridRows[0]);
    cudaGraphSetConditional(small, rows && demand > studentGridRows[0] && demand <= studentGridRows[1]);
    cudaGraphSetConditional(medium, rows && demand > studentGridRows[1] && demand <= studentGridRows[2]);
    cudaGraphSetConditional(large, rows && demand > studentGridRows[2]);
}
// Only the producer advances the FIFO. It can defer a small speculative
// packet while the consumer is busy. The demand path always drains the tail.
extern "C" __global__ void room_need_student_frame(unsigned long long flag, const sts::train::StudentWork *work) {
    cudaGraphSetConditional(flag, !work->counts[0]);
}
// Estimate the number of independent pages that another rule sweep can
// advance. One slow effect must not hold a ready packet at the tail.
extern "C" __global__ void room_fill_student_from_rules(unsigned long long advance,
        const unsigned long long *open, sts::train::SearchQueues q, int preferredRows,
        const sts::train::SearchService *service) {
    using namespace rule_conditions;
    const int ready = static_cast<int>(q.student.cursor->tail - q.student.cursor->head);
    bool more = false;
    unsigned returned = 0;
    if (!threadIdx.x && service->teacherOwnsReceipt) returned = readyWord(&service->teacherFinished);
    if (ready < preferredRows && !__shfl_sync(~0u, returned, 0)) {
        const int words = (q.pages.count + 31) / 32;
        int pages = 0, free = 0, unseeded = 0;
        for (int i = threadIdx.x; i < words; i += 32) {
            pages += __popc(readyWord(q.rules.words + i) | readyWord(q.effects.words + i) |
                            readyWord(q.normal.words + i) | readyWord(q.decisions.words + i));
            free += __popc(readyWord(q.pages.freeWords + i));
        }
        for (int g = threadIdx.x; g < q.pages.games; g += 32)
            unseeded += readyWord(q.pages.unseeded + g);
        pages = __reduce_add_sync(~0u, pages);
        free = __reduce_add_sync(~0u, free);
        unseeded = __reduce_add_sync(~0u, unseeded);
        const bool opening = openRoot(open);
        // With no ready row, advance any runnable work. With an underfilled
        // frame, ask for enough producers to double it or fill the deficit.
        const int needed = ready ? min(preferredRows - ready, max(32, ready)) : 1;
        more = pages + min(free, unseeded) >= needed || (opening && (!ready || free));
    }
    if (!threadIdx.x) cudaGraphSetConditional(advance, more);
}
extern "C" __global__ void room_prefetch_student_frame(unsigned long long flag, sts::train::StudentReady ready,
        int preferredRows) {
    cudaGraphSetConditional(flag, ready.cursor->tail - ready.cursor->head >= preferredRows);
}
extern "C" __global__ void room_consume_student_frame(unsigned long long flag, const sts::train::StudentWork *work) {
    cudaGraphSetConditional(flag, work->counts[0] != 0);
}
extern "C" __global__ void room_retire_student_frame(sts::train::StudentWork *work,
        sts::train::StudentTraffic *traffic, sts::train::SearchService *service) {
    const int n = work->counts[0];
    ++traffic->packets;
    traffic->decisions += n;
    ++traffic->issued;
    ++traffic->sinceReceipt;
    if (service->teacherOwnsReceipt && !rule_conditions::readyWord(&service->teacherFinished)) {
        ++service->overlapPackets;
        service->overlapDecisions += n;
    }
    work->counts[0] = 0;
}
extern "C" __global__ void room_note_prefetch(const sts::train::StudentWork *work, sts::train::StudentTraffic *traffic) {
    traffic->prefetchedPackets += work->counts[0] != 0;
    traffic->prefetchedRows += work->counts[0];
}
extern "C" __global__ void room_student_delivery(unsigned long long drain, unsigned long long dispatch,
        sts::train::StudentTraffic *traffic, const sts::train::SearchService *service) {
    const bool issued = traffic->issued != 0;
    const bool collect = !issued || traffic->sinceReceipt >= 8;
    traffic->issued = 0;
    if (collect) traffic->sinceReceipt = 0;
    const bool overlap = service->teacherOwnsReceipt != 0;
    const bool returned = overlap && rule_conditions::readyWord(&service->teacherFinished);
    cudaGraphSetConditional(dispatch, collect && !overlap);
    cudaGraphSetConditional(drain, issued && !returned && !collect);
}
