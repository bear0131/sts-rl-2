#include "exit_cache.h"
#include <cuda_runtime.h>
#include <cub/device/device_select.cuh>
#include <algorithm>
#include <climits>
#include <new>

namespace {
constexpr int threads = 128;
constexpr unsigned lanes = 0xffffffffu;
int blocks(int count) {
    return (count + threads - 1) / threads;
}
int powerOfTwo(int value) {
    int p = 1;
    while (p < value)
        p *= 2;
    return p;
}

// Hashes determine probe locations only. Each successful match also compares
// every resource word. Numeric equality within a step treats +/-0 as equal;
// the persistent cache keys use the bytes of the earliest representative.
__device__ unsigned mix(unsigned value) {
    value ^= value >> 16;
    value *= 0x7feb352du;
    value ^= value >> 15;
    value *= 0x846ca68bu;
    return value ^ (value >> 16);
}
__device__ unsigned warpHash(const float *row, int width, bool numeric) {
    unsigned hash = 0;
    for (int c = 1 + (threadIdx.x & 31); c < width; c += 32) {
        const unsigned word = numeric && row[c] == 0 ? 0u : __float_as_uint(row[c]);
        hash ^= mix(word + 0x9e3779b9u * c);
    }
    for (int delta = 16; delta; delta /= 2)
        hash ^= __shfl_xor_sync(lanes, hash, delta);
    return hash;
}
struct Batch {
    int owners, width, limit, buckets;
    int2 *packet; // [first, end) in the persistent list of raw leaf destinations
    const float **source;
    float *owned;
    const std::int64_t *scopes;
    std::int64_t *leafIds;
    float *values;
    int *missingRows;
    ExitCounts *counts;
    int *rawGroup, *table, *first, *groupRows, *uniqueCount, *ownerPacket;
    int *cacheSlot, *position, *keyIndex;
    float *resolved;
    int2 *sizes, *offset;
};
struct Storage {
    int capacity, buckets, width;
    std::int64_t *scope;
    float *resources, *value;
    unsigned *hash;
    int *head, *next, *lru, *touched, *intermediate;
};

__global__ void bindBatch(Batch *current, Batch next) {
    *current = next;
}
__global__ void openPacket(const Batch *current, const int *rows, int capacity) {
    const auto &b = *current;
    int first = b.packet->y, n = *rows;
    if (n < 0 || n > capacity || n > b.owners * b.limit - first || (n && !b.values)) {
        b.counts->invalid = 1;
        n = 0;
    }
    *b.packet = make_int2(first, first + n);
}
__device__ void indexRow(const Batch &b, const float *features, const std::int64_t *ids, int row, int firstRow) {
    int i = row - firstRow;
    const float *src = features + size_t(i) * b.width;
    b.source[row] = src;
    b.leafIds[row] = ids[i];
    int owner = int(src[0]);
    if (owner < 0 || owner >= b.owners || float(owner) != src[0] || b.scopes[owner] <= 0) {
        atomicExch(&b.counts->invalid, 1);
        return;
    }
    int prev = atomicCAS(b.ownerPacket + owner, -1, firstRow);
    if (prev != -1 && prev != firstRow)
        atomicExch(&b.counts->invalid, 1);
}
__device__ void groupRow(const Batch &b, int row) {
    int lane = threadIdx.x & 31;
    const float *input = b.source[row];
    int owner = int(input[0]);
    int index = warpHash(input, b.width, true) & (b.buckets - 1);
    for (int attempt = 0; attempt < b.buckets; ++attempt) {
        int slot = owner * b.buckets + index;
        int incumbent = -1;
        if (!lane)
            incumbent = atomicCAS(b.table + slot, -1, row);
        incumbent = __shfl_sync(lanes, incumbent, 0);
        bool same = true;
        if (incumbent >= 0) {
            const float *other = b.source[incumbent];
            for (int c = 1 + lane; c < b.width; c += 32)
                same &= input[c] == other[c];
        }
        if (__all_sync(lanes, same)) {
            if (!lane) {
                atomicMin(b.first + slot, row);
                b.rawGroup[row] = slot;
                if (incumbent < 0) {
                    int i = atomicAdd(b.uniqueCount + owner, 1);
                    if (i < b.limit) {
                        int key = owner * b.limit + i;
                        b.groupRows[key] = slot;
                        b.keyIndex[slot] = key;
                    } else
                        atomicExch(&b.counts->invalid, 1);
                }
            }
            return;
        }
        index = (index + 1) & (b.buckets - 1);
    }
    if (!lane) {
        b.rawGroup[row] = -1;
        atomicExch(&b.counts->invalid, 1);
    }
}

__device__ void lookupRow(const Batch &b, Storage s, int row) {
    int g = b.rawGroup[row];
    if (b.first[g] != row)
        return;
    int owner = g / b.buckets, lane = threadIdx.x & 31;
    const float *input = b.source[row];
    float *owned = b.owned + size_t(b.keyIndex[g]) * b.width;
    for (int c = lane; c < b.width; c += 32)
        owned[c] = input[c];
    std::uint64_t scope = b.scopes[owner];
    unsigned hash = warpHash(input, b.width, false) ^ mix(unsigned(scope)) ^ mix(unsigned(scope >> 32));
    int hit = -1;
    for (int k = s.head[hash & (s.buckets - 1)]; k >= 0; k = s.next[k]) {
        if (s.hash[k] != hash || s.scope[k] != scope)
            continue;
        const float *key = s.resources + size_t(k) * (s.width - 1);
        bool equal = true;
        for (int c = 1 + lane; c < b.width; c += 32)
            equal &= __float_as_uint(input[c]) == __float_as_uint(key[c - 1]);
        if (__all_sync(lanes, equal)) {
            hit = k;
            break;
        }
    }
    if (!lane) {
        b.source[row] = owned;
        b.cacheSlot[g] = hit;
        if (hit >= 0) {
            s.touched[hit] = 1;
            b.resolved[g] = s.value[hit];
        }
    }
}
__global__ void indexPacket(const Batch *current, const float *features, const std::int64_t *ids) {
    const auto &b = *current;
    if (b.counts->invalid) return;
    const int2 packet = *b.packet;
    for (int row = packet.x + blockIdx.x * blockDim.x + threadIdx.x; row < packet.y;
         row += gridDim.x * blockDim.x)
        indexRow(b, features, ids, row, packet.x);
}
template<bool probe> __global__ void processPacket(const Batch *current, Storage storage) {
    const auto &b = *current;
    if (b.counts->invalid) return;
    const int2 packet = *b.packet;
    for (int row = packet.x + (blockIdx.x * blockDim.x + threadIdx.x) / 32; row < packet.y;
         row += gridDim.x * blockDim.x / 32) {
        if constexpr (probe) lookupRow(b, storage, row);
        else groupRow(b, row);
    }
}
__device__ bool greaterGroup(Batch b, int left, int right) {
    if (left < 0 || right < 0)
        return left < 0 && right >= 0;
    const float *a = b.source[b.first[left]];
    const float *d = b.source[b.first[right]];
    for (int c = 1; c < b.width; ++c)
        if (a[c] != d[c])
            return a[c] > d[c];
    return false;
}
__global__ void orderGroups(Batch b) {
    if (b.counts->invalid)
        return;
    extern __shared__ int sorted[];
    int owner = blockIdx.x, n = min(b.uniqueCount[owner], b.limit);
    int rounded = 1;
    while (rounded < n)
        rounded *= 2;
    for (int i = threadIdx.x; i < rounded; i += blockDim.x)
        sorted[i] = i < n ? b.groupRows[owner * b.limit + i] : -1;
    __syncthreads();
    for (int width = 2; width <= rounded; width *= 2) {
        for (int stride = width / 2; stride; stride /= 2) {
            for (int pair = threadIdx.x; pair < rounded / 2; pair += blockDim.x) {
                int left = (pair / stride) * (2 * stride) + pair % stride, right = left + stride;
                int a = sorted[left], d = sorted[right];
                if ((left & width) ? greaterGroup(b, d, a) : greaterGroup(b, a, d)) {
                    sorted[left] = d;
                    sorted[right] = a;
                }
            }
            __syncthreads();
        }
    }
    if (!threadIdx.x) {
        int hits = 0, misses = 0;
        for (int i = 0; i < n; ++i) {
            int g = sorted[i];
            b.position[g] = b.cacheSlot[g] < 0 ? misses++ : hits++;
        }
        b.sizes[owner] = make_int2(hits, misses);
    }
}
__global__ void countGroups(Batch b) {
    if (b.counts->invalid)
        return;
    int2 total = make_int2(0, 0);
    for (int o = 0; o < b.owners; ++o) {
        b.offset[o] = total;
        total.x += b.sizes[o].x;
        total.y += b.sizes[o].y;
    }
    b.counts->distinct = total.x + total.y;
    b.counts->misses = total.y;
}
struct Untouched {
    const int *touched;
    __device__ bool operator()(int slot) const {
        return !touched[slot];
    }
};
__global__ void compact(Batch b, Storage s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (b.counts->invalid || i >= b.owners * b.limit || i % b.limit >= b.uniqueCount[i / b.limit])
        return;
    int g = b.groupRows[i], hit = b.cacheSlot[g];
    int2 offset = b.offset[i / b.limit];
    if (hit < 0) {
        int m = offset.y + b.position[g];
        b.position[g] = m;
        b.missingRows[m] = b.first[g];
    } else {
        int hits = b.counts->distinct - b.counts->misses;
        s.intermediate[s.capacity - hits + offset.x + b.position[g]] = hit;
    }
}
template <bool hits> __global__ void publish(const Batch *current, const float *scores) {
    const auto &b = *current;
    if (b.counts->invalid) return;
    const int2 packet = *b.packet;
    for (int row = (hits ? packet.x : 0) + blockIdx.x * blockDim.x + threadIdx.x; row < packet.y;
         row += gridDim.x * blockDim.x) {
        int g = b.rawGroup[row];
        if ((b.cacheSlot[g] >= 0) == hits)
            b.values[b.leafIds[row]] = hits ? b.resolved[g] : scores[b.position[g]];
    }
}
__device__ void storeOne(Batch b, Storage s, const float *scores, int m) {
    int row = b.missingRows[m], slot = s.intermediate[m % s.capacity], lane = threadIdx.x & 31;
    const float *input = b.source[row];
    std::uint64_t scope = b.scopes[int(input[0])];
    unsigned hash = warpHash(input, b.width, false) ^ mix(unsigned(scope)) ^ mix(unsigned(scope >> 32));
    if (!lane) {
        s.hash[slot] = hash;
        s.scope[slot] = scope;
        s.value[slot] = scores[m];
    }
    for (int c = 1 + lane; c < b.width; c += 32)
        s.resources[size_t(slot) * (b.width - 1) + c - 1] = input[c];
}
__global__ void storeMisses(Batch b, Storage s, const float *scores) {
    if (b.counts->invalid)
        return;
    int count = b.counts->misses, first = max(0, count - s.capacity);
    for (int m = first + (blockIdx.x * blockDim.x + threadIdx.x) / 32; m < count;
         m += gridDim.x * blockDim.x / 32)
        storeOne(b, s, scores, m);
}
__global__ void gatherMisses(Batch b, float *destination) {
    int lane = threadIdx.x & 31;
    for (int m = (blockIdx.x * blockDim.x + threadIdx.x) / 32; m < b.counts->misses;
         m += gridDim.x * blockDim.x / 32) {
        const float *src = b.source[b.missingRows[m]];
        for (int c = lane; c < b.width; c += 32)
            destination[size_t(m) * b.width + c] = src[c];
    }
}
__global__ void initialOrder(Storage s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < s.capacity)
        s.lru[i] = i;
}
__global__ void reindex(Batch b, Storage s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.capacity)
        return;
    if (!b.counts->invalid)
        s.lru[i] = s.intermediate[(i + b.counts->misses) % s.capacity];
    if (s.scope[i])
        s.next[i] = atomicExch(s.head + (s.hash[i] & (s.buckets - 1)), i);
}
} // namespace

struct ExitCache {
    int maxOwners, maxRows, workerBlocks;
    cudaStream_t stream;
    Batch b{};
    Batch *current = nullptr;
    Storage s{};
    int *selected = nullptr;
    void *scan = nullptr;
    size_t scanBytes = 0;
    enum Phase { Idle, Receiving, Sealed } phase = Idle;
    void *allocations[32]{};
    int used = 0;
    template <class T> cudaError_t alloc(T *&p, size_t n) {
        void *memory = nullptr;
        auto err = cudaMalloc(&memory, std::max<size_t>(1, n) * sizeof(T));
        if (err == cudaSuccess) {
            p = static_cast<T *>(memory);
            allocations[used++] = memory;
        }
        return err;
    }
    ~ExitCache() {
        for (int i = 0; i < used; ++i)
            cudaFree(allocations[i]);
    }
};
#define TRY(call)                                                                                            \
    do {                                                                                                     \
        cudaError_t e = (call);                                                                              \
        if (e != cudaSuccess)                                                                                \
            return e;                                                                                        \
    } while (false)
static cudaError_t allocateCache(ExitCache &c, int owners, int limit, int width, int capacity) {
    auto &b = c.b;
    auto &s = c.s;
    c.maxOwners = owners;
    c.maxRows = owners * limit;
    int device;
    TRY(cudaGetDevice(&device));
    TRY(cudaDeviceGetAttribute(&c.workerBlocks, cudaDevAttrMultiProcessorCount, device));
    b.width = s.width = width;
    b.limit = limit;
    b.buckets = powerOfTwo(limit * 2);
    s.capacity = capacity;
    s.buckets = powerOfTwo(std::max(1, capacity * 2));
    size_t groups = size_t(owners) * b.buckets;
    TRY(c.alloc(b.rawGroup, c.maxRows));
    TRY(c.alloc(c.current, 1));
    TRY(c.alloc(b.table, groups));
    TRY(c.alloc(b.first, groups));
    TRY(c.alloc(b.groupRows, c.maxRows));
    TRY(c.alloc(b.uniqueCount, owners));
    TRY(c.alloc(b.ownerPacket, owners));
    TRY(c.alloc(b.source, c.maxRows));
    TRY(c.alloc(b.leafIds, c.maxRows));
    TRY(c.alloc(b.missingRows, c.maxRows));
    TRY(c.alloc(b.owned, size_t(c.maxRows) * width));
    TRY(c.alloc(b.packet, 1));
    TRY(c.alloc(b.keyIndex, groups));
    TRY(c.alloc(b.cacheSlot, groups));
    TRY(c.alloc(b.position, groups));
    TRY(c.alloc(b.resolved, groups));
    TRY(c.alloc(b.sizes, owners));
    TRY(c.alloc(b.offset, owners));
    TRY(c.alloc(s.scope, capacity));
    TRY(c.alloc(s.resources, size_t(capacity) * (width - 1)));
    TRY(c.alloc(s.value, capacity));
    TRY(c.alloc(s.hash, capacity));
    TRY(c.alloc(s.head, s.buckets));
    TRY(c.alloc(s.next, capacity));
    TRY(c.alloc(s.lru, capacity));
    TRY(c.alloc(s.touched, capacity));
    TRY(c.alloc(s.intermediate, capacity));
    TRY(c.alloc(c.selected, 1));
    TRY(cudaMemsetAsync(s.scope, 0, size_t(capacity) * sizeof(*s.scope), c.stream));
    TRY(cudaMemsetAsync(s.head, 0xff, size_t(s.buckets) * sizeof(int), c.stream));
    if (capacity) {
        initialOrder<<<blocks(capacity), threads, 0, c.stream>>>(s);
        TRY(cudaGetLastError());
        TRY(cub::DeviceSelect::If(nullptr, c.scanBytes, s.lru, s.intermediate, c.selected, capacity,
                                  Untouched{s.touched}, c.stream));
        unsigned char *mem = nullptr;
        TRY(c.alloc(mem, c.scanBytes));
        c.scan = mem;
    }
    return cudaSuccess;
}
extern "C" cudaError_t stsExitCreate(ExitCache **out, int owners, int limit, int width, std::uint64_t bytes,
                                     cudaStream_t stream) {
    if (!out || owners < 1 || limit < 1 || limit > 1024 || owners > INT_MAX / (32 * powerOfTwo(limit * 2)) ||
        width < 2 || width > 65536)
        return cudaErrorInvalidValue;
    auto cap = bytes / (524ull + 4ull * (width - 1));
    if (cap > (1u << 28))
        return cudaErrorInvalidValue;
    *out = nullptr;
    auto *c = new (std::nothrow) ExitCache{};
    if (!c)
        return cudaErrorMemoryAllocation;
    c->stream = stream;
    auto err = allocateCache(*c, owners, limit, width, int(cap));
    if (err != cudaSuccess) {
        delete c;
        return err;
    }
    *out = c;
    return cudaSuccess;
}
extern "C" cudaError_t stsExitDestroy(ExitCache *c) {
    delete c;
    return cudaSuccess;
}
extern "C" cudaError_t stsExitBegin(ExitCache *c, const std::int64_t *scopes, float *values, int owners,
                                    ExitCounts *counts) {
    if (!c || c->phase != ExitCache::Idle || owners < 1 || owners > c->maxOwners || !counts || !scopes)
        return cudaErrorInvalidValue;
    auto &b = c->b;
    auto &s = c->s;
    auto st = c->stream;
    b.owners = owners;
    b.scopes = scopes;
    b.values = values;
    b.counts = counts;
    bindBatch<<<1, 1, 0, st>>>(c->current, b);
    TRY(cudaGetLastError());
    TRY(cudaMemsetAsync(counts, 0, sizeof(*counts), st));
    TRY(cudaMemsetAsync(b.packet, 0, sizeof(*b.packet), st));
    size_t groups = size_t(owners) * b.buckets;
    TRY(cudaMemsetAsync(b.table, 0xff, groups * sizeof(int), st));
    TRY(cudaMemsetAsync(b.first, 0x7f, groups * sizeof(int), st));
    TRY(cudaMemsetAsync(b.uniqueCount, 0, owners * sizeof(int), st));
    TRY(cudaMemsetAsync(b.ownerPacket, 0xff, owners * sizeof(int), st));
    TRY(cudaMemsetAsync(s.touched, 0, s.capacity * sizeof(int), st));
    c->phase = ExitCache::Receiving;
    return cudaSuccess;
}
extern "C" cudaError_t stsExitReceiveOnStream(ExitCache *c, const float *features, const std::int64_t *leafIds,
                                              const int *rows, int capacity, cudaStream_t st) {
    if (!c || c->phase != ExitCache::Receiving || !rows || capacity < 0 || capacity > c->maxRows ||
        (capacity && (!features || !leafIds)))
        return cudaErrorInvalidValue;
    const auto *b = c->current;
    openPacket<<<1, 1, 0, st>>>(b, rows, capacity);
    if (capacity) {
        // The rules that produce the next packet can be running on another
        // stream. Bound receiver CTAs by the device's SM count and walk only
        // this packet. A zero-row frame must not schedule one warp for every
        // leaf that could fit in the entire arena.
        int rowsGrid = std::min(blocks(capacity), c->workerBlocks);
        int warpGrid = std::min(blocks(capacity * 32), c->workerBlocks);
        indexPacket<<<rowsGrid, threads, 0, st>>>(b, features, leafIds);
        processPacket<false><<<warpGrid, threads, 0, st>>>(b, c->s);
        processPacket<true><<<warpGrid, threads, 0, st>>>(b, c->s);
        publish<true><<<rowsGrid, threads, 0, st>>>(b, nullptr);
    }
    return cudaGetLastError();
}
extern "C" cudaError_t stsExitSeal(ExitCache *c) {
    if (!c || c->phase != ExitCache::Receiving)
        return cudaErrorInvalidValue;
    auto &b = c->b;
    auto &s = c->s;
    auto st = c->stream;
    {
        orderGroups<<<b.owners, threads, powerOfTwo(b.limit) * sizeof(int), st>>>(b);
        countGroups<<<1, 1, 0, st>>>(b);
        if (s.capacity)
            TRY(cub::DeviceSelect::If(c->scan, c->scanBytes, s.lru, s.intermediate, c->selected, s.capacity,
                                      Untouched{s.touched}, st));
        compact<<<blocks(b.owners * b.limit), threads, 0, st>>>(b, s);
        TRY(cudaGetLastError());
    }
    c->phase = ExitCache::Sealed;
    return cudaSuccess;
}
extern "C" cudaError_t stsExitGather(ExitCache *c, float *destination) {
    if (!c || c->phase != ExitCache::Sealed || !destination)
        return cudaErrorInvalidValue;
    gatherMisses<<<std::min(1024, blocks(c->b.owners * c->b.limit * 32)), threads, 0, c->stream>>>(
        c->b, destination);
    return cudaGetLastError();
}
extern "C" cudaError_t stsExitFinish(ExitCache *c, const float *scores) {
    if (!c || c->phase != ExitCache::Sealed)
        return cudaErrorInvalidValue;
    auto &b = c->b;
    auto &s = c->s;
    auto st = c->stream;
    {
        publish<false><<<blocks(b.owners * b.limit), threads, 0, st>>>(c->current, scores);
        if (s.capacity) {
            storeMisses<<<std::min(1024, blocks(b.owners * b.limit * 32)), threads, 0, st>>>(b, s, scores);
            TRY(cudaMemsetAsync(s.head, 0xff, s.buckets * sizeof(int), st));
            reindex<<<blocks(s.capacity), threads, 0, st>>>(b, s);
        }
        TRY(cudaGetLastError());
    }
    c->phase = ExitCache::Idle;
    return cudaSuccess;
}
extern "C" cudaError_t stsExitAbandon(ExitCache *c) {
    if (!c || c->phase == ExitCache::Idle)
        return cudaErrorInvalidValue;
    c->phase = ExitCache::Idle;
    return cudaSuccess;
}
