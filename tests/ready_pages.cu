#include <cuda_runtime.h>
#include "training/ready_pages.cuh"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace sts::train;
namespace {
constexpr int pageCount = 97, tile = 13;
struct Fixture {
    unsigned ruleWords[4], studentWords[4], counts[2];
    int owners[pageCount], claimed[2][pageCount], fifo[128], taken[pageCount + tile];
    StudentCursor cursor;
};
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
__global__ void publishParity(ReadyPages pages, int parity) {
    const int page = 2 * int(threadIdx.x) + parity;
    if (page >= pages.count) return;
    pages.tasks[page] = page;
    publishPage(pages, page);
}
__global__ void publishReused(ReadyPages pages, const int *taken) {
    const int page = taken[threadIdx.x];
    pages.tasks[page] = pageCount + page;
    publishPage(pages, page);
}
__global__ void consume(StudentReady queue, int expected, int *taken) {
    const int n = studentCount(queue, blockDim.x);
    if (n != expected) asm volatile("trap;");
    if (threadIdx.x < n) taken[threadIdx.x] = studentTask(queue, threadIdx.x);
    __syncthreads();
    if (!threadIdx.x) queue.cursor->head += n;
}
void checkPages(std::vector<int> ids) {
    std::sort(ids.begin(), ids.end());
    if (ids.size() != pageCount) throw std::runtime_error("missing or extra pages");
    for (int i = 0; i < pageCount; ++i)
        if (ids[i] != i) throw std::runtime_error("page duplicated or stale");
}
void exercise(Fixture &f, cudaStream_t a, cudaStream_t b) {
    ReadyPages rules{f.ruleWords, f.owners, pageCount};
    StudentReady student{{f.studentWords, f.owners, pageCount}, f.fifo, &f.cursor, 127};
    RuleBatch first{&f.counts[0], f.claimed[0]}, second{&f.counts[1], f.claimed[1]};
    publishParity<<<1,64,0,a>>>(rules, 0);
    publishParity<<<1,64,0,b>>>(rules, 1);
    rollout_collect_rules<<<1,128,0,a>>>(rules, first);
    rollout_collect_rules<<<1,128,0,b>>>(rules, second);
    check(cudaDeviceSynchronize());
    // A publication after a word was scanned may legitimately appear one pass later.
    rollout_collect_rules<<<1,128,0,a>>>(rules, first);
    check(cudaStreamSynchronize(a));
    std::vector<int> ids;
    for (int i = 0; i < 2; ++i) {
        if (f.counts[i] > pageCount) throw std::runtime_error("rule batch overflow");
        ids.insert(ids.end(), f.claimed[i], f.claimed[i] + f.counts[i]);
    }
    checkPages(ids);

    f.cursor.head = f.cursor.tail = 0xfffffff7ull;
    publishParity<<<1,64,0,a>>>(student.pages, 0);
    publishParity<<<1,64,0,b>>>(student.pages, 1);
    check(cudaDeviceSynchronize());
    rollout_collect_students<<<1,128,0,a>>>(student);
    consume<<<1,tile,0,a>>>(student, tile, f.taken);
    publishReused<<<1,tile,0,a>>>(student.pages, f.taken);
    rollout_collect_students<<<1,128,0,a>>>(student);
    consume<<<1,pageCount-tile,0,a>>>(student, pageCount - tile, f.taken + tile);
    consume<<<1,32,0,a>>>(student, tile, f.taken + pageCount);
    consume<<<1,32,0,a>>>(student, 0, f.taken);
    check(cudaStreamSynchronize(a));
    checkPages(std::vector<int>(f.taken, f.taken + pageCount));
    std::vector<int> reused(f.taken + pageCount, f.taken + pageCount + tile);
    std::vector<int> expected(f.taken, f.taken + tile);
    for (int &id : expected) id += pageCount;
    std::sort(expected.begin(), expected.end());
    std::sort(reused.begin(), reused.end());
    if (reused != expected) throw std::runtime_error("reused pages overtook waiting students");
}
}
int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        Fixture *data;
        check(cudaMallocManaged(&data, sizeof(Fixture)));
        *data = Fixture{};
        cudaStream_t a, b;
        check(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
        exercise(*data, a, b);
        check(cudaStreamDestroy(a));
        check(cudaStreamDestroy(b));
        check(cudaFree(data));
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
