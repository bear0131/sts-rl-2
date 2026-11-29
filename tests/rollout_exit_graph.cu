#include "exit_cache.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

struct FrameLoop;
extern "C" int make_loop(FrameLoop **, cudaGraph_t, const long long *, int);
extern "C" int run_loop(FrameLoop *, cudaStream_t);
extern "C" void release_loop(FrameLoop *);

namespace {
void check(cudaError_t error) {
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
struct Fixture {
    std::int64_t scopes[3], ids[3];
    long long loop[29];
    int rows, early[4], otherLane;
    ExitCounts counts;
    float features[6], values[3], requests[6], scores[3];
};
__global__ void seed(Fixture *f) {
    f->rows = 3;
    for (int i = 0; i < 3; ++i) {
        f->scopes[i] = 11 + i;
        f->ids[i] = i;
        f->features[2 * i] = float(i);
        f->features[2 * i + 1] = float(i);
        f->scores[i] = float(i + 7);
    }
}
__global__ void arm(Fixture *f) {
    f->loop[0] = 1;
    f->loop[2] = 1;
    f->loop[28] = 4;
    for (float &value : f->values)
        value = -1;
}
// Reuse the very same two words for three different owners. The device picks
// both the owner and packet length after the preceding iteration completes.
__global__ void produce(Fixture *f) {
    int step = int(f->loop[5]);
    f->rows = step != 1;
    int owner = step == 0 ? 2 : step == 2 ? 1 : 0;
    f->ids[0] = owner;
    f->features[0] = float(owner);
    f->features[1] = owner == 1 ? 11.f : float(owner);
}
__global__ void observe(Fixture *f) {
    int step = int(f->loop[5]++);
    f->early[step] = f->otherLane == step + 1 && f->values[2] == 9 && f->values[1] == -1 &&
                     f->values[0] == (step == 3 ? 7 : -1);
    // The final producer row overwrites the only address the miss used.
}
__global__ void advanceOtherLane(Fixture *f) {
    ++f->otherLane;
}
void verify(cudaStream_t stream) {
    Fixture *f = nullptr;
    check(cudaMallocManaged(&f, sizeof(Fixture)));
    check(cudaMemsetAsync(f, 0, sizeof(Fixture), stream));
    ExitCache *cache = nullptr;
    check(stsExitCreate(&cache, 3, 8, 2, 8 * (524 + 4), stream));
    seed<<<1, 1, 0, stream>>>(f);
    check(stsExitBegin(cache, f->scopes, f->values, 3, &f->counts));
    check(stsExitReceiveOnStream(cache, f->features, f->ids, &f->rows, 3, stream));
    check(stsExitSeal(cache));
    check(stsExitFinish(cache, f->scores));

    arm<<<1, 1, 0, stream>>>(f);
    check(stsExitBegin(cache, f->scopes, f->values, 3, &f->counts));
    cudaStream_t producer, receiver;
    cudaEvent_t packetReady, packetRead;
    check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&receiver, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&packetReady, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&packetRead, cudaEventDisableTiming));
    check(cudaStreamBeginCapture(producer, cudaStreamCaptureModeThreadLocal));
    produce<<<1, 1, 0, producer>>>(f);
    check(cudaEventRecord(packetReady, producer));
    check(cudaStreamWaitEvent(receiver, packetReady, 0));
    check(stsExitReceiveOnStream(cache, f->features, f->ids, &f->rows, 1, receiver));
    check(cudaEventRecord(packetRead, receiver));
    advanceOtherLane<<<1, 1, 0, producer>>>(f);
    check(cudaStreamWaitEvent(producer, packetRead, 0));
    observe<<<1, 1, 0, producer>>>(f);
    cudaGraph_t frame;
    check(cudaStreamEndCapture(producer, &frame));
    check(cudaEventDestroy(packetRead));
    check(cudaEventDestroy(packetReady));
    check(cudaStreamDestroy(receiver));
    check(cudaStreamDestroy(producer));
    FrameLoop *loop = nullptr;
    check(cudaError_t(make_loop(&loop, frame, f->loop, 0)));
    check(cudaError_t(run_loop(loop, stream)));
    check(stsExitSeal(cache));
    check(stsExitGather(cache, f->requests));
    check(stsExitFinish(cache, f->scores));
    check(cudaStreamSynchronize(stream));
    bool ok = f->counts.invalid == 0 && f->counts.distinct == 3 && f->counts.misses == 1 &&
              f->requests[0] == 1 && f->requests[1] == 11 && f->values[1] == 7 && f->loop[5] == 4;
    for (int x : f->early)
        ok &= x == 1;
    // Reuse the captured producer and packet addresses with a new target and
    // new game scopes. No graph node may retain the first round's destinations.
    Fixture *second = nullptr;
    check(cudaMallocManaged(&second, sizeof(Fixture)));
    for (int i = 0; i < 3; ++i) {
        second->scopes[i] = 81 + i;
        second->values[i] = -23;
        f->values[i] = -17;
    }
    f->loop[5] = 0;
    f->otherLane = 0;
    check(stsExitBegin(cache, second->scopes, second->values, 3, &second->counts));
    check(cudaError_t(run_loop(loop, stream)));
    check(stsExitSeal(cache));
    check(stsExitGather(cache, second->requests));
    check(stsExitFinish(cache, f->scores));
    check(cudaStreamSynchronize(stream));
    ok &= second->counts.distinct == 3 && second->counts.misses == 3 && !second->counts.invalid &&
          f->otherLane == 4;
    for (int i = 0; i < 3; ++i)
        ok &= second->values[i] == i + 7 && f->values[i] == -17;
    check(cudaFree(second));
    release_loop(loop);
    check(cudaGraphDestroy(frame));
    check(stsExitDestroy(cache));
    check(cudaFree(f));
    if (!ok)
        throw std::runtime_error("GPU did not deliver a hit before the next packet or lost a pending miss");
}
} // namespace
int main() {
    int devices = 0;
    auto rc = cudaGetDeviceCount(&devices);
    if (rc == cudaErrorNoDevice || (rc == cudaSuccess && !devices))
        return 77;
    try {
        check(rc);
        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        verify(stream);
        check(cudaStreamDestroy(stream));
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
