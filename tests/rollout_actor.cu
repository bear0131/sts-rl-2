#include "actor_queue.h"
#include "policy.cuh"
#include <cstdio>
#include <cmath>

struct FrameLoop;
extern "C" int make_loop(FrameLoop**, cudaGraph_t, const long long*, int);
extern "C" int run_loop(FrameLoop*, cudaStream_t);
extern "C" void release_loop(FrameLoop*);

namespace {
constexpr int buttons = sts::rollout::public_buttons;
struct Fixture {
    ActorRows board;
    int layout[2 * (buttons + 3)], settled[2], phase[2], visits[2 * buttons], selected[2], posted[4], bell;
    float leaves[2], means[2 * buttons];
    int2 destinations[2];
    float input[2 * buttons], logp[2 * buttons], values[2], behavior[2 * buttons], logits[2 * buttons], finalValues[2];
    bool seen[2 * buttons];
    unsigned long long tickets[2], mailboxes[2];
    sts::rollout::ReadyPolicy jobs[2];
    int count, chosen[2], received;
    long long ruleStatus[29];
    unsigned long long start;
};
__global__ void initialize(Fixture* f) {
    for (int i = 0; i < 2; ++i) {
        f->destinations[i] = make_int2(1 - i, i);
        int* row = f->layout + i * (buttons + 3);
        row[0] = i;
        row[1] = row[2] = 1;
        row[3] = 3 + i;
        f->values[i] = i + .25f;
        f->leaves[i] = f->values[i];
        for (int j = 0; j < buttons; ++j) f->logp[i * buttons + j] = j == 3 + i ? 0.f : -INFINITY;
    }
    f->settled[0] = 1;
    f->ruleStatus[0] = f->ruleStatus[2] = f->ruleStatus[28] = 1;
}
// If the actor waits for the producer's entire window, the witness stays zero.
// A deadline lets that regression fail normally without wedging the test GPU.
__global__ void releaseNext(Fixture* f, unsigned long long timeout) {
    const auto start = clock64();
    while (atomicAdd(f->posted + 1, 0) < 1 && clock64() - start < timeout) __nanosleep(256);
    f->received = atomicAdd(f->posted + 1, 0);
    f->settled[1] = 1;
}
__global__ void ruleFrame(Fixture* f) {
    if (!f->start) f->start = clock64();
    const int committed = atomicAdd(f->posted + 1, 0);
    if (committed || clock64() - f->start > 1000000000ull) {
        f->received = committed;
        f->settled[1] = 1;
        f->ruleStatus[0] = 0;
    }
}
}
#define CUDA(call) do { auto rc = (call); if (rc != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); return 1; } } while (0)

int test(bool conditional) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    Fixture* f;
    CUDA(cudaMalloc(&f, sizeof(Fixture)));
    cudaStream_t rules, actor;
    CUDA(cudaStreamCreateWithFlags(&rules, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&actor, cudaStreamNonBlocking));
    cudaFuncAttributes attributes{};
    CUDA(cudaFuncGetAttributes(&attributes, releaseNext));
    CUDA(cudaMemsetAsync(f, 0, sizeof(Fixture), rules));
    initialize<<<1, 1, 0, rules>>>(f);
    ActorRows rows{2, f->layout, f->leaves, f->settled, f->phase, f->means, f->visits, f->selected, f->posted, nullptr};
    CUDA(stsActorBind(&f->board, rows, rules));
    CUDA(cudaStreamSynchronize(rules));
    cudaGraph_t model;
    CUDA(cudaStreamBeginCapture(actor, cudaStreamCaptureModeGlobal));
    CUDA(stsActorInputs(&f->board, 2, f->destinations, f->input, f->seen, &f->count, actor));
    CUDA(stsActorChoose(&f->board, 2, f->destinations, f->logp, f->logp, f->values, f->tickets, 7,
                        f->jobs, &f->count, f->chosen, f->behavior, f->logits, f->finalValues, f->mailboxes, actor));
    CUDA(stsActorCommitted(&f->board, &f->count, actor));
    CUDA(cudaStreamEndCapture(actor, &model));
    ActorGraph* service;
    CUDA(stsActorCreate(&service, &f->board, model, actor));
    FrameLoop* ruleLoop = nullptr;
    cudaGraph_t frame{};
    if (conditional) {
        CUDA(cudaStreamBeginCapture(rules, cudaStreamCaptureModeGlobal));
        ruleFrame<<<1, 1, 0, rules>>>(f);
        CUDA(cudaStreamEndCapture(rules, &frame));
        CUDA(static_cast<cudaError_t>(make_loop(&ruleLoop, frame, f->ruleStatus, 0)));
    }
    // Warm graph and kernels before measuring cross-stream progress on their
    // second window. A first lazy module load may synchronize a CUDA context.
    CUDA(stsActorOpen(service, &f->bell, rules, actor));
    CUDA(stsActorClose(service, &f->bell, rules));
    CUDA(cudaDeviceSynchronize());
    CUDA(stsActorOpen(service, &f->bell, rules, actor));
    CUDA(stsActorOffer(&f->board, 2, rules));
    if (conditional) {
        CUDA(static_cast<cudaError_t>(run_loop(ruleLoop, rules)));
    } else {
        releaseNext<<<1, 1, 0, rules>>>(f, 1000000000ull);
    }
    CUDA(stsActorOffer(&f->board, 2, rules));
    CUDA(stsActorClose(service, &f->bell, rules));
    CUDA(stsActorFlush(service, actor));
    CUDA(cudaDeviceSynchronize());
    Fixture got;
    CUDA(cudaMemcpy(&got, f, sizeof(got), cudaMemcpyDeviceToHost));
    if (got.received != 1 || got.posted[0] != 2 || got.posted[1] != 2 || got.posted[3] != 2) {
        std::fprintf(stderr, "early %d, offered %d, committed %d, packets %d\n", got.received, got.posted[0],
                     got.posted[1], got.posted[3]);
        return 1;
    }
    for (int i = 0; i < 2; ++i) {
        if (got.chosen[1-i] != 3+i || got.finalValues[i] != i+.25f || got.input[i*buttons+3+i] != i+.25f ||
            !got.seen[i*buttons+3+i] || got.logits[i*buttons+3+i] != 0.f) return 1;
    }
    CUDA(stsActorDestroy(service));
    if (conditional) {
        release_loop(ruleLoop);
        CUDA(cudaGraphDestroy(frame));
    }
    CUDA(cudaGraphDestroy(model));
    CUDA(cudaFree(f));
    CUDA(cudaStreamDestroy(actor));
    CUDA(cudaStreamDestroy(rules));
    return 0;
}

int main() {
    const int single = test(false);
    if (single) return single;
    std::puts("concurrent rule kernel passed");
    std::fflush(stdout);
    return test(true);
}
