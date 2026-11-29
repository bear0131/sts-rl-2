#include "actor_queue.h"
#include "root_results.cuh"
#include "policy.cuh"
#include <cuda.h>
#include <new>

namespace {
constexpr int width = sts::rollout::public_buttons;
constexpr int columns = width + 3;
constexpr int threads = 128;
enum Phase { Waiting, Ready, Taken };
constexpr int Closed = 1 << 30; // low bits count notifications
// An exit notification can already hold the old window when the producer
// closes it. Its notification bit must never clear that window's close bit.
__device__ int* currentBell(ActorRows* board) {
    return reinterpret_cast<int*>(sts::rollout::loadEpoch(
        reinterpret_cast<sts::rollout::U64*>(&board->bell)));
}
__device__ void setBell(ActorRows* board, int* bell) {
    sts::rollout::storeEpoch(reinterpret_cast<sts::rollout::U64*>(&board->bell),
                             reinterpret_cast<sts::rollout::U64>(bell));
}

__global__ void bind(ActorRows* board, ActorRows rows) { *board = rows; }

__global__ void publishLosses(ActorRows* board, const long long* roots, const long long* generations,
                              const int* budgets, const int* completed, const int* outcomes,
                              const long long* ruleStatus, int capacity) {
    const int slot = blockIdx.x;
    if (!slot && !threadIdx.x && ruleStatus[0] > 0)
        atomicMax(board->posted + 2, atomicAdd(board->posted + 1, 0));
    const auto* root = roots + 4 * slot;
    const int owner = int(root[1]), n = budgets[slot];
    if (owner < 0 || generations[slot] != root[0] || n <= 0 || completed[slot] != n) return;
    const auto& b = *board;
    if (owner >= b.owners || n > capacity) asm volatile("trap;");
    __shared__ int first;
    if (!threadIdx.x) first = !b.settled[owner];
    __syncthreads();
    if (!first) return;
    const int* layout = b.layout + owner * columns;
    if (layout[0] != root[2] || layout[1] != n) asm volatile("trap;");
    for (int leaf = threadIdx.x; leaf < n; leaf += blockDim.x)
        if (outcomes[slot * capacity + leaf] == 2) b.leaves[layout[0] + leaf] = 0.f;
    __syncthreads();
    if (!threadIdx.x) b.settled[owner] = 1;
}

// The exit receiver orders this kernel after the packet's scores are visible.
// A cutoff or a teacher miss remains NaN and cannot release a partial decision.
__global__ void offer(ActorRows* board) {
    const auto& b = *board;
    const int owner = blockIdx.x, t = threadIdx.x;
    if (owner >= b.owners) return;
    __shared__ int examine;
    if (!t) examine = b.settled[owner] && atomicAdd(b.phase + owner, 0) == Waiting;
    __syncthreads();
    if (!examine) return;
    const int* layout = b.layout + owner * columns;
    const int n = layout[1], count = layout[2];
    if (count < 1 || count > width || n < 1 || n > 1024) asm volatile("trap;");
    const float* scores = b.leaves + layout[0];
    bool missing = false;
    for (int i = t; i < n; i += blockDim.x) missing |= !isfinite(scores[i]);
    if (__syncthreads_or(missing)) return;
    for (int a = t / 32; a < min(count, n); a += blockDim.x / 32) {
        const int visits = 1 + (n - 1 - a) / count;
        const float mean = sts::rollout::meanWorlds(scores + a, count, visits);
        if (!(t & 31)) {
            const int button = layout[3 + a];
            if (button < 0 || button >= width) asm volatile("trap;");
            b.mean[owner * width + button] = mean;
            b.visits[owner * width + button] = visits;
        }
    }
    __syncthreads();
    if (!t) {
        __threadfence();
        atomicExch(b.phase + owner, Ready);
        atomicAdd(b.posted, 1);
        if (auto* bell = currentBell(board)) atomicAdd(bell, 1);
    }
}

__global__ void openWindow(ActorRows* board, int* bell) {
    *bell = 0;
    setBell(board, bell);
    // Notify the first consumer even if a root finished during admission.
    for (int i = 0; i < board->owners; ++i) {
        if (atomicAdd(board->phase + i, 0) == Ready) {
            atomicAdd(bell, 1);
            break;
        }
    }
}
__global__ void closeWindow(ActorRows* board, int* bell) {
    setBell(board, nullptr);
    atomicOr(bell, Closed);
}
__global__ void watch(int** window, int* signal) { *window = signal; }

// Run on the independent policy stream. A hardware stream wait parks the
// consumer until the first publication. Between later publications only lane
// zero of one block polls the window. The entire block retires before inference.
__global__ void take(ActorRows* board, int* const* window, cudaGraphConditionalHandle work) {
    const auto& b = *board;
    int* signal = *window;
    __shared__ int observed;
    for (;;) {
        if (!threadIdx.x) observed = signal ? atomicAdd(signal, 0) : Closed;
        __syncthreads();
        int taken = 0;
        for (int i = threadIdx.x; i < b.owners; i += blockDim.x) {
            const bool acquired = atomicCAS(b.phase + i, Ready, Taken) == Ready;
            if (acquired) __threadfence();
            b.selected[i] = int(acquired);
            taken += acquired;
        }
        const int any = __syncthreads_or(taken != 0);
        if (any || (observed & Closed)) {
            if (!threadIdx.x) cudaGraphSetConditional(work, any);
            return;
        }
        if (!threadIdx.x) {
            while (atomicAdd(signal, 0) == observed) __nanosleep(256);
        }
        __syncthreads();
    }
}

__global__ void pack(ActorRows* board, const int2* destinations, float* means, bool* seen, int* count) {
    const int owner = blockIdx.x;
    if (!owner && !threadIdx.x) *count = 0;
    if (!board->selected[owner]) return;
    const int row = destinations[owner].y;
    for (int b = threadIdx.x; b < width; b += blockDim.x) {
        means[row * width + b] = board->mean[owner * width + b];
        seen[row * width + b] = board->visits[owner * width + b] > 0;
    }
}
using namespace sts::rollout;
__global__ void choose(ActorRows* board, const int2* destinations, const float* logp, const float* logits, const float* values,
                       const U64* tickets, U64 ordinal, ReadyPolicy* jobs, int* count, int* buttons,
                       float* behavior, float* finalLogits, float* finalValues, U64* mailboxes) {
    const int owner = blockIdx.x;
    if (!board->selected[owner]) return;
    const int2 dst = destinations[owner];
    const float* probs = logp + dst.y * width;
    for (int b = threadIdx.x; b < width; b += 32) {
        behavior[owner * width + b] = probs[b];
        finalLogits[dst.y * width + b] = logits[dst.y * width + b];
    }
    __shared__ double cdf[width];
    int button = chooseButton(probs, tickets[dst.x], cdf);
    if (!threadIdx.x) {
        buttons[dst.x] = button;
        finalValues[dst.y] = values[dst.y];
        jobs[atomicAdd(count, 1)] = {ordinal, dst.x, dst.y};
        publish(mailboxes + dst.x, ordinal, Stage::Chosen);
    }
}
__global__ void committed(ActorRows* board, const int* count) {
    atomicAdd(board->posted + 1, *count);
    atomicAdd(board->posted + 3, 1);
}
}

struct ActorGraph {
    ActorRows* board;
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    int** window{};
    cudaEvent_t opened{};
    ~ActorGraph() {
        if (exec) cudaGraphExecDestroy(exec);
        if (window) cudaFree(window);
        if (graph) cudaGraphDestroy(graph);
        if (opened) cudaEventDestroy(opened);
    }
};

extern "C" cudaError_t stsActorBind(ActorRows* board, ActorRows rows, cudaStream_t stream) {
    if (!board || rows.owners <= 0 || !rows.layout || !rows.leaves || !rows.settled || !rows.phase ||
        !rows.mean || !rows.visits || !rows.selected || !rows.posted || rows.bell) return cudaErrorInvalidValue;
    bind<<<1, 1, 0, stream>>>(board, rows);
    return cudaGetLastError();
}
extern "C" cudaError_t stsActorTerminals(ActorRows* board, const long long* roots, const long long* generations,
                                        const int* budgets, const int* completed, const int* outcomes,
                                        const long long* ruleStatus, int slots, int capacity, cudaStream_t stream) {
    publishLosses<<<slots, threads, 0, stream>>>(board, roots, generations, budgets, completed, outcomes, ruleStatus, capacity);
    return cudaGetLastError();
}
extern "C" cudaError_t stsActorOffer(ActorRows* board, int maxOwners, cudaStream_t stream) {
    offer<<<maxOwners, threads, 0, stream>>>(board);
    return cudaGetLastError();
}
extern "C" cudaError_t stsActorCreate(ActorGraph** out, ActorRows* board, cudaGraph_t model, cudaStream_t consumer) {
    if (!out || !board || !model) return cudaErrorInvalidValue;
    *out = nullptr;
    auto* actor = new (std::nothrow) ActorGraph{board};
    if (!actor) return cudaErrorMemoryAllocation;
#define TRY(call) do { auto rc = (call); if (rc != cudaSuccess) { delete actor; return rc; } } while (0)
    TRY(cudaGraphCreate(&actor->graph, 0));
    TRY(cudaEventCreateWithFlags(&actor->opened, cudaEventDisableTiming));
    TRY(cudaMalloc(&actor->window, sizeof(int*)));
    // These three submissions bracket an unresolved hardware stream wait. Make
    // their first module loads before either stream can wait for the other.
    cudaFuncAttributes attr{};
    TRY(cudaFuncGetAttributes(&attr, openWindow));
    TRY(cudaFuncGetAttributes(&attr, closeWindow));
    TRY(cudaFuncGetAttributes(&attr, watch));
    TRY(cudaFuncGetAttributes(&attr, offer));
    cudaGraphConditionalHandle work;
    TRY(cudaGraphConditionalHandleCreate(&work, actor->graph, 0, 0));
    cudaKernelNodeParams kernel{};
    void* args[] = {&board, &actor->window, &work};
    kernel.func = reinterpret_cast<void*>(take);
    kernel.gridDim = dim3(1);
    kernel.blockDim = dim3(threads);
    kernel.kernelParams = args;
    cudaGraphNode_t select, invoke, modelNode, next;
    TRY(cudaGraphAddKernelNode(&select, actor->graph, nullptr, 0, &kernel));
    cudaGraphNodeParams ready{};
    ready.type = cudaGraphNodeTypeConditional;
    ready.conditional.type = cudaGraphCondTypeWhile;
    ready.conditional.handle = work;
    ready.conditional.size = 1;
    TRY(cudaGraphAddNode(&invoke, actor->graph, &select, 1, &ready));
    const auto packet = ready.conditional.phGraph_out[0];
    TRY(cudaGraphAddChildGraphNode(&modelNode, packet, nullptr, 0, model));
    TRY(cudaGraphAddKernelNode(&next, packet, &modelNode, 1, &kernel));
    TRY(cudaGraphInstantiate(&actor->exec, actor->graph, 0));
    TRY(cudaGraphUpload(actor->exec, consumer));
#undef TRY
    *out = actor;
    return cudaSuccess;
}
extern "C" cudaError_t stsActorDestroy(ActorGraph* actor) { delete actor; return cudaSuccess; }
extern "C" cudaError_t stsActorOpen(ActorGraph* actor, int* bell, cudaStream_t producer, cudaStream_t consumer) {
    if (!actor || !bell || producer == consumer) return cudaErrorInvalidValue;
    openWindow<<<1, 1, 0, producer>>>(actor->board, bell);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    rc = cudaEventRecord(actor->opened, producer);
    if (rc != cudaSuccess) return rc;
    rc = cudaStreamWaitEvent(consumer, actor->opened, 0);
    if (rc != cudaSuccess) return rc;
    const auto wait = cuStreamWaitValue32(consumer, reinterpret_cast<CUdeviceptr>(bell), 1, CU_STREAM_WAIT_VALUE_GEQ);
    if (wait != CUDA_SUCCESS) return static_cast<cudaError_t>(wait);
    watch<<<1, 1, 0, consumer>>>(actor->window, bell);
    rc = cudaGetLastError();
    return rc == cudaSuccess ? cudaGraphLaunch(actor->exec, consumer) : rc;
}
extern "C" cudaError_t stsActorClose(ActorGraph* actor, int* bell, cudaStream_t producer) {
    if (!actor || !bell) return cudaErrorInvalidValue;
    closeWindow<<<1, 1, 0, producer>>>(actor->board, bell);
    return cudaGetLastError();
}
extern "C" cudaError_t stsActorFlush(ActorGraph* actor, cudaStream_t consumer) {
    watch<<<1, 1, 0, consumer>>>(actor->window, nullptr);
    const auto rc = cudaGetLastError();
    return rc == cudaSuccess ? cudaGraphLaunch(actor->exec, consumer) : rc;
}
extern "C" cudaError_t stsActorInputs(ActorRows* board, int owners, const int2* destinations,
                                     float* means, bool* seen, int* count, cudaStream_t stream) {
    pack<<<owners, threads, 0, stream>>>(board, destinations, means, seen, count);
    return cudaGetLastError();
}
extern "C" cudaError_t stsActorChoose(ActorRows* board, int owners, const int2* destinations,
                                     const float* logp, const float* logits, const float* values, const unsigned long long* tickets,
                                     unsigned long long ordinal, void* jobs, int* count, int* buttons,
                                     float* behavior, float* finalLogits, float* finalValues,
                                     unsigned long long* mailboxes, cudaStream_t stream) {
    choose<<<owners, 32, 0, stream>>>(board, destinations, logp, logits, values, tickets, ordinal,
        static_cast<sts::rollout::ReadyPolicy*>(jobs), count, buttons, behavior, finalLogits, finalValues, mailboxes);
    return cudaGetLastError();
}
extern "C" cudaError_t stsActorCommitted(ActorRows* board, const int* count, cudaStream_t stream) {
    committed<<<1, 1, 0, stream>>>(board, count);
    return cudaGetLastError();
}
