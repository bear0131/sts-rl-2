#include <cuda_runtime.h>
#include <new>

struct FrameLoop {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
};

// A partially consumed frame must finish even when its live count crossed the floor.
__global__ void continue_frame(cudaGraphConditionalHandle handle, const long long* status, int floor) {
    const bool running = status[2] && !status[3] && !status[27] && status[5] < status[28];
    cudaGraphSetConditional(handle, running && status[0] > 0 && (status[1] != 0 || status[0] > floor));
}

extern "C" void release_loop(FrameLoop* loop) {
    if (!loop) return;
    if (loop->executable) cudaGraphExecDestroy(loop->executable);
    if (loop->graph) cudaGraphDestroy(loop->graph);
    delete loop;
}

extern "C" int make_loop(FrameLoop** out, cudaGraph_t frame, const long long* status, int floor) {
    *out = nullptr;
    auto* loop = new (std::nothrow) FrameLoop{};
    if (!loop) return cudaErrorMemoryAllocation;
#define CHECK(call) do { auto rc = (call); if (rc != cudaSuccess) { release_loop(loop); return rc; } } while (0)
    CHECK(cudaGraphCreate(&loop->graph, 0));
    cudaGraphConditionalHandle handle;
    CHECK(cudaGraphConditionalHandleCreate(&handle, loop->graph, 1, cudaGraphCondAssignDefault));
    void* arguments[] = {&handle, &status, &floor};
    cudaKernelNodeParams gate{};
    gate.func = reinterpret_cast<void*>(continue_frame);
    gate.gridDim = dim3(1);
    gate.blockDim = dim3(1);
    gate.kernelParams = arguments;

    cudaGraphNode_t entry, condition, child, next;
    CHECK(cudaGraphAddKernelNode(&entry, loop->graph, nullptr, 0, &gate));
    cudaGraphNodeParams node{};
    node.type = cudaGraphNodeTypeConditional;
    node.conditional.type = cudaGraphCondTypeWhile;
    node.conditional.handle = handle;
    node.conditional.size = 1;
    CHECK(cudaGraphAddNode(&condition, loop->graph, &entry, 1, &node));
    const auto body = node.conditional.phGraph_out[0];
    CHECK(cudaGraphAddChildGraphNode(&child, body, nullptr, 0, frame));
    CHECK(cudaGraphAddKernelNode(&next, body, &child, 1, &gate));
    CHECK(cudaGraphInstantiate(&loop->executable, loop->graph, 0));
#undef CHECK
    *out = loop;
    return cudaSuccess;
}

extern "C" int run_loop(FrameLoop* loop, cudaStream_t stream) {
    return cudaGraphLaunch(loop->executable, stream);
}

extern "C" const char* loop_error(int error) {
    return cudaGetErrorString(static_cast<cudaError_t>(error));
}
