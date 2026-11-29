#pragma once
#include "rollout_driver.h"

namespace sts::train::driver {
struct GraphOwner {
    CUgraph graph{};
    GraphOwner() { check(cuGraphCreate(&graph, 0), "create student graph"); }
    GraphOwner(const GraphOwner &) = delete;
    ~GraphOwner() { cuGraphDestroy(graph); }
};
// Append ordered phases to the body CUDA owns. Each conditional is created
// in its actual parent, so no conditional graph needs to be cloned.
struct GraphBody {
    CUgraph graph;
    CUcontext context;
    CUstream stream;
    CUgraphNode last{};
    CUgraphConditionalHandle condition(unsigned initial = 0) const {
        CUgraphConditionalHandle h{};
        check(cuGraphConditionalHandleCreate(&h, graph, context, initial, CU_GRAPH_COND_ASSIGN_DEFAULT),
              "create device predicate");
        return h;
    }
    void child(CUgraph body) {
        CUgraphNode next{};
        check(cuGraphAddChildGraphNode(&next, graph, last ? &last : nullptr, last ? 1 : 0, body),
              "append student phase");
        last = next;
    }
    void join(const std::vector<CUgraphNode> &producers) {
        check(cuGraphAddEmptyNode(&last, graph, producers.data(), producers.size()), "join student and rule workers");
    }
    template<class F> void kernels(F launch) {
        GraphOwner batch;
        check(cuStreamBeginCaptureToGraph(stream, batch.graph, nullptr, nullptr, 0, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
              "capture student queue phase");
        CUgraph result{};
        try { launch(stream); } catch (...) { cuStreamEndCapture(stream, &result); throw; }
        check(cuStreamEndCapture(stream, &result), "finish student queue phase");
        child(batch.graph);
    }
    // Add directly to the owned conditional body. A device-updatable kernel
    // cannot be cloned through cuGraphAddChildGraphNode.
    template<class... Args>
    CUgraphDeviceNode sizedKernel(CUfunction fn, int blocks, int threads, Args... args) {
        void *arguments[] = {&args...};
        CUDA_KERNEL_NODE_PARAMS params{};
        params.func = fn;
        params.gridDimX = blocks;
        params.gridDimY = params.gridDimZ = 1;
        params.blockDimX = threads;
        params.blockDimY = params.blockDimZ = 1;
        params.kernelParams = arguments;
        CUgraphNode node{};
        check(cuGraphAddKernelNode(&node, graph, last ? &last : nullptr, last ? 1 : 0, &params),
              "add rule kernel to the service graph");
        CUkernelNodeAttrValue attr{};
        attr.deviceUpdatableKernelNode.deviceUpdatable = 1;
        check(cuGraphKernelNodeSetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &attr),
              "allow device sizing of rule kernel");
        check(cuGraphKernelNodeGetAttribute(node, CU_KERNEL_NODE_ATTRIBUTE_DEVICE_UPDATABLE_KERNEL_NODE, &attr),
              "obtain rule kernel device handle");
        require(attr.deviceUpdatableKernelNode.devNode != nullptr, "rule kernel has no device handle");
        last = node;
        return attr.deviceUpdatableKernelNode.devNode;
    }
    GraphBody branch(CUgraphConditionalHandle h, CUgraphConditionalNodeType type) {
        CUgraphNodeParams p{};
        p.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
        p.conditional.handle = h;
        p.conditional.ctx = context;
        p.conditional.type = type;
        p.conditional.size = 1;
        CUgraphNode next{};
        check(cuGraphAddNode(&next, graph, last ? &last : nullptr, last ? 1 : 0, &p), "append student conditional");
        last = next;
        return {p.conditional.phGraph_out[0], context, stream};
    }
};
}
