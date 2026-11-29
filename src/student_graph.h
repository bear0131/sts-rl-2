#pragma once
#include "rollout_driver.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <memory>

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
class StudentDeviceGraph {
    struct ModelTile {
        at::cuda::CUDAGraph graph{true};
        at::Tensor logits;
    };
    std::vector<std::unique_ptr<ModelTile>> models;
    CUgraphExec exec{};
public:
    template<class Build> explicit StudentDeviceGraph(Build build) {
        CUcontext context{};
        check(cuCtxGetCurrent(&context), "get student context");
        GraphOwner root;
        auto stream = c10::cuda::getStreamFromPool();
        check(cuStreamSynchronize(nullptr), "initialize student graph inputs");
        c10::cuda::CUDAStreamGuard guard(stream);
        GraphBody body{root.graph, context, stream.stream()};
        build(body, *this);
        check(cuGraphInstantiateWithFlags(&exec, root.graph, 0), "instantiate student/teacher dispatch graph");
    }
    template<class F> CUdeviceptr model(GraphBody &body, F score) {
        // Independent model branches need distinct library workspaces during replay.
        check(cuStreamSynchronize(body.stream), "initialize student tile inputs");
        const auto modelStream = c10::cuda::getStreamFromPool();
        c10::cuda::CUDAStreamGuard guard(modelStream);
        score();
        check(cuStreamSynchronize(modelStream.stream()), "warm student operators");
        auto tile = std::make_unique<ModelTile>();
        tile->graph.capture_begin();
        try { tile->logits = score(); } catch (...) { tile->graph.capture_end(); throw; }
        tile->graph.capture_end();
        body.child(tile->graph.raw_cuda_graph());
        auto result = reinterpret_cast<CUdeviceptr>(tile->logits.data_ptr());
        models.emplace_back(std::move(tile));
        return result;
    }
    StudentDeviceGraph(const StudentDeviceGraph &) = delete;
    ~StudentDeviceGraph() { if (exec) cuGraphExecDestroy(exec); }
    void launch(CUstream stream = nullptr) const { check(cuGraphLaunch(exec, stream), "launch device work graph"); }
};
}
