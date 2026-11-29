#pragma once
#include "rollout_graph.h"
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <memory>

namespace sts::train::driver {
class StudentDeviceGraph {
    struct ModelTile {
        at::cuda::CUDAGraph graph{true};
        at::Tensor logits;
    };
    std::vector<std::unique_ptr<ModelTile>> models;
    CUgraphExec exec{};
public:
    template<class Build> explicit StudentDeviceGraph(Build build, bool upload = false) {
        CUcontext context{};
        check(cuCtxGetCurrent(&context), "get student context");
        GraphOwner root;
        auto stream = c10::cuda::getStreamFromPool();
        check(cuStreamSynchronize(nullptr), "initialize student graph inputs");
        c10::cuda::CUDAStreamGuard guard(stream);
        GraphBody body{root.graph, context, stream.stream()};
        build(body, *this);
        check(cuGraphInstantiateWithFlags(&exec, root.graph, 0), "instantiate student/teacher dispatch graph");
        if (upload) {
            check(cuGraphUpload(exec, stream.stream()), "upload device-sized rule graph");
            check(cuStreamSynchronize(stream.stream()), "publish device rule handles");
        }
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
