#pragma once
#include <cuda.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sts::train::driver {
inline void check(CUresult result, const char *operation) {
    if (result == CUDA_SUCCESS)
        return;
    const char *detail = nullptr;
    cuGetErrorString(result, &detail);
    throw std::runtime_error(std::string(operation) + ": " + (detail ? detail : "CUDA error"));
}
inline void require(bool condition, const char *error) {
    if (!condition)
        throw std::runtime_error(error);
}
struct Module {
    CUmodule handle{};
    std::unordered_map<std::string_view, CUfunction> functions;
    std::string filename;
    explicit Module(const char *file) : filename(file) {
        check(cuModuleLoad(&handle, file), file);
        try {
            unsigned int count = 0;
            check(cuModuleGetFunctionCount(&count, handle), "count sampler kernels");
            std::vector<CUfunction> kernels(count);
            check(cuModuleEnumerateFunctions(kernels.data(), count, handle), "enumerate sampler kernels");
            for (auto fn : kernels) {
                const char *name = nullptr;
                check(cuFuncGetName(&name, fn), "read sampler kernel name");
                functions.emplace(name, fn);
            }
        } catch (...) {
            cuModuleUnload(handle);
            throw;
        }
    }
    Module(const Module &) = delete;
    ~Module() { cuModuleUnload(handle); }
    int workerBlocks(const char *name, int threads) const {
        auto fn = functions.at(name);
        CUdevice device;
        int sms, active;
        check(cuCtxGetDevice(&device), "current GPU");
        check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "SM count");
        check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, 0), "worker occupancy");
        require(active > 0, "worker block cannot reside on the GPU");
        return sms * active;
    }
    template <class... T>
    void runOn(CUstream stream, const char *name, int blocks, int threads, T... values) const {
        auto fn = functions.at(name);
        void *args[] = {static_cast<void *>(&values)...};
        check(cuLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, stream, args, nullptr), name);
    }
    template <class... T> void run(const char *name, int blocks, int threads, T... values) const {
        runOn(nullptr, name, blocks, threads, values...);
    }
};
// The entry sets the condition once. Each pass publishes its own decision to
// continue, so no host thread has to retire or resubmit a rule wave.
class QueueGraph {
    CUgraphExec exec{};
    template <class Build>
    static void capture(CUstream stream, CUgraph target, Build build, CUgraphConditionalHandle flag) {
        check(cuStreamBeginCaptureToGraph(stream, target, nullptr, nullptr, 0, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
              "capture GPU queue work");
        CUgraph result{};
        try {
            build(stream, flag);
        } catch (...) {
            cuStreamEndCapture(stream, &result);
            throw;
        }
        check(cuStreamEndCapture(stream, &result), "finish GPU queue capture");
    }

  public:
    template <class Entry, class Body> QueueGraph(Entry entry, Body body) {
        CUcontext context{};
        CUgraph graph{}, first{};
        CUstream stream{};
        try {
            check(cuCtxGetCurrent(&context), "get queue graph context");
            check(cuGraphCreate(&graph, 0), "create queue graph");
            check(cuGraphCreate(&first, 0), "create queue graph entry");
            check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create queue capture stream");
            CUgraphConditionalHandle flag{};
            check(cuGraphConditionalHandleCreate(&flag, graph, context, 0, CU_GRAPH_COND_ASSIGN_DEFAULT),
                  "create queue loop condition");
            capture(stream, first, entry, flag);
            CUgraphNode begin{}, loop{};
            check(cuGraphAddChildGraphNode(&begin, graph, nullptr, 0, first), "attach queue entry");
            CUgraphNodeParams params{};
            params.type = CU_GRAPH_NODE_TYPE_CONDITIONAL;
            params.conditional.type = CU_GRAPH_COND_TYPE_WHILE;
            params.conditional.ctx = context;
            params.conditional.handle = flag;
            params.conditional.size = 1;
            check(cuGraphAddNode(&loop, graph, &begin, 1, &params), "add device-controlled queue loop");
            capture(stream, params.conditional.phGraph_out[0], body, flag);
            check(cuGraphInstantiateWithFlags(&exec, graph, 0), "instantiate GPU queue graph");
        } catch (...) {
            if (stream) cuStreamDestroy(stream);
            if (first) cuGraphDestroy(first);
            if (graph) cuGraphDestroy(graph);
            throw;
        }
        cuStreamDestroy(stream);
        cuGraphDestroy(first);
        cuGraphDestroy(graph);
    }
    QueueGraph(const QueueGraph &) = delete;
    ~QueueGraph() { cuGraphExecDestroy(exec); }
    void launch(CUstream stream) const {
        check(cuGraphLaunch(exec, stream), "launch GPU queue graph");
    }
};
class RuleStream {
    CUstream stream{};
    CUevent published{};

  public:
    RuleStream() {
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create rule stream");
        try {
            check(cuEventCreate(&published, CU_EVENT_DISABLE_TIMING), "create rule publication event");
        } catch (...) {
            cuStreamDestroy(stream);
            throw;
        }
    }
    RuleStream(const RuleStream &) = delete;
    ~RuleStream() {
        cuStreamSynchronize(stream);
        cuEventDestroy(published);
        cuStreamDestroy(stream);
    }
    void submit(const QueueGraph &rules) {
        check(cuEventRecord(published, nullptr), "publish queued model results");
        check(cuStreamWaitEvent(stream, published, 0), "acquire model results on rule stream");
        rules.launch(stream);
    }
    void finish() { check(cuStreamSynchronize(stream), "finish rule stream"); }
};
struct Arena {
    std::vector<CUdeviceptr> pointers;
    CUdeviceptr allocate(std::size_t bytes, bool clear = true) {
        CUdeviceptr ptr{};
        check(cuMemAlloc(&ptr, bytes), "device allocation");
        pointers.push_back(ptr);
        if (clear)
            check(cuMemsetD8Async(ptr, 0, bytes, nullptr), "device clear");
        return ptr;
    }
    template <class T> CUdeviceptr upload(const std::vector<T> &values) {
        if (values.empty())
            return 0;
        const auto bytes = values.size() * sizeof(T);
        auto ptr = allocate(bytes, false);
        check(cuMemcpyHtoD(ptr, values.data(), bytes), "packet upload");
        return ptr;
    }
    ~Arena() {
        for (auto ptr : pointers)
            cuMemFree(ptr);
    }
};
template <class T> std::vector<T> readback(CUdeviceptr ptr, std::size_t count) {
    std::vector<T> result(count);
    if (count)
        check(cuMemcpyDtoH(result.data(), ptr, count * sizeof(T)), "packet receipt");
    return result;
}
} // namespace sts::train::driver
