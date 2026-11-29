#pragma once
#include <cuda.h>
#include <algorithm>
#include <atomic>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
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
    explicit Module(const char *file) {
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
struct RuleStream {
    CUstream stream{};
    CUevent restored{};
    RuleStream() {
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create rules stream");
        check(cuEventCreate(&restored, CU_EVENT_DISABLE_TIMING), "create restoration event");
        check(cuEventRecord(restored, nullptr), "record restored roots");
        check(cuStreamWaitEvent(stream, restored, 0), "make restored roots visible to rules");
    }
    ~RuleStream() {
        cuEventDestroy(restored);
        cuStreamDestroy(stream);
    }
};
// Keep two bounded rule launches queued independently of model dispatch. A
// bounded launch can retire during a synchronizing LibTorch allocation.
class RuleWorker {
    RuleStream rules;
    std::atomic<bool> stopping{false}, failed{false};
    std::exception_ptr error;
    std::thread worker;

  public:
    template <class Submit> explicit RuleWorker(Submit submit) {
        CUcontext context{};
        check(cuCtxGetCurrent(&context), "rule worker context");
        worker = std::thread([this, context, submit] {
            CUevent completed[2]{};
            try {
                check(cuCtxSetCurrent(context), "bind rule worker context");
                for (auto &event : completed) {
                    check(cuEventCreate(&event, CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC),
                          "rule event");
                    submit(rules.stream);
                    check(cuEventRecord(event, rules.stream), "publish rule launch");
                }
                for (unsigned i = 0; !stopping.load(); ++i) {
                    auto event = completed[i % 2];
                    check(cuEventSynchronize(event), "retire rule launch");
                    if (stopping.load())
                        break;
                    submit(rules.stream);
                    check(cuEventRecord(event, rules.stream), "publish next rule launch");
                }
                check(cuStreamSynchronize(rules.stream), "drain rule work");
            } catch (...) {
                error = std::current_exception();
                failed.store(true);
                cuStreamSynchronize(rules.stream);
            }
            for (auto event : completed)
                if (event)
                    cuEventDestroy(event);
        });
    }
    void checkStatus() const {
        if (failed.load())
            std::rethrow_exception(error);
    }
    void stop() {
        stopping.store(true);
        if (worker.joinable())
            worker.join();
    }
    ~RuleWorker() { stop(); }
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
