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
    int residentBlocks(const char *name, int threads) const {
        CUdevice device;
        int sms, active;
        check(cuCtxGetDevice(&device), "current GPU");
        check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device), "SM count");
        check(cuOccupancyMaxActiveBlocksPerMultiprocessor(&active, functions.at(name), threads, 0), "worker occupancy");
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
class SearchStream {
    CUstream stream{};
    CUevent published{};

  public:
    SearchStream() {
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create search stream");
        try {
            check(cuEventCreate(&published, CU_EVENT_DISABLE_TIMING), "create rule publication event");
        } catch (...) {
            cuStreamDestroy(stream);
            throw;
        }
    }
    SearchStream(const SearchStream &) = delete;
    ~SearchStream() {
        cuStreamSynchronize(stream);
        cuEventDestroy(published);
        cuStreamDestroy(stream);
    }
    template <class F> void afterDefault(F launch) {
        check(cuEventRecord(published, nullptr), "publish work from default stream");
        check(cuStreamWaitEvent(stream, published, 0), "acquire work on search stream");
        launch(stream);
    }
    void joinDefault() {
        check(cuEventRecord(published, stream), "publish completed search service");
        check(cuStreamWaitEvent(nullptr, published, 0), "reclaim student frame on default stream");
    }
    void finish() { check(cuStreamSynchronize(stream), "finish rule stream"); }
};
template<class T> class PinnedReceipt {
    T *value{};
public:
    PinnedReceipt() { check(cuMemAllocHost(reinterpret_cast<void **>(&value), sizeof(T)), "allocate host receipt"); }
    PinnedReceipt(const PinnedReceipt &) = delete;
    ~PinnedReceipt() { cuMemFreeHost(value); }
    const T &receive(CUdeviceptr ptr) {
        check(cuMemcpyDtoHAsync(value, ptr, sizeof(T), nullptr), "deliver teacher receipt");
        check(cuStreamSynchronize(nullptr), "wait for teacher receipt");
        return *value;
    }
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
