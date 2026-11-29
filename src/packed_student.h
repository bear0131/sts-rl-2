#pragma once
#include "combat_teacher.h"
#include "rollout_driver.h"
#include <filesystem>
#include <fstream>
#include <memory>

namespace sts::train::driver {
class PackedStudentModel {
    struct Kernel {
        std::unique_ptr<Module> module;
        CUfunction fn;
        int threads, shared, args, abiArgs;
    };
    std::map<std::string, Kernel> kernels;
    std::map<std::string, at::Tensor> weights;
    CUdeviceptr x, attention, second, z, coef, workspace;
    int sms;
    template<class T> static CUdeviceptr address(T *p) { return reinterpret_cast<CUdeviceptr>(p); }
    CUdeviceptr weight(const std::string &name) const { return address(weights.at(name).data_ptr()); }
    void launch(CUstream stream, const std::string &name, int blocks, int columns,
                std::initializer_list<CUdeviceptr> pointers) const {
        const auto &k = kernels.at(name);
        require(int(pointers.size()) == k.args && k.abiArgs <= 32, "packed student kernel argument mismatch");
        CUdeviceptr values[32]{};
        void *arguments[32]{};
        std::copy(pointers.begin(), pointers.end(), values);
        for (int i = 0; i < k.abiArgs; ++i) arguments[i] = &values[i];
        check(cuLaunchKernel(k.fn, blocks, columns, 1, k.threads, 1, 1, k.shared, stream, arguments, nullptr),
              name.c_str());
    }
public:

    PackedStudentModel(Arena &mem, int capacity, int tokenCapacity, const std::filesystem::path &directory,
                       std::map<std::string, at::Tensor> bound) : weights(std::move(bound)) {
        std::ifstream manifest(directory / "launch.txt");
        std::string version, key, symbol;
        int prefix = 0, threads, shared, args;
        require(bool(manifest >> version >> prefix) && version == "packed-student-v2" && prefix == maxPrefix,
                "missing or incompatible packed-student launch manifest");
        while (manifest >> key >> symbol >> threads >> shared >> args) {
            Kernel kernel{std::make_unique<Module>((directory / (key + ".cubin")).string().c_str()),
                          {}, threads, shared, args, 0};
            kernel.fn = kernel.module->functions.at(symbol);
            size_t offset, size;
            while (cuFuncGetParamInfo(kernel.fn, kernel.abiArgs, &offset, &size) == CUDA_SUCCESS) {
                require(size == sizeof(CUdeviceptr), "unexpected packed-student kernel ABI");
                ++kernel.abiArgs;
            }
            require(kernel.abiArgs >= args && kernel.abiArgs <= args + 2, "incompatible student cubin");
            if (shared > 48 * 1024)
                check(cuFuncSetAttribute(kernel.fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared),
                      "configure student shared memory");
            require(kernels.emplace(key, std::move(kernel)).second, "duplicate student module");
        }
        require(manifest.eof() && kernels.size() == 10, "incomplete packed-student module set");
        CUdevice gpu;
        check(cuCtxGetDevice(&gpu), "student GPU");
        check(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, gpu), "student SM count");
        auto floats = [&](size_t count) { return mem.allocate(sizeof(float) * count, false); };
        const size_t nt = tokenCapacity, rows = capacity;
        workspace = floats(nt * 288);
        x = floats(nt * 64); attention = floats(nt * 64); second = floats(nt * 64);
        z = floats(rows * 225); coef = floats(rows * 24);
    }
    static PackedStudent allocateFrame(Arena &mem, int capacity, int tokenCapacity) {
        auto alloc = [&]<class T>(T *&p, size_t n) { p = reinterpret_cast<T *>(mem.allocate(n * sizeof(T), false)); };
        PackedStudent f{};
        f.capacity = capacity;
        f.tokenCapacity = tokenCapacity;
        const size_t rows = capacity, nt = tokenCapacity, na = rows * studentButtons;
        const size_t nb = rows * ((studentSlots + 15) / 16);
        alloc(f.totals, 6); alloc(f.meta, 4 * rows); alloc(f.keys, na); alloc(f.actionOwners, na);
        alloc(f.queryMap, 161 * rows); alloc(f.blocks1, 2 * nb); alloc(f.blocks2, 2 * nb);
        alloc(f.legal, 7 * rows); alloc(f.remaining, rows); alloc(f.identity, rows);
        alloc(f.prefixOwners, rows); alloc(f.tasks, rows); alloc(f.starts, 4 * rows); alloc(f.lengths, 4 * rows);
        alloc(f.symbols, nt); alloc(f.slots, nt); alloc(f.queries, nt); alloc(f.present, nt);
        alloc(f.selected, rows * 10); alloc(f.scores, na); alloc(f.masks, 8 * rows);
        // Selection tokens are emitted with a 128-float stride. They may be
        // written while the other frame is using the model's QKV workspace.
        alloc(f.features, nt * 128);
        return f;
    }
    static_assert(studentSlots <= 128, "attention modules support up to 128 dynamic keys per row");
    void forward(CUstream stream, CUdeviceptr pageInputs, const PackedStudent &f, int gridRows) const {
        const auto c = address(f.totals), queries = address(f.queries), starts = address(f.starts);
        const auto map = address(f.queryMap), meta = address(f.meta), identity = address(f.identity);
        const int rows = std::min(gridRows, f.capacity);
        auto grid = [&](int n, int tile = 32) { return std::min((n + tile - 1) / tile, sms * 8); };
        auto w = [&](const char *name) { return weight(name); };
        launch(stream, "input", grid(24 * rows), 1, {pageInputs, address(f.symbols), address(f.slots),
               address(f.features), workspace, workspace, workspace, x, c});
        for (int layer = 0; layer < 2; ++layer) {
            const auto l = std::to_string(layer);
            const auto b = [&](const char *name) { return weight("blocks." + l + "." + name); };
            launch(stream, "qkv", grid(24 * rows), 3, {x, b("norm1.weight"), b("norm1.bias"),
                   b("qkv.weight"), b("qkv.bias"), workspace, c});
            const int n = (layer ? 8 : 24) * rows;
            launch(stream, "attention" + l,
                   std::min(sms * 32, 4 * ((n + 15) / 16 + rows)), 1,
                   {workspace, address(f.present), queries, starts, address(f.lengths),
                    address(layer ? f.blocks2 : f.blocks1), attention, c, weight("keys" + l), weight("values" + l),
                    w("lengths"), address(f.prefixOwners), identity});
            launch(stream, "mix" + l, grid(n), 1, {attention, x, queries, b("mix.weight"), b("mix.bias"),
                   b("norm2.weight"), b("norm2.bias"), b("ff1.weight"), b("ff1.bias"), b("ff2.weight"),
                   b("ff2.bias"), layer ? second : x, c});
        }
        launch(stream, "head", grid(8 * rows), 3, {second, w("norm.weight"), w("norm.bias"),
               w("head.weight"), workspace, c, w("head.bias")});
        launch(stream, "state", grid(rows, 16), 2, {workspace, starts, map, meta, w("state.weight"), w("state.bias"), z, c});
        launch(stream, "subset", std::min(rows, sms * 8), 1, {workspace, starts, map, meta, z, address(f.legal),
               address(f.selected), address(f.remaining), w("complete_head.subset.prefix.weight"),
               w("complete_head.subset.choice_key.weight"), w("complete_head.subset.stop.weight"),
               w("complete_head.subset.stop.bias"), w("completions"), w("value_head.2.weight"),
               w("value_head.2.bias"), coef, c, identity});
        launch(stream, "actions", grid(rows * 8, 16), 1, {address(f.keys), address(f.actionOwners), meta, map, starts,
               z, coef, workspace, address(f.legal), address(f.scores), c, identity});
    }
};
}
