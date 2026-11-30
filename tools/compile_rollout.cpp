// Build the native battle module using the CUDA compiler library. Include
// directories identify the simulator source, its device headers and this repo.
#include <nvrtc.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(nvrtcResult status) {
    if (status != NVRTC_SUCCESS)
        throw std::runtime_error(nvrtcGetErrorString(status));
}
struct Program {
    nvrtcProgram program{};
    ~Program() {
        if (program)
            nvrtcDestroyProgram(&program);
    }
};
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc < 5)
            throw std::invalid_argument("expected entry.cu, output.cubin, sm_NNN and include directories");
        std::ifstream input(argv[1], std::ios::binary);
        if (!input)
            throw std::runtime_error("cannot open CUDA entry");
        std::string source{std::istreambuf_iterator<char>(input), {}};
        Program p;
        const bool rooms = std::string(argv[4]) == "--rooms";
        // The room module includes the canonical simulator sources. Their C++
        // containers are defined by the device runtime before these includes.
        const char *headers[] = {"algorithm", "array", "bitset", "cassert", "cmath", "cstdint", "cstdlib",
                                 "fstream", "functional", "iomanip", "iostream", "memory", "sstream",
                                 "stdexcept", "string", "utility", "vector"};
        std::vector<const char *> empty(std::size(headers), "#pragma once\n");
        check(nvrtcCreateProgram(&p.program, source.c_str(), argv[1], rooms ? int(empty.size()) : 0,
                                 rooms ? empty.data() : nullptr, rooms ? headers : nullptr));
        std::vector<std::string> options{"--std=c++17",
                                         "--device-as-default-execution-space",
                                         "--fmad=false",
                                         "--diag-suppress=177",
                                         "-DSTS_FULL480_DECK=1",
                                         "-DSTS_TRAINING_BATTLE=1",
                                         "-DSTS_FLAT_RULES=1",
                                         "-DSTS_PLAIN_DECISION=1",
                                         std::string("--gpu-architecture=") + argv[3]};
        options.push_back("-I"+std::filesystem::absolute(argv[1]).parent_path().string());
        for (int i = rooms ? 5 : 4; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg.rfind("--maxrregcount", 0) == 0 || arg.rfind("-D", 0) == 0)
                options.push_back(arg);
            else
                options.push_back(std::string("-I") + arg);
        }
        std::vector<const char *> flags;
        for (const auto &opt : options)
            flags.push_back(opt.c_str());
        auto status = nvrtcCompileProgram(p.program, int(flags.size()), flags.data());
        std::size_t length = 0;
        check(nvrtcGetProgramLogSize(p.program, &length));
        if (length > 1) {
            std::vector<char> log(length);
            check(nvrtcGetProgramLog(p.program, log.data()));
            std::cerr << log.data();
        }
        check(status);
        check(nvrtcGetCUBINSize(p.program, &length));
        if (!length)
            throw std::runtime_error("missing native code");
        std::vector<char> cubin(length);
        check(nvrtcGetCUBIN(p.program, cubin.data()));
        std::filesystem::path output(argv[2]), temporary(output);
        temporary += ".tmp";
        std::ofstream file(temporary, std::ios::binary);
        file.write(cubin.data(), cubin.size());
        file.close();
        if (!file)
            throw std::runtime_error("cannot write CUDA module");
        std::filesystem::rename(temporary, output);
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
