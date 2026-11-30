cmake_minimum_required(VERSION 3.19)
project(sts_search_research LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

set(STS_MAIN_SOURCE "" CACHE PATH "Path to sts-rl-2 repository root")
set(STS_MAIN_BUILD "" CACHE PATH "Path to existing sts-rl-2 native build directory")
set(STS_TORCH_ROOT "" CACHE PATH "LibTorch installation root")

if(NOT STS_MAIN_SOURCE OR NOT STS_MAIN_BUILD OR NOT STS_TORCH_ROOT)
    message(FATAL_ERROR "Pass -DSTS_MAIN_SOURCE=... -DSTS_MAIN_BUILD=... -DSTS_TORCH_ROOT=...")
endif()

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)

add_executable(sts-search-audit search_audit.cpp)
target_include_directories(sts-search-audit PRIVATE
    "${STS_MAIN_SOURCE}/src"
    "${STS_MAIN_SOURCE}/cuda"
    "${STS_MAIN_SOURCE}/game/include"
    "${STS_MAIN_SOURCE}/game/vendor"
)
target_include_directories(sts-search-audit SYSTEM PRIVATE "${STS_TORCH_ROOT}/include")
target_compile_options(sts-search-audit PRIVATE -O2 -ffp-contract=off)
target_link_options(sts-search-audit PRIVATE "LINKER:--no-as-needed")
target_link_libraries(sts-search-audit PRIVATE
    "${STS_MAIN_BUILD}/libsts_combat_teacher.a"
    "${STS_MAIN_BUILD}/libsts_combat_snapshot.a"
    "${STS_MAIN_BUILD}/libsts_training_checkpoint.a"
    "${STS_MAIN_BUILD}/libsts_game.a"
    "${STS_TORCH_ROOT}/lib/libtorch_cuda.so"
    "${STS_TORCH_ROOT}/lib/libtorch_cpu.so"
    "${STS_TORCH_ROOT}/lib/libc10_cuda.so"
    "${STS_TORCH_ROOT}/lib/libc10.so"
    CUDA::cuda_driver
    CUDA::cudart
    Threads::Threads
    OpenSSL::Crypto
)
