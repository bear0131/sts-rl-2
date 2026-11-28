#include <cuda_runtime.h>
#include "root_admission.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace sts::rollout;
extern "C" int make_admission_check(void**, int, int, RootRequest*, int*, RootTables, U64*, cudaStream_t);
extern "C" int run_admission_check(void*, cudaStream_t);
extern "C" void close_admission_check(void*);

namespace {
void check(int status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(cudaError_t(status)));
}
void require(bool value) {
    if (!value) throw std::runtime_error("ready root differs from its logical game");
}
struct Storage {
    std::vector<void*> allocations;
    void* graph = nullptr;
    template <class T> T* allocate(int count) {
        T* data;
        check(cudaMallocManaged(&data, size_t(count)*sizeof(T)));
        allocations.push_back(data);
        return data;
    }
    ~Storage() {
        if (graph) close_admission_check(graph);
        for (auto data : allocations) cudaFree(data);
    }
};

void run() {
    constexpr int games=67, slots=5, budget=64;
    Storage memory;
    auto* jobs = memory.allocate<RootRequest>(games);
    auto* posted = memory.allocate<int>(1);
    auto* totals = memory.allocate<U64>(4);
    auto* legal = memory.allocate<int>(games*public_buttons);
    RootTables out{legal, memory.allocate<int>(games), memory.allocate<int>(games*public_buttons),
                   memory.allocate<U32>(games*public_buttons), memory.allocate<U64>(games),
                   memory.allocate<U64>(games*budget*5), budget};
    std::fill_n(totals, 4, 0ull);
    std::fill_n(legal, games*public_buttons, -1);
    for (int g=0; g<games; ++g)
        for (int i=0; i<3+g%8; ++i) legal[g*public_buttons+11*i+g%5] = 1000*g+i;
    check(make_admission_check(&memory.graph, games, slots, jobs, posted, out, totals, nullptr));
    check(cudaDeviceSynchronize());
    U64 total=0;
    for (int packet=0; packet<4; ++packet) {
        std::fill_n(out.action_count, games, -1);
        *posted=0;
        for (int i=0; i<games && packet<3; ++i) {
            const int g=(17*i+packet)%games;
            if ((g+packet)%4==0) continue;
            jobs[(*posted)++]={{newLaneKey(19,g), U64(1700+19*g+packet)}, g, budget};
        }
        check(run_admission_check(memory.graph, nullptr));
        check(cudaDeviceSynchronize());
        for (int i=0; i<*posted; ++i) {
            const auto job=jobs[i];
            const int g=job.game, n=3+g%8;
            require(out.action_count[g]==n && out.nonce[g]==(ticket(job.decision,Draw::RootNonce)>>1));
            std::array<int,public_buttons> order{};
            for (int b=0; b<n; ++b) order[b]=11*b+g%5;
            shuffleButtons(job.decision, order.data(), n);
            for (int b=0; b<n; ++b) {
                require(out.public_order[g*public_buttons+b]==order[b]);
                require(out.native_order[g*public_buttons+b]==U32(legal[g*public_buttons+order[b]]));
            }
            for (int w=0; w<(budget+n-1)/n; ++w) {
                U64 expected[5];
                writeWorld(job.decision,w,expected);
                require(std::equal(expected,expected+5,out.worlds+5*(g*budget+w)));
            }
        }
        for (int g=0; g<games; ++g)
            if (packet==3 || (g+packet)%4==0) require(out.action_count[g]==-1);
        total+=*posted;
    }
    require(totals[0]==total && totals[1]==total-3*slots && totals[2]==3);
}
}

int main() {
    int devices=0;
    const auto rc=cudaGetDeviceCount(&devices);
    if (rc==cudaErrorNoDevice || (rc==cudaSuccess && !devices)) return 77;
    try { check(rc); run(); }
    catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
