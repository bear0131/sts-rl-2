#include <cuda_runtime.h>
#include "training/ready_pages.cuh"
#include "training/student_admission.cuh"
#include "leaf_growth_probe.cuh"
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <vector>

using namespace sts::train;
namespace {
constexpr int pageCount = 97, tile = 13;
constexpr int games = 3, cap = 64;
struct Fixture {
    unsigned ruleWords[4][4], studentWords[4], counts[2][4];
    int owners[pageCount], claimed[2][4][pageCount], fifo[128], taken[pageCount + tile];
    StudentCursor cursor;
    unsigned freeWords[4], unseeded[games], waveBase[games], seeded[games * cap];
    int occupants[pageCount];
    StudentCharges charges[studentAdmissionThreads];
    int admitted;
};
void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
__global__ void publishParity(ReadyPages pages, int parity) {
    const int page = 2 * int(threadIdx.x) + parity;
    if (page >= pages.count) return;
    pages.tasks[page] = page;
    publishPage(pages, page);
}
__global__ void publishReused(ReadyPages pages, const int *taken) {
    const int page = taken[threadIdx.x];
    pages.tasks[page] = pageCount + page;
    publishPage(pages, page);
}
__global__ void publishRules(ReadyPages actions, ReadyPages effects, ReadyPages normal, ReadyPages decisions, int parity) {
    const int page = 2 * int(threadIdx.x) + parity;
    if (page >= actions.count) return;
    const ReadyPages stages[] = {actions, effects, normal, decisions};
    actions.tasks[page] = page;
    publishPage(stages[page % 4], page);
}
__global__ void seed(BattlePages pool, Fixture *f) {
    const int page = blockIdx.x * blockDim.x + threadIdx.x;
    const int task = assignWorld(pool, page, cap);
    if (task < 0) return;
    if (page >= pool.count || task >= games * cap || atomicCAS(f->occupants + page, 0, task + 1) != 0)
        asm volatile("trap;");
    atomicAdd(f->seeded + task, 1u);
}
__global__ void recycle(BattlePages pool, Fixture *f) {
    const int page = blockIdx.x * blockDim.x + threadIdx.x;
    if (page < pool.count && f->occupants[page]) {
        f->occupants[page] = 0;
        publishBits(pool.freeWords + page / 32, 1u << (page % 32));
    }
}
void checkWorlds(Fixture &f, cudaStream_t a, cudaStream_t b) {
    const unsigned free[] = {0x0f0f0f0fu, 0x11001100u, 0x80000001u, 1u};
    std::copy(free, free + 4, f.freeWords);
    BattlePages pool{f.freeWords, f.unseeded, pageCount, games, f.waveBase};
    for (const auto &budgets : {std::vector<unsigned>{33, 60, 16}, std::vector<unsigned>{0, 1, 64}}) {
        std::fill(f.waveBase, f.waveBase + games, 0u);
        std::copy(budgets.begin(), budgets.end(), f.unseeded);
        std::fill(f.seeded, f.seeded + games * cap, 0u);
        for (int turn = 0; turn < games * cap; ++turn) {
            seed<<<4,32,0,a>>>(pool, &f);
            seed<<<4,32,0,b>>>(pool, &f);
            check(cudaDeviceSynchronize());
            recycle<<<4,32,0,a>>>(pool, &f);
            check(cudaStreamSynchronize(a));
            if (!std::any_of(f.unseeded, f.unseeded + games, [](unsigned n){ return n != 0; })) break;
        }
        if (!std::equal(free, free + 4, f.freeWords)) throw std::runtime_error("lost or fabricated a battle page");
        for (int game = 0; game < games; ++game)
            for (int leaf = 0; leaf < cap; ++leaf)
                if (f.seeded[game * cap + leaf] != unsigned(unsigned(leaf) < budgets[game]))
                    throw std::runtime_error("wrong leaf multiplicity after reserving worlds");
    }
    // Verify multi-wave range publication with non-zero base offsets.
    std::fill(f.seeded, f.seeded + games * cap, 0u);
    const unsigned wave0[games] = {12, 8, 20}, wave1[games] = {15, 22, 10};
    for (int g = 0; g < games; ++g) { f.waveBase[g] = 0; f.unseeded[g] = wave0[g]; }
    for (int turn = 0; turn < games * cap; ++turn) {
        seed<<<4,32,0,a>>>(pool, &f);
        seed<<<4,32,0,b>>>(pool, &f);
        check(cudaDeviceSynchronize());
        recycle<<<4,32,0,a>>>(pool, &f);
        check(cudaStreamSynchronize(a));
        if (!std::any_of(f.unseeded, f.unseeded + games, [](unsigned n){ return n != 0; })) break;
    }
    for (int g = 0; g < games; ++g) { f.waveBase[g] = wave0[g]; f.unseeded[g] = wave1[g]; }
    for (int turn = 0; turn < games * cap; ++turn) {
        seed<<<4,32,0,a>>>(pool, &f);
        seed<<<4,32,0,b>>>(pool, &f);
        check(cudaDeviceSynchronize());
        recycle<<<4,32,0,a>>>(pool, &f);
        check(cudaStreamSynchronize(a));
        if (!std::any_of(f.unseeded, f.unseeded + games, [](unsigned n){ return n != 0; })) break;
    }
    if (!std::equal(free, free + 4, f.freeWords)) throw std::runtime_error("lost page in multi-wave test");
    for (int game = 0; game < games; ++game)
        for (int leaf = 0; leaf < cap; ++leaf)
            if (f.seeded[game * cap + leaf] != unsigned(unsigned(leaf) < wave0[game] + wave1[game]))
                throw std::runtime_error("wrong leaf multiplicity after multi-wave publish");
}
void checkAdmission(Fixture &f, cudaStream_t stream) {
    StudentReady ready{{nullptr, nullptr, studentPacketRows}, nullptr, &f.cursor, 0};
    struct Limits { int rows, tokens, variants; bool selection, growth; };
    const Limits cases[] = {{0, 121, 1, false, false}, {1, 121, 1, true, true},
                            {16384, 26 * 16384, 2048, false, false}, {16384, 26 * 16384, 2048, true, false},
                            {16384, 26 * 16384, 2048, false, true}, {1031, 26 * 1024, 119, true, true},
                            {65, 26 * 32, 32, false, false}};
    for (const auto shape : cases) {
        std::fill(f.charges, f.charges + studentAdmissionThreads, StudentCharges{});
        int expected = 0, tokens = 0, variants = 0;
        for (int i = 0; i < shape.rows; ++i) {
            const bool selection = shape.selection && (i % 5 != 2), growing = shape.growth && (i % 3 != 1);
            if (selection) f.charges[i / 32].selections |= 1u << (i % 32);
            if (growing) f.charges[i / 32].growing |= 1u << (i % 32);
            tokens += selection ? selectionStudentTokens : normalStudentTokens;
            variants += growing;
            expected += tokens <= shape.tokens && variants <= shape.variants;
        }
        f.cursor.head = 0xfffffff7ull;
        f.cursor.tail = f.cursor.head + shape.rows;
        rollout_admit_student_packet<<<1,studentAdmissionThreads,0,stream>>>(ready, f.charges, studentPacketRows,
                                                                            shape.tokens, shape.variants, &f.admitted);
        check(cudaStreamSynchronize(stream));
        if (f.admitted != expected) throw std::runtime_error("device admitted the wrong student FIFO prefix");
    }
}
__global__ void consume(StudentReady queue, int expected, int *taken) {
    const int n = studentCount(queue, blockDim.x);
    if (n != expected) asm volatile("trap;");
    if (threadIdx.x < n) taken[threadIdx.x] = studentTask(queue, threadIdx.x);
    __syncthreads();
    if (!threadIdx.x) queue.cursor->head += n;
}
void checkPages(std::vector<int> ids) {
    std::sort(ids.begin(), ids.end());
    if (ids.size() != pageCount) throw std::runtime_error("missing or extra pages");
    for (int i = 0; i < pageCount; ++i)
        if (ids[i] != i) throw std::runtime_error("page duplicated or stale");
}
void exercise(Fixture &f, cudaStream_t a, cudaStream_t b) {
    ReadyPages stages[4];
    for (int i = 0; i < 4; ++i) stages[i] = {f.ruleWords[i], f.owners, pageCount};
    StudentReady student{{f.studentWords, f.owners, pageCount}, f.fifo, &f.cursor, 127};
    auto collect = [&](int service, cudaStream_t stream) {
        auto batch = [&](int i) { return RuleBatch{&f.counts[service][i], f.claimed[service][i]}; };
        RuleBatches out{batch(0), batch(1), batch(2), batch(3)};
        rollout_collect_rule_stages<<<1,128,0,stream>>>(stages[0], stages[1], stages[2], stages[3], out);
    };
    publishRules<<<1,64,0,a>>>(stages[0], stages[1], stages[2], stages[3], 0);
    publishRules<<<1,64,0,b>>>(stages[0], stages[1], stages[2], stages[3], 1);
    collect(0, a);
    collect(1, b);
    check(cudaDeviceSynchronize());
    // A publication after a word was scanned may legitimately appear one pass later.
    collect(0, a);
    check(cudaStreamSynchronize(a));
    std::vector<int> ids;
    for (int service = 0; service < 2; ++service) {
        for (int stage = 0; stage < 4; ++stage) {
            auto count = f.counts[service][stage];
            if (count > pageCount) throw std::runtime_error("rule batch overflow");
            for (unsigned i = 0; i < count; ++i) {
                const int page = f.claimed[service][stage][i];
                if (page % 4 != stage) throw std::runtime_error("page entered the wrong rule stage");
                ids.push_back(page);
            }
        }
    }
    checkPages(ids);

    f.cursor.head = f.cursor.tail = 0xfffffff7ull;
    publishParity<<<1,64,0,a>>>(student.pages, 0);
    publishParity<<<1,64,0,b>>>(student.pages, 1);
    check(cudaDeviceSynchronize());
    rollout_collect_students<<<1,128,0,a>>>(student);
    consume<<<1,tile,0,a>>>(student, tile, f.taken);
    publishReused<<<1,tile,0,a>>>(student.pages, f.taken);
    rollout_collect_students<<<1,128,0,a>>>(student);
    consume<<<1,pageCount-tile,0,a>>>(student, pageCount - tile, f.taken + tile);
    consume<<<1,32,0,a>>>(student, tile, f.taken + pageCount);
    consume<<<1,32,0,a>>>(student, 0, f.taken);
    check(cudaStreamSynchronize(a));
    checkPages(std::vector<int>(f.taken, f.taken + pageCount));
    std::vector<int> reused(f.taken + pageCount, f.taken + pageCount + tile);
    std::vector<int> expected(f.taken, f.taken + tile);
    for (int &id : expected) id += pageCount;
    std::sort(expected.begin(), expected.end());
    std::sort(reused.begin(), reused.end());
    if (reused != expected) throw std::runtime_error("reused pages overtook waiting students");
    checkWorlds(f, a, b);
    checkAdmission(f, a);
}
}
int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    try {
        Fixture *data;
        check(cudaMallocManaged(&data, sizeof(Fixture)));
        *data = Fixture{};
        cudaStream_t a, b;
        check(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
        check(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
        exercise(*data, a, b);
        int *growth;
        check(cudaMallocManaged(&growth, 9 * sizeof(int)));
        test_leaf_growth<<<1,32,0,a>>>(growth);
        check(cudaStreamSynchronize(a));
        for (int slot = 0; slot < 9; ++slot) {
            int expected = -1;
            auto visit = [&](int i) {
                if (slot < 8 && i % 12 - 2 == slot && i % 5 != 0) expected = i;
            };
            for (int i = 0; i < 97; ++i) visit(i);
            for (int i = 5; i < 12; ++i) visit(i);
            if (growth[slot] != expected) throw std::runtime_error("deck growth write order");
        }
        check(cudaFree(growth));
        check(cudaStreamDestroy(a));
        check(cudaStreamDestroy(b));
        check(cudaFree(data));
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
