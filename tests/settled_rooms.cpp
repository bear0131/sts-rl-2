// Independent room-only device regression. Read current terminal states, apply
// their effects on the GPU, and compare complete serialized rooms to exitBattle.
#include "../src/combat_snapshot.h"
#include "../src/rollout_driver.h"
#include "../src/rollout_graph.h"
#include "../src/run_boundary.h"
#include "training/room_capture.cuh"
#include "training/battle_entrance.h"
#include "training/observation_writer.h"
#include "training/student_tiles.h"
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
namespace {
using namespace sts::train::driver;
using Word = unsigned long long;
using Roots = sts::train::CombatSnapshot;
#define STS_VERIFY_MODEL
#include "../src/resident_rooms.inc"

void checkStudentTiles(Arena &mem, const Module &module) {
    using namespace sts::train;
    constexpr int count = 263;
    std::vector<StudentRow> source(count);
    for (int i = 0; i < count; ++i) source[i].task = i;
    source[257].positions[2] = 16;
    source[258].positions[7] = 32;
    source[259].positions[8] = 64;
    source[260].owner = 1;
    source[261].changed = source[262].changed = 1;
    StudentWork work{};
    work.counts[0] = count;
    const auto counters = mem.upload(std::vector<StudentWork>{work}), rows = mem.upload(source);
    const auto ids = mem.allocate(studentGroups * count * sizeof(int));
    module.run("room_group_students", count, 32, counters, rows, mem.upload(std::vector<int>{commonPrefix,
               commonPrefix + 1}), ids, count);
    work = readback<StudentWork>(counters, 1)[0];
    const int expected[] = {257, 1, 1, 1, 1, 2};
    require(std::equal(std::begin(expected), std::end(expected), work.sizes), "incorrect student model buckets");
    const auto order = readback<int>(ids, studentGroups * count);
    std::vector<int> seen(count);
    for (int g = 0; g < studentGroups; ++g)
        for (int j = 0; j < work.sizes[g]; ++j) ++seen.at(order[g * count + j]);
    require(std::all_of(seen.begin(), seen.end(), [](int n){ return n == 1; }), "student row lost or duplicated");
    const auto tile = studentTiles[0];
    work.offsets[0] = 256;
    const auto packed = mem.allocate(tile.rows * sizeof(StudentRow));
    const auto sourceFeatures = mem.allocate(count * studentSlots * 64 * sizeof(float));
    const auto sourceMask = mem.allocate(count * studentSlots);
    module.run("room_load_student_tile", tile.rows, 128, mem.upload(std::vector<StudentWork>{work}), 0,
               count, ids, rows, sourceFeatures, sourceMask, packed,
               mem.allocate(tile.rows * tile.width * 64 * sizeof(float)), mem.allocate(tile.rows * tile.width),
               tile.width);
    const auto result = readback<StudentRow>(packed, tile.rows);
    require(result[0].task == order[256] && std::all_of(result.begin() + 1, result.end(),
            [](const auto &r){ return r.task == -1; }), "padding acquired a student decision");
}
void checkRuleLease(Arena &mem, const Module &module) {
    using namespace sts::train;
    constexpr int n = 8195;
    std::vector<int> ids(n);
    std::iota(ids.begin(), ids.end(), 100);
    const auto words = mem.allocate(((n + 31) / 32) * sizeof(unsigned));
    const auto owner = mem.allocate(sizeof(RuleStageLease)), count = mem.allocate(sizeof(unsigned));
    const auto tasks = mem.allocate((n + 1) * sizeof(int)), mark = mem.allocate(sizeof(unsigned));
    ReadyPages pages{reinterpret_cast<unsigned *>(words), reinterpret_cast<int *>(mem.upload(ids)), n};
    RuleBatch batch{reinterpret_cast<unsigned *>(count), reinterpret_cast<int *>(tasks)};
    CUcontext ctx;
    CUstream stream;
    check(cuCtxGetCurrent(&ctx), "get rule lease test context");
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create rule lease test stream");
    GraphOwner graph;
    GraphBody body{graph.graph, ctx, stream};
    const auto flag = body.condition();
    body.kernels([&](CUstream s) { module.runOn(s, "room_claim_rule_stage", 1, 256, flag, pages, batch, owner, 1u); });
    auto claimed = body.branch(flag, CU_GRAPH_COND_TYPE_IF);
    claimed.kernels([&](CUstream s) { check(cuMemsetD32Async(mark, 1, 1, s), "mark successful rule claim"); });
    CUgraphExec exec;
    check(cuGraphInstantiateWithFlags(&exec, graph.graph, 0), "instantiate rule lease test");
    auto publish = [&](const std::vector<int> &indices) {
        std::vector<unsigned> bits((n + 31) / 32);
        for (int page : indices) bits.at(page / 32) |= 1u << (page % 32);
        check(cuMemcpyHtoD(words, bits.data(), bits.size() * sizeof(unsigned)), "publish test rule pages");
    };
    auto run = [&](const std::vector<int> &indices, unsigned expectedOwner) {
        check(cuMemsetD32Async(mark, 0, 1, nullptr), "clear rule claim mark");
        check(cuGraphLaunch(exec, nullptr), "execute rule claim");
        const auto length = readback<unsigned>(count, 1).front();
        require(length == indices.size() && readback<unsigned>(mark, 1).front() == unsigned(length != 0),
                "wrong rule batch size or conditional");
        if (length) {
            auto rows = readback<int>(tasks, length);
            std::sort(rows.begin(), rows.end());
            for (unsigned i = 0; i < length; ++i) require(rows[i] == ids.at(indices[i]), "rule task lost or duplicated");
        }
        auto state = readback<RuleStageLease>(owner, 1).front();
        require(state.owner == expectedOwner, "rule lease ownership changed incorrectly");
        return state;
    };
    const std::vector<int> sparse{2, 31, 32, 8193, 8194};
    const RuleStageLease occupied{2};
    check(cuMemcpyHtoD(owner, &occupied, sizeof(occupied)), "reserve competing lease");
    publish(sparse);
    run({}, 2);
    check(cuMemsetD32Async(owner, 0, 1, nullptr), "release competing lease");
    run(sparse, 1);
    std::vector<int> all(n);
    std::iota(all.begin(), all.end(), 0);
    publish(all);
    auto state = run(all, 1);
    require(state.continued == 1 && state.rows == n + sparse.size(), "incorrect rule continuation totals");
    publish(sparse);
    run({}, 0);  // Yield after a pool of work without removing any pending bits.
    run(sparse, 1);
    state = run({}, 0);
    require(state.served == 0 && state.batches == 3 && state.continued == 1, "lease failed to drain");
    require(readback<int>(tasks + n * sizeof(int), 1).front() == 0, "rule batch overflow");
    check(cuGraphExecDestroy(exec), "destroy rule lease test");
    check(cuStreamDestroy(stream), "destroy rule lease stream");
}
// Run a single scheduler decision without relying on simultaneous stream execution.
void checkSearchService(Arena &mem, const Module &module) {
    using namespace sts::train;
    GraphOwner graph;
    CUcontext context;
    CUstream stream;
    check(cuCtxGetCurrent(&context), "get scheduler test context");
    check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "create scheduler test stream");
    GraphBody body{graph.graph, context, stream};
    const auto start = body.condition(), outer = body.condition(1);
    const auto drain = body.condition(), collect = body.condition();
    const auto counts = mem.allocate(12 * sizeof(int)), rooms = mem.allocate(sizeof(RoomBatch));
    const auto delivered = mem.allocate(sizeof(int)), marks = mem.allocate(4 * sizeof(unsigned));
    const auto work = mem.allocate(sizeof(StudentWork)), service = mem.allocate(sizeof(SearchService));
    const auto open = mem.allocate(sizeof(Word)), committed = mem.allocate(sizeof(Word));
    const auto word = mem.allocate(sizeof(unsigned));
    const auto cursor = mem.allocate(sizeof(StudentCursor));
    const ReadyPages pages{reinterpret_cast<unsigned *>(word), nullptr, 32};
    const StudentReady fifo{pages, nullptr, reinterpret_cast<StudentCursor *>(cursor), 31};
    const SearchQueues queues{pages, pages, pages, pages, fifo, 1, {pages.words, pages.words, 32, 1}};
    body.kernels([&](CUstream s) {
        module.runOn(s, "room_begin_search_service", 1, 1, start, service, counts);
        module.runOn(s, "room_student_delivery", 1, 1, drain, collect, work, service);
    });
    auto mark = [&](CUgraphConditionalHandle flag, int column) {
        auto branch = body.branch(flag, CU_GRAPH_COND_TYPE_IF);
        branch.kernels([&](CUstream s) {
            check(cuMemsetD32Async(marks + column * sizeof(unsigned), 1, 1, s), "mark scheduler decision");
        });
    };
    mark(start, 0);
    mark(drain, 1);
    auto harvest = body.branch(collect, CU_GRAPH_COND_TYPE_IF);
    harvest.kernels([&](CUstream s) {
        check(cuMemsetD32Async(marks + 2 * sizeof(unsigned), 1, 1, s), "mark teacher collection");
        module.runOn(s, "room_packet_condition", 1, 1, outer, drain, counts, rooms, delivered);
    });
    body.kernels([&](CUstream s) {
        module.runOn(s, "room_continue_search_service", 1, 32, outer, open, committed, queues, service);
    });
    mark(outer, 3);
    CUgraphConditionalHandle grids[4];
    for (auto &h : grids) h = body.condition();
    const auto frameTotals = mem.allocate(6 * sizeof(int)), chosen = mem.allocate(4 * sizeof(unsigned));
    body.kernels([&](CUstream s) {
        module.runOn(s, "room_student_grid", 1, 1, grids[0], grids[1], grids[2], grids[3], frameTotals);
    });
    for (int i = 0; i < 4; ++i) {
        auto grid = body.branch(grids[i], CU_GRAPH_COND_TYPE_IF);
        grid.kernels([&](CUstream s) {
            check(cuMemsetD32Async(chosen + i * sizeof(unsigned), 1, 1, s), "mark student grid");
        });
    }
    CUgraphExec exec;
    check(cuGraphInstantiateWithFlags(&exec, graph.graph, 0), "instantiate scheduler test");
    auto run = [&](SearchService state, int n, int wave, int queued, int remaining, int teacherRows,
                   int published, std::vector<unsigned> expected, int publishedAfter) {
        StudentWork batch{};
        batch.counts[0] = n;
        batch.wave = wave;
        const StudentCursor positions{0, static_cast<unsigned>(queued)};
        int counters[12]{};
        counters[3] = remaining;
        counters[4] = teacherRows;
        counters[11] = published;
        check(cuMemcpyHtoD(work, &batch, sizeof(batch)), "set student work");
        check(cuMemcpyHtoD(service, &state, sizeof(state)), "set receipt ownership");
        check(cuMemcpyHtoD(cursor, &positions, sizeof(positions)), "set student FIFO");
        check(cuMemcpyHtoD(counts, counters, sizeof(counters)), "set collection counts");
        check(cuMemsetD32Async(marks, 0, 4, nullptr), "clear scheduler decisions");
        check(cuMemsetD32Async(delivered, 0, 1, nullptr), "clear delivery cursor");
        check(cuGraphLaunch(exec, nullptr), "run scheduler test");
        require(readback<unsigned>(marks, 4) == expected, "incorrect search/teacher dependency");
        require(readback<int>(delivered, 1).front() == publishedAfter, "unexpected teacher receipt mutation");
        const auto after = readback<SearchService>(service, 1).front();
        const auto concurrent = state.teacherOwnsReceipt && !state.teacherFinished ? unsigned(n) : 0u;
        require(after.overlapDecisions == concurrent && after.overlapPackets == unsigned(concurrent != 0),
                "incorrect student accounting during teacher work");
    };
    run({0, 0, 1}, 3, 0, 0, 1, 0, 0, {1, 1, 0, 1}, 0);
    run({0, 0, 1}, 3, 7, 0, 1, 0, 0, {1, 0, 1, 1}, 0);
    run({0, 0, 0}, 0, 0, 0, 1, 1, 0, {1, 0, 1, 0}, 0);
    run({0, 0, 0}, 0, 0, 0, 1, 0, 1, {1, 0, 1, 0}, 1);
    run({1, 0, 0}, 3, 7, 4, 1, 1, 1, {1, 0, 0, 1}, 0);
    run({1, 0, 0}, 0, 0, 0, 1, 1, 1, {1, 0, 0, 0}, 0);
    run({1, 1, 1}, 3, 0, 4, 1, 1, 1, {1, 0, 0, 0}, 0);
    run({1, 1, 0}, 0, 0, 0, 0, 0, 0, {0, 0, 0, 0}, 0);
    // With every search queue empty, a committed action still wakes the device service.
    check(cuMemsetD32Async(committed, 1, 1, nullptr), "publish committed game");
    run({1, 0, 0}, 0, 0, 0, 1, 0, 0, {1, 0, 0, 1}, 0);
    auto checkGrid = [&](int rows, int tokens, int queries, int actions, int expected) {
        const int totals[] = {tokens, queries, 0, 0, rows, actions};
        check(cuMemcpyHtoD(frameTotals, totals, sizeof(totals)), "set packed frame totals");
        check(cuMemsetD32Async(chosen, 0, 4, nullptr), "reset model grids");
        check(cuGraphLaunch(exec, nullptr), "select model grid");
        std::vector<unsigned> wanted(4, 0);
        if (expected >= 0) wanted[expected] = 1;
        require(readback<unsigned>(chosen, 4) == wanted, "wrong number or size of active model grids");
    };
    checkGrid(0, 0, 0, 0, -1);
    checkGrid(32, 24 * 32, 8 * 32, 8 * 32, 0);
    checkGrid(32, 24 * 32 + 1, 7, 32, 1);
    checkGrid(256, 256, 8 * 256 + 1, 256, 2);
    checkGrid(1024, 1024, 1024, 8 * 1024 + 1, 3);
    checkGrid(16384, 320000, 90000, 65000, 3);
    check(cuGraphExecDestroy(exec), "destroy scheduler test");
    check(cuStreamDestroy(stream), "destroy scheduler test stream");
}
void compare(Arena &mem, const Module &module, const Roots &packet) {
    ResidentRooms rooms(mem, module, packet);
    require(packet.games.empty() && !packet.anchors.empty() && !packet.lossGames.empty(),
            "expected saved victories, escapes, and a loss");
    std::vector<sts::train::RoomNotice> notices(rooms.size());
    std::vector<sts::train::RoomResult> effects(rooms.size());
    std::vector<int> jobs(rooms.size());
    std::iota(jobs.begin(), jobs.end(), 0);
    for (int i = 0; i < rooms.size(); ++i) {
        const auto &saved = packet.rooms.at(rooms.slots[i]);
        const auto battle = saved.battle();
        sts::train::captureRoomResult(*battle, effects[i]);
        auto &notice = notices[i];
        notice.anchor = battle->outcome != sts::Outcome::PLAYER_LOSS;
        notice.ready = 1;
        notice.nextOrdinal = saved.lane.ordinal + notice.anchor;
    }
    check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(rooms.flow.results), effects.data(),
                       effects.size() * sizeof(effects[0])),
          "current battle results");
    check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(rooms.flow.notice), notices.data(),
                       notices.size() * sizeof(notices[0])),
          "anchor receipts");
    check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(rooms.flow.jobs), jobs.data(), jobs.size() * sizeof(int)),
          "ready rooms");
    rooms.settleInputs(rooms.size());
    Roots output;
    rooms.collect(packet, output, false);
    rooms.release();
    check(cuCtxSynchronize(), "finish device room regression");
}
} // namespace
int main(int argc, char **argv) {
    try {
        require(argc == 2 || argc == 3, "expected room.cubin [ended-rooms.bin]");
        CUdevice device;
        CUcontext context;
        check(cuInit(0), "initialize CUDA");
        check(cuDeviceGet(&device, 0), "locate GPU");
        check(cuDevicePrimaryCtxRetain(&context, device), "retain context");
        check(cuCtxSetCurrent(context), "select context");
        check(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 65536), "room stack");
        {
            Arena mem;
            Module module(argv[1]);
            checkRuleLease(mem, module);
            checkSearchService(mem, module);
            checkStudentTiles(mem, module);
            if (argc == 3) {
                std::ifstream file(argv[2], std::ios::binary);
                compare(mem, module, Roots::read(file));
            }
        }
        check(cuDevicePrimaryCtxRelease(device), "release context");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
