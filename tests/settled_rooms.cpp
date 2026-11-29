// Independent room-only device regression. Read current terminal states, apply
// their effects on the GPU, and compare complete serialized rooms to exitBattle.
#include "../src/combat_snapshot.h"
#include "../src/rollout_driver.h"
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
void compare(const char *moduleFile, const Roots &packet) {
    Arena mem;
    Module module(moduleFile);
    checkStudentTiles(mem, module);
    const auto counters = mem.upload(std::vector<int>{1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0});
    const auto roomBatch = mem.allocate(sizeof(sts::train::RoomBatch)), delivered = mem.allocate(sizeof(int));
    auto decide = [&](CUstream stream, CUgraphConditionalHandle flag) {
        module.runOn(stream, "room_packet_condition", 1, 1, flag, counters, roomBatch, delivered);
    };
    QueueGraph packets(decide, [&](CUstream stream, CUgraphConditionalHandle flag) {
        check(cuMemsetD32Async(counters + 4 * sizeof(int), 1, 1, stream), "publish one teacher exit");
        decide(stream, flag);
    });
    packets.launch(nullptr);
    require(readback<int>(counters + 4 * sizeof(int), 1)[0] == 1, "student queue alone woke the host");
    check(cuMemsetD32Async(counters + 4 * sizeof(int), 0, 1, nullptr), "clear teacher exit");
    check(cuMemsetD32Async(counters, 0, 1, nullptr), "empty student queue");
    check(cuMemsetD32Async(counters + 11 * sizeof(int), 1, 1, nullptr), "publish a room");
    packets.launch(nullptr);
    require(readback<int>(counters, 1)[0] == 0 && readback<int>(delivered, 1)[0] == 1,
            "queue graph missed a room delivery");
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
        require(argc == 3, "expected room.cubin ended-rooms.bin");
        std::ifstream file(argv[2], std::ios::binary);
        const auto packet = Roots::read(file);
        CUdevice device;
        CUcontext context;
        check(cuInit(0), "initialize CUDA");
        check(cuDeviceGet(&device, 0), "locate GPU");
        check(cuDevicePrimaryCtxRetain(&context, device), "retain context");
        check(cuCtxSetCurrent(context), "select context");
        check(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 65536), "room stack");
        compare(argv[1], packet);
        check(cuDevicePrimaryCtxRelease(device), "release context");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
