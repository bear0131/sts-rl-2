// Independent room-only device regression. Read current terminal states, apply
// their effects on the GPU, and compare complete serialized rooms to exitBattle.
#include "../src/combat_snapshot.h"
#include "../src/rollout_driver.h"
#include "../src/run_boundary.h"
#include "training/room_capture.cuh"
#include "training/battle_entrance.h"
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

void compare(const char *moduleFile, const Roots &packet) {
    Arena mem;
    Module module(moduleFile);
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
