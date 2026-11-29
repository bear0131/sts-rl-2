#include "../src/exit_memo_storage.h"
#include "training/student_frame.h"
#include "training/room_result.h"
#include <iostream>

namespace {
using namespace sts::train;
using namespace sts::train::driver;
void exitShapes(const Module &live) {
    Arena mem;
    RunInventory inventory{};
    inventory.relicCount = 4;
    inventory.relics[1] = 11;
    inventory.relics[3] = 9;
    inventory.deckCount = 2;
    constexpr int n = exitBlockRows + 1;
    std::vector<ExitRow> rows(n);
    rows[0].counters[0] = 1; // physical hole
    rows[1].counters[1] = rows[1].counters[3] = 1;
    rows[17].potions[0] = rows[17].potions[2] = rows[17].potions[4] = 2;
    rows.back().misc[1] = 15;
    const auto shapes = mem.allocate(2 * sizeof(ExitShape));
    live.run("rollout_exit_shapes", (n + 3) / 4, 128, mem.upload(rows), mem.upload(std::vector{n}),
             mem.upload(std::vector{inventory}), shapes);
    auto out = readback<ExitShape>(shapes, 2);
    require(out[0].relics == 2 && out[0].resources == 6 && !out[0].changed,
            "block widths must use the largest individual exit");
    require(!out[1].relics && out[1].resources == 3 && out[1].changed, "incorrect tail exit plan");
}
void exercise(const Module &live) {
    Arena mem;
    constexpr int capacity = 8;
    // One persistent slot per owner deliberately makes all keys collide.
    const auto memo = allocateExitMemo(mem, 2, capacity, 1);
    ScoreWork scores{};
    scores.values = memoArray<float>(mem, 12);
    scores.received = memoArray<int>(mem, 2, true);
    const auto budget = mem.upload(std::vector<int>{100, 100});
    const auto remaining = mem.upload(std::vector<int>{12});
    const auto inventory = mem.upload(std::vector<RunInventory>(2));
    const auto misses = mem.allocate(sizeof(int));
    int leaf = 0;
    auto packet = [&](std::initializer_list<std::pair<int, int>> inputs, int expectedMisses, int epoch) {
        std::vector<ExitRow> rows;
        std::vector<float> expected;
        const auto start = leaf;
        for (auto [owner, gold] : inputs) {
            ExitRow row{};
            row.owner = owner;
            row.leaf = leaf++;
            row.gold = float(gold);
            row.counters[relicSlots - 1] = float(leaf);
            row.misc[0] = leaf;
            rows.push_back(row);
            expected.push_back(row.gold + owner * 10.f + (owner == 0 ? epoch : 0));
        }
        const int n = int(rows.size());
        check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(memo.raw), rows.data(), n * sizeof(ExitRow)), "upload exits");
        check(cuMemcpyHtoD(reinterpret_cast<CUdeviceptr>(memo.rawCount), &n, sizeof(n)), "set exit count");
        check(cuMemsetD32(reinterpret_cast<CUdeviceptr>(memo.table), ~0u, 2 * capacity), "clear packet keys");
        check(cuMemsetD32(misses, 0, 1), "clear miss count");
        live.run("rollout_key_exits", 2, 128, memo, inventory);
        live.run("rollout_lookup_exits", 2, 128, memo, misses, scores, budget, remaining, RoomFlow{});
        const int missing = readback<int>(misses, 1)[0];
        require(missing == expectedMisses, "wrong number of distinct uncached exits");
        if (missing) {
            std::vector<float> values;
            for (const auto &row : readback<ExitRow>(reinterpret_cast<CUdeviceptr>(memo.unique), missing))
                values.push_back(row.gold + row.owner * 10.f + (row.owner == 0 ? epoch : 0));
            live.run("rollout_publish_exits", 2, 128, memo, mem.upload(values), scores, budget, remaining, RoomFlow{});
        }
        require(readback<float>(reinterpret_cast<CUdeviceptr>(scores.values + start), n) == expected,
                "exit memo delivered a different owner's, key's or room's value");
    };
    packet({{0, 1}, {0, 1}, {1, 1}}, 2, 0);
    packet({{0, 1}, {0, 2}, {0, 2}, {1, 1}}, 1, 0);
    packet({{0, 2}, {1, 1}}, 0, 0);
    const auto changed = mem.upload(std::vector<int>{0});
    live.run("rollout_exit_scope", 1, 1, memo, changed, 1);
    packet({{0, 2}, {0, 2}, {1, 1}}, 1, 32);
    require(readback<int>(remaining, 1)[0] == 0 &&
            readback<unsigned long long>(reinterpret_cast<CUdeviceptr>(memo.delivered), 1)[0] == 12,
            "exit delivery count differs from input");
}
}
int main(int argc, char **argv) {
    using namespace sts::train::driver;
    try {
        require(argc == 2, "expected live module");
        check(cuInit(0), "initialize CUDA");
        CUdevice device;
        CUcontext context;
        check(cuDeviceGet(&device, 0), "select device");
        check(cuDevicePrimaryCtxRetain(&context, device), "retain context");
        check(cuCtxSetCurrent(context), "set context");
        const Module live(argv[1]);
        exercise(live);
        exitShapes(live);
        std::cout << "exact exit memo: collisions, fan-out, owner and room isolation passed\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
