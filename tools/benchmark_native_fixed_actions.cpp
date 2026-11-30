#include "combat_snapshot.h"
#include "rollout_driver.h"
#include "sim/search/Action.h"
#include "training/student_frame.h"
#include <array>
#include <chrono>
#include <iostream>
#include <numeric>
using namespace sts::train;
using namespace sts::train::driver;
using Word = unsigned long long;
using Action = sts::search::Action;
using Kind = sts::search::ActionType;
constexpr int stride = CombatSnapshot::maxWords;
struct Segment {
  std::array<unsigned, 10> h;
  std::vector<Word> start, end;
  std::array<unsigned, 4> action{};
};

std::vector<Segment> load() {
  std::vector<Segment> data;
  while (std::cin.peek() != EOF) {
    Segment r{};
    std::cin.read(reinterpret_cast<char *>(r.h.data()), 40);
    require(bool(std::cin) && r.h[3] >= 1 && r.h[3] <= 4, "invalid segment");
    auto read = [&](unsigned n) {
      require(n && n <= stride, "invalid state length");
      std::vector<Word> a(n);
      require(bool(std::cin.read(reinterpret_cast<char *>(a.data()),
                                 n * sizeof(Word))),
              "short state");
      return a;
    };
    r.start = read(r.h[8]);
    r.end = read(r.h[9]);
    r.action.fill(Action(Kind::END_TURN).bits);
    r.action[0] = r.h[6];
    if (r.h[3] > 2 && (r.action[0] >> 29) == 7) {
      SavedBoundary saved{};
      saved.battleWords = r.start;
      const auto battle = saved.battle();
      int target = -1;
      for (int j = 0; j < battle->monsters.monsterCount; ++j)
        if (battle->monsters.arr[j].isTargetable()) {
          require(target == -1, "follow-up target is not forced");
          target = j;
        }
      const int group = r.action[0] & 0xffff;
      require(target >= 0 && group < 15, "invalid forced target");
      r.action[1] = Action(group < 10 ? Kind::CARD : Kind::POTION,
                           group < 10 ? group : group - 10, target)
                        .bits;
    }
    if (r.h[3] > 1)
      r.action[r.h[3] - 1] = r.h[7];
    else
      require(r.h[6] == r.h[7], "one-action record disagrees");
    data.push_back(std::move(r));
  }
  require(!data.empty(), "empty corpus");
  return data;
}

struct Timing {
  double ms{}, wall{};
  long long moves{}, words{}, canonicalized{};
};
Timing run(const Module &live, const Module &room,
           const std::vector<Segment> &data, int first, int n, int bytes,
           int repeats, int branchBytes, int originBytes) {
  Arena arena;
  auto ints = [&](int k) { return arena.allocate(k * sizeof(int)); };
  auto states = arena.allocate(size_t(n) * bytes, false), made = ints(n);
  auto branchData = arena.allocate(size_t(n) * branchBytes, false);
  auto origins = arena.allocate(size_t(n) * originBytes, false);
  auto prefix = ints(n), arrivals = ints(n),
       head = arena.allocate(sizeof(Word)), next = ints(n);
  auto idle = arena.allocate(sizeof(Word)), remaining = ints(1),
       receipts = arena.allocate(n * sizeof(RealReceipt));
  auto headers = ints(5 * n),
       out = arena.allocate(size_t(stride) * n * sizeof(Word), false);
  auto lanes = arena.allocate(n * sizeof(sts::rollout::Decision));
  std::vector<Word> packed(size_t(stride) * n);
  std::vector<int> lens(n), pfx(n), order(n);
  std::iota(order.begin(), order.end(), 0);
  for (int j = 0; j < n; ++j) {
    const auto &r = data[first + j];
    std::copy(r.start.begin(), r.start.end(),
              packed.begin() + size_t(j) * stride);
    lens[j] = int(r.start.size());
    pfx[j] = r.h[4];
  }
  auto original = arena.upload(packed), lengths = arena.upload(lens),
       initial = arena.upload(pfx), slots = arena.upload(order);
  RealWork work{};
  work.head = reinterpret_cast<Word *>(head);
  work.next = reinterpret_cast<int *>(next);
  work.rows = reinterpret_cast<RealReceipt *>(receipts);
  work.boundaryWords = reinterpret_cast<Word *>(out);
  work.boundaryHeaders = reinterpret_cast<int *>(headers);
  work.window.arrivals = reinterpret_cast<int *>(arrivals);
  auto condition = [&](CUstream s, CUgraphConditionalHandle flag) {
    room.runOn(s, "room_rule_queue_condition", 1, 32, flag, head, idle, idle,
               idle, 0);
  };
  QueueGraph graph(condition, [&](CUstream s, CUgraphConditionalHandle flag) {
    live.runOn(s, "rollout_apply_real", (n + 31) / 32, 32, work, states, lanes,
               prefix, remaining);
    condition(s, flag);
  });
  struct Wave {
    CUdeviceptr rows, links, start;
    int count;
  };
  std::vector<Wave> waves;
  for (unsigned k = 0; k < 4; ++k) {
    std::vector<RealReceipt> rows(n);
    std::vector<int> links(n);
    Word h = 0;
    int active = 0;
    for (int j = n - 1; j >= 0; --j)
      if (k < data[first + j].h[3]) {
        rows[j].bits = data[first + j].action[k];
        links[j] = int(h);
        h = j + 1;
        ++active;
      }
    if (active)
      waves.push_back({arena.upload(rows), arena.upload(links),
                       arena.upload(std::vector<Word>{h}), active});
  }
  CUevent start{}, stop{};
  check(cuEventCreate(&start, 0), "start event");
  check(cuEventCreate(&stop, 0), "stop event");
  std::vector<double> times, walls;
  Timing timing;
  for (int pass = 0; pass <= repeats; ++pass) {
    check(cuMemcpyDtoDAsync(prefix, initial, n * sizeof(int), nullptr),
          "initial prefixes");
    live.run("rollout_restore_battles", (n + 7) / 8, 8, states, made, original,
             lengths, n, branchData, origins);
    check(cuCtxSynchronize(), "restore archived starts");
    auto begin = std::chrono::steady_clock::now();
    check(cuEventRecord(start, nullptr), "start actions");
    for (auto w : waves) {
      check(
          cuMemcpyDtoDAsync(receipts, w.rows, n * sizeof(RealReceipt), nullptr),
          "frozen choices");
      check(cuMemcpyDtoDAsync(next, w.links, n * sizeof(int), nullptr),
            "ready records");
      check(cuMemcpyDtoDAsync(head, w.start, sizeof(Word), nullptr),
            "ready head");
      check(cuMemsetD32Async(arrivals, 0, n, nullptr),
            "reset arrival counters");
      check(cuMemsetD32Async(remaining, 2 * w.count, 1, nullptr),
            "set outstanding refs");
      graph.launch(nullptr);
    }
    check(cuEventRecord(stop, nullptr), "stop actions");
    check(cuEventSynchronize(stop), "complete fixed actions");
    double wall = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - begin)
                      .count();
    float ms;
    check(cuEventElapsedTime(&ms, start, stop), "elapsed");
    if (pass) {
      times.push_back(ms);
      walls.push_back(wall);
    }
    if (pass == 0 || pass == repeats) {
      live.run("live_export_battles", (n + 7) / 8, 8, states, slots, out,
               headers, n);
      auto sizes = readback<int>(headers, 5 * n),
           finalPrefix = readback<int>(prefix, n);
      auto result = readback<Word>(out, size_t(n) * stride);
      for (int j = 0; j < n; ++j) {
        const auto &r = data[first + j];
        auto expected = r.end;
        if (sizes[5 * j + 3] != int(sts::Outcome::UNDECIDED) &&
            sizes[5 * j] != int(expected.size())) {
          // The current terminal codec omits dead callbacks. Compare
          // the queue length and every field on either side of its payload.
          const int queued = sizes[5 * j + 1];
          const int emitted = sizes[5 * j];
          const int discarded = int(expected.size()) - emitted;
          require(queued > 0 && emitted > 0 && emitted <= stride &&
                      (discarded == 5 * queued || discarded == 10 * queued),
                  "unexpected terminal codec size");
          const auto start = result.begin() + size_t(j) * stride;
          auto diff =
              std::mismatch(start, start + emitted, expected.begin()).first -
              start;
          require(diff < emitted && start[diff] == 0 &&
                      expected[diff] == unsigned(queued),
                  "unexpected terminal queue field");
          expected[diff] = 0;
          expected.erase(expected.begin() + diff + 1,
                         expected.begin() + diff + 1 + discarded);
          if (pass == 0)
            ++timing.canonicalized;
        }
        if (finalPrefix[j] != int(r.h[5]) ||
            sizes[5 * j] != int(expected.size()) ||
            !std::equal(expected.begin(), expected.end(),
                        result.begin() + size_t(j) * stride)) {
          throw std::runtime_error(
              "terminal state mismatch record=" + std::to_string(first + j) +
              " words=" + std::to_string(sizes[5 * j]) +
              " expected=" + std::to_string(expected.size()));
        }
        if (pass == 0) {
          timing.words += expected.size();
          for (unsigned k = 0; k < r.h[3]; ++k) {
            const unsigned type = r.action[k] >> 29;
            timing.moves += type != 7 && type != 5;
          }
        }
      }
    }
    live.run("rollout_destroy_battles", (n + 7) / 8, 8, states, made, n);
    check(cuCtxSynchronize(), "clear archived states");
  }
  std::sort(times.begin(), times.end());
  std::sort(walls.begin(), walls.end());
  timing.ms = times.at(repeats / 2);
  timing.wall = walls.at(repeats / 2);
  cuEventDestroy(start);
  cuEventDestroy(stop);
  return timing;
}
int main(int argc, char **argv) {
  try {
    require(
        argc == 5,
        "usage: live.cubin room.cubin batch odd-repeats < uncompressed-corpus");
    const int batch = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
    require(batch > 0 && repeats > 0 && repeats % 2,
            "invalid timing configuration");
    auto corpus = load();
    long long actions = 0;
    for (const auto &r : corpus)
      actions += r.h[3];
    CUcontext ctx{};
    check(cuInit(0), "driver");
    check(cuDevicePrimaryCtxRetain(&ctx, 0), "context");
    check(cuCtxSetCurrent(ctx), "select context");
    check(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 65536), "rule stack");
    check(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 512ull << 20), "heap");
    Module live(argv[1]), room(argv[2]);
    Arena a;
    auto abi = a.allocate(8 * sizeof(int));
    live.run("rollout_successor_layout", 1, 1, abi);
    auto layout = readback<int>(abi, 8);
    live.run("rollout_battle_storage_layout", 1, 1, abi);
    const auto parts = readback<int>(abi, 2);
    Timing totals;
    for (int first = 0; first < int(corpus.size()); first += batch) {
      auto t = run(live, room, corpus, first,
                   std::min(batch, int(corpus.size()) - first), layout.at(2),
                   repeats, parts.at(0), parts.at(1));
      totals.ms += t.ms;
      totals.wall += t.wall;
      totals.words += t.words;
      totals.moves += t.moves;
      totals.canonicalized += t.canonicalized;
    }
    std::cout << "segments=" << corpus.size() << " frozen_actions=" << actions
              << " transitions=" << totals.moves
              << " checked_words=" << totals.words
              << " settled_canonicalizations=" << totals.canonicalized
              << " batch=" << batch << " warm_repetitions=" << repeats
              << " sum_batch_median_gpu_ms=" << totals.ms
              << " sum_batch_median_wall_ms=" << totals.wall << std::endl;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
