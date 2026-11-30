// Standalone search-research diagnostic binary (L0 RootLeafBank export, exact
// GPU Fast verification, exact CP568 teacher scoring, and L1 same-state
// full-combat counterfactuals).
//
// Depends one-way on mainline headers, static libraries, and compiled cubins.
// Mainline training/rollout paths remain untouched.

#include "checkpoint_digest.h"
#include "combat_snapshot.h"
#include "combat_teacher.h"
#include "constants/Cards.h"
#include "constants/MonsterIds.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "exit_memo_storage.h"
#include "game/Random.h"
#include "packed_student.h"
#include "rollout/policy_packet.h"
#include "rollout_driver.h"
#include "rollout_file.h"
#include "run_boundary.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "split_targets.cuh"
#include "student_graph.h"
#include "training/battle_entrance.h"
#include "training/student_frame.h"
#include "training/teacher_frame.h"

#include <ATen/ATen.h>
#include <c10/core/InferenceMode.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <cuda.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using Word = unsigned long long;
using json = nlohmann::json;
constexpr int maxWords = 8192;
using namespace sts::train::driver;
using Roots = sts::train::CombatSnapshot;

#include "resident_rooms.inc"
#include "student_search.inc"


std::uint64_t mix64(std::uint64_t v) {
    v += 0x9e3779b97f4a7c15ULL;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    return v ^ (v >> 31);
}

void redeterminizeBattleCpu(sts::BattleContext &bc, std::uint64_t nonce) {
    auto s = [&](std::uint64_t stream) { return mix64(nonce ^ mix64(stream)); };
    bc.aiRng = sts::Random(s(1));
    bc.cardRandomRng = sts::Random(s(2));
    bc.miscRng = sts::Random(s(3));
    bc.monsterHpRng = sts::Random(s(4));
    bc.potionRng = sts::Random(s(5));
    bc.shuffleRng = sts::Random(s(6));
    std::sort(bc.cards.drawPile.begin(), bc.cards.drawPile.end(),
              [](const sts::CardInstance &a, const sts::CardInstance &b) {
                  return a.getUniqueId() < b.getUniqueId();
              });
    java::Collections::shuffle(bc.cards.drawPile.begin(), bc.cards.drawPile.end(), java::Random(s(7)));
}

int legalPublicButtonsCpu(const sts::BattleContext &bc, int prefix, std::array<unsigned, 198> &bitsOut) {
    bitsOut.fill(~0u);
    if (bc.outcome != sts::Outcome::UNDECIDED)
        return 0;
    const auto legal = sts::search::autoregressiveActions(bc, prefix & split_target::hand_mask);
    for (const auto &action : legal) {
        unsigned native = action.bits;
        int id = sts::search::jointActionId(action, bc) - sts::search::kJointEnd;
        id = split_target::project(id, prefix, native);
        if (id >= 0 && id < 198)
            bitsOut[id] = native;
    }
    int count = 0;
    for (unsigned b : bitsOut)
        if (b != ~0u)
            ++count;
    return count;
}

std::pair<std::string, std::string> describeButtonCpu(const sts::BattleContext &bc, int prefix, int button,
                                                      unsigned bits) {
    if (button == 0)
        return {"end_turn", "End Turn"};
    if (button >= 1 && button <= 5) {
        const int target = button - 1;
        const int pending = split_target::pending(prefix);
        std::string src = "Target";
        if (pending >= 0 && pending < 10 && pending < bc.cards.cardsInHand) {
            const auto &c = bc.cards.hand[pending];
            src = std::string(sts::getCardName(c.id)) + (c.upgraded ? "+" : "");
        } else if (pending >= 10 && pending < 15) {
            src = sts::getPotionName(bc.potions[pending - 10]);
        }
        std::string mname = (target < bc.monsters.monsterCount)
                                ? std::string(sts::monsterIdStrings[int(bc.monsters.arr[target].id)])
                                : ("Monster#" + std::to_string(target));
        return {"select_target", src + " -> " + mname + "[" + std::to_string(target) + "]"};
    }
    if (button >= 6 && button <= 90) {
        const int group = (button - 1) / 6;
        const int target = (button - 1) % 6;
        if (group < 10) {
            std::string cname = (group < bc.cards.cardsInHand)
                                    ? (std::string(sts::getCardName(bc.cards.hand[group].id)) +
                                       (bc.cards.hand[group].upgraded ? "+" : ""))
                                    : ("Hand#" + std::to_string(group));
            if ((bits >> 29) == 7)
                return {"play_card_targeted", "Play " + cname + " (pick target)"};
            if (target < 5 && target < bc.monsters.monsterCount) {
                std::string mname = sts::monsterIdStrings[int(bc.monsters.arr[target].id)];
                return {"play_card", "Play " + cname + " -> " + mname + "[" + std::to_string(target) + "]"};
            }
            return {"play_card", "Play " + cname};
        } else {
            const int pslot = group - 10;
            std::string pname = (pslot < 5) ? std::string(sts::getPotionName(bc.potions[pslot]))
                                            : ("Potion#" + std::to_string(pslot));
            if ((bits >> 29) == 7)
                return {"use_potion_targeted", "Use " + pname + " (pick target)"};
            if (target < 5 && target < bc.monsters.monsterCount) {
                std::string mname = sts::monsterIdStrings[int(bc.monsters.arr[target].id)];
                return {"use_potion", "Use " + pname + " -> " + mname + "[" + std::to_string(target) + "]"};
            }
            return {"use_potion", "Use " + pname};
        }
    }
    if (button >= 91 && button < 187) {
        return {"pick_card", "PickCard#" + std::to_string(button - 91)};
    }
    if (button >= 187 && button < 197) {
        const int h = button - 187;
        std::string cname = (h < bc.cards.cardsInHand)
                                ? (std::string(sts::getCardName(bc.cards.hand[h].id)) +
                                   (bc.cards.hand[h].upgraded ? "+" : ""))
                                : ("Hand#" + std::to_string(h));
        return {"multi_select_add", "SelectHand " + cname + "[" + std::to_string(h) + "]"};
    }
    if (button == 197)
        return {"multi_select_stop", "ConfirmMultiSelect"};
    return {"other", "Button#" + std::to_string(button)};
}

json summarizeRootMeta(int slot, const sts::train::SavedBoundary &saved, const std::vector<int> *publicOrder = nullptr) {
    auto bc = saved.battle();
    require(bc != nullptr, "expected live battle in summarizeRootMeta");
    std::array<unsigned, 198> bits{};
    const int nLegal = legalPublicButtonsCpu(*bc, saved.prefix, bits);

    json monsters = json::array();
    for (int i = 0; i < bc->monsters.monsterCount; ++i) {
        const auto &m = bc->monsters.arr[i];
        if (m.curHp <= 0 && !m.isTargetable())
            continue;
        monsters.push_back({
            {"idx", i},
            {"name", sts::monsterIdStrings[int(m.id)]},
            {"hp", m.curHp},
            {"max_hp", m.maxHp},
            {"block", m.block},
            {"targetable", m.isTargetable()},
            {"move_id", int(m.moveHistory[0])},
        });
    }
    json hand = json::array();
    for (int i = 0; i < bc->cards.cardsInHand; ++i) {
        const auto &c = bc->cards.hand[i];
        hand.push_back({
            {"slot", i},
            {"name", std::string(sts::getCardName(c.id)) + (c.upgraded ? "+" : "")},
            {"cost", c.costForTurn},
        });
    }
    json potions = json::array();
    for (int i = 0; i < bc->potionCapacity; ++i) {
        if (bc->potions[i] != sts::Potion::EMPTY_POTION_SLOT && bc->potions[i] != sts::Potion::INVALID)
            potions.push_back(sts::getPotionName(bc->potions[i]));
    }
    json relics = json::array();
    for (const auto &r : saved.room.relics.relics)
        relics.push_back(sts::getRelicName(r.id));

    std::vector<int> order;
    if (publicOrder) {
        order = *publicOrder;
    } else {
        for (int b = 0; b < 198; ++b)
            if (bits[b] != ~0u)
                order.push_back(b);
    }
    json labels = json::array();
    json kinds = json::array();
    for (int b : order) {
        auto [kind, label] = describeButtonCpu(*bc, saved.prefix, b, bits[b]);
        kinds.push_back(kind);
        labels.push_back(label);
    }

    return {
        {"slot", slot},
        {"act", saved.room.act},
        {"floor", saved.room.floorNum},
        {"is_boss", saved.room.curRoom == sts::Room::BOSS},
        {"is_elite", saved.room.curRoom == sts::Room::ELITE},
        {"room_type", int(saved.room.curRoom)},
        {"turn", bc->turn},
        {"player_hp", bc->player.curHp},
        {"player_max_hp", bc->player.maxHp},
        {"player_block", bc->player.block},
        {"energy", bc->player.energy},
        {"deck_size", int(saved.room.deck.size())},
        {"draw_size", int(bc->cards.drawPile.size())},
        {"discard_size", int(bc->cards.discardPile.size())},
        {"exhaust_size", int(bc->cards.exhaustPile.size())},
        {"input_state", int(bc->inputState)},
        {"pending_target", split_target::pending(saved.prefix) >= 0},
        {"n_legal", nLegal},
        {"potions", potions},
        {"relics", relics},
        {"monsters", monsters},
        {"hand", hand},
        {"legal_buttons", order},
        {"action_kinds", kinds},
        {"action_labels", labels},
        {"lane_key", saved.lane.lane_key},
        {"lane_ordinal", saved.lane.ordinal},
    };
}

struct SingleStepOut {
    int count = 0;
    int cap = 0;
    std::vector<int> slots;
    std::vector<int> publicOrder;             // [count * 198]
    std::vector<int> visits;                  // [count * 198]
    std::vector<float> means;                 // [count * 198]
    std::vector<float> behavior;              // [count * 198]
    std::vector<float> values;                // [count * cap]
    std::vector<unsigned> slotSpec;           // [count * cap]
    std::vector<sts::train::RootRaceState> race; // [count]
    std::vector<int> waveEnd;                 // [count]
    std::vector<sts::train::CombatStep> steps; // [count]
    std::vector<sts::train::UpperReceipt> rooms; // [count]
    std::vector<sts::train::RoomResult> roomResults; // [count]
    Roots advanced;
    bool hasAdvanced = false;
};

int computeCap(const Roots &packet, int minCap = 1) {
    int cap = minCap;
    for (int b : packet.budgets)
        cap = std::max(cap, b);
    require(cap > 0, "empty search budget");
    return cap;
}

// Run exactly `horizon` steps of production `runStudentSearch` and read back all
// internal search buffers (when horizon == 1, `recycle == false`, so every leaf
// value, race state, visit count, mean, and teacher logp stays intact!).
SingleStepOut runPacketWindow(const sts::train::Checkpoint &cp, const Roots &packet, const Module &live,
                              const Module &roomModule, int horizon, const RolloutTune &tune,
                              bool exportAdvanced, bool readFullLeafArrays) {
    c10::cuda::CUDACachingAllocator::emptyCache();
    Arena mem;
    c10::InferenceMode inference;
    auto contexts = packet.contexts;
    contexts.insert(contexts.end(), packet.anchorContexts.begin(), packet.anchorContexts.end());
    const int initial = int(packet.lengths.size());
    ResidentRooms rooms(mem, roomModule, packet, horizon);
    const int count = rooms.size();
    require(count > 0, "empty packet");

    std::vector<sts::train::EpisodeClock> clocks(count);
    for (int g = 0; g < count; ++g) {
        const int slot = rooms.slots[g];
        const auto &state = packet.rooms.at(slot);
        std::pair<int, int> clock{state.elapsed, state.episodeLimit};
        if (clock.first < 0 && std::size_t(slot) < cp.episodeClocks.size())
            clock = cp.episodeClocks[slot];
        if (clock.first >= 0)
            clocks[g] = {clock.first, clock.second};
    }
    rooms.flow.clock = reinterpret_cast<sts::train::EpisodeClock *>(mem.upload(clocks));

    auto abi = mem.allocate(8 * sizeof(int));
    live.run("rollout_successor_layout", 1, 1, abi);
    auto layout = readback<int>(abi, 8);
    live.run("rollout_battle_storage_layout", 1, 1, abi);
    const auto parts = readback<int>(abi, 2);

    const int budget = computeCap(packet, std::max(cp.normalBudget, cp.bossBudget));
    const auto samples = std::size_t(count) * horizon;
    const auto rootData = mem.allocate(std::size_t(count) * parts[0], false);
    const auto origins = mem.allocate(std::size_t(count) * parts[1], false);
    const auto states = mem.allocate(std::size_t(count) * layout[2], false);
    const auto made = mem.allocate(count * sizeof(int));
    const auto words = initial ? mem.upload(packet.words) : CUdeviceptr{},
               lengths = initial ? mem.upload(packet.lengths) : CUdeviceptr{};
    auto allLanes = packet.lanes;
    for (int i = initial; i < count; ++i)
        allLanes.push_back(packet.rooms.at(rooms.slots[i]).lane);
    const auto lanes = mem.upload(allLanes);
    auto initialPrefix = packet.prefixes, initialBudget = packet.budgets;
    initialPrefix.resize(count);
    initialBudget.resize(count);
    const auto prefix = mem.upload(initialPrefix), budgets = mem.upload(initialBudget);

    using sts::train::RealReceipt;
    const auto receipts = mem.allocate(count * sizeof(RealReceipt));
    const auto boundaryWords = mem.allocate(std::size_t(count) * Roots::maxWords * sizeof(Word), false);
    const auto headers = mem.allocate(count * 5 * sizeof(int));
    auto ints = [&](std::size_t n) { return reinterpret_cast<int *>(mem.allocate(n * sizeof(int))); };
    auto floats = [&](std::size_t n) { return reinterpret_cast<float *>(mem.allocate(n * sizeof(float))); };
    auto epochs = [&](int n) { return reinterpret_cast<Word *>(mem.allocate(n * sizeof(Word))); };
    const auto traceColumns = samples * sts::train::studentButtons;
    auto *history = floats(traceColumns);
    auto *visitHistory = ints(traceColumns);

    using sts::train::CombatStep;
    const sts::train::CombatWindow window{
        count, horizon, int(packet.anchors.size()), ints(count), ints(1), epochs(1), epochs(1), ints(count),
        ints(count), reinterpret_cast<CombatStep *>(mem.allocate(samples * sizeof(CombatStep))), history, visitHistory};
    const sts::train::RealWork real{reinterpret_cast<Word *>(mem.allocate(sizeof(Word))),
                                    reinterpret_cast<int *>(mem.allocate(count * sizeof(int), false)),
                                    reinterpret_cast<RealReceipt *>(receipts),
                                    reinterpret_cast<Word *>(boundaryWords),
                                    reinterpret_cast<int *>(headers),
                                    window,
                                    rooms.flow};
    const auto order = mem.allocate(std::size_t(count) * layout[0]);
    const auto worlds = mem.allocate(count * sizeof(int));
    const auto leaves = std::size_t(count) * budget;

    std::size_t available{}, totalMemory{};
    check(cuMemGetInfo(&available, &totalMemory), "available search memory");
    const auto studentAbi = mem.allocate(13 * sizeof(int));
    live.run("rollout_student_layout", 1, 1, studentAbi);
    const auto studentLayout = readback<int>(studentAbi, 13);
    const auto bytesPerPage = std::size_t(layout[2]) + parts[0] + studentLayout[10] + studentLayout[11];
    const auto desired = std::min<std::size_t>(leaves, 16384);
    int physicalPages = int(std::min<std::size_t>({leaves, std::min<std::size_t>(16384, std::max<std::size_t>(budget, desired)), available / 4 / bytesPerPage}));
    if (tune.maxPages > 0)
        physicalPages = std::min(physicalPages, tune.maxPages);
    require(physicalPages > 0, "insufficient GPU memory for search pages");

    const auto storage = mem.allocate(std::size_t(physicalPages) * layout[2], false);
    const auto branchData = mem.allocate(std::size_t(physicalPages) * parts[0], false);
    const auto leases = mem.allocate(leaves * sizeof(int));
    const auto played = mem.allocate(leaves * sizeof(int));
    constexpr int shards = 16;
    const auto remaining = mem.upload(std::vector<int>{count});
    const int capacity = int(leaves + packet.anchors.size() + count);
    const std::size_t columns = std::size_t(count) * sts::train::studentButtons;
    const sts::train::ScoreWork scores{
        epochs(shards), epochs(1),       ints(capacity), ints(count),
        ints(count),    ints(columns),   ints(columns),  ints(count),
        floats(leaves), floats(columns), epochs(1),      epochs(1),
        ints(count),    ints(leaves),    ints(count),
        reinterpret_cast<unsigned *>(mem.allocate(leaves * sizeof(unsigned), false)),
        reinterpret_cast<sts::train::RootRaceState *>(mem.allocate(std::size_t(count) * sizeof(sts::train::RootRaceState)))};

    auto inventories = packet.inventories;
    for (const auto &ctx : packet.anchorContexts)
        inventories.push_back(ctx.inventory);
    inventories.resize(count);
    const auto inventory = mem.upload(inventories);
    const auto exits = mem.allocate(std::size_t(capacity) * sizeof(sts::train::ExitRow));
    const auto exitCount = mem.upload(std::vector<int>{int(packet.anchors.size())});

    // Restore pre-existing exits/anchors if any
    {
        auto exitSlots = packet.anchorGames;
        exitSlots.insert(exitSlots.end(), packet.lossGames.begin(), packet.lossGames.end());
        const int n = int(exitSlots.size());
        if (n > 0) {
            std::vector<Word> ew(std::size_t(n) * Roots::maxWords);
            std::vector<int> el;
            std::vector<sts::rollout::Decision> ec;
            std::vector<sts::train::RunInventory> ei;
            for (int i = 0; i < n; ++i) {
                const auto &st = packet.rooms.at(exitSlots[i]).battleWords;
                el.push_back(int(st.size()));
                ec.push_back(packet.rooms.at(exitSlots[i]).lane);
                std::copy(st.begin(), st.end(), ew.begin() + std::size_t(i) * Roots::maxWords);
                if (i < int(packet.anchorContexts.size()))
                    ei.push_back(packet.anchorContexts[i].inventory);
            }
            live.run("rollout_restore_exits", (n + 7) / 8, 8, states + std::size_t(initial) * layout[2],
                     made + initial * sizeof(int), mem.upload(ew), mem.upload(el),
                     ei.empty() ? CUdeviceptr{} : mem.upload(ei), exits, initial, int(leaves), n, rooms.flow,
                     mem.upload(ec), rootData + std::size_t(initial) * parts[0],
                     origins + std::size_t(initial) * parts[1]);
        }
    }
    if (initial)
        live.run("rollout_restore_battles", (initial + 7) / 8, 8, states, made, words, lengths, initial, rootData, origins);

    sts::train::CombatTeacher model(cp, contexts, at::Device(at::kCUDA, 0));
    const int anchors = int(packet.anchors.size());
    if (anchors) {
        for (int start = 0; start < anchors; start += 128) {
            const int n = std::min(128, anchors - start);
            auto *batch = reinterpret_cast<sts::train::ExitRow *>(exits) + start;
            auto score = model.scoreExits(batch, n);
            live.run("rollout_release_saved_anchors", (n + 31) / 32, 32, rooms.flow, initial + start,
                     reinterpret_cast<CUdeviceptr>(score.data_ptr()), n);
        }
    }

    sts::train::DeviceTrajectory noArchive{};
    const auto search = runStudentSearch(
        mem, live, model, packet, count, budget, shards, lanes, states, prefix, budgets, order, worlds, storage,
        leases, played, remaining, inventory, exits, exitCount, real, scores, rooms, made, cp, noArchive,
        physicalPages, studentLayout, rootData, origins, branchData, tune);

    SingleStepOut out;
    out.count = count;
    out.cap = budget;
    out.slots = rooms.slots;
    out.steps = search.steps;
    out.rooms = search.rooms;
    out.roomResults = readback<sts::train::RoomResult>(reinterpret_cast<CUdeviceptr>(rooms.flow.results), count);
    out.behavior = readback<float>(reinterpret_cast<CUdeviceptr>(window.behavior), traceColumns);

    if (readFullLeafArrays) {
        out.publicOrder = readback<int>(reinterpret_cast<CUdeviceptr>(scores.publicOrder), columns);
        out.visits = readback<int>(reinterpret_cast<CUdeviceptr>(scores.visits), columns);
        out.means = readback<float>(reinterpret_cast<CUdeviceptr>(scores.means), columns);
        out.values = readback<float>(reinterpret_cast<CUdeviceptr>(scores.values), leaves);
        out.slotSpec = readback<unsigned>(reinterpret_cast<CUdeviceptr>(scores.slotSpec), leaves);
        out.race = readback<sts::train::RootRaceState>(reinterpret_cast<CUdeviceptr>(scores.race), count);
        out.waveEnd = readback<int>(reinterpret_cast<CUdeviceptr>(scores.waveEnd), count);
    }

    if (exportAdvanced) {
        const auto cursors = readback<sts::rollout::Decision>(lanes, count);
        const auto upper = readback<sts::train::UpperLane>(search.upperLanes, count);
        const auto lastBudget = readback<int>(budgets, count);
        const auto prefixes = readback<int>(prefix, count);
        const auto finalClocks =
            readback<sts::train::EpisodeClock>(reinterpret_cast<CUdeviceptr>(rooms.flow.clock), count);
        std::vector<int> battles;
        for (int g = 0; g < count; ++g)
            if (upper[g].state == sts::train::InBattle)
                battles.push_back(g);
        if (!battles.empty())
            live.run("live_export_battles", (int(battles.size()) + 7) / 8, 8, states, mem.upload(battles),
                     boundaryWords, headers, int(battles.size()));
        const auto h = readback<int>(headers, battles.size() * 5);
        std::vector<int> positions(count, -1);
        for (int i = 0; i < int(battles.size()); ++i)
            positions[battles[i]] = i;

        out.advanced.rank = packet.rank;
        out.advanced.round = packet.round;
        out.advanced.slots = packet.slots;
        rooms.exportRooms([&](int g, const std::string &encoded) {
            std::istringstream stream(encoded, std::ios::binary);
            auto room = sts::train::readRoom(stream);
            const int i = positions[g], slot = rooms.slots[g];
            if (i < 0) {
                out.advanced.captureRoom(slot, room, upper[g].decision, upper[g].cursor);
            } else {
                const int length = h[i * 5];
                require(length > 0 && length <= Roots::maxWords && h[i * 5 + 4], "invalid exported battle");
                out.advanced.captureDevice(
                    slot, room, prefixes[g], lastBudget[g], cursors[g], upper[g].cursor,
                    readback<Word>(boundaryWords + std::size_t(i) * Roots::maxWords * sizeof(Word), length));
            }
            out.advanced.rooms.at(slot).elapsed = finalClocks[g].elapsed;
            out.advanced.rooms.at(slot).episodeLimit = finalClocks[g].limit;
        });
        out.hasAdvanced = true;
    }

    live.run("rollout_destroy_battles", (count + 7) / 8, 8, states, made, count);
    rooms.release();
    check(cuCtxSynchronize(), "retire audit packet");
    c10::cuda::CUDACachingAllocator::emptyCache();
    return out;
}

// Score live combat rows directly with CombatTeacher::scoreLive given custom
// per-root (search_mean[198], search_seen[198]) inputs (or nullptr for no-search).
struct TeacherEvalOut {
    std::vector<float> logp;   // [count * 198]
    std::vector<float> values; // [count]
};

TeacherEvalOut evalTeacherOnRoots(const sts::train::Checkpoint &cp, const Roots &packet, const Module &live,
                                  const std::vector<float> *customSearchMeanSeen) {
    c10::cuda::CUDACachingAllocator::emptyCache();
    Arena mem;
    c10::InferenceMode inference;
    const int count = int(packet.games.size());
    require(count > 0 && count == int(packet.rooms.size()), "evalTeacherOnRoots requires pure live-battle snapshot");

    auto abi = mem.allocate(8 * sizeof(int));
    live.run("rollout_successor_layout", 1, 1, abi);
    auto layout = readback<int>(abi, 8);
    live.run("rollout_battle_storage_layout", 1, 1, abi);
    const auto parts = readback<int>(abi, 2);
    auto studentAbi = mem.allocate(13 * sizeof(int));
    live.run("rollout_student_layout", 1, 1, studentAbi);
    auto studentLayout = readback<int>(studentAbi, 13);

    const auto rootData = mem.allocate(std::size_t(count) * parts[0], false);
    const auto origins = mem.allocate(std::size_t(count) * parts[1], false);
    const auto states = mem.allocate(std::size_t(count) * layout[2], false);
    const auto made = mem.allocate(count * sizeof(int));
    const auto words = mem.upload(packet.words);
    const auto lengths = mem.upload(packet.lengths);
    live.run("rollout_restore_battles", (count + 7) / 8, 8, states, made, words, lengths, count, rootData, origins);

    sts::train::CombatTeacher model(cp, packet.contexts, at::Device(at::kCUDA, 0));
    auto bindings = model.bindStudentInputs(studentLayout.size() > 12 && studentLayout[12] != 0);
    const auto weights = reinterpret_cast<CUdeviceptr>(bindings.data_ptr());

    std::vector<int> isBoss(count);
    for (int g = 0; g < count; ++g)
        isBoss[g] = packet.rooms.at(packet.games[g]).room.curRoom == sts::Room::BOSS;
    const auto boss = mem.upload(isBoss);
    const auto prefix = mem.upload(packet.prefixes);
    const auto lanes = mem.upload(packet.lanes);
    const auto inventory = mem.upload(packet.inventories);
    std::vector<int> ownerIds(count);
    std::iota(ownerIds.begin(), ownerIds.end(), 0);
    const auto owners = mem.upload(ownerIds);

    const auto rows = mem.allocate(std::size_t(count) * sizeof(sts::train::TeacherRow));
    const auto sizes = mem.allocate(6 * sizeof(int));
    const auto raw = mem.allocate(std::size_t(count) * studentLayout[2] * sizeof(float), false);
    const auto cat = mem.allocate(std::size_t(count) * studentLayout[3] * sizeof(int), false);

    sts::train::ScoreWork emptyScores{};
    sts::train::RealWork emptyReal{};
    sts::train::BattlePages emptyPool{};
    live.run("rollout_teacher_inputs", count, 128, emptyScores, emptyReal, states, CUdeviceptr{}, lanes, prefix,
             CUdeviceptr{}, 1, weights, inventory, boss, rows, sizes, raw, cat, CUdeviceptr{}, owners, 0, emptyPool);
    const auto dims = readback<int>(sizes, 6);

    if (customSearchMeanSeen != nullptr) {
        require(customSearchMeanSeen->size() == std::size_t(count) * 198 * 2, "customSearchMeanSeen size mismatch");
        auto hostRows = readback<sts::train::TeacherRow>(rows, count);
        for (int g = 0; g < count; ++g) {
            for (int k = 0; k < hostRows[g].nLegal; ++k) {
                const int btn = hostRows[g].ids[k];
                const float mean = (*customSearchMeanSeen)[(g * 198 + btn) * 2 + 0];
                const float seen = (*customSearchMeanSeen)[(g * 198 + btn) * 2 + 1];
                hostRows[g].search[k][0] = seen > 0.5f ? mean : 0.f;
                hostRows[g].search[k][1] = seen > 0.5f ? 1.f : 0.f;
            }
        }
        check(cuMemcpyHtoD(rows, hostRows.data(), hostRows.size() * sizeof(sts::train::TeacherRow)),
              "upload custom search features");
    }

    auto [logpT, valT] = model.scoreLive(reinterpret_cast<const sts::train::TeacherRow *>(rows), count, dims[1],
                                         dims[2], dims[3], dims[5] != 0);
    auto logpCpu = logpT.to(at::kCPU).contiguous();
    auto valCpu = valT.to(at::kCPU).contiguous();

    TeacherEvalOut out;
    out.logp.assign(logpCpu.data_ptr<float>(), logpCpu.data_ptr<float>() + count * 198);
    out.values.assign(valCpu.data_ptr<float>(), valCpu.data_ptr<float>() + count);

    live.run("rollout_destroy_battles", (count + 7) / 8, 8, states, made, count);
    check(cuCtxSynchronize(), "finish teacher eval");
    c10::cuda::CUDACachingAllocator::emptyCache();
    return out;
}

template <class T> void appendBin(std::ofstream &out, const T *ptr, std::size_t n) {
    if (n)
        out.write(reinterpret_cast<const char *>(ptr), std::streamsize(n * sizeof(T)));
    require(bool(out), "failed writing binary output");
}

template <class T> void writeBin(const std::filesystem::path &path, const std::vector<T> &v) {
    std::ofstream out(path, std::ios::binary);
    appendBin(out, v.data(), v.size());
}

// ============================================================================
// Subcommand 1: collect
// Run `Fast` (or `off`) step-by-step from a starting .stsbat, capturing every
// multi-choice combat root (grouped by game_id & fight_id) up to `maxRoots`.
// ============================================================================
int cmdCollect(int argc, char **argv) {
    require(argc >= 6,
            "usage: collect CHECKPOINT SNAPSHOT LIVE_CUBIN ROOM_CUBIN OUT_DIR [--steps 48] [--max-roots 1200] [--race-preset fast]");
    const std::string cpPath = argv[1], snapPath = argv[2], livePath = argv[3], roomPath = argv[4];
    const std::filesystem::path outDir = argv[5];
    int totalSteps = 48;
    int maxRoots = 1200;
    std::string preset = "fast";
    for (int i = 6; i + 1 < argc; i += 2) {
        std::string f = argv[i];
        if (f == "--steps") totalSteps = std::stoi(argv[i + 1]);
        else if (f == "--max-roots") maxRoots = std::stoi(argv[i + 1]);
        else if (f == "--race-preset") preset = argv[i + 1];
        else throw std::runtime_error("unknown collect option: " + f);
    }
    std::filesystem::create_directories(outDir);

    const auto cp = sts::train::Checkpoint::readModel(cpPath);
    std::ifstream in(snapPath, std::ios::binary);
    require(bool(in), "cannot open snapshot");
    Roots cur = Roots::read(in);
    Module live(livePath.c_str()), rooms(roomPath.c_str());

    RolloutTune tune{};
    tune.applyRacePreset(preset);

    // Track per-original-slot episode & fight boundaries so game_id / fight_id
    // are exact and consecutive roots of the same fight stay grouped together.
    std::unordered_map<int, int> epIdx, prevAct, prevFloor, fightSeq, stepInFight;
    std::unordered_map<int, bool> wasInBattle;
    for (const auto &[slot, sb] : cur.rooms) {
        epIdx[slot] = 0;
        prevAct[slot] = sb.room.act;
        prevFloor[slot] = sb.room.floorNum;
        fightSeq[slot] = 0;
        stepInFight[slot] = 0;
        wasInBattle[slot] = !sb.battleWords.empty();
    }

    Roots collected;
    collected.rank = cur.rank;
    collected.round = cur.round;
    collected.slots = 4096;

    std::vector<json> metaRecords;
    std::unordered_map<std::string, std::vector<int>> fightToRootIdxs;
    int nextRootSlot = 0;

    for (int t = 0; t < totalSteps && nextRootSlot < maxRoots; ++t) {
        // Capture current multi-choice live combat roots BEFORE advancing 1 step
        std::unordered_map<int, int> activeSlotToRootIdx;
        for (int origSlot : cur.games) {
            if (nextRootSlot >= maxRoots)
                break;
            const auto &sb = cur.rooms.at(origSlot);
            auto bc = sb.battle();
            if (!bc || bc->outcome != sts::Outcome::UNDECIDED)
                continue;
            if (bc->player.hasRelicRuntime(sts::RelicId::RUNIC_DOME))
                continue;
            std::array<unsigned, 198> bits{};
            const int nLegal = legalPublicButtonsCpu(*bc, sb.prefix, bits);
            if (nLegal < 2)
                continue;

            const std::string gid = "s" + std::to_string(origSlot) + "_e" + std::to_string(epIdx[origSlot]);
            const std::string fid = gid + "_f" + std::to_string(fightSeq[origSlot]) + "_a" +
                                    std::to_string(sb.room.act) + "_fl" + std::to_string(sb.room.floorNum);
            const int rIdx = nextRootSlot++;
            collected.captureDevice(rIdx, sb.room, sb.prefix, sb.budget, sb.lane, sb.cursor, sb.battleWords);
            collected.rooms.at(rIdx).elapsed = sb.elapsed;
            collected.rooms.at(rIdx).episodeLimit = sb.episodeLimit;

            json rec = summarizeRootMeta(rIdx, sb);
            rec["orig_slot"] = origSlot;
            rec["game_id"] = gid;
            rec["fight_id"] = fid;
            rec["step_in_fight"] = stepInFight[origSlot];
            rec["global_step"] = t;
            rec["fight_outcome"] = "unfinished";
            rec["fight_end_hp"] = -1;
            metaRecords.push_back(std::move(rec));
            fightToRootIdxs[fid].push_back(rIdx);
            activeSlotToRootIdx[origSlot] = rIdx;
        }

        // Advance all 128 games by 1 step under `preset`
        auto stepOut = runPacketWindow(cp, cur, live, rooms, 1, tune, true, false);

        // Record actual action taken and check fight endings
        for (int g = 0; g < stepOut.count; ++g) {
            const int origSlot = stepOut.slots[g];
            const auto &cstep = stepOut.steps[g];
            const auto &rstep = stepOut.rooms[g];
            auto it = activeSlotToRootIdx.find(origSlot);
            if (it != activeSlotToRootIdx.end() && cstep.action.started) {
                auto &rec = metaRecords[it->second];
                rec["traj_chosen_button"] = cstep.action.button;
                rec["traj_leaves"] = cstep.leaves;
                rec["traj_value"] = cstep.value;
                rec["traj_logp"] = cstep.logp;
            }
            if (cstep.action.started && cstep.outcome != int(sts::Outcome::UNDECIDED)) {
                const std::string gid = "s" + std::to_string(origSlot) + "_e" + std::to_string(epIdx[origSlot]);
                const auto &sb = cur.rooms.at(origSlot);
                const std::string fid = gid + "_f" + std::to_string(fightSeq[origSlot]) + "_a" +
                                        std::to_string(sb.room.act) + "_fl" + std::to_string(sb.room.floorNum);
                std::string outcomeStr = cstep.outcome == int(sts::Outcome::PLAYER_VICTORY)
                                             ? "won"
                                             : (cstep.outcome == int(sts::Outcome::PLAYER_ESCAPE) ? "escaped" : "lost");
                int endHp = 0;
                auto advIt = stepOut.advanced.rooms.find(origSlot);
                if (advIt != stepOut.advanced.rooms.end()) {
                    if (!advIt->second.battleWords.empty()) {
                        auto endBc = advIt->second.battle();
                        if (endBc) endHp = endBc->player.curHp;
                    } else {
                        endHp = advIt->second.room.curHp;
                    }
                }
                for (int rIdx : fightToRootIdxs[fid]) {
                    metaRecords[rIdx]["fight_outcome"] = outcomeStr;
                    metaRecords[rIdx]["fight_end_hp"] = endHp;
                }
            }
            // Update episode / fight trackers for next step
            const auto &nextSb = stepOut.advanced.rooms.at(origSlot);
            const bool nowBattle = !nextSb.battleWords.empty();
            const bool ended = rstep.phase
                                   ? (rstep.outcome != int(sts::GameOutcome::UNDECIDED) || rstep.newAct > 3)
                                   : (cstep.outcome == int(sts::Outcome::PLAYER_LOSS));
            if (ended || nextSb.room.act < prevAct[origSlot] ||
                (nextSb.room.act == prevAct[origSlot] && nextSb.room.floorNum < prevFloor[origSlot])) {
                ++epIdx[origSlot];
                fightSeq[origSlot] = 0;
                stepInFight[origSlot] = 0;
            } else if (nowBattle && !wasInBattle[origSlot]) {
                ++fightSeq[origSlot];
                stepInFight[origSlot] = 0;
            } else if (nowBattle && (nextSb.room.floorNum != prevFloor[origSlot] || nextSb.room.act != prevAct[origSlot])) {
                ++fightSeq[origSlot];
                stepInFight[origSlot] = 0;
            } else if (nowBattle) {
                ++stepInFight[origSlot];
            }
            prevAct[origSlot] = nextSb.room.act;
            prevFloor[origSlot] = nextSb.room.floorNum;
            wasInBattle[origSlot] = nowBattle;
        }
        cur = std::move(stepOut.advanced);
        if ((t + 1) % 8 == 0 || t + 1 == totalSteps || nextRootSlot >= maxRoots) {
            std::cout << "collect step=" << (t + 1) << "/" << totalSteps << " roots=" << nextRootSlot << std::endl;
        }
    }

    collected.slots = std::max(1, nextRootSlot);
    {
        std::ofstream out(outDir / "roots.stsbat", std::ios::binary);
        collected.write(out);
    }
    {
        std::ofstream out(outDir / "collect_meta.jsonl");
        for (const auto &rec : metaRecords)
            out << rec.dump() << '\n';
    }
    std::cout << "collect_done roots=" << nextRootSlot << " fights=" << fightToRootIdxs.size()
              << " out=" << outDir.string() << std::endl;
    return 0;
}

// ============================================================================
// Subcommand 2: dump-bank
// Export full L0 RootLeafBank:
//   Pass A: exact GPU Fast (leaves, specs, race state, visits, means, teacher logp)
//   Pass B: exact GPU Normal (256/1024)
//   Pass C: full paired search-world matrix [n, W_search] on exact saved lanes
//   Pass D: independent eval-world matrix [n, W_eval] on salted lanes (4 x 32)
//   Pass E: teacher no-search & ref-high (eval_means) logp + value isolation check
// ============================================================================
int cmdDumpBank(int argc, char **argv) {
    require(argc >= 6,
            "usage: dump-bank CHECKPOINT ROOTS_STSBAT LIVE_CUBIN ROOM_CUBIN OUT_DIR [--start-root 0] [--max-roots N] [--eval-worlds 128] [--batch 32]");
    const std::string cpPath = argv[1], rootsPath = argv[2], livePath = argv[3], roomPath = argv[4];
    const std::filesystem::path outDir = argv[5];
    int startRoot = 0;
    int maxRoots = -1;
    int evalWorlds = 128;
    int batchSize = 32;
    std::string candidate;
    for (int i = 6; i + 1 < argc; i += 2) {
        std::string f = argv[i];
        if (f == "--start-root") startRoot = std::stoi(argv[i + 1]);
        else if (f == "--max-roots") maxRoots = std::stoi(argv[i + 1]);
        else if (f == "--eval-worlds") evalWorlds = std::stoi(argv[i + 1]);
        else if (f == "--batch") batchSize = std::stoi(argv[i + 1]);
        else if (f == "--candidate") candidate = argv[i + 1];
        else throw std::runtime_error("unknown dump-bank option: " + f);
    }
    require(evalWorlds > 0 && evalWorlds % 32 == 0, "eval-worlds must be a positive multiple of 32");
    std::filesystem::create_directories(outDir);

    const auto cp = sts::train::Checkpoint::readModel(cpPath);
    std::ifstream in(rootsPath, std::ios::binary);
    require(bool(in), "cannot open roots.stsbat");
    Roots allRoots = Roots::read(in);
    Module live(livePath.c_str()), rooms(roomPath.c_str());

    require(startRoot >= 0 && startRoot < int(allRoots.games.size()), "start-root out of range");
    std::vector<int> allSlots(allRoots.games.begin() + startRoot, allRoots.games.end());
    if (maxRoots > 0 && int(allSlots.size()) > maxRoots)
        allSlots.resize(maxRoots);
    const int M = int(allSlots.size());
    require(M > 0, "no live battle roots in roots.stsbat");

    // Accumulators across batches
    std::vector<int32_t> nActionsVec, wSearchVec, wEvalVec, budgetVec;
    std::vector<uint8_t> isBossVec;
    std::vector<int32_t> publicOrderAll;
    std::vector<float> searchValuesAll, evalValuesAll;
    std::vector<uint8_t> searchOutcomesAll, evalOutcomesAll;
    std::vector<uint16_t> searchTransAll, searchDrawsAll;

    std::vector<int32_t> fastVisitsAll, fastUsedLeaves, fastWaveWorlds, fastWaveIndex, fastSurvCount, fastChosenIdx;
    std::vector<uint8_t> fastSurvivorsAll;
    std::vector<uint32_t> fastLeafSpecsAll;
    std::vector<float> fastMeansAll, fastLeafValuesAll, fastLogpAll, fastValueAll;

    std::vector<int32_t> normVisitsAll, normChosenIdx;
    std::vector<float> normMeansAll, normLogpAll, normValueAll;
    std::vector<int32_t> candidateVisits;
    std::vector<float> candidateMeans, candidateLogp;

    std::vector<float> noSearchLogpAll, noSearchValueAll, refHighLogpAll, refHighValueAll;
    std::vector<json> metaOut;
    double maxValueDrift = 0.0;

    const auto t0 = std::chrono::steady_clock::now();
    for (int start = 0; start < M; start += batchSize) {
        const int B = std::min(batchSize, M - start);
        Roots batch;
        batch.rank = allRoots.rank;
        batch.round = allRoots.round;
        batch.slots = B;
        for (int g = 0; g < B; ++g) {
            const auto &sb = allRoots.rooms.at(allSlots[start + g]);
            const int prodBudget = (sb.room.curRoom == sts::Room::BOSS) ? cp.bossBudget : cp.normalBudget;
            batch.captureDevice(g, sb.room, sb.prefix, prodBudget, sb.lane, sb.cursor, sb.battleWords);
            batch.rooms.at(g).elapsed = sb.elapsed;
            batch.rooms.at(g).episodeLimit = sb.episodeLimit;
        }

        // Pass A: Exact GPU Fast
        RolloutTune tuneFast{};
        tuneFast.applyRacePreset("fast");
        auto fastOut = runPacketWindow(cp, batch, live, rooms, 1, tuneFast, false, true);

        // Pass B: Exact GPU Normal
        RolloutTune tuneNorm{};
        tuneNorm.applyRacePreset("off");
        auto normOut = runPacketWindow(cp, batch, live, rooms, 1, tuneNorm, false, true);
        SingleStepOut candidateOut;
        if (!candidate.empty()) {
            RolloutTune tune{};
            tune.applyRacePreset(candidate);
            candidateOut = runPacketWindow(cp, batch, live, rooms, 1, tune, false, true);
        }

        // Determine per-root legal count n and canonical publicOrder from Pass A
        std::vector<int> ns(B), ws(B);
        std::vector<std::vector<int>> orders(B);
        for (int g = 0; g < B; ++g) {
            const auto &sb = batch.rooms.at(g);
            auto bc = sb.battle();
            std::array<unsigned, 198> bits{};
            ns[g] = legalPublicButtonsCpu(*bc, sb.prefix, bits);
            require(ns[g] >= 2, "expected multi-choice root");
            orders[g].resize(ns[g]);
            for (int a = 0; a < ns[g]; ++a)
                orders[g][a] = fastOut.publicOrder[g * 198 + a];

            const bool boss = sb.room.curRoom == sts::Room::BOSS;
            const int prodB = boss ? cp.bossBudget : cp.normalBudget;
            const int targetW = boss ? std::max(80, (prodB + ns[g] - 1) / ns[g])
                                     : std::max(32, (prodB + ns[g] - 1) / ns[g]);
            ws[g] = targetW;
        }

        // Pass C: Full search-world matrix on exact saved lanes
        Roots searchBatch;
        searchBatch.rank = batch.rank;
        searchBatch.round = batch.round;
        searchBatch.slots = B;
        for (int g = 0; g < B; ++g) {
            const auto &sb = batch.rooms.at(g);
            searchBatch.captureDevice(g, sb.room, sb.prefix, ns[g] * ws[g], sb.lane, sb.cursor, sb.battleWords);
            searchBatch.rooms.at(g).elapsed = sb.elapsed;
            searchBatch.rooms.at(g).episodeLimit = sb.episodeLimit;
        }
        auto searchOut = runPacketWindow(cp, searchBatch, live, rooms, 1, tuneNorm, false, true);

        // Pass D: Independent eval-world matrix (evalWorlds / 32 salted chunks of 32 worlds each)
        const int chunkW = 32;
        const int nChunks = evalWorlds / chunkW;
        std::vector<std::vector<float>> evalMats(B);
        for (int g = 0; g < B; ++g)
            evalMats[g].assign(std::size_t(ns[g]) * evalWorlds, 0.f);

        for (int c = 0; c < nChunks; ++c) {
            const Word salt = mix64(0xE7A15EED12345678ULL + Word(c) * 0x9E3779B97F4A7C15ULL);
            Roots evalBatch;
            evalBatch.rank = batch.rank;
            evalBatch.round = batch.round;
            evalBatch.slots = B;
            for (int g = 0; g < B; ++g) {
                const auto &sb = batch.rooms.at(g);
                auto lane = sb.lane;
                lane.lane_key ^= salt;
                evalBatch.captureDevice(g, sb.room, sb.prefix, ns[g] * chunkW, lane, sb.cursor, sb.battleWords);
                evalBatch.rooms.at(g).elapsed = sb.elapsed;
                evalBatch.rooms.at(g).episodeLimit = sb.episodeLimit;
            }
            auto evOut = runPacketWindow(cp, evalBatch, live, rooms, 1, tuneNorm, false, true);
            for (int g = 0; g < B; ++g) {
                const int n = ns[g];
                // Map chunk's shuffled publicOrder back to Pass A's canonical order
                std::array<int, 198> btnToCanon;
                btnToCanon.fill(-1);
                for (int a = 0; a < n; ++a)
                    btnToCanon[orders[g][a]] = a;
                for (int localA = 0; localA < n; ++localA) {
                    const int btn = evOut.publicOrder[g * 198 + localA];
                    const int canonA = btnToCanon[btn];
                    require(canonA >= 0, "eval chunk publicOrder mismatch");
                    for (int w = 0; w < chunkW; ++w) {
                        const float v = evOut.values[std::size_t(g) * evOut.cap + w * n + localA];
                        evalMats[g][std::size_t(canonA) * evalWorlds + (c * chunkW + w)] = v;
                    }
                }
            }
        }

        // Pass E: Teacher no-search and ref-high (eval_means) logp + value isolation check
        auto noSearchOut = evalTeacherOnRoots(cp, batch, live, nullptr);
        std::vector<float> refInputs(std::size_t(B) * 198 * 2, 0.f);
        for (int g = 0; g < B; ++g) {
            const int n = ns[g];
            for (int a = 0; a < n; ++a) {
                double sum = 0.0;
                for (int w = 0; w < evalWorlds; ++w)
                    sum += double(evalMats[g][std::size_t(a) * evalWorlds + w]);
                const int btn = orders[g][a];
                refInputs[(g * 198 + btn) * 2 + 0] = float(sum / evalWorlds);
                refInputs[(g * 198 + btn) * 2 + 1] = 1.0f;
            }
        }
        auto refHighOut = evalTeacherOnRoots(cp, batch, live, &refInputs);

        // Append batch results to global vectors
        for (int g = 0; g < B; ++g) {
            const int origSlot = allSlots[start + g];
            const auto &sb = allRoots.rooms.at(origSlot);
            const int n = ns[g];
            const int W = ws[g];
            const bool boss = sb.room.curRoom == sts::Room::BOSS;
            const int prodB = boss ? cp.bossBudget : cp.normalBudget;

            // Verify value isolation between no-search, fast, normal, ref-high
            maxValueDrift = std::max(maxValueDrift, std::abs(double(refHighOut.values[g]) - double(noSearchOut.values[g])));
            maxValueDrift = std::max(maxValueDrift, std::abs(double(fastOut.steps[g].value) - double(noSearchOut.values[g])));
            maxValueDrift = std::max(maxValueDrift, std::abs(double(normOut.steps[g].value) - double(noSearchOut.values[g])));

            nActionsVec.push_back(n);
            wSearchVec.push_back(W);
            wEvalVec.push_back(evalWorlds);
            isBossVec.push_back(uint8_t(boss));
            budgetVec.push_back(prodB);

            // Check Pass C publicOrder == Pass A publicOrder (same lane -> identical shuffle)
            for (int a = 0; a < n; ++a) {
                require(searchOut.publicOrder[g * 198 + a] == orders[g][a], "Pass C publicOrder disagrees with Pass A");
                publicOrderAll.push_back(orders[g][a]);
            }

            // Search matrix [n, W] row-major (action-major)
            const float avgTrans = searchOut.steps[g].leaves > 0
                                       ? float(searchOut.steps[g].moves) / float(searchOut.steps[g].leaves)
                                       : 0.f;
            const float avgDraws = searchOut.steps[g].leaves > 0
                                       ? float(searchOut.steps[g].draws) / float(searchOut.steps[g].leaves)
                                       : 0.f;
            const uint16_t meanTransU16 = uint16_t(std::clamp(int(std::lround(avgTrans)), 0, 65535));
            const uint16_t meanDrawsU16 = uint16_t(std::clamp(int(std::lround(avgDraws)), 0, 65535));
            for (int a = 0; a < n; ++a) {
                for (int w = 0; w < W; ++w) {
                    const float v = searchOut.values[std::size_t(g) * searchOut.cap + w * n + a];
                    searchValuesAll.push_back(v);
                    searchOutcomesAll.push_back(v <= 0.f ? uint8_t(2) : uint8_t(1));
                    searchTransAll.push_back(meanTransU16);
                    searchDrawsAll.push_back(meanDrawsU16);
                }
            }

            // Eval matrix [n, evalWorlds]
            for (float v : evalMats[g]) {
                evalValuesAll.push_back(v);
                evalOutcomesAll.push_back(v <= 0.f ? uint8_t(2) : uint8_t(1));
            }

            // GPU Fast reference fields
            const auto &rs = fastOut.race[g];
            const int used = rs.usedLeaves;
            fastUsedLeaves.push_back(used);
            fastWaveWorlds.push_back(rs.waveWorlds);
            fastWaveIndex.push_back(rs.waveIndex);
            fastSurvCount.push_back(rs.survivorCount);
            for (int k = 0; k < rs.survivorCount; ++k)
                fastSurvivorsAll.push_back(rs.survivors[k]);
            for (int j = 0; j < used; ++j) {
                fastLeafSpecsAll.push_back(fastOut.slotSpec[std::size_t(g) * fastOut.cap + j]);
                fastLeafValuesAll.push_back(fastOut.values[std::size_t(g) * fastOut.cap + j]);
            }

            int fChosen = -1, nChosen = -1;
            for (int a = 0; a < n; ++a) {
                const int btn = orders[g][a];
                fastVisitsAll.push_back(fastOut.visits[g * 198 + btn]);
                fastMeansAll.push_back(fastOut.means[g * 198 + btn]);
                fastLogpAll.push_back(fastOut.behavior[g * 198 + btn]);
                if (btn == fastOut.steps[g].action.button) fChosen = a;

                normVisitsAll.push_back(normOut.visits[g * 198 + btn]);
                if (!candidate.empty()) {
                    require(candidateOut.publicOrder[g * 198 + a] == btn, "candidate action order changed");
                    candidateVisits.push_back(candidateOut.visits[g * 198 + btn]);
                    candidateMeans.push_back(candidateOut.means[g * 198 + btn]);
                    candidateLogp.push_back(candidateOut.behavior[g * 198 + btn]);
                }
                normMeansAll.push_back(normOut.means[g * 198 + btn]);
                normLogpAll.push_back(normOut.behavior[g * 198 + btn]);
                if (btn == normOut.steps[g].action.button) nChosen = a;

                noSearchLogpAll.push_back(noSearchOut.logp[g * 198 + btn]);
                refHighLogpAll.push_back(refHighOut.logp[g * 198 + btn]);
            }
            fastValueAll.push_back(fastOut.steps[g].value);
            fastChosenIdx.push_back(fChosen);
            normValueAll.push_back(normOut.steps[g].value);
            normChosenIdx.push_back(nChosen);
            noSearchValueAll.push_back(noSearchOut.values[g]);
            refHighValueAll.push_back(refHighOut.values[g]);

            json rec = summarizeRootMeta(origSlot, sb, &orders[g]);
            rec["root_id"] = startRoot + start + g;
            rec["fast_moves"] = fastOut.steps[g].moves;
            rec["fast_draws"] = fastOut.steps[g].draws;
            rec["fast_cuts"] = fastOut.steps[g].cuts;
            rec["fast_losses"] = fastOut.steps[g].losses;
            rec["normal_moves"] = normOut.steps[g].moves;
            rec["normal_draws"] = normOut.steps[g].draws;
            rec["normal_cuts"] = normOut.steps[g].cuts;
            rec["normal_losses"] = normOut.steps[g].losses;
            metaOut.push_back(std::move(rec));
        }

        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cout << "dump-bank progress=" << (start + B) << "/" << M << " elapsed_sec=" << std::fixed
                  << std::setprecision(2) << sec << " max_val_drift=" << std::scientific << maxValueDrift << std::endl;
    }

    require(maxValueDrift < 1e-4, "teacher value readout was not isolated from search features!");

    writeBin(outDir / "n_actions.i32", nActionsVec);
    writeBin(outDir / "w_search.i32", wSearchVec);
    writeBin(outDir / "w_eval.i32", wEvalVec);
    writeBin(outDir / "is_boss.u8", isBossVec);
    writeBin(outDir / "budget.i32", budgetVec);
    writeBin(outDir / "public_order.i32", publicOrderAll);
    writeBin(outDir / "search_values.f32", searchValuesAll);
    writeBin(outDir / "search_outcomes.u8", searchOutcomesAll);
    writeBin(outDir / "search_transitions.u16", searchTransAll);
    writeBin(outDir / "search_draws.u16", searchDrawsAll);
    writeBin(outDir / "eval_values.f32", evalValuesAll);
    writeBin(outDir / "eval_outcomes.u8", evalOutcomesAll);

    writeBin(outDir / "gpu_fast_visits.i32", fastVisitsAll);
    writeBin(outDir / "gpu_fast_means.f32", fastMeansAll);
    writeBin(outDir / "gpu_fast_used_leaves.i32", fastUsedLeaves);
    writeBin(outDir / "gpu_fast_wave_worlds.i32", fastWaveWorlds);
    writeBin(outDir / "gpu_fast_wave_index.i32", fastWaveIndex);
    writeBin(outDir / "gpu_fast_survivor_count.i32", fastSurvCount);
    writeBin(outDir / "gpu_fast_survivors.u8", fastSurvivorsAll);
    writeBin(outDir / "gpu_fast_leaf_specs.u32", fastLeafSpecsAll);
    writeBin(outDir / "gpu_fast_leaf_values.f32", fastLeafValuesAll);
    writeBin(outDir / "gpu_fast_logp.f32", fastLogpAll);
    writeBin(outDir / "gpu_fast_value.f32", fastValueAll);
    writeBin(outDir / "gpu_fast_chosen_idx.i32", fastChosenIdx);

    writeBin(outDir / "gpu_normal_visits.i32", normVisitsAll);
    writeBin(outDir / "gpu_normal_means.f32", normMeansAll);
    writeBin(outDir / "gpu_normal_logp.f32", normLogpAll);
    writeBin(outDir / "gpu_normal_value.f32", normValueAll);
    writeBin(outDir / "gpu_normal_chosen_idx.i32", normChosenIdx);
    if (!candidate.empty()) {
        writeBin(outDir / "candidate_visits.i32", candidateVisits);
        writeBin(outDir / "candidate_means.f32", candidateMeans);
        writeBin(outDir / "candidate_logp.f32", candidateLogp);
    }

    writeBin(outDir / "no_search_logp.f32", noSearchLogpAll);
    writeBin(outDir / "no_search_value.f32", noSearchValueAll);
    writeBin(outDir / "ref_high_logp.f32", refHighLogpAll);
    writeBin(outDir / "ref_high_value.f32", refHighValueAll);

    {
        std::ofstream out(outDir / "roots_meta.jsonl");
        for (const auto &r : metaOut)
            out << r.dump() << '\n';
    }
    json idx = {
        {"checkpoint", cpPath},
        {"round", cp.round},
        {"rank", cp.rank},
        {"num_roots", M},
        {"eval_worlds", evalWorlds},
        {"max_value_isolation_drift", maxValueDrift},
    };
    if (!candidate.empty()) idx["candidate"] = candidate;
    {
        std::ofstream out(outDir / "bank_index.json");
        out << idx.dump(2) << '\n';
    }
    std::cout << "dump_bank_done roots=" << M << " max_val_drift=" << maxValueDrift << std::endl;
    return 0;
}

// ============================================================================
// Subcommand 3: score-teacher
// Evaluate arbitrary float32[M, 198, 2] (mean, seen) inputs through exact CP568
// CombatTeacher::scoreLive on GPU.
// ============================================================================
int cmdScoreTeacher(int argc, char **argv) {
    require(argc >= 7,
            "usage: score-teacher CHECKPOINT ROOTS_STSBAT LIVE_CUBIN SEARCH_IN_BIN LOGP_OUT_BIN [--indices JSON] [--batch 32]");
    const std::string cpPath = argv[1], rootsPath = argv[2], livePath = argv[3], inBinPath = argv[4],
                      outBinPath = argv[5];
    std::string indicesPath;
    int batchSize = 32;
    for (int i = 6; i + 1 < argc; i += 2) {
        std::string f = argv[i];
        if (f == "--indices") indicesPath = argv[i + 1];
        else if (f == "--batch") batchSize = std::stoi(argv[i + 1]);
        else throw std::runtime_error("unknown score-teacher option: " + f);
    }
    const auto cp = sts::train::Checkpoint::readModel(cpPath);
    std::ifstream in(rootsPath, std::ios::binary);
    require(bool(in), "cannot open roots.stsbat");
    Roots allRoots = Roots::read(in);
    Module live(livePath.c_str());

    std::vector<int> selectedSlots;
    if (!indicesPath.empty()) {
        std::ifstream jf(indicesPath);
        json arr;
        jf >> arr;
        for (int idx : arr)
            selectedSlots.push_back(allRoots.games.at(idx));
    } else {
        selectedSlots = allRoots.games;
    }
    const int M = int(selectedSlots.size());

    std::ifstream binIn(inBinPath, std::ios::binary);
    require(bool(binIn), "cannot open search_in.bin");
    std::vector<float> searchIn(std::size_t(M) * 198 * 2);
    binIn.read(reinterpret_cast<char *>(searchIn.data()), std::streamsize(searchIn.size() * sizeof(float)));
    require(bool(binIn), "truncated search_in.bin");

    std::vector<float> logpAll;
    logpAll.reserve(std::size_t(M) * 198);
    for (int start = 0; start < M; start += batchSize) {
        const int B = std::min(batchSize, M - start);
        Roots batch;
        batch.rank = allRoots.rank;
        batch.round = allRoots.round;
        batch.slots = B;
        for (int g = 0; g < B; ++g) {
            const auto &sb = allRoots.rooms.at(selectedSlots[start + g]);
            batch.captureDevice(g, sb.room, sb.prefix, sb.budget, sb.lane, sb.cursor, sb.battleWords);
        }
        std::vector<float> slice(searchIn.begin() + std::size_t(start) * 198 * 2,
                                 searchIn.begin() + std::size_t(start + B) * 198 * 2);
        auto res = evalTeacherOnRoots(cp, batch, live, &slice);
        logpAll.insert(logpAll.end(), res.logp.begin(), res.logp.end());
    }
    writeBin(outBinPath, logpAll);
    std::cout << "score_teacher_done roots=" << M << " out=" << outBinPath << std::endl;
    return 0;
}

// ============================================================================
// Subcommand 4: replay-cf
// L1 same-state full-combat counterfactual continuation:
// From exact saved states s_t, pair R independent redeterminized combat worlds
// across candidate first actions [b_1, b_2, ...], force each first action, and
// play EVERY replica to combat end under the SAME continuation search policy.
// ============================================================================
bool applyFirstButtonCpu(sts::BattleContext &bc, int &prefix, int targetButton) {
    std::array<unsigned, 198> bits{};
    legalPublicButtonsCpu(bc, prefix, bits);
    const unsigned chosen = bits[targetButton];
    if (chosen == ~0u)
        return false;
    if ((chosen >> 29) == 7) {
        const unsigned group = chosen & 0xffff;
        require(prefix == split_target::mode && group < 15, "invalid split-target source selection");
        prefix |= int(group + 1) << 10;
        return true;
    }
    const sts::search::Action action(chosen);
    if (action.getActionType() == sts::search::kSelectNext) {
        prefix |= 1 << action.getSourceIdx();
        return true;
    }
    sts::search::Action resolved = action;
    if (action.getActionType() == sts::search::kSelectStop)
        resolved = sts::search::Action(sts::search::ActionType::MULTI_CARD_SELECT, prefix & split_target::hand_mask);
    resolved.execute(bc);
    prefix &= split_target::mode;
    return true;
}

int cmdReplayCf(int argc, char **argv) {
    require(argc >= 7,
            "usage: replay-cf CHECKPOINT ROOTS_STSBAT CASES_JSON LIVE_CUBIN ROOM_CUBIN OUT_JSON [--replicas 16] [--continuation off|fast] [--max-steps 160] [--chunk 20]");
    const std::string cpPath = argv[1], rootsPath = argv[2], casesPath = argv[3], livePath = argv[4],
                      roomPath = argv[5], outPath = argv[6];
    int replicas = 16;
    std::string contPreset = "off";
    int maxSteps = 160;
    int chunkSteps = 12;
    for (int i = 7; i + 1 < argc; i += 2) {
        std::string f = argv[i];
        if (f == "--replicas") replicas = std::stoi(argv[i + 1]);
        else if (f == "--continuation") contPreset = argv[i + 1];
        else if (f == "--max-steps") maxSteps = std::stoi(argv[i + 1]);
        else if (f == "--chunk") chunkSteps = std::stoi(argv[i + 1]);
        else throw std::runtime_error("unknown replay-cf option: " + f);
    }

    const auto cp = sts::train::Checkpoint::readModel(cpPath);
    std::ifstream in(rootsPath, std::ios::binary);
    require(bool(in), "cannot open roots.stsbat");
    Roots allRoots = Roots::read(in);
    json casesJson;
    {
        std::ifstream jf(casesPath);
        require(bool(jf), "cannot open cases.json");
        jf >> casesJson;
    }
    Module live(livePath.c_str()), rooms(roomPath.c_str());
    RolloutTune tune{};
    tune.applyRacePreset(contPreset);

    struct JobMeta {
        int caseIdx;
        int rootId;
        int button;
        std::string label;
        int replica;
        int startHp;
        int startPotions;
        bool done = false;
        std::string outcome = "unfinished";
        int endHp = -1;
        int endPotions = -1;
        float exitValue = 0.f;
        int stepsToEnd = 0;
    };

    std::vector<JobMeta> jobs;
    std::vector<sts::train::SavedBoundary> liveInit;
    std::vector<int> liveJobIds;
    std::vector<std::pair<int, sts::train::SavedBoundary>> immediateAnchors;

    const auto countPotions = [](const sts::BattleContext &bc) {
        int c = 0;
        for (int i = 0; i < bc.potionCapacity; ++i)
            if (bc.potions[i] != sts::Potion::EMPTY_POTION_SLOT && bc.potions[i] != sts::Potion::INVALID)
                ++c;
        return c;
    };

    for (int ci = 0; ci < int(casesJson.size()); ++ci) {
        const auto &c = casesJson[ci];
        const int rootId = c.at("root_id").get<int>();
        const int rootSlot = allRoots.games.at(rootId);
        const auto &base = allRoots.rooms.at(rootSlot);
        auto baseBc = base.battle();
        require(baseBc != nullptr, "missing battle for cf case");
        const int startHp = baseBc->player.curHp;
        const int startPot = countPotions(*baseBc);

        for (const auto &cand : c.at("candidates")) {
            const int button = cand.at("button").get<int>();
            const std::string label = cand.value("label", std::to_string(button));
            for (int r = 0; r < replicas; ++r) {
                const int jid = int(jobs.size());
                JobMeta jm{ci, rootId, button, label, r, startHp, startPot};

                auto bc = base.battle();
                // Paired hidden combat world `r` shared identically across all candidate buttons of case `ci`
                const std::uint64_t worldNonce = mix64(0xCF000001ULL ^ (std::uint64_t(rootId) << 20) ^ std::uint64_t(r));
                redeterminizeBattleCpu(*bc, worldNonce);
                int prefix = base.prefix;
                const bool ok = applyFirstButtonCpu(*bc, prefix, button);
                require(ok, "candidate button illegal after redeterminization");

                Roots tmpSnap;
                tmpSnap.slots = 1;
                sts::rollout::Decision contLane{};
                contLane.lane_key = mix64(0xCF000002ULL ^ (std::uint64_t(rootId) << 20) ^ std::uint64_t(r));
                contLane.ordinal = 1;
                const int contBudget = (base.room.curRoom == sts::Room::BOSS) ? cp.bossBudget : cp.normalBudget;
                tmpSnap.capture(0, base.room, *bc, prefix, contBudget, contLane, base.cursor);
                sts::train::SavedBoundary post = std::move(tmpSnap.rooms.at(0));
                post.slot = jid;
                post.elapsed = 0;
                post.episodeLimit = 6000;

                if (bc->outcome == sts::Outcome::PLAYER_LOSS) {
                    jm.done = true;
                    jm.outcome = "lost";
                    jm.endHp = 0;
                    jm.endPotions = countPotions(*bc);
                    jm.exitValue = 0.f;
                    jm.stepsToEnd = 1;
                } else if (bc->outcome != sts::Outcome::UNDECIDED) {
                    jm.done = true;
                    jm.outcome = bc->outcome == sts::Outcome::PLAYER_VICTORY ? "won" : "escaped";
                    jm.endHp = bc->player.curHp;
                    jm.endPotions = countPotions(*bc);
                    jm.stepsToEnd = 1;
                    immediateAnchors.emplace_back(jid, std::move(post));
                } else {
                    liveJobIds.push_back(jid);
                    liveInit.push_back(std::move(post));
                }
                jobs.push_back(std::move(jm));
            }
        }
    }

    // Score any immediate win/escape exits with CombatTeacher::scoreExits
    if (!immediateAnchors.empty()) {
        std::vector<sts::train::CombatContext> ctxs;
        std::vector<sts::train::ExitRow> rows;
        ctxs.reserve(immediateAnchors.size());
        rows.reserve(immediateAnchors.size());
        for (int i = 0; i < int(immediateAnchors.size()); ++i) {
            auto bc = immediateAnchors[i].second.battle();
            ctxs.emplace_back(immediateAnchors[i].second.room, *bc);
            sts::train::ExitRow er{};
            sts::train::writeExit(*bc, ctxs.back().inventory, i, i, er);
            rows.push_back(er);
        }
        sts::train::CombatTeacher model(cp, ctxs, at::Device(at::kCUDA, 0));
        Arena mem;
        const auto dRows = mem.upload(rows);
        auto vals = model.scoreExits(reinterpret_cast<const sts::train::ExitRow *>(dRows), int(rows.size()))
                        .to(at::kCPU)
                        .contiguous();
        const float *vp = vals.data_ptr<float>();
        for (int i = 0; i < int(immediateAnchors.size()); ++i)
            jobs[immediateAnchors[i].first].exitValue = vp[i];
    }

    // Play live post-action battles to combat completion in batches of 128 slots,
    // advancing `chunkSteps` at a time and retiring every replica as soon as its fight finishes.
    constexpr int maxBatchSlots = 128;
    for (int batchStart = 0; batchStart < int(liveJobIds.size()); batchStart += maxBatchSlots) {
        const int nb = std::min(maxBatchSlots, int(liveJobIds.size()) - batchStart);
        std::vector<int> activeJobIds(liveJobIds.begin() + batchStart, liveJobIds.begin() + batchStart + nb);
        std::vector<sts::train::SavedBoundary> activeStates;
        activeStates.reserve(nb);
        for (int i = 0; i < nb; ++i)
            activeStates.push_back(std::move(liveInit[batchStart + i]));

        int elapsedSteps = 0;
        while (!activeJobIds.empty() && elapsedSteps < maxSteps) {
            const int h = std::min(chunkSteps, maxSteps - elapsedSteps);
            const int curN = int(activeJobIds.size());
            Roots pkt;
            pkt.rank = cp.rank;
            pkt.round = cp.round;
            pkt.slots = curN;
            for (int g = 0; g < curN; ++g) {
                const auto &s = activeStates[g];
                pkt.captureDevice(g, s.room, s.prefix, s.budget, s.lane, s.cursor, s.battleWords);
                pkt.rooms.at(g).elapsed = s.elapsed;
                pkt.rooms.at(g).episodeLimit = s.episodeLimit;
            }
            auto res = runPacketWindow(cp, pkt, live, rooms, h, tune, true, false);

            std::vector<int> nextJobIds;
            std::vector<sts::train::SavedBoundary> nextStates;

            // Collect slots that won/escaped on the very last step of chunk (need 1 extra anchor step)
            std::vector<std::pair<int, sts::train::SavedBoundary>> needAnchorStep;

            for (int g = 0; g < curN; ++g) {
                const int jid = activeJobIds[g];
                auto &jm = jobs[jid];
                int finishStep = -1;
                int finishOutcome = int(sts::Outcome::UNDECIDED);
                for (int s = 0; s < h; ++s) {
                    const auto &cs = res.steps[std::size_t(s) * curN + g];
                    if (cs.action.started && cs.outcome != int(sts::Outcome::UNDECIDED)) {
                        finishStep = s;
                        finishOutcome = cs.outcome;
                        break;
                    }
                }
                if (finishStep >= 0) {
                    jm.done = true;
                    jm.stepsToEnd = 1 + elapsedSteps + finishStep + 1;
                    if (finishOutcome == int(sts::Outcome::PLAYER_LOSS)) {
                        jm.outcome = "lost";
                        jm.endHp = 0;
                        jm.exitValue = 0.f;
                    } else {
                        jm.outcome = finishOutcome == int(sts::Outcome::PLAYER_VICTORY) ? "won" : "escaped";
                        // Exact post-combat HP and potion count captured at battle end
                        jm.endHp = res.roomResults[g].hp;
                        jm.endPotions = res.roomResults[g].potionCount;
                        // Look for anchor step (phase == 1) right after finishStep
                        bool foundAnchor = false;
                        for (int s = finishStep + 1; s < h; ++s) {
                            const auto &rs = res.rooms[std::size_t(s) * curN + g];
                            if (rs.phase == 1) {
                                jm.exitValue = rs.value;
                                foundAnchor = true;
                                break;
                            }
                        }
                        if (!foundAnchor) {
                            needAnchorStep.emplace_back(jid, res.advanced.rooms.at(g));
                        }
                    }
                } else {
                    const auto &adv = res.advanced.rooms.at(g);
                    if (adv.battleWords.empty()) {
                        // Battle ended unexpectedly without combat step marker (e.g. truncated)
                        jm.done = true;
                        jm.outcome = "ended_other";
                        jm.endHp = adv.room.curHp;
                        jm.stepsToEnd = 1 + elapsedSteps + h;
                    } else {
                        nextJobIds.push_back(jid);
                        nextStates.push_back(adv);
                    }
                }
            }

            if (!needAnchorStep.empty()) {
                const int na = int(needAnchorStep.size());
                Roots apkt;
                apkt.rank = cp.rank;
                apkt.round = cp.round;
                apkt.slots = na;
                for (int i = 0; i < na; ++i) {
                    const auto &s = needAnchorStep[i].second;
                    if (s.battleWords.empty()) {
                        apkt.captureRoom(i, s.room, s.lane, s.cursor);
                    } else {
                        apkt.captureDevice(i, s.room, s.prefix, s.budget, s.lane, s.cursor, s.battleWords);
                    }
                    apkt.rooms.at(i).elapsed = s.elapsed;
                    apkt.rooms.at(i).episodeLimit = s.episodeLimit;
                }
                auto ares = runPacketWindow(cp, apkt, live, rooms, 1, tune, false, false);
                for (int i = 0; i < na; ++i) {
                    const auto &rs = ares.rooms[i];
                    if (rs.phase == 1) {
                        jobs[needAnchorStep[i].first].exitValue = rs.value;
                    }
                }
            }

            elapsedSteps += h;
            activeJobIds = std::move(nextJobIds);
            activeStates = std::move(nextStates);
        }
        std::cout << "replay-cf batch=" << (batchStart + nb) << "/" << liveJobIds.size() << std::endl;
    }

    json out = {
        {"checkpoint", cpPath},
        {"continuation", contPreset},
        {"replicas", replicas},
        {"max_steps", maxSteps},
        {"results", json::array()},
    };
    for (const auto &jm : jobs) {
        out["results"].push_back({
            {"case_idx", jm.caseIdx},
            {"root_id", jm.rootId},
            {"button", jm.button},
            {"label", jm.label},
            {"replica", jm.replica},
            {"start_hp", jm.startHp},
            {"start_potions", jm.startPotions},
            {"done", jm.done},
            {"outcome", jm.outcome},
            {"end_hp", jm.endHp},
            {"end_potions", jm.endPotions},
            {"exit_value", jm.exitValue},
            {"steps_to_end", jm.stepsToEnd},
        });
    }
    std::ofstream of(outPath);
    of << out.dump(2) << '\n';
    std::cout << "replay_cf_done jobs=" << jobs.size() << " out=" << outPath << std::endl;
    return 0;
}

// Start whole games at Neow with the character, ascension, reward rules and
// time limit of the training run. Independently keyed lanes pair all three RNG
// streams across policies, even if an earlier game takes a different path.
int seedGames(int argc, char **argv) {
    require(argc >= 6 && argc <= 8, "usage: seed-games TEMPLATE_STSBAT OUT_STSBAT SEED FIRST COUNT [RANK [ROUND]]");
    std::ifstream in(argv[1], std::ios::binary);
    const auto source = Roots::read(in);
    const auto &example = source.rooms.begin()->second;
    const auto seed = std::stoull(argv[3]);
    const int first = std::stoi(argv[4]), count = std::stoi(argv[5]);
    require(first >= 0 && count > 0 && count <= 4096, "invalid cohort range");
    Roots cohort;
    cohort.rank = argc >= 7 ? std::stoi(argv[6]) : source.rank;
    cohort.round = argc == 8 ? std::stoi(argv[7]) : source.round;
    cohort.slots = count;
    for (int slot = 0; slot < count; ++slot) {
        const sts::rollout::Decision lane{sts::rollout::newLaneKey(seed, std::uint64_t(first) + slot), 0};
        const auto gameSeed = sts::rollout::ticket(lane, sts::rollout::Draw::RootNonce) >> 1;
        sts::GameContext game(example.room.cc, gameSeed, example.room.ascension);
        game.fixedRewardWorldline = example.room.fixedRewardWorldline;
        cohort.captureRoom(slot, game, lane);
        auto &saved = cohort.rooms.at(slot);
        saved.episodeStart = 1;
        saved.elapsed = 0;
        saved.episodeLimit = example.episodeLimit;
    }
    writeAdvanced(cohort, argv[2]);
    return 0;
}

int selectGames(int argc, char **argv) {
    require(argc == 4, "usage: select-games BOUNDARY SLOT_IDS_JSON OUT_STSBAT");
    std::ifstream in(argv[1], std::ios::binary), ids(argv[2]);
    const auto source = Roots::read(in);
    const auto slots = json::parse(ids).get<std::vector<int>>();
    Roots subset;
    subset.rank = source.rank;
    subset.round = source.round;
    subset.slots = source.slots;
    for (int slot : slots) {
        const auto &s = source.rooms.at(slot);
        if (s.battleWords.empty())
            subset.captureRoom(slot, s.room, s.lane, s.cursor);
        else
            subset.captureDevice(slot, s.room, s.prefix, s.budget, s.lane, s.cursor, s.battleWords);
        auto &saved = subset.rooms.at(slot);
        saved.elapsed = s.elapsed;
        saved.episodeLimit = s.episodeLimit;
        saved.episodeStart = s.episodeStart;
    }
    writeAdvanced(subset, argv[3]);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    try {
        require(argc >= 2, "usage: sts-search-audit <collect|dump-bank|score-teacher|replay-cf|seed-games|select-games> ...");
        const std::string cmd = argv[1];
        if (cmd == "seed-games") return seedGames(argc - 1, argv + 1);
        if (cmd == "select-games") return selectGames(argc - 1, argv + 1);
        check(cuInit(0), "CUDA init");
        CUdevice device;
        CUcontext context;
        check(cuDeviceGet(&device, 0), "GPU");
        check(cuDevicePrimaryCtxRetain(&context, device), "GPU context");
        check(cuCtxSetCurrent(context), "select context");
        check(cuCtxSetLimit(CU_LIMIT_STACK_SIZE, 65536), "rule stack");
        check(cuCtxSetLimit(CU_LIMIT_MALLOC_HEAP_SIZE, 512ull << 20), "device heap");

        int rc = 0;
        if (cmd == "collect") rc = cmdCollect(argc - 1, argv + 1);
        else if (cmd == "dump-bank") rc = cmdDumpBank(argc - 1, argv + 1);
        else if (cmd == "score-teacher") rc = cmdScoreTeacher(argc - 1, argv + 1);
        else if (cmd == "replay-cf") rc = cmdReplayCf(argc - 1, argv + 1);
        else throw std::runtime_error("unknown subcommand: " + cmd);

        check(cuDevicePrimaryCtxRelease(device), "release context");
        return rc;
    } catch (const std::exception &e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
}
