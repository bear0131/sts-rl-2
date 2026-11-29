#pragma once
#include "combat_context.h"
#include "training/upper_room.h"
#include "rollout_checkpoint.h"
#include <iosfwd>
#include <map>

namespace sts::train {
struct SavedBoundary {
    int slot, prefix, budget;
    rollout::Decision lane;
    RoomCursor cursor;
    GameContext room;
    std::vector<unsigned long long> battleWords;
    int episodeStart = -1; // Legacy boundaries inherit their original checkpoint marker.
    int elapsed = -1, episodeLimit = 6000;
    std::unique_ptr<BattleContext> battle() const;
};
struct CombatSnapshot {
    static constexpr int maxWords = 8192;
    int rank = 0, round = 0, slots = 0, losses = 0;
    std::map<int, SavedBoundary> rooms;
    std::vector<int> games, budgets, prefixes, lengths, anchorGames, lossGames;
    std::vector<rollout::Decision> lanes;
    std::vector<unsigned long long> words;
    std::vector<CombatContext> contexts, anchorContexts;
    std::vector<RunInventory> inventories;
    std::vector<ExitRow> anchors;
    // slots is the original rank capacity. A per-game handoff contains one
    // named record and may arrive while every other environment is still busy.
    int upper() const { return int(rooms.size()) - int(games.size()) - int(anchors.size()) - losses; }
    void capture(int slot, const GameContext &, const BattleContext &, int prefix, int budget,
                 rollout::Decision, RoomCursor cursor = {});
    void captureRoom(int slot, const GameContext &, rollout::Decision, RoomCursor cursor = {});
    void captureDevice(int slot, const GameContext &, int prefix, int budget, rollout::Decision, RoomCursor,
                       std::vector<unsigned long long> currentWords);
    void write(std::ostream &) const;
    static CombatSnapshot read(std::istream &);
    void validate() const;

  private:
    void add(SavedBoundary, const BattleContext *);
};
} // namespace sts::train
