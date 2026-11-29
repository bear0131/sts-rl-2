#include "combat_snapshot.h"
#include "run_boundary.h"
#include "native/include/state_codec.h"
#include <algorithm>
#include <cstring>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <type_traits>

namespace sts::train {
namespace {
void check(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}
template <class T> void get(std::istream &in, T &v) {
    static_assert(std::is_trivially_copyable_v<T>);
    check(bool(in.read(reinterpret_cast<char *>(&v), sizeof(v))), "truncated current boundary");
}
template <class T> void put(std::ostream &out, const T &v) {
    static_assert(std::is_trivially_copyable_v<T>);
    check(bool(out.write(reinterpret_cast<const char *>(&v), sizeof(v))), "failed to write current boundary");
}
constexpr char magic[8] = {'S', 'T', 'S', 'B', 'N', 'D', '0', '2'};
constexpr char roomMagic[8] = {'S', 'T', 'S', 'B', 'N', 'D', '0', '3'};
constexpr char startsMagic[8] = {'S', 'T', 'S', 'B', 'N', 'D', '0', '4'};
} // namespace
std::unique_ptr<BattleContext> SavedBoundary::battle() const {
    if (battleWords.empty())
        return nullptr;
    auto result = std::make_unique<BattleContext>();
    device_state::Archive<true> load{const_cast<unsigned long long *>(battleWords.data()),
                                     int(battleWords.size())};
    load.field(*result);
    check(load.at == int(battleWords.size()), "incomplete battle boundary");
    return result;
}
void CombatSnapshot::add(SavedBoundary row, const BattleContext *battle) {
    const int slot = row.slot;
    check(unsigned(slot) < unsigned(slots) && rooms.find(slot) == rooms.end(), "invalid or duplicate slot");
    const auto &saved = rooms.emplace(slot, std::move(row)).first->second;
    if (!battle) {
        losses += saved.room.outcome == GameOutcome::PLAYER_LOSS;
        return;
    }
    if (battle->outcome == Outcome::PLAYER_LOSS) {
        lossGames.push_back(slot);
        ++losses;
        return;
    }
    if (battle->outcome == Outcome::PLAYER_VICTORY || battle->outcome == Outcome::PLAYER_ESCAPE) {
        auto &context = anchorContexts.emplace_back(saved.room, *battle);
        writeExit(*battle, context.inventory, 0, 0, anchors.emplace_back());
        anchorGames.push_back(slot);
        return;
    }
    check(battle->outcome == Outcome::UNDECIDED && saved.budget > 0 && saved.budget <= 100000,
          "invalid live branch budget or outcome");
    auto &ctx = contexts.emplace_back(saved.room, *battle);
    games.push_back(slot);
    inventories.push_back(ctx.inventory);
    budgets.push_back(saved.budget);
    prefixes.push_back(saved.prefix);
    lanes.push_back(saved.lane);
    lengths.push_back(int(saved.battleWords.size()));
    const auto offset = words.size();
    words.resize(offset + maxWords);
    std::copy(saved.battleWords.begin(), saved.battleWords.end(), words.begin() + offset);
}
void CombatSnapshot::capture(int slot, const GameContext &game, const BattleContext &battle, int prefix,
                             int budget, rollout::Decision lane, RoomCursor cursor) {
    SavedBoundary row{slot, prefix, budget, lane, cursor, game.clone(), {}};
    row.battleWords.resize(maxWords);
    device_state::Archive<false> save{row.battleWords.data(), maxWords};
    save.settled_battle = battle.outcome != Outcome::UNDECIDED;
    save.field(const_cast<BattleContext &>(battle));
    check(save.portable && save.at > 0 && save.at <= maxWords, "battle has an unsupported pending operation");
    row.battleWords.resize(save.at);
    add(std::move(row), &battle);
}
void CombatSnapshot::captureDevice(int slot, const GameContext &game, int prefix, int budget,
                                   rollout::Decision lane, RoomCursor cursor,
                                   std::vector<unsigned long long> currentWords) {
    check(!currentWords.empty() && currentWords.size() <= maxWords, "invalid current GPU battle");
    SavedBoundary row{slot, prefix, budget, lane, cursor, game.clone(), std::move(currentWords)};
    auto state = row.battle();
    add(std::move(row), state.get());
}
void CombatSnapshot::captureRoom(int slot, const GameContext &game, rollout::Decision lane,
                                 RoomCursor cursor) {
    add({slot, 0, 0, lane, cursor, game.clone(), {}}, nullptr);
}
void CombatSnapshot::validate() const {
    check(slots > 0 && slots <= 4096 && !rooms.empty() && rooms.size() <= std::size_t(slots) && rank >= 0 &&
              round >= 0,
          "invalid boundary record count");
    check(games.size() + anchors.size() + losses <= rooms.size() && anchorGames.size() == anchors.size(),
          "invalid battle counts");
}
void CombatSnapshot::write(std::ostream &out) const {
    validate();
    put(out, startsMagic);
    put(out, rank);
    put(out, round);
    put(out, slots);
    put(out, int(rooms.size()));
    for (auto &[slot, row] : rooms) {
        put(out, slot);
        put(out, row.prefix);
        put(out, row.budget);
        put(out, row.lane.lane_key);
        put(out, row.lane.ordinal);
        put(out, row.cursor.reviewing);
        put(out, row.cursor.rewardStage);
        put(out, row.cursor.relic);
        put(out, row.cursor.key);
        put(out, row.cursor.gold);
        put(out, row.cursor.potion);
        put(out, row.episodeStart);
        put(out,row.elapsed);put(out,row.episodeLimit);
        writeRoom(out, row.room);
        // -1 represents room control at a battle entrance or completed run.
        const bool entrance = row.battleWords.empty() && row.room.screenState == ScreenState::BATTLE;
        put(out, entrance ? -1 : int(row.battleWords.size()));
        if (!row.battleWords.empty())
            check(bool(out.write(reinterpret_cast<const char *>(row.battleWords.data()),
                                 row.battleWords.size() * sizeof(row.battleWords[0]))),
                  "failed to write battle words");
    }
}
CombatSnapshot CombatSnapshot::read(std::istream &in) {
    char tag[8];
    get(in, tag);
    const bool hasStarts = !std::memcmp(tag, startsMagic, 8);
    const bool roomControl = hasStarts || !std::memcmp(tag, roomMagic, 8);
    check(roomControl || !std::memcmp(tag, magic, 8), "unknown current-state snapshot format");
    CombatSnapshot result;
    get(in, result.rank);
    get(in, result.round);
    get(in, result.slots);
    int rows;
    get(in, rows);
    check(result.slots > 0 && result.slots <= 4096 && rows > 0 && rows <= result.slots, "invalid slot count");
    for (int i = 0; i < rows; ++i) {
        SavedBoundary row{};
        get(in, row.slot);
        get(in, row.prefix);
        get(in, row.budget);
        get(in, row.lane.lane_key);
        get(in, row.lane.ordinal);
        get(in, row.cursor.reviewing);
        get(in, row.cursor.rewardStage);
        get(in, row.cursor.relic);
        get(in, row.cursor.key);
        get(in, row.cursor.gold);
        get(in, row.cursor.potion);
        if(hasStarts) {
            get(in,row.episodeStart);
            get(in,row.elapsed);get(in,row.episodeLimit);
            check(row.elapsed>=-1 && row.episodeLimit>0 && row.elapsed<=row.episodeLimit,"invalid saved episode clock");
            check(row.episodeStart>=-1 && row.episodeStart<=1,"invalid episode start marker");
        }
        check(unsigned(row.cursor.rewardStage) <= 6 && unsigned(row.cursor.reviewing) <= 1 &&
                  row.cursor.relic >= 0 && row.cursor.key >= 0 && row.cursor.gold >= 0 &&
                  row.cursor.potion >= 0,
              "invalid staged reward cursor");
        row.room = readRoom(in);
        int n;
        get(in, n);
        const bool entrance = roomControl && n == -1 && row.prefix == 0 && row.budget == 0 &&
                              row.room.screenState == ScreenState::BATTLE;
        if (entrance) n = 0;
        check(unsigned(n) <= maxWords, "invalid battle boundary length");
        row.battleWords.resize(n);
        if (n)
            check(bool(in.read(reinterpret_cast<char *>(row.battleWords.data()), n * 8)),
                  "truncated battle words");
        else
            check(entrance || row.room.screenState != ScreenState::BATTLE, "battle screen missing its current state");
        auto battle = row.battle();
        result.add(std::move(row), battle.get());
    }
    check(in.peek() == std::char_traits<char>::eof(), "trailing boundary data");
    result.validate();
    return result;
}
} // namespace sts::train
