#include "training/room_platform.cuh"
#define throw gpu_fail(__LINE__), (void)
#include "src/game/Card.cpp"
#include "src/game/Game.cpp"
#include "src/game/Deck.cpp"
#include "src/game/Map.cpp"
#include "src/game/Neow.cpp"
#include "src/game/Shop.cpp"
#include "src/game/CombatReward.cpp"
#include "src/game/RunContinuation.cpp"
#include "src/game/GameContext.cpp"
#include "src/sim/search/GameAction.cpp"
#undef throw
#include "game/CombatExitRelics.h"
#include "training/room_result.h"
#include "training/room_codec.h"
#include "training/room_view.cuh"
#include "training/battle_entrance.h"
#include "training/queue_conditions.cuh"
#include "training/student_tiles.cuh"
#include "training/trajectory_dispatch.cuh"

namespace {
using namespace sts;
template <bool reading> struct RoomBytes {
    unsigned char *data;
    int length, at{};
    void check(bool ok, const char *reason) {
        if (!ok) {
            printf("room archive: %s\n", reason);
            gpu_fail(__LINE__);
        }
    }
    void bytes(void *ptr, int n) {
        check(n <= length - at, "incomplete room");
        if (data) {
            if constexpr (reading)
                memcpy(ptr, data + at, n);
            else
                memcpy(data + at, ptr, n);
        }
        at += n;
    }
};
void applyResult(GameContext &g, const train::RoomResult &r) {
    assert(g.screenState == ScreenState::BATTLE && g.outcome == GameOutcome::UNDECIDED);
    if (r.implanted) {
        if (r.omamori)
            --g.relics.getRelicValueRef(RelicId::OMAMORI);
        else
            g.deck.obtain(g, CardId::PARASITE);
    }
    g.potions = r.potions;
    g.potionCount = r.potionCount;
    g.aiRng = r.ai;
    g.cardRandomRng = r.cardRandom;
    g.monsterHpRng = r.monsterHp;
    g.shuffleRng = r.shuffle;
    if (!g.fixedRewardWorldline) {
        g.miscRng = r.misc;
        g.potionRng = r.potion;
    }
    g.curHp = r.hp;
    g.maxHp = r.maxHp;
    g.gold = r.gold;
    applyCombatExitRelics(g, r, r.hp > 0 && (r.won || r.escaped), r.tail != 0);
    for (int j = 0; j < g.deck.size(); ++j)
        if (r.changed[j / 32] & (1u << (j % 32)))
            g.deck.cards[j].misc = r.dagger[j];
    g.info.stolenGold = r.stolen;
    if (r.won)
        g.regainControl();
    else if (r.escaped)
        g.afterEscape();
    else
        g.outcome = GameOutcome::PLAYER_LOSS;
}
} // namespace
extern "C" __global__ void room_layout(int *size) {
    size[0] = sizeof(sts::GameContext);
    size[1] = sizeof(sts::train::RoomResult);
    size[2] = sizeof(sts::train::BattleEntrance);
    size[3] = sizeof(sts::train::UpperRow);
    size[4] = sizeof(sts::train::UpperLane);
    size[5] = sizeof(sts::train::RoomBatch);
    size[6] = sizeof(sts::train::RoomNotice);
    size[7] = sizeof(sts::train::UpperReceipt);
    size[8] = sizeof(sts::train::Observation);
}
extern "C" __global__ void room_restore(sts::GameContext *games, unsigned char *bytes, const int *offsets,
                                        int n) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n)
        return;
    auto &game = *new (games + g) sts::GameContext{};
    RoomBytes<true> input{bytes + offsets[g], offsets[g + 1] - offsets[g]};
    sts::train::RoomCodec<true, decltype(input)>{input}.room(game);
    assert(input.at == input.length);
}
extern "C" __global__ void room_settle(sts::GameContext *games, sts::train::RoomFlow flow, int first, int n,
                                       int *remaining) {
    const int job = blockIdx.x * blockDim.x + threadIdx.x;
    if (job >= n)
        return;
    const int i = flow.jobs[first + job];
    assert(flow.notice[i].ready && !flow.notice[i].settled);
    flow.notice[i].beforeAct = games[i].act;
    flow.notice[i].beforeFloor = games[i].floorNum;
    applyResult(games[i], flow.results[i]);
    flow.notice[i].settled = 1;
    if (remaining)
        flow.notice[i].otherWork = atomicSub(remaining, 1) - 1;
}
extern "C" __global__ void room_export(sts::GameContext *games, unsigned char *bytes, const int *offsets,
                                       int *lengths, int n) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n)
        return;
    RoomBytes<false> out{bytes ? bytes + offsets[g] : nullptr,
                         bytes ? offsets[g + 1] - offsets[g] : 2147483647};
    sts::train::RoomCodec<false, decltype(out)>{out}.room(games[g]);
    lengths[g] = out.at;
}
extern "C" __global__ void room_destroy(sts::GameContext *games, int n) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < n)
        games[g].~GameContext();
}

namespace sts::train {
extern "C" __global__ void room_write_entrances(const GameContext *games, const int *owners, BattleEntrance *entries) {
    const int owner = owners[blockIdx.x];
    const auto &g = games[owner];
    auto &e = entries[owner];
    for (int i = threadIdx.x; i < g.deck.size(); i += blockDim.x)
        e.deck.cards[i] = g.deck.cards[i];
    assert(g.relics.size() <= 208);
    for (int i = threadIdx.x; i < g.relics.size(); i += blockDim.x) {
        e.relics.relics[i].id = g.relics.relics[i].id;
        e.relics.relics[i].data = g.relics.relics[i].data;
    }
    if (threadIdx.x) return;
    e.seed = g.seed;
    e.floorNum = g.floorNum;
    e.act = g.act;
    e.ascension = g.ascension;
    e.keys[0] = g.redKey;
    e.keys[1] = g.greenKey;
    e.keys[2] = g.blueKey;
    e.curRoom = g.curRoom;
    e.curEvent = g.curEvent;
    e.encounter = g.info.encounter;
    e.curHp = g.curHp;
    e.maxHp = g.maxHp;
    e.gold = g.gold;
    e.miscRng = g.miscRng;
    e.potionRng = g.potionRng;
    e.burningBuff = g.curRoom == Room::ELITE && g.map->burningEliteX == g.curMapNodeX &&
                            g.map->burningEliteY == g.curMapNodeY
                        ? g.map->burningEliteBuff
                        : -1;
    e.potionCount = g.potionCount;
    e.potionCapacity = g.potionCapacity;
    e.potions = g.potions;
    e.deck.cards.resize(g.deck.size());
    e.deck.bottleIdxs = g.deck.bottleIdxs;
    e.relics.relicBits0 = g.relics.relicBits0;
    e.relics.relicBits1 = g.relics.relicBits1;
    e.relics.relics.resize(g.relics.size());
}
inline void resetRoom(GameContext &g, UpperLane &lane, EpisodeClock &clock) {
    const auto seed = rollout::ticket(lane.decision, rollout::Draw::RootNonce) >> 1;
    const auto cc = g.cc;
    const int asc = g.ascension;
    const bool fixedRewards = g.fixedRewardWorldline;
    g.~GameContext();
    new (&g) GameContext(cc, seed, asc);
    g.fixedRewardWorldline = fixedRewards;
    lane.cursor = {};
    clock.elapsed = 0;
}
inline void nextRoom(GameContext &g, UpperLane &lane, EpisodeClock &clock) {
    if (g.outcome != GameOutcome::UNDECIDED || g.act > 3)
        resetRoom(g, lane, clock);
    reviewRoom(g, lane.cursor);
    if (lane.decision.ordinal - lane.first >= unsigned(lane.limit)) {
        lane.state = WindowDone;
        return;
    }
    lane.state = g.screenState == ScreenState::BATTLE ? EnterBattle : ReadyRoom;
}
inline void measureUpper(const UpperRow &r, UpperShape &shape) {
    int deck = 0, relic = 0, resources = 3, actions = 0, state = 1;
    for (int i = 0; i < 96; ++i)
        if (r.deck[i]) {
            deck = i + 1;
            ++state;
        }
    for (int i = 0; i < 208; ++i)
        if (r.relic[i]) {
            relic = i + 1;
            ++state;
            resources += r.counters[i] != 0;
        }
    for (int id : r.potion)
        resources += id != 0;
    for (int id : r.mapRoom)
        state += id != 0;
    if (r.phase == 2)
        for (int id : r.preview)
            state += id != 0;
    if (r.phase == 3) {
        for (int id : r.offer)
            state += id != 0;
        for (float v : r.offeredGold)
            state += v > 0;
        for (int id : r.offeredRelic)
            state += id != 0;
        for (int id : r.offeredPotion)
            state += id != 0;
        state += r.offeredKey[0] || r.offeredKey[1];
    }
    if (r.phase == 4) {
        for (int id : r.select)
            state += id != 0;
        for (int id : r.selected)
            state += id != 0;
    }
    if (r.phase == 6) {
        for (int id : r.option)
            state += id != 0;
        for (int id : r.bonus)
            state += id != 0;
    }
    if (r.phase == 8)
        for (int id : r.bossRelic)
            state += id != 0;
    if (r.phase == 9) {
        for (int id : r.shopCard)
            state += id != 0;
        for (int id : r.shopRelic)
            state += id != 0;
        for (int id : r.shopPotion)
            state += id != 0;
    }
    for (int v : r.legal)
        actions += v != 0;
    assert(actions > 0 || r.phase == 1);
    atomicOr(&shape.screens, 1 << r.phase);
    atomicMax(&shape.state, state);
    atomicMax(&shape.resources, resources);
    atomicMax(&shape.actions, actions);
    atomicMax(&shape.deck, deck);
    atomicMax(&shape.relic, relic);
}
} // namespace sts::train
extern "C" __global__ void room_accept(sts::GameContext *g, sts::train::RoomFlow flow,
                                       sts::train::UpperLane *lanes, int first, int n,
                                       sts::train::UpperReceipt *trace, int owners, int *remaining,
                                       int *initialPending) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int slot = flow.jobs[first + i];
    auto &lane = lanes[slot];
    lane.decision.ordinal = flow.notice[slot].nextOrdinal;
    lane.cursor = {};
    if (flow.notice[slot].anchor) {
        auto before = lane.decision;
        --before.ordinal;
        const int offset = int(before.ordinal - lane.first);
        assert(offset >= 0 && offset < lane.limit);
        if (offset == 0)
            atomicSub(initialPending, 1);
        auto &anchor = trace[offset * owners + slot];
        anchor.decision = before;
        anchor.phase = 1;
        anchor.owner = slot;
        anchor.action = 0;
        anchor.value = flow.notice[slot].value;
        anchor.act = flow.notice[slot].beforeAct;
        anchor.floor = flow.notice[slot].beforeFloor;
        anchor.newAct = g[slot].act;
        anchor.newFloor = g[slot].floorNum;
        anchor.outcome = int(g[slot].outcome);
    }
    auto &clock = flow.clock[slot];
    if (flow.notice[slot].anchor)
        ++clock.elapsed;
    if (flow.notice[slot].anchor && clock.elapsed >= clock.limit &&
        g[slot].outcome == sts::GameOutcome::UNDECIDED && g[slot].act <= 3) {
        lane.state = sts::train::LimitRoom;
        return;
    }
    sts::train::nextRoom(g[slot], lane, clock);
    if (lane.state == sts::train::WindowDone)
        atomicSub(remaining, 1);
}
extern "C" __global__ void room_prepare(sts::GameContext *g, sts::train::UpperLane *lanes,
                                        sts::train::UpperRow *rows, sts::train::RoomBatch *batch,
                                        int *entrances,
                                        sts::train::UpperRow *battleRows, int n, int *remaining,
                                        sts::train::EpisodeClock *clocks, int *expiryOwners,
                                        sts::train::UpperRow *expiryRows) {
    using namespace sts::train;
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= n)
        return;
    auto &lane = lanes[slot];
    if (lane.state == LimitLive || lane.state == LimitAnchor || lane.state == LimitRoom) {
        auto kind = lane.state;
        if (kind == LimitRoom && g[slot].screenState == sts::ScreenState::BATTLE)
            kind = LimitOpening;
        const int group = kind - LimitLive;
        const int i = atomicAdd(&batch->expired[group], 1);
        expiryOwners[group * n + i] = slot;
        if (kind == LimitRoom || kind == LimitOpening) {
            const int view = kind - LimitRoom;
            auto &row = expiryRows[view * n + i];
            auto cursor = lane.cursor;
            reviewRoom(g[slot], cursor);
            roomView(g[slot], cursor, slot, row);
            measureUpper(row, batch->expiredViews[view]);
            atomicAdd(&batch->expiredViews[view].count, 1);
        }
        lane.state = LimitInFlight;
        return;
    }
    if (lane.state != ReadyRoom && lane.state != EnterBattle)
        return;
    nextRoom(g[slot], lane, clocks[slot]);
    if (lane.state == WindowDone) {
        atomicSub(remaining, 1);
        return;
    }
    if (lane.state == EnterBattle) {
        const int row = atomicAdd(&batch->battle.count, 1);
        entrances[row] = slot;
        roomView(g[slot], lane.cursor, slot, battleRows[row]);
        measureUpper(battleRows[row], batch->battle);
        lane.state = InBattle;
        return;
    }
    const int row = atomicAdd(&batch->policy.count, 1);
    roomView(g[slot], lane.cursor, slot, rows[row]);
    rows[row].step = int(lane.decision.ordinal - lane.first);
    measureUpper(rows[row], batch->policy);
    lane.state = PolicyInFlight;
}
extern "C" __global__ void room_boundary_views(const sts::GameContext *games,
                                               const sts::train::UpperLane *lanes, sts::train::UpperRow *views,
                                               int count) {
    const int owner = blockIdx.x * blockDim.x + threadIdx.x;
    if (owner >= count)
        return;
    auto &row = views[owner];
    const auto &game = games[owner];
    if (game.outcome == sts::GameOutcome::UNDECIDED && game.act <= 3) {
        auto cursor = lanes[owner].cursor;
        sts::train::reviewRoom(game, cursor);
        sts::train::roomView(game, cursor, owner, row);
    } else {
        row = {};
        row.owner = owner;
    }
}
extern "C" __global__ void room_choose(sts::GameContext *g, sts::train::UpperLane *lanes,
                                       const sts::train::UpperRow *rows, const float *logp, const float *values,
                                       sts::train::UpperReceipt *trajectory, float *behavior, int games, int n,
                                       int *remaining, int *initialPending, sts::train::EpisodeClock *clocks) {
    using namespace sts::train;
    const int i = blockIdx.x;
    if (i >= n)
        return;
    const auto &row = rows[i];
    auto &lane = lanes[row.owner];
    auto &game = g[row.owner];
    const int step = int(lane.decision.ordinal - lane.first), index = step * games + row.owner;
    const float *p = logp + i * 198;
    __shared__ double mass[198];
    for (int j = threadIdx.x; j < 198; j += blockDim.x) {
        mass[j] = row.legal[j] ? exp(double(p[j])) : 0.;
        if (behavior)
            behavior[index * 198 + j] = p[j];
    }
    __syncthreads();
    if (threadIdx.x)
        return;
    double total = 0.;
    for (int j = 0; j < 198; ++j) {
        total += mass[j];
        mass[j] = total;
    }
    const double cut =
        double(sts::rollout::ticket(lane.decision, sts::rollout::Draw::RealAction) >> 11) * 0x1.0p-53 * total;
    int button = 0;
    while (button < 198 && mass[button] <= cut)
        ++button;
    assert(button < 198 && row.legal[button] && step >= 0 && step < lane.limit);
    if (step == 0)
        atomicSub(initialPending, 1);
    auto &receipt = trajectory[index];
    receipt.decision = lane.decision;
    receipt.owner = row.owner;
    receipt.phase = row.phase;
    receipt.action = button;
    receipt.logp = p[button];
    receipt.value = values[i];
    receipt.act = game.act;
    receipt.floor = game.floorNum;
    receipt.transition = applyRoomButton(game, lane.cursor, button);
    receipt.newAct = game.act;
    receipt.newFloor = game.floorNum;
    receipt.outcome = int(game.outcome);
    ++lane.decision.ordinal;
    auto &clock = clocks[row.owner];
    ++clock.elapsed;
    if (clock.elapsed >= clock.limit && game.outcome == sts::GameOutcome::UNDECIDED && game.act <= 3) {
        lane.state = LimitRoom;
        return;
    }
    nextRoom(game, lane, clock);
    if (lane.state == WindowDone)
        atomicSub(remaining, 1);
}
extern "C" __global__ void room_finish_expiry(sts::GameContext *games, sts::train::UpperLane *lanes,
                                              sts::train::EpisodeClock *clocks, const int *owners, int n,
                                              const float *value, sts::train::TimeLimitValue *trace, int count,
                                              int *remaining) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const int g = owners[i];
    auto &lane = lanes[g];
    const int step = int(lane.decision.ordinal - lane.first) - 1;
    assert(lane.state == sts::train::LimitInFlight && step >= 0 && step < lane.limit && isfinite(value[i]));
    trace[step * count + g] = {1, value[i]};
    sts::train::resetRoom(games[g], lane, clocks[g]);
    sts::train::nextRoom(games[g], lane, clocks[g]);
    if (lane.state == sts::train::WindowDone)
        atomicSub(remaining, 1);
}
