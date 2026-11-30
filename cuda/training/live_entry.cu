// All queue callbacks, constructed battles and their destructors live in this module.
#include "device_std.h"
#ifdef __CUDACC_RTC__
#ifndef STS_COMPACT_CARD_CAP
#define STS_COMPACT_CARD_CAP 64
#endif
enum class PlayerStatus : std::uint8_t;
namespace sts {
struct CardInstance;
struct PlayerBomb;
}
namespace std {
template<> struct vector_capacity<sts::CardInstance> { static constexpr int value = STS_COMPACT_CARD_CAP; };
template<> struct vector_capacity<::PlayerStatus> { static constexpr int value = 8; };
template<> struct vector_capacity<sts::PlayerBomb> { static constexpr int value = 2; };
template<> struct vector_capacity<int> { static constexpr int value = 16; };
}
#endif
#include "src/combat/Actions.cpp"
#include "src/combat/BattleContext.cpp"
#include "src/combat/CardInstance.cpp"
#include "src/combat/CardManager.cpp"
#include "src/combat/CardQueue.cpp"
#include "src/combat/Monster.cpp"
#include "src/combat/MonsterGroup.cpp"
#include "src/combat/MonsterMoveDamage.cpp"
#include "src/combat/MonsterSpecific.cpp"
#include "src/combat/Player.cpp"
#include "src/game/Game.cpp"
#include "src/game/Card.cpp"
#include "src/sim/search/Action.cpp"
#include "src/sim/search/Nosl.cpp"
#include "training/battle_entrance.h"
#include "../../game/include/combat/RoomOpening.h"
extern "C" __global__ void rollout_enter_battles(sts::BattleContext *states, int *made,
                                                 const sts::train::BattleEntrance *entries,
                                                 const int *owners, int count, sts::BattleBranchData *data, sts::BattleOrigin *origins) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count) return;
    const int g = owners[row];
    if (made[g]) states[g].~BattleContext();
    auto &battle = *new (states + g) sts::BattleContext(data + g, origins + g);
    const auto &entry = entries[g];
    sts::startRoomBattle(battle, entry, entry.encounter, entry.burningBuff,
                         [](const sts::MonsterGroup &group) { return hasBossMonster(group); });
    battle.setHeavenlyPunishment(true);
    made[g] = 1;
}
#include "native/include/state_codec.h"
#include "sim/search/CombatChoices.h"
#include "bridge_common.h"
#include "public_action.h"
#include "training/combat_choice.cuh"
#include "training/room_capture.cuh"
#include "training/live_archive.cuh"
#define STS_NATIVE_PRINTED_CARDS
#define STS_TRANSPOSED_WEIGHTS
#include "rollout/paired_pcg.cuh"
#include "../deck_inputs.cuh"
#include "training/successor_branches.cuh"
#include "training/settled_boundary.cuh"
#include "training/student_dispatch.cuh"
#include "training/teacher_dispatch.cuh"
#include "training/upper_room.h"

extern "C" __global__ void rollout_admit_room_roots(
    const sts::train::BattleEntrance *entries,const int *owners,int n,const sts::train::UpperLane *upper,
    int regularBudget,int bossBudget,sts::rollout::Decision *cursors,int *prefixes,int *budgets,
    sts::train::RunInventory *inventories,float *inputs,int *growing,int *isBoss,
    sts::train::RealWork real,sts::train::ScoreWork scores,int *worlds,bool publish) {
    using namespace sts::train;
    const int row=blockIdx.x;
    if(row>=n)return;
    const int g=owners[row],t=threadIdx.x;
    const auto &entry=entries[g];
    auto &inv=inventories[g];
    for(int j=t;j<relicSlots;j+=blockDim.x) {
        const bool valid=j<entry.relics.relics.size();
        inv.relics[j]=valid?int(entry.relics.relics[j].id)+1:0;
        inv.initialCounters[j]=valid && entry.relics.relics[j].id!=sts::RelicId::ANCIENT_TEA_SET?
            entry.relics.relics[j].data/10.f:0.f;
    }
    for(int j=t;j<sts::Deck::MAX_SIZE;j+=blockDim.x)inv.misc[j]=j<entry.deck.size()?entry.deck.cards[j].misc:0;
    if(!t) {
        inv.deckCount=entry.deck.size();inv.relicCount=entry.relics.relics.size();
        bool growth=false;
        for(const auto &c:entry.deck.cards)growth|=c.id==sts::CardId::RITUAL_DAGGER;
        growing[g]=growth;
        isBoss[g]=entry.curRoom==sts::Room::BOSS;
        budgets[g]=isBoss[g]?bossBudget:regularBudget;
        prefixes[g]=split_target::mode;
        cursors[g]=upper[g].decision;
        real.window.position[g]=int(upper[g].decision.ordinal-upper[g].first);
        worlds[g]=scores.received[g]=scores.published[g]=0;
        if(scores.waveEnd) scores.waveEnd[g]=0;
        real.rows[g]={};real.rooms.notice[g]={};
        real.boundaryHeaders[g*5]=0;
        for(int k=0;k<3;++k)inputs[g*68+64+k]=entry.keys[k];
        inputs[g*68+67]=entry.ascension/20.f;
    }
    __syncthreads();
    if(!t && publish)successor_branches::pushRange(real.window.open,real.window.openNext,g,g);
}

// Only committed game work enters this queue. Keep the game on its own GPU
// page while the independent rule stages and the teacher consume their own work.
extern "C" __global__ void rollout_apply_real(sts::train::RealWork work, sts::BattleContext *games,
                                              sts::rollout::Decision *cursors, int *prefixes, int *remaining,
                                              int *successors) {
    const int worker = blockIdx.x * blockDim.x + threadIdx.x;
    if (worker >= work.window.games) return;
    successors[worker] = -1;
    const int game = successor_branches::popTask(work.head, work.next);
    if (game < 0)
        return;
    auto &row = work.rows[game];
    auto &state = games[game];
    device_state::require(!row.started);
    bool moved;
    bool pending = begin_live_choice(state, prefixes[game], row.bits, moved);
    row.moved = moved;
    row.started = 1;
    if (pending) state.resolveDecision();
    if (state.outcome != sts::Outcome::UNDECIDED) {
        int *header = work.boundaryHeaders + 5 * game;
        export_battle(state, work.boundaryWords + 8192 * game, header);
        device_state::require(header[0] > 0 && header[0] <= 8192 && header[4]);
    }
    row.nextOrdinal = ++cursors[game].ordinal;
    const int step = work.window.position[game];
    auto &record = work.window.steps[step * work.window.games + game];
    const auto &clock = work.rooms.clock[game];
    const bool teacherDone = decisionReceipts(record) & teacherWritten;
    row.otherWork = max(0, atomicAdd(remaining, 0) - (teacherDone ? 1 : 2));
    if (state.outcome == sts::Outcome::UNDECIDED && step + 1 < work.window.limit &&
        clock.elapsed + int((row.bits >> 29) != 7) < clock.limit) {
        successors[worker] = game;
    } else {
        publishReceipt(work.window, game, record, atRoomBoundary);
    }
}

#include "training/combat_window.cuh"
extern "C" __global__ void rollout_expired_anchors(const sts::BattleContext *games,const int *owners,int n,
                                                    const sts::train::RunInventory *inventory,sts::train::ExitRow *rows) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){const int g=owners[i]; sts::train::writeExit(games[g],inventory[g],g,-1,rows[i]);}
}

extern "C" __global__ void rollout_restore_battles(sts::BattleContext *states, int *made,
                                                   unsigned long long *words, const int *lengths, int count,
                                                   sts::BattleBranchData *data, sts::BattleOrigin *origins) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    device_state::require(!made[i] && lengths[i] > 0 && lengths[i] <= 8192);
    auto &battle = *new (states + i) sts::BattleContext(data + i, origins + i);
    device_state::Archive<true> input{words + i * 8192, lengths[i]};
    input.field(battle);
    device_state::require(input.at == lengths[i] && battle.outcome == sts::Outcome::UNDECIDED);
    made[i] = 1;
}
extern "C" __global__ void rollout_destroy_battles(sts::BattleContext *states, int *made, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count || !made[i])
        return;
    states[i].~BattleContext();
    made[i] = 0;
}
// Recover a pre-reward real game directly from its finished battle. The
// original rules and callbacks are never executed during this operation.
extern "C" __global__ void rollout_restore_exits(sts::BattleContext *states, int *made,
                                                 unsigned long long *words, const int *lengths,
                                                 const sts::train::RunInventory *inventory,
                                                 sts::train::ExitRow *output, int rootBase, int leafBase,
                                                 int count, sts::train::RoomFlow rooms,
                                                 const sts::rollout::Decision *lanes, sts::BattleBranchData *data, sts::BattleOrigin *origins) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    device_state::require(!made[i] && lengths[i] > 0 && lengths[i] <= 8192);
    auto &battle = *new (states + i) sts::BattleContext(data + i, origins + i);
    device_state::Archive<true> in{words + i * 8192, lengths[i]};
    in.field(battle);
    device_state::require(in.at == lengths[i] && battle.outcome != sts::Outcome::UNDECIDED);
    made[i] = 1;
    const int g = rootBase + i;
    sts::train::captureRoomResult(battle, rooms.results[g]);
    const bool anchor = battle.outcome != sts::Outcome::PLAYER_LOSS;
    if (anchor) sts::train::writeExit(battle, inventory[i], g, leafBase + i, output[i]);
    if (!anchor) rooms.publish(g);
    rooms.notice[g].anchor = anchor;
    rooms.notice[g].nextOrdinal = lanes[i].ordinal + int(anchor);
}
extern "C" __global__ void rollout_release_saved_anchors(sts::train::RoomFlow rooms, int first,
                                                        const float *values, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto &row = rooms.notice[first + i];
    device_state::require(row.anchor && !row.ready && isfinite(values[i]));
    row.value = values[i];
    rooms.publish(first + i);
}

extern "C" __global__ void rollout_battle_storage_layout(int *out) {
    out[0] = sizeof(sts::BattleBranchData);
    out[1] = sizeof(sts::BattleOrigin);
}
