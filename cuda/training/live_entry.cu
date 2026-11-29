// All queue callbacks, constructed battles and their destructors live in this module.
#include "device_std.h"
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
#include "native/include/state_codec.h"
#include "sim/search/CombatChoices.h"
#include "bridge_common.h"
#include "public_action.h"
#include "training/combat_choice.cuh"
#include "training/live_archive.cuh"
#include "training/successor_branches.cuh"
#include "training/settled_boundary.cuh"
#define STS_NATIVE_PRINTED_CARDS
#include "rollout/paired_pcg.cuh"
#include "../deck_inputs.cuh"
#include "training/student_dispatch.cuh"
#include "training/teacher_dispatch.cuh"

// Only committed game work enters this queue. Keep the game on its own GPU
// page and yield a long effect chain without holding any search worker.
extern "C" __global__ void rollout_apply_real(sts::train::RealWork work, sts::BattleContext *games,
                                              sts::rollout::Decision *cursors, int *prefixes, int *remaining) {
    const int game = successor_branches::popTask(work.head, work.next);
    if (game < 0)
        return;
    auto &row = work.rows[game];
    auto &state = games[game];
    bool pending = true;
    if (!row.started) {
        bool moved;
        pending = begin_live_choice(state, prefixes[game], row.bits, moved);
        row.moved = moved;
        row.started = 1;
    }
    for (int effect = 0; effect < 4 && pending; ++effect)
        pending = successor_branches::step(state);
    if (pending) {
        successor_branches::pushRange(work.head, work.next, game, game);
        return;
    }
    if (state.outcome != sts::Outcome::UNDECIDED) {
        int *header = work.boundaryHeaders + 5 * game;
        export_battle(state, work.boundaryWords + 8192 * game, header);
        device_state::require(header[0] > 0 && header[0] <= 8192 && header[4]);
    }
    row.nextOrdinal = ++cursors[game].ordinal;
    row.otherWork = atomicAdd(remaining,0) - (2-atomicAdd(work.window.arrivals+game,0));
    device_state::require(row.otherWork >= 0);
    release_decision(work.window,game,remaining);
}

#include "training/combat_window.cuh"

extern "C" __global__ void rollout_restore_battles(sts::BattleContext *states, int *made,
                                                   unsigned long long *words, const int *lengths, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    device_state::require(!made[i] && lengths[i] > 0 && lengths[i] <= 8192);
    auto &battle = *new (states + i) sts::BattleContext{};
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
                                                 int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    device_state::require(!made[i] && lengths[i] > 0 && lengths[i] <= 8192);
    auto &battle = *new (states + i) sts::BattleContext{};
    device_state::Archive<true> in{words + i * 8192, lengths[i]};
    in.field(battle);
    device_state::require(in.at == lengths[i] && (battle.outcome == sts::Outcome::PLAYER_VICTORY ||
                                                  battle.outcome == sts::Outcome::PLAYER_ESCAPE));
    made[i] = 1;
    sts::train::writeExit(battle, inventory[i], rootBase + i, leafBase + i, output[i]);
}
