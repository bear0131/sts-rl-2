#pragma once
#include "training/live_archive.cuh"
#include "training/combat_choice.cuh"
#include "training/branch_rules.h"
#include "rollout/policy.cuh"

__device__ inline bool begin_live_choice(sts::BattleContext &state, int &prefix, unsigned bits, bool &moved) {
    device_state::require(bits != 0xffffffffu && state.outcome == sts::Outcome::UNDECIDED);
    moved = !deck_chain::select_source(bits, prefix);
    if (!moved)
        return false;
    bool pending =
        successor_branches::begin(state, deck_chain::resolve_choice(sts::search::Action(bits), prefix));
    prefix &= split_target::mode;
    return pending;
}

__device__ inline bool apply_live_choice(sts::BattleContext &state, int &prefix, unsigned bits) {
    bool moved;
    bool pending = begin_live_choice(state, prefix, bits, moved);
    while (pending)
        pending = successor_branches::step(state);
    return moved;
}

// The policy packet owns the named games. Input rows can be in any model order
// or at different trajectory positions. Every public button advances ordinal,
// including target prefixes which leave the simulator revision unchanged.
extern "C" __global__ void rollout_commit_combat(const sts::rollout::ReadyPolicy *ready, const int *count,
                                                 sts::BattleContext *games, sts::rollout::Decision *cursors,
                                                 int *prefixes, const int *bitsByGame, const int *chosen,
                                                 unsigned long long *revisions, int *transitions,
                                                 int *outcomes, unsigned long long *mailboxes,
                                                 unsigned long long *boundaryWords, int *boundaryHeaders) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= *count)
        return;
    const auto job = ready[i];
    if (!sts::rollout::claim(mailboxes + job.game, job.ordinal, sts::rollout::Stage::Chosen,
                             sts::rollout::Stage::Applying))
        return;
    auto &cursor = cursors[job.game];
    const int button = chosen[job.game];
    device_state::require(cursor.ordinal == job.ordinal && button >= 0 &&
                          button < sts::rollout::public_buttons);
    const unsigned bits = unsigned(bitsByGame[job.game * sts::rollout::public_buttons + button]);
    const bool moved = apply_live_choice(games[job.game], prefixes[job.game], bits);
    revisions[job.game] += moved;
    transitions[job.game] = moved;
    outcomes[job.game] = int(games[job.game].outcome);
    ++cursor.ordinal;
    const auto next = games[job.game].outcome == sts::Outcome::UNDECIDED ? sts::rollout::Stage::ObserveCombat
                                                                         : sts::rollout::Stage::SettleCombat;
    if (next == sts::rollout::Stage::SettleCombat) {
        int *header = boundaryHeaders + job.game * 5;
        export_battle(games[job.game], boundaryWords + job.game * 8192, header);
        device_state::require(header[0] > 0 && header[0] <= 8192 && header[4]);
    }
    sts::rollout::publish(mailboxes + job.game, cursor.ordinal, next);
}
