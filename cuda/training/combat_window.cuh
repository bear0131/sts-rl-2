#pragma once
// Transfer exactly one completed decision into its own trajectory position.
// Regular successors own the game immediately. Room and horizon boundaries
// arrive on the retire queue once their teacher has released the room prefix.
extern "C" __global__ void rollout_finish_decision(sts::train::RealWork real, sts::train::ScoreWork scores,
                                                   const sts::BattleContext *games,
                                                   int *leases, sts::train::SearchLeaf *progress,
                                                   const int *firstMoves, int *worlds,
                                                const int *budgets, int cap, int *remaining,
                                                const sts::train::RunInventory *inventory, sts::train::ExitRow *exits,
                                                sts::train::UpperLane *upper, const int *successors) {
    using namespace sts::train;
    const auto window = real.window;
    const int t = threadIdx.x;
    __shared__ int g;
    if (!t)
        g = successors ? successors[blockIdx.x] : successor_branches::popTask(window.retire, window.retireNext);
    __syncthreads();
    if (g < 0)
        return;
    const int step = window.position[g];
    device_state::require(step >= 0 && step < window.limit);
    const int row = step * window.games + g;
    auto &out = window.steps[row];
    const int leaves = worlds[g] ? (scores.waveEnd ? scores.waveEnd[g] : budgets[g]) : 0;
    const auto outcome = games[g].outcome;
    const bool recycle = step + 1 < window.limit;
    const bool again = outcome == sts::Outcome::UNDECIDED && recycle;
    if (!t) {
        device_state::require(scores.received[g] == leaves && (scores.published[g] > 0) == (leaves > 0));
        out.action = real.rows[g];
        out.outcome = int(outcome);
        out.leaves = leaves;
        out.published = scores.published[g];
        if (!step)
            atomicSub(window.initialPending, 1);
        out.whileFirstOpen = step > 0 && atomicAdd(window.initialPending, 0) > 0;
    }
    for (int b = t; b < 198; b += blockDim.x) {
        const int src = g * 198 + b, dst = row * 198 + b;
        if (window.visits) window.visits[dst] = scores.visits[src];
        if (recycle) {
            scores.means[src] = 0.f;
            scores.visits[src] = 0;
        }
    }
    int totals[7]{};
    for (int j = t; j < leaves; j += blockDim.x) {
        const int task = g * cap + j;
        auto &leaf = progress[task];
        device_state::require(leases[task] == 1 && leaf.page==-1 && leaf.depth == 1 + leaf.draws + leaf.forced &&
                              leaf.transitions <= leaf.depth &&
                              (leaf.cut || leaf.outcome != int(sts::Outcome::UNDECIDED)));
        totals[0] += firstMoves[task];
        totals[1] += leaf.depth;
        totals[2] += leaf.transitions;
        totals[3] += leaf.draws;
        totals[4] += leaf.forced;
        totals[5] += leaf.outcome == int(sts::Outcome::UNDECIDED);
        totals[6] += leaf.outcome == int(sts::Outcome::PLAYER_LOSS);
        if (recycle) {
            leases[task] = 0;
            leaf = SearchLeaf{};
        }
    }
    int *fields[] = {&out.firstMoves, &out.buttons, &out.moves, &out.draws,
                     &out.forced,     &out.cuts,    &out.losses};
    for (int k = 0; k < 7; ++k) {
        int sum = __reduce_add_sync(~0u, totals[k]);
        if (!(t & 31) && sum)
            atomicAdd(fields[k], sum);
    }
    __syncthreads();
    if (!t) {
        window.position[g] = step + 1;
        auto &clock=real.rooms.clock[g];
        clock.elapsed+=(out.action.bits>>29)!=7;
        if(clock.elapsed>=clock.limit && outcome!=sts::Outcome::PLAYER_LOSS){
            upper[g].decision.ordinal=out.action.nextOrdinal;
            upper[g].state=outcome==sts::Outcome::UNDECIDED ? LimitLive : LimitAnchor;
        } else if (again) {
            scores.received[g] = 0;
            scores.published[g] = 0;
            if (scores.waveEnd) scores.waveEnd[g] = 0;
            worlds[g] = 0;
            out.advancedBeforeValue = !(decisionReceipts(out) & teacherWritten);
            real.rows[g] = RealReceipt{};
            successor_branches::pushRange(window.open, window.openNext, g, g);
        } else if (outcome == sts::Outcome::PLAYER_LOSS ||
                   (outcome != sts::Outcome::UNDECIDED && step + 1 < window.limit)) {
            auto &notice = real.rooms.notice[g];
            captureRoomResult(games[g], real.rooms.results[g]);
            notice.nextOrdinal = out.action.nextOrdinal;
            if (outcome == sts::Outcome::PLAYER_LOSS) {
                real.rooms.publish(g);
            } else {
                ++notice.nextOrdinal;
                notice.anchor = 1;
                const int idx = window.anchorCount + window.games * cap + g;
                writeExit(games[g], inventory[g], g, -1, exits[idx]);
                successor_branches::pushRange(scores.exitHeads, scores.exitNext, idx, idx);
            }
        } else
            atomicSub(remaining, 1);
    }
}
