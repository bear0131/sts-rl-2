#pragma once
#include "training/teacher_frame.h"

namespace teacher_dispatch {
using namespace sts::train;
using namespace deck_input;
template <class Pile> inline void pileCounts(const Pile &pile, int (*counts)[3]) {
    for (int i = threadIdx.x; i < int(pile.size()); i += blockDim.x) {
        const auto &card = pile[i];
        const int id = int(card.id);
        device_state::require(id > 0 && id < teacherCards);
        const int level = card.getUpgradeCount();
        atomicAdd(counts[id], 1);
        if (level > 0) {
            atomicAdd(counts[id] + 1, 1);
            atomicAdd(counts[id] + 2, level);
        }
    }
}
} // namespace teacher_dispatch

extern "C" __global__ void rollout_teacher_inputs(
    sts::train::ScoreWork scores, sts::train::RealWork real, const sts::BattleContext *states,
    sts::BattleContext *pages, const sts::rollout::Decision *lanes, const int *prefixes,
    sts::train::SearchLeaf *progress, int cap, const unsigned long long *weights,
    const sts::train::RunInventory *inventory, const int *boss, sts::train::TeacherRow *rows, int *sizes,
    float *rawSpace, int *catSpace, int *remaining, const int *observationOwners, int observationStep,
    sts::train::BattlePages pool) {
    using namespace teacher_dispatch;
    using successor_branches::popTask;
    __shared__ int g, cut, row, pile[3 * teacherCards][3];
    const int tid = threadIdx.x;
    if (!tid) {
        g = observationOwners ? observationOwners[blockIdx.x] : popTask(scores.policyHead, scores.policyNext);
        cut = !observationOwners && g < 0 ? popTask(scores.cutHead, scores.cutNext) : -1;
        if (cut >= 0)
            g = cut / cap;
        if (observationOwners && observationStep==-1 && !real.rooms.notice[g].anchor) g=-1;
        if (observationOwners) {
            row=blockIdx.x;
            if (g<0) rows[row].owner=-1;
        } else if (g >= 0)
            row = atomicAdd(sizes, 1);
    }
    __syncthreads();
    if (g < 0)
        return;
    auto &out = rows[row];
    const auto &b = cut < 0 ? states[g] : pages[progress[cut].page];
    const int prefix = cut < 0 ? prefixes[g] : progress[cut].prefix;
    float *raw = rawSpace + row * RAW;
    int *cat = catSpace + row * CAT;
    for (int i = tid; i < RAW; i += blockDim.x)
        raw[i] = 0.f;
    for (int i = tid; i < CAT; i += blockDim.x)
        cat[i] = 0;
    for (int i = tid; i < 3 * teacherCards; i += blockDim.x)
        for (int k = 0; k < 3; ++k)
            pile[i][k] = 0;
    for (int i = tid; i < 198; i += blockDim.x)
        out.bits[i] = ~0u;
    __syncthreads();
    if (!tid) {
        struct Compact {
            int *categorical;
            float *scalars;
            int selectionCount;
        } packed{cat, raw, 0};
        compact_leaf::packInto<false>(b, packed);
        const bool ended = b.outcome != sts::Outcome::UNDECIDED;
        if (ended) out.bits[0] = 0;
        else for (const auto &action : sts::search::autoregressiveActions(b, prefix & split_target::hand_mask)) {
            unsigned bits = action.bits;
            const int id = split_target::project(
                sts::search::jointActionId(action, b) - sts::search::kJointEnd, prefix, bits);
            if (id >= 0) {
                device_state::require(id < 198);
                out.bits[id] = bits;
            }
        }
        int n = 0, picks = 0;
        for (int i = 0; i < 198; ++i)
            if (out.bits[i] != ~0u) {
                out.ids[n++] = i;
                if (i >= 91 && i < 187)
                    picks = max(picks, i - 90);
            }
        device_state::require(n > 0);
        for (int i = 0; i < 96; ++i)
            if (cat[31 + i] || cat[127 + i] > 0)
                picks = max(picks, i + 1);
        out.nLegal = n;
        out.nPick = picks;
        out.owner = g;
        out.cut = cut;
        out.step = observationOwners && observationStep>=0 ? observationStep : real.window.position[g];
        out.anchor = ended ? (b.outcome == sts::Outcome::PLAYER_ESCAPE ? 2 : 1) : 0;
        out.hpFraction = raw[0] / fmaxf(1.f, raw[1]);
        out.prefix = prefix;
        if (cut >= 0)
            atomicAdd(sizes + 4, 1);
        out.category[0] = int(split_target::pending(prefix) >= 0);
        out.category[1] = select_context(weights)[cat[30]];
        out.category[2] = cat[223];
        out.potionSlot = max(0, split_target::pending(prefix) - 9);
        atomicMax(sizes + 2, picks);
        atomicMax(sizes + 3, n);
        auto &res = out.resources;
        res.owner = g;
        res.leaf = cut;
        res.hp = fminf(raw[0], HP_SCALE) / HP_SCALE;
        res.maxHp = fminf(raw[1], HP_SCALE) / HP_SCALE;
        res.gold = raw[5] / GOLD_SCALE;
        for (int i = 0; i < 5; ++i)
            res.potions[i] = potion(weights)[cat[25 + i]];
        for (int i = 0; i < inventory[g].deckCount; ++i)
            res.misc[i] = inventory[g].misc[i];
        readGrowth(b, res.misc, inventory[g].deckCount);
        for (int i = 0; i < inventory[g].deckCount; ++i) {
            if (res.misc[i] != inventory[g].misc[i]) {
                atomicExch(sizes + 5, 1);
                break;
            }
        }
    }
    pileCounts(b.cards.drawPile, pile);
    pileCounts(b.cards.discardPile, pile + teacherCards);
    pileCounts(b.cards.exhaustPile, pile + 2 * teacherCards);
    __syncthreads();
    if (!tid) {
        int n = 0;
        for (int i = 0; i < 3 * teacherCards; ++i)
            if (pile[i][0]) {
                out.pileId[n] = i % teacherCards;
                out.pileZone[n] = i / teacherCards;
                out.pileFields[n][0] = float(pile[i][0]);
                out.pileFields[n][1] = float(pile[i][1]);
                out.pileFields[n++][2] = float(pile[i][2]) / UPGRADE_SCALE;
            }
        out.nPile = n;
        atomicMax(sizes + 1, n);
        out.player[0] = raw[2] / BLOCK_SCALE;
        out.player[1] = raw[3] / ENERGY_SCALE;
        out.player[2] = (raw[4] + 1) / TURN_SCALE;
        float *flags = out.player + 3 + playerBuffs + 24;
        flags[0] = raw[6 + deck_input::PS + 24];
        flags[1] = float(boss[g]);
        flags[2] = max(0, int(raw[PICK]) - __popc(prefix & split_target::hand_mask)) / PICK_SCALE;
        flags[3] = raw[PICK + 1];
        flags[4] = raw[PICK + 2];
    }
    for (int i = tid; i < playerBuffs; i += blockDim.x) {
        int j = player_status_columns(weights)[i];
        out.player[3 + i] = j < 0 ? 0.f : raw[6 + j] / BUFF_SCALE;
    }
    if (tid < 24) {
        float x = raw[6 + deck_input::PS + tid];
        out.player[3 + playerBuffs + tid] = binary_counters(weights)[tid] ? float(x != 0) : x / COUNTER_SCALE;
    }
    for (int i = tid; i < relicSlots; i += blockDim.x)
        out.resources.counters[i] =
            i < inventory[g].relicCount
                ? relic_value(weights, inventory[g].relics[i], inventory[g].initialCounters[i], raw)
                : 0.f;
    if (tid < 10) {
        int id = card(weights)[cat[tid]], up = int(raw[HAND + 2 * tid]);
        out.handId[tid] = id;
        out.handUp[tid] = float(up) / UPGRADE_SCALE;
        float *f = out.handFeatures[tid];
        f[0] = scaled_cost(raw[HAND + 2 * tid + 1]);
        f[1] = (id == int(sts::CardId::SEARING_BLOW) ? float(double(up) * (up + 7.) * .5 + 12.)
                                                     : damage(weights)[id * 2 + int(up > 0)]) /
               DMG_SCALE;
        f[2] = block(weights)[id * 2 + int(up > 0)] / BLOCK_SCALE;
        f[3] = float((prefix >> tid) & 1);
        f[4] = float(split_target::pending(prefix) == tid);
    }
    if (tid < 96) {
        out.pickHandle[tid] = cat[127 + tid];
        out.pickId[tid] = card(weights)[cat[31 + tid]];
        out.pickPresent[tid] = cat[127 + tid] > 0 || out.pickId[tid] != 0;
        out.pickUp[tid] = raw[PICK + 4 + tid] / UPGRADE_SCALE;
        out.pickCost[tid] = scaled_cost(raw[PICK + 100 + tid]);
    }
    for (int i = tid; i < 5 * (6 + monsterBuffs); i += blockDim.x) {
        int j = i / (6 + monsterBuffs), k = i % (6 + monsterBuffs), m = 6 + deck_input::PS + 25 + 6 * j;
        int mv = move(weights)[cat[15 + j]];
        if (k == 0) {
            out.enemyId[j] = monster(weights)[cat[10 + j]];
            out.enemyMove[j] = mv;
            out.intent[j] = mv == EXPLODER_MOVE ? 0 : cat[20 + j];
        }
        float x = 0;
        switch (k) {
        case 0:
            x = raw[m];
            break;
        case 1:
            x = fminf(raw[m + 1], HP_SCALE) / HP_SCALE;
            break;
        case 2:
            x = raw[m + 1] / fmaxf(raw[m + 2], 1.f);
            break;
        case 3:
            x = raw[m + 3] / BLOCK_SCALE;
            break;
        case 4:
            x = mv == EXPLODER_MOVE ? 0.f : raw[m + 4] / DMG_SCALE;
            break;
        case 5:
            x = mv == EXPLODER_MOVE ? 0.f : raw[m + 5] / HITS_SCALE;
            break;
        default: {
            int at = monster_status_columns(weights)[k - 6];
            if (at >= 0 && raw[m] > 0)
                x = raw[6 + deck_input::PS + 25 + 30 + j * deck_input::MS + at] / BUFF_SCALE;
        }
        }
        out.enemy[j][k] = x;
    }
    for (int k = tid; k < out.nLegal; k += blockDim.x) {
        const int index = g * 198 + out.ids[k];
        bool seen = !observationOwners && cut < 0 && scores.visits[index] > 0;
        out.search[k][0] = seen ? scores.means[index] : 0.f;
        out.search[k][1] = float(seen);
    }
    __syncthreads();
    if (!tid && cut>=0) release_battle_page(pool,pages,progress[cut]);
    if (!tid && cut < 0 && !observationOwners) {
        // Policy/value and game transition each own a ticket. The forced action
        // can execute as soon as its pre-action observation is complete.
        atomicAdd(remaining, 1);
        if(out.nLegal==1) successor_branches::pushRange(real.head, real.next, g, g);
    }
}

extern "C" __global__ void rollout_teacher_choose(sts::train::ScoreWork scores, sts::train::RealWork real,
                                                  const sts::rollout::Decision *lanes, const int *budgets,
                                                  const sts::train::TeacherRow *rows, const float *logp,
                                                  const float *values, int *remaining) {
    using namespace sts::rollout;
    const int i = blockIdx.x, t = threadIdx.x;
    const auto &row = rows[i];
    const int g = row.owner;
    if (row.cut >= 0) {
        if (!t)
            accept_leaf_value(scores, g, row.cut, budgets[g], values[i], remaining);
        return;
    }
    const float *p = logp + i * public_buttons;
    const int pos = row.step * real.window.games + g;
    if (real.window.behavior)
        for (int k = t; k < public_buttons; k += 32)
            real.window.behavior[pos * public_buttons + k] = p[k];
    __syncwarp();
    __shared__ double cdf[public_buttons];
    const int selected =
        row.nLegal == 1 ? row.ids[0] : chooseButton(p, ticket(lanes[g], Draw::RealAction), cdf);
    if (!t) {
        device_state::require(isfinite(values[i]) && selected >= 0 && row.bits[selected] != ~0u &&
                              isfinite(p[selected]));
        auto &record = real.window.steps[pos];
        record.value = values[i];
        record.logp = p[selected];
        if (row.nLegal != 1) {
            real.rows[g].button = selected;
            real.rows[g].bits = row.bits[selected];
        }
        publishReceipt(real.window, g, record, teacherWritten);
        atomicSub(remaining, 1);
        if (row.nLegal != 1) successor_branches::pushRange(real.head, real.next, g, g);
    }
}
