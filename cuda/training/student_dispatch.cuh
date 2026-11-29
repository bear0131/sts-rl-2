// Each block claims one multi-action leaf with a legal set already prepared by the rule worker.
#pragma once
#include "training/upper_room.h"
#include "training/teacher_frame.h"
#include "training/relic_vector.cuh"
#define STS_FRAME_SELECTIONS
#include "training/branch_vector_cache.cuh"
#undef STS_FRAME_SELECTIONS
namespace student_dispatch {
using namespace sts::train;
using namespace successor_branches;
inline void returnChoice(SearchQueues queues, SearchLeaf &leaf, int task, unsigned bits) {
    leaf.chosen = bits;
    leaf.stage = 1;
    pushRange(queues.rules + task % queues.shards, queues.ruleNext, task, task);
}
} // namespace student_dispatch
extern "C" __global__ void rollout_student_layout(int *out) {
    out[0] = sizeof(sts::train::StudentRow);
    out[1] = sizeof(sts::train::SearchLeaf);
    out[2] = deck_input::RAW;
    out[3] = deck_input::CAT;
    out[4] = sizeof(sts::train::TeacherRow);
    out[5] = sizeof(sts::train::BattleEntrance);
    out[6] = sizeof(sts::train::UpperLane);
    out[7] = sizeof(sts::train::SearchQueues);
    out[8] = sizeof(sts::train::CombatStep);
    out[9] = sizeof(sts::train::RealWork);
    out[10] = sizeof(training_battle::LiveInputs);
    out[11] = sizeof(deck_input::ProjectedButtons);
}
extern "C" __global__ void rollout_remaining(int *remaining, int *counts, const int *publishedRooms) {
    counts[3] = atomicAdd(remaining, 0);
    counts[11] = *publishedRooms;
}
extern "C" __global__ void
rollout_student_inputs(sts::train::SearchQueues queues, sts::train::SearchLeaf *progress,
                       const sts::BattleContext *pages, const sts::rollout::Decision *cursors,
                       const unsigned long long *weights, const sts::train::RunInventory *inventory,
                       const float *contexts, const int *growth, int cap, sts::train::StudentRow *rows,
                       float *features, bool *present, int *counts, float *rawSpace, int *catSpace,
                       training_battle::LiveInputs *cache, const int *positions,
                       const deck_input::ProjectedButtons *buttons) {
    using namespace student_dispatch;
    static_assert(deck_input::TOKENS == studentSlots && deck_input::RELIC_WIDTH == relicSlots);
    __shared__ unsigned bits[studentButtons], slots[8];
    __shared__ int task, row, ids[studentButtons], legal[studentButtons], meta[4], remaining, allocator[5];
    __shared__ float selected[10];
    __shared__ deck_input::IntentFields intent[5];
    int tid = threadIdx.x;
    if (!tid) {
        task = -1;
        for (int k = 0; k < queues.shards && task < 0; ++k)
            task = popTask(queues.student + (blockIdx.x + k) % queues.shards, queues.studentNext);
    }
    __syncthreads();
    if (task < 0)
        return;
    const int g = task / cap, page = progress[task].page;
    const auto &b = pages[page];
    auto &leaf = progress[task];
    const int prefix = leaf.prefix;
    float *raw = rawSpace + blockIdx.x * deck_input::RAW;
    int *cat = catSpace + blockIdx.x * deck_input::CAT;
    if (!tid) {
        for (auto &value : allocator)
            value = 0;
        const auto &moves = buttons[page];
        device_state::require(moves.count > 1);
        deck_input::prepare_projected<true, true, true>(
            b, moves.by_id, moves.mask, moves.count, 0, prefix, weights, bits, ids, nullptr, nullptr, nullptr, nullptr, nullptr, meta,
            nullptr, allocator, studentButtons, 0, raw, cat, legal, selected, &remaining, false, slots);
        device_state::require(!allocator[2] && meta[3] && meta[0] > 0);
        row = atomicAdd(counts, 1);
        atomicMax(counts + 1, meta[1]);
    }
    __syncthreads();
    auto &out = rows[row];
    const auto &inv = inventory[g];
    if (!tid) {
        out.task = task;
        out.owner = g;
        out.prefix = prefix;
        out.remaining = remaining;
        out.changed = 0;
        if (growth[g]) {
            for (int j = 0; j < inv.deckCount; ++j)
                out.misc[j] = inv.misc[j];
            readGrowth(b, out.misc, inv.deckCount);
            for (int j = 0; j < inv.deckCount; ++j)
                out.changed |= out.misc[j] != inv.misc[j];
            if (out.changed)
                atomicAdd(counts + 2, 1);
        }
    }
    for (int i = tid; i < studentButtons; i += blockDim.x)
        out.legal[i] = int((unsigned(legal[i / 32]) >> (i % 32)) & 1);
    for (int i = tid; i < meta[0]; i += blockDim.x)
        out.bits[ids[i]] = bits[i];
    const bool normal = deck_input::native_turn(b, prefix, false);
    auto &cached = cache[page];
    if (!tid) {
        const auto generation = (static_cast<unsigned long long>(positions[g]) << 32) | unsigned(task);
        training_battle::follow_rules(cached, b, g, generation, leaf.transitions, prefix, 0);
    }
    if (normal && tid < 5)
        intent[tid] = deck_input::normal_intent(b, tid);
    __syncthreads();
    for (int slot = tid / 32; slot < studentSlots; slot += blockDim.x / 32) {
        const int w = slot / 32;
        const unsigned bit = 1u << (slot % 32), used = slots[w] | slots[w + 4];
        int pos = 0;
        if (used & bit) {
            pos = __popc(used & (bit - 1));
            for (int j = 0; j < w; ++j)
                pos += __popc(slots[j] | slots[j + 4]);
            if (!(tid & 31))
                present[row * studentSlots + pos] = bool(slots[w] & bit);
            auto *output = features + (row * studentSlots + pos) * 64;
            for (int dim = tid & 31; dim < 64; dim += 32) {
                auto encode = [&](auto scalars, auto categories) {
                    if (slot >= training_battle::BranchInputs::cached_slots)
                        return deck_input::token<true>(b, weights, scalars, categories, contexts + g * 68,
                                                       inv.relics, inv.initialCounters, prefix, slot, dim);
                    training_battle::LiveVectors view{{&cached.row, page}, 0, &cached};
                    view.update(b, weights, scalars, categories, contexts + g * 68, inv.relics,
                                inv.initialCounters, prefix, slot, dim);
                    return cached.row.vectors[slot][dim];
                };
                output[dim] = normal ? encode(deck_input::NormalScalars{b, intent},
                                               deck_input::NormalCategories{b, intent}) : encode(raw, cat);
            }
        }
        if (!(tid & 31))
            out.positions[slot] = pos;
    }
    __syncthreads();
    if (!tid)
        cached.row.valid[0] |= (slots[0] | slots[4]) & ((1u << training_battle::BranchInputs::cached_slots) - 1);
}

extern "C" __global__ void rollout_student_choose_tile(sts::train::SearchQueues queues,
                                                  sts::train::SearchLeaf *progress,
                                                  const sts::train::StudentRow *rows, const float *scores,
                                                  int count) {
    using namespace student_dispatch;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= count || rows[row].task < 0)
        return;
    const auto &in = rows[row];
    auto &leaf = progress[in.task];
    const auto *x = scores + row * studentButtons;
    float high = -__int_as_float(0x7f800000);
    for (int k = 0; k < studentButtons; ++k)
        if (in.legal[k])
            high = fmaxf(high, x[k]);
    double sum = 0;
    for (int k = 0; k < studentButtons; ++k)
        if (in.legal[k])
            sum += exp(double(x[k]) - double(high));
    device_state::require(sum > 0 && isfinite(sum));
    const double threshold = paired_pcg::uniform(leaf.rng) * sum;
    double accumulated = 0;
    int pick = -1;
    for (int k = 0; k < studentButtons; ++k)
        if (in.legal[k]) {
            pick = k;
            accumulated += exp(double(x[k]) - double(high));
            if (accumulated > threshold)
                break;
        }
    device_state::require(pick >= 0);
    ++leaf.draws;
    returnChoice(queues, leaf, in.task, in.bits[pick]);
}
