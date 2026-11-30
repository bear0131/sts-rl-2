// Each block encodes one row of the device's ready FIFO.
#pragma once
#include "training/upper_room.h"
#include "training/teacher_frame.h"
#include "training/relic_vector.cuh"
#include "projected_observation.cuh"
#define STS_FRAME_SELECTIONS
#include "training/branch_vector_cache.cuh"
#undef STS_FRAME_SELECTIONS
namespace student_dispatch {
using namespace sts::train;
using namespace successor_branches;
// The branch page is the sole owner of its mutations until it publishes a
// student decision. Reading this receipt clears only the observed zone bits.
struct StudentPageInputs {
    training_battle::BranchInputs row;
    training_battle::RelicCounters relic[2];
    unsigned long long generation, simulated;
    int root, initialized, prefix, native;
    unsigned availableZones;
    deck_input::IntentFields intents[5];
    bool rememberIntent(int i, deck_input::IntentFields current) {
        const auto previous = intents[i];
        intents[i] = current;
        return previous.damage != current.damage || previous.hits != current.hits || previous.kind != current.kind;
    }

    void follow(sts::BattleContext &battle, int game, unsigned long long identity,
                unsigned long long transitions, int currentPrefix) {
        using namespace training_battle;
        const bool ordinary = deck_input::native_turn(battle, currentPrefix, false);
        const unsigned available = (((1u << battle.cards.cardsInHand) - 1) << 1) |
                                   (((1u << battle.monsters.monsterCount) - 1) << 11) |
                                   (((1u << battle.potionCapacity) - 1) << 16);
        const unsigned dirty = takeEntityWrites(battle) | (available ^ availableZones);
        if (!initialized || generation != identity || root != game) {
            row.admit();
        } else if (ordinary != bool(native) || simulated != transitions) {
            const unsigned retained = ordinary && native ? (row.valid[0] & zoneSlots & ~dirty) : 0;
            row.discard_vectors();
            row.valid[0] = retained;
        } else {
            row.valid[0] &= ~dirty;
        }
        row.select(prefix, currentPrefix);
        row.valid[0] &= ~1u;
        root = game;
        generation = identity;
        simulated = transitions;
        prefix = currentPrefix;
        native = ordinary;
        initialized = 1;
        availableZones = available;
    }
};
struct SelectionObservation {
    const deck_input::ProjectedButtons &page;
    template<class Row> void operator()(const sts::BattleContext &battle, Row &row) const {
        struct Choices { int zone; SelectionCards cards; };
        device_state::require(battle.inputState == sts::InputState::CARD_SELECT);
        compact_leaf::packWithChoices<false>(battle, row, Choices{page.selection.zone, {battle, page}});
    }
};
inline void returnChoice(SearchQueues queues, SearchLeaf &leaf, unsigned bits) {
    leaf.chosen = bits;
    publishPage(queues.rules, leaf.page);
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
    out[10] = sizeof(student_dispatch::StudentPageInputs);
    out[11] = sizeof(deck_input::ProjectedButtons);
}
extern "C" __global__ void rollout_remaining(int *remaining, int *counts, const int *publishedRooms) {
    counts[3] = atomicAdd(remaining, 0);
    counts[11] = *publishedRooms;
}
#include "training/packed_student.h"
#include "training/policy_writer.cuh"
#include "training/student_admission.cuh"

extern "C" __global__ void rollout_student_charges(sts::train::StudentReady queue,
        const sts::train::SearchLeaf *leaves, const int *growing, int cap, int rowLimit,
        sts::train::StudentCharges *charges) {
    using namespace sts::train;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int available = studentCount(queue, rowLimit);
    if ((row & ~31) >= available) return;
    const bool live = row < available;
    const int task = live ? studentTask(queue, row) : 0;
    const unsigned selections = __ballot_sync(~0u, live && leaves[task].selectionScreen);
    const unsigned growth = __ballot_sync(~0u, live && growing[task / cap]);
    if (!(threadIdx.x & 31)) charges[row / 32] = {selections, growth};
}

extern "C" __global__ void
rollout_student_inputs(sts::train::SearchQueues queues, sts::train::SearchLeaf *progress,
                       sts::BattleContext *pages, const unsigned long long *weights,
                       const sts::train::RunInventory *inventory, const float *contexts,
                       const int *growth, int cap, sts::train::PackedStudent frame,
                       sts::train::StudentWork *work, float *rawSpace, int *catSpace,
                       student_dispatch::StudentPageInputs *cache, const int *positions,
                       const deck_input::ProjectedButtons *buttons, sts::train::VariantCache variants) {
    using namespace student_dispatch;
    static_assert(deck_input::TOKENS == studentSlots);
    __shared__ int actionStart, allocator[5], legal[7];
    __shared__ unsigned bits[studentButtons];
    __shared__ training_battle::RowScratch scratch;
    const int tid = threadIdx.x;
    for (int row = blockIdx.x; row < work->counts[0]; row += gridDim.x) {
        const int task = studentTask(queues.student, row);
        const auto &leaf = progress[task];
        const int g = task / cap, page = leaf.page;
        const auto &b = pages[page];
        const auto &inv = inventory[g];
        auto &cached = cache[page];
        if (!tid) {
            for (auto &value : allocator) value = 0;
            const auto &moves = buttons[page];
            device_state::require(moves.count > 1);
            actionStart = atomicAdd(frame.totals + 5, moves.count);
            deck_input::prepare_projected<true, true, true>(
                b, moves.by_id, moves.mask, moves.count, 0, leaf.prefix, weights, bits, frame.keys + actionStart,
                nullptr, nullptr, nullptr, nullptr, nullptr, frame.meta + row * 4, nullptr, allocator, studentButtons, 0,
                rawSpace + row * deck_input::RAW, catSpace + row * deck_input::CAT, legal,
                frame.selected + row * 10, frame.remaining + row, false, frame.masks + row * 8,
                deck_input::LocalActions{}, SelectionObservation{moves});
            device_state::require(!allocator[2] && frame.meta[row * 4 + 3]);
            frame.meta[row * 4 + 2] = actionStart;
            for (int i = 0; i < 7; ++i) frame.legal[row * 7 + i] = legal[i];
            frame.identity[row] = row;
            frame.tasks[row] = task;
            frame.prefixOwners[row] = g;
            if (growth[g]) {
                auto &v = variants.current[row];
                v.owner = g;
                for (int j = 0; j < sts::Deck::MAX_SIZE; ++j) v.misc[j] = j < inv.deckCount ? inv.misc[j] : 0;
                readGrowth(b, v.misc, inv.deckCount);
                bool changed = false;
                for (int j = 0; j < inv.deckCount; ++j) changed |= v.misc[j] != inv.misc[j];
                if (changed) variants.changed[atomicAdd(work->counts + 2, 1)] = row;
            }
            const auto generation = (static_cast<unsigned long long>(positions[g]) << 32) | unsigned(task);
            cached.follow(pages[page], g, generation, leaf.transitions, leaf.prefix);
        }
        __syncthreads();
        const int nt = frame.tokenCapacity, nb = frame.capacity * ((studentSlots + 15) / 16);
        const long long offset = static_cast<long long>(page) * (sizeof(cached) / sizeof(float));
        training_battle::PageVectors<StudentPageInputs> carried{{&cached.row, 0}, offset, &cached};
        training_battle::write_row<false, false, true, true>(training_battle::Block{}, scratch, b, row, leaf.prefix, false,
            weights, frame.meta, allocator, rawSpace, catSpace, frame.legal, inv.relics, inv.initialCounters,
            contexts + g * 68, frame.masks, frame.features, frame.symbols, frame.slots, frame.present, frame.queries,
            frame.blocks1, frame.blocks2, frame.actionOwners, frame.starts, frame.lengths, frame.queryMap, frame.scores,
            frame.totals, nt, nt, nb, nb, carried);
        __syncthreads();
        if (!tid) {
            device_state::require(!allocator[2]);
            const auto *slots = frame.masks + row * 8;
            cached.row.valid[0] |= (slots[0] | slots[4]) & ((1u << training_battle::BranchInputs::cached_slots) - 1);
        }
        __syncthreads();
    }
}

namespace student_dispatch {
inline bool sameVariant(const PrefixVariant &a, const PrefixVariant &b) {
    if (!a.destination || a.owner != b.owner || a.scope != b.scope) return false;
    for (int i = 0; i < sts::Deck::MAX_SIZE; ++i) if (a.misc[i] != b.misc[i]) return false;
    return true;
}
}
extern "C" __global__ void rollout_student_variants(sts::train::PackedStudent frame, sts::train::StudentWork *work,
                                                    sts::train::VariantCache v, const int *scopes,
                                                    sts::train::StudentReady ready) {
    using namespace student_dispatch;
    const int n = work->counts[0];
    ready.cursor->head += n;
    work->sizes[0] = n;
    int pending = 0, temporary = 0;
    // Changes to a permanent card inside a search are rare. One issuer owns
    // bank allocation and publishes a complete prefix before any reader runs.
    for (int i = 0; i < work->counts[2]; ++i) {
        const int row = v.changed[i];
        auto &key = v.current[row];
        key.scope = scopes[key.owner];
        int free = -1, dest = -1;
        for (int j = 0; j < v.perOwner; ++j) {
            const int index = key.owner * v.perOwner + j;
            const auto &slot = v.slots[index];
            if (sameVariant(slot, key)) { dest = slot.destination; break; }
            if (free < 0 && (!slot.destination || slot.scope != key.scope)) free = index;
        }
        if (dest < 0 && free < 0) {
            for (int j = 0; j < pending; ++j)
                if (sameVariant(v.pending[j], key)) { dest = v.pending[j].destination; break; }
        }
        if (dest < 0) {
            dest = v.owners + (free >= 0 ? free : v.owners * v.perOwner + temporary++);
            key.destination = dest;
            if (free >= 0) v.slots[free] = key;
            v.pending[pending++] = key;
        }
        frame.prefixOwners[row] = dest;
    }
    work->sizes[5] = pending;
}
extern "C" __global__ void rollout_load_variant(sts::train::VariantCache v, const sts::train::StudentWork *work) {
    if (!threadIdx.x) *v.input = v.pending[work->offsets[5]];
}
extern "C" __global__ void rollout_student_choose(sts::train::SearchQueues queues, sts::train::SearchLeaf *progress,
                                                  sts::train::PackedStudent frame, deck_input::ProjectedButtons *buttons) {
    using namespace student_dispatch;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= frame.totals[4]) return;
    const int task = frame.tasks[row], start = frame.meta[row * 4 + 2], n = frame.meta[row * 4];
    auto &leaf = progress[task];
    const auto *x = frame.scores + start;
    float high = -__int_as_float(0x7f800000);
    for (int k = 0; k < n; ++k) high = fmaxf(high, x[k]);
    double sum = 0;
    for (int k = 0; k < n; ++k) sum += exp(double(x[k]) - double(high));
    device_state::require(sum > 0 && isfinite(sum));
    const double threshold = paired_pcg::uniform(leaf.rng) * sum;
    double accumulated = 0;
    int pick = 0;
    for (; pick < n - 1; ++pick) {
        accumulated += exp(double(x[pick]) - double(high));
        if (accumulated > threshold) break;
    }
    ++leaf.draws;
    auto &moves = buttons[leaf.page];
    unsigned chosen = moves.by_id[frame.keys[start + pick]];
    if ((chosen >> 29) == 7 && leaf.depth + 1 < 200) {
        const int group = int(chosen & 0xffffu);
        device_state::require(group < 15 && leaf.prefix == split_target::mode);
        deck_chain::select_source(chosen, leaf.prefix);
        ++leaf.depth;
        moves.selectTargets(group);
        device_state::require(moves.count > 0);
        if (moves.count > 1) {
            leaf.chosen = chosen;
            publishPage(queues.student.pages, leaf.page);
            return;
        }
        ++leaf.forced;
        chosen = moves.by_id[__ffs(moves.mask.words[0]) - 1];
    }
    returnChoice(queues, leaf, chosen);
}
