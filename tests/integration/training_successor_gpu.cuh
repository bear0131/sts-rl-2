#include "native/include/state_codec.h"
#include "sim/search/CombatChoices.h"
#include "bridge_common.h"
#include "deck_inputs.cuh"
#include "training/normal_actions.cuh"
#include "training/successor_block.cuh"
#include "training/successor_direct.cuh"
#include "training/public_facts.cuh"

static inline unsigned char* packed_address(unsigned char* arena, int i) {
    return reinterpret_cast<unsigned char*>(reinterpret_cast<const unsigned long long*>(arena)[i]);
}
#define STS_PUBLIC_FACTS_OBSERVER
#include "training/decision.cuh"
#include "training/chain_relics.cuh"
#include "training/branch_observer.cuh"

extern "C" __global__ void successor_layout(unsigned long long* out) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out[0] = sizeof(sts::BattleContext);
        out[1] = sizeof(sts::Action);
    }
}

using Battle = sts::BattleContext;
#define SUCCESSOR_PARAMETERS Battle* states, const int* prefixes, const training_battle::BoundaryBuffers* io, \
    int mode, int n, int actions, int tokens, int queries, int b1, int b2

extern "C" __global__ void successor_common(SUCCESSOR_PARAMETERS) {
    const int i = blockIdx.x;
    if (i >= n || !training_battle::direct_successor(states[i], prefixes[i], mode != 0)) return;
    __shared__ training_battle::RowScratch s;
    training_battle::emit_direct_successor(states[i], i, i, i, prefixes[i], *io,
        {actions, tokens, queries, b1, b2}, s);
}

extern "C" __global__ void successor_exception(SUCCESSOR_PARAMETERS) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= n || training_battle::direct_successor(states[i], prefixes[i], mode != 0)) return;
    __shared__ training_battle::RowScratch s[4];
    training_battle::emit_boundary(states[i], i, i, i, prefixes[i], mode != 0, *io,
        {actions, tokens, queries, b1, b2}, s[threadIdx.x >> 5]);
}

extern "C" __global__ void successor_facts(SUCCESSOR_PARAMETERS) {
    const int i = blockIdx.x;
    if (i >= n || !io->meta[i * 4 + 3]) return;
    __shared__ training_battle::facts::PublicFacts f;
    const auto& b = states[i];
    const int prefix = prefixes[i];
    const int* ids = io->relics + i * deck_input::RELIC_WIDTH;
    const float* counters = io->counters + i * deck_input::RELIC_WIDTH;
    const float* input = io->inputs + i * 68;
    training_battle::write_row<true>(training_battle::Block{}, f.row, b, i, prefix, mode != 0,
        io->weights, io->meta, io->allocator, io->raw, io->cat, io->legal, ids, counters, input,
        io->masks, io->features, io->symbols, io->slots, io->present, io->queries, io->blocks1,
        io->blocks2, io->owners, io->starts, io->lengths, io->query_map, io->scores, io->totals,
        tokens, queries, b1, b2);
    if (!deck_input::native_turn(b, prefix, mode != 0) || io->meta[i*4] == 1 || f.row.overflow) return;
    training_battle::facts::write_vectors(b, prefix, io->weights, input, ids, counters, io->features, io->meta[i*4+1], f);
}
#undef SUCCESSOR_PARAMETERS

// Both writers receive the training decision ABI and one extra queue. The
// queue has one count followed by space for one original row per live state.
#define DECISION_PARAMETERS unsigned char* arena, const int* live, const int* prefixes, \
    const unsigned long long* weights, unsigned* bits, int* keys, int* sources, int* targets, \
    int* meta, int* allocator, float* raw, int* cat, int* legal, float* selected, int* remaining, \
    const int* count, const int* value_mode, unsigned* masks, int* exceptions, int capacity

extern "C" __global__ void decision_normal_rows(DECISION_PARAMETERS) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    training_battle::BoundaryBuffers io{};
    io.weights = weights; io.bits = bits; io.keys = keys; io.sources = sources;
    io.targets = targets; io.meta = meta; io.allocator = allocator; io.legal = legal;
    io.selected = selected; io.remaining = remaining; io.masks = masks;
    for (int row = warp; row < *count; row += gridDim.x * blockDim.x / 32) {
        const int id = live[row], prefix = prefixes[id];
        const auto& b = *reinterpret_cast<const Battle*>(packed_address(arena, id));
        if (training_battle::direct_successor(b, prefix, *value_mode != 0))
            training_battle::prepare_normal(b, row, prefix, io, capacity);
        else if (lane == 0)
            exceptions[1 + atomicAdd(exceptions, 1)] = row;
    }
}

extern "C" __global__ void decision_exception_rows(DECISION_PARAMETERS) {
    const int n = exceptions[0];
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < n; j += gridDim.x * blockDim.x) {
        const int row = exceptions[1 + j], id = live[row];
        const auto& b = *reinterpret_cast<const Battle*>(packed_address(arena, id));
        training_battle::prepare_row(b, row, prefixes[id], *value_mode != 0, weights, bits,
            keys, sources, targets, meta, allocator, raw, cat, legal, selected, remaining, masks, capacity);
    }
}
#undef DECISION_PARAMETERS
