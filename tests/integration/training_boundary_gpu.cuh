#include "bridge_common.h"
#include "deck_inputs.cuh"
#include "training/normal_actions.cuh"

static inline unsigned char *packed_address(unsigned char *arena, int i) {
    return reinterpret_cast<unsigned char *>(reinterpret_cast<const Word *>(arena)[i]);
}
#include "training/decision.cuh"
#include "training/boundary.cuh"
#include "training/role_inputs.cuh"
#include "training/successor_block.cuh"
#ifdef STS_PLAIN_DECISION
#include "training/branch_inputs.cuh"
#endif

#if defined(STS_TRAINING_BATTLE) && !defined(STS_FLAT_RULES)
extern bool advanceProgram(Battle &);
#endif
static inline void settle(Battle *states, const unsigned *header, int *prefix, unsigned *chosen,
                          int *status, int row) {
    for (unsigned depth = 0; depth < header[row * 10 + 3]; ++depth) {
        start_step(states, header, prefix, chosen, status, depth, row);
        if (status[row]) {
#if defined(STS_TRAINING_BATTLE) && !defined(STS_FLAT_RULES)
            if (!advanceProgram(states[row]))
#endif
                states[row].executeActions();
        }
    }
}
extern "C" __global__ void boundary_layout(int *out) {
    out[0] = sizeof(Battle); out[1] = deck_input::RAW; out[2] = deck_input::CAT;
    out[3] = deck_input::RELIC_WIDTH; out[4] = sizeof(training_battle::BoundaryBuffers);
}
extern "C" __global__ void boundary_settle(Battle *b, const unsigned *h, int *prefix, unsigned *chosen,
                                           int *status, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) settle(b, h, prefix, chosen, status, i);
}
#ifdef STS_PLAIN_DECISION
using BranchInputs = training_battle::BranchInputs;
extern "C" __global__ void branch_input_size(int* size) { *size = sizeof(BranchInputs); }

// operation: 0 = admit/observe, 1 = advance/observe, 2 = observe existing.
// The native arena and the persistent model inputs share the physical lane.
// A single block finishes all effects (including forced moves) before reading
// or publishing the next decision. There is no intervening batch-wide reset.
extern "C" __global__ void branch_rule_inputs(Battle* battles, const unsigned* header,
    int* prefixes, unsigned* chosen, int* status, const int* physical, BranchInputs* inputs,
    const training_battle::BoundaryBuffers* buffers, int* counts, int operation, int mode,
    int n, int ac, int tc, int qc, int b1, int b2) {
    const int row = blockIdx.x;
    if (row >= n) return;
    const int lane = physical[row], tid = threadIdx.x;
    auto& state = inputs[lane];
    auto& battle = battles[lane];
    const auto& io = *buffers;
    if (!tid) {
        if (operation == 0) state.admit();
#ifdef STS_TRACK_PILES
        const unsigned previous_piles = state.valid[0];
#endif
        if (operation == 1) {
            for (unsigned k = 0; k < header[lane*10+3]; ++k) {
                const int before = prefixes[lane];
                const auto old_mode = battle.inputState;
                start_step(battles, header, prefixes, chosen, status, k, lane);
                const unsigned bits = chosen[lane];
                const NativeAction action(bits);
                if ((bits >> 29) == 7 || action.getActionType() == sts::search::kSelectNext) {
                    state.select(before, prefixes[lane]);
                    ++counts[lane*5];
                } else if (status[lane] && old_mode == sts::InputState::PLAYER_NORMAL &&
                           action.getActionType() == NativeType::CARD && battle.tryPlainPlayerCard()) {
                    state.played_plain_card();
                    ++counts[lane*5+1];
                } else {
                    if (status[lane]) battle.executeActions();
                    state.discard_vectors();
                    ++counts[lane*5+2];
                }
            }
        }
#ifdef STS_TRACK_PILES
        state.follow_piles(battle, previous_piles);
#endif
        if (mode >= 0)
            training_battle::prepare_row(battle, row, prefixes[lane], mode != 0, io.weights,
                io.bits, io.keys, io.sources, io.targets, io.meta, io.allocator, io.raw, io.cat,
                io.legal, io.selected, io.remaining, io.masks, ac, training_battle::BranchActions{&state});
    }
    __syncthreads();
    if (mode < 0 || !io.meta[row*4+3]) return;
    __shared__ training_battle::RowScratch scratch;
    training_battle::write_row(training_battle::Block{}, scratch, battle, row, prefixes[lane],
        mode != 0, io.weights, io.meta, io.allocator, io.raw, io.cat, io.legal,
        io.relics + lane*deck_input::RELIC_WIDTH, io.counters + lane*deck_input::RELIC_WIDTH,
        io.inputs + lane*68, io.masks, io.features, io.symbols, io.slots, io.present, io.queries,
        io.blocks1, io.blocks2, io.owners, io.starts, io.lengths, io.query_map, io.scores, io.totals,
        tc, qc, b1, b2, training_battle::BranchVectors{&state, lane});
    __syncthreads();
    if ((io.meta[row*4] != 1 || mode) && !scratch.overflow && tid < 4) {
        const unsigned used = io.masks[row*8+tid] | io.masks[row*8+4+tid];
        const unsigned old = state.valid[tid];
        atomicAdd(counts + lane*5+3, __popc(used & old));
        atomicAdd(counts + lane*5+4, __popc(used & ~old));
        state.valid[tid] = old | used;
    }
}
#endif
template<bool advance>
__device__ void boundary_tile(Battle *b, const unsigned *h, int *prefix, unsigned *chosen, int *status,
                              const training_battle::BoundaryBuffers *io, int mode, int n,
                              training_battle::Capacity cap) {
    // Several independent branches share a block. Each warp owns both its
    // writable state and its output row all the way to the policy boundary.
    const int warp = threadIdx.x >> 5;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (i >= n) return;
    if constexpr (advance) {
        if ((threadIdx.x & 31) == 0) settle(b, h, prefix, chosen, status, i);
        __syncwarp();
    }
    if (mode < 0) return;
    __shared__ training_battle::RowScratch scratch[4];
    training_battle::emit_boundary(b[i], i, i, i, prefix[i], mode != 0, *io, cap, scratch[warp]);
}
#define BOUNDARY_PARAMETERS Battle *b, const unsigned *h, int *prefix, unsigned *chosen, int *status, \
    const training_battle::BoundaryBuffers *io, int mode, int n, int ac, int tc, int qc, int b1, int b2
extern "C" __global__ void boundary_fused(BOUNDARY_PARAMETERS) {
    boundary_tile<true>(b, h, prefix, chosen, status, io, mode, n, {ac, tc, qc, b1, b2});
}
extern "C" __global__ void boundary_write(BOUNDARY_PARAMETERS) {
    boundary_tile<false>(b, h, prefix, chosen, status, io, mode, n, {ac, tc, qc, b1, b2});
}
extern "C" __global__ void boundary_successor_block(BOUNDARY_PARAMETERS) {
    const int i=blockIdx.x;
    if (i>=n || mode<0) return;
    __shared__ training_battle::SuccessorScratch s;
    training_battle::successor_block(b[i],i,i,i,prefix[i],mode!=0,*io,{ac,tc,qc,b1,b2},s);
}
extern "C" __global__ void boundary_plan(BOUNDARY_PARAMETERS) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n || mode < 0) return;
    __shared__ training_battle::RowScratch scratch[4];
    training_battle::emit_boundary<true>(b[row], row, row, row, prefix[row], mode != 0, *io,
        {ac, tc, qc, b1, b2}, scratch[threadIdx.x >> 5]);
}
#undef BOUNDARY_PARAMETERS

template<training_battle::FeatureFamily family>
__device__ void successor_features(Battle *b, const int *prefix,
                                   const training_battle::BoundaryBuffers *io, int mode, int n) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (row >= n || mode != 0 || io->allocator[2] || io->meta[row * 4] <= 1 ||
        !deck_input::native_turn(b[row], prefix[row], false)) return;
    __shared__ deck_input::IntentFields intents[4][5];
    training_battle::write_family<family>(b[row], row, row, row, prefix[row], *io,
                                         intents[threadIdx.x >> 5]);
}
#define FEATURE_KERNEL(family) \
extern "C" __global__ void boundary_##family(Battle *b, int *prefix, \
        const training_battle::BoundaryBuffers *io, int mode, int n) { \
    successor_features<training_battle::FeatureFamily::family>(b, prefix, io, mode, n); \
}
FEATURE_KERNEL(player)
FEATURE_KERNEL(monsters)
FEATURE_KERNEL(cards_and_potions)
FEATURE_KERNEL(relics)
FEATURE_KERNEL(piles)
#undef FEATURE_KERNEL
