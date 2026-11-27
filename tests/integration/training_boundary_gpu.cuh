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
