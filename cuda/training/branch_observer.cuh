// Adapter for the existing live scheduler. The simulator publishes one count
// for all decisions and one for decisions which changed only the prefix.
#pragma once
#include "training/branch_vector_cache.cuh"
#ifdef STS_NORMAL_TURNS
#include "training/normal_turn_row.cuh"
#endif

extern "C" __global__ void branch_live_size(int* size) { *size = sizeof(training_battle::LiveInputs); }
#ifdef STS_FRAME_SELECTIONS
extern "C" __global__ void branch_frame_selection_layout(int* cached_slots) {
    *cached_slots = training_battle::BranchInputs::cached_slots;
}
#endif
extern "C" __global__ void branch_live_legal_layout(int* word) {
    training_battle::LiveInputs layout;
    const auto* begin = reinterpret_cast<const unsigned char*>(&layout);
    const auto* mask = reinterpret_cast<const unsigned char*>(layout.row.legal);
    *word = (mask - begin) / sizeof(unsigned);
}

extern "C" __global__ void branch_live_decision(unsigned char* arena, const int* live, const int* prefixes,
    const unsigned long long* weights, unsigned* bits, int* keys, int* sources, int* targets, int* meta,
    int* allocator, float* raw, int* cat, int* legal, float* selected, int* remaining, const int* count,
    const int* mode, unsigned* slots, training_battle::LiveInputs* states, const int* roots,
    const unsigned long long* generations, const unsigned long long* stats, int capacity, int stat_width) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row >= *count) return;
    const int lane = live[row], root = roots[lane];
    const auto& b = *reinterpret_cast<const sts::BattleContext*>(packed_address(arena,lane));
    const auto* step = stats + static_cast<long long>(lane)*stat_width;
    auto& state = states[lane];
    training_battle::follow_rules(state, b, root, generations[root], step[0]-step[11], prefixes[lane], *mode);
    training_battle::prepare_row(b,row,prefixes[lane],*mode != 0,weights,bits,keys,sources,targets,
        meta,allocator,raw,cat,legal,selected,remaining,slots,capacity,training_battle::LiveActions{{&state.row}});
}

#ifdef STS_SCALAR_BUTTONS
// The two optional source/target output pointers use the same launch ABI as
// branch_live_decision. Here the student reads one button and a query mask.
extern "C" __global__ void branch_button_decision(unsigned char* arena, const int* live, const int* prefixes,
    const unsigned long long* weights, unsigned* bits, int* buttons, int*, int*, int* meta,
    int* allocator, float* raw, int* cat, int* legal, float* selected, int* remaining, const int* count,
    const int* mode, unsigned* slots, training_battle::LiveInputs* states, const int* roots,
    const unsigned long long* generations, const unsigned long long* stats, int capacity, int stat_width) {
    const int row = blockIdx.x*blockDim.x+threadIdx.x;
    if (row >= *count) return;
    const int lane = live[row], root = roots[lane];
    const auto& b = *reinterpret_cast<const sts::BattleContext*>(packed_address(arena,lane));
    const auto* step = stats + static_cast<long long>(lane)*stat_width;
    auto& state = states[lane];
    training_battle::follow_rules(state,b,root,generations[root],step[0]-step[11],prefixes[lane],*mode);
    training_battle::prepare_row<true>(b,row,prefixes[lane],*mode != 0,weights,bits,buttons,nullptr,nullptr,
        meta,allocator,raw,cat,legal,selected,remaining,slots,capacity,training_battle::LiveActions{{&state.row}});
}
#endif

extern "C" __global__ void branch_live_input_view(unsigned char* arena, const int* live, const int* worlds,
    const int* prefixes, const unsigned long long* weights, const int* meta, int* allocator, const float* raw,
    const int* cat, int* legal, const int* relics, const float* counters, const float* inputs, const int* count,
    const int* mode, const unsigned* masks, float* features, long long* offsets, long long* slots, bool* present,
    long long* queries, int* blocks1, int* blocks2, int* owners, long long* starts, long long* lengths,
    int* query_map, float* scores, int* totals, training_battle::LiveInputs* states, int roots,
    int tokens, int query_capacity, int first_blocks, int second_blocks) {
    if (allocator[2] & 3) return;
    __shared__ training_battle::RowScratch scratch;
    for (int row = blockIdx.x; row < *count; row += gridDim.x) {
        const int lane = live[row], root = worlds[row] % roots, tid = threadIdx.x;
        auto& state = states[lane].row;
        const auto& b = *reinterpret_cast<const sts::BattleContext*>(packed_address(arena,lane));
        const long long base = static_cast<long long>(lane)*sizeof(training_battle::LiveInputs)/sizeof(float);
        training_battle::write_row<false,false,true>(training_battle::Block{},scratch,b,row,prefixes[lane],*mode != 0,weights,
            meta,allocator,raw,cat,legal,relics+root*deck_input::RELIC_WIDTH,counters+root*deck_input::RELIC_WIDTH,
            inputs+lane*68,masks,features,offsets,slots,present,queries,blocks1,blocks2,owners,starts,lengths,
            query_map,scores,totals,tokens,query_capacity,first_blocks,second_blocks,
            training_battle::LiveVectors{{&state,0},base,states+lane});
        __syncthreads();
        if ((meta[row*4] != 1 || *mode) && !scratch.overflow && tid < 4) {
            const unsigned used = masks[row*8+tid] | masks[row*8+4+tid];
#ifdef STS_FRAME_SELECTIONS
            if (tid == 0) state.valid[0] |= used & ((1u << training_battle::BranchInputs::cached_slots) - 1);
#else
            state.valid[tid] |= used;
#endif
        }
        __syncthreads();
    }
}
