// A branch carries its latest relic input through compaction and frame retries.
// Each 32-channel half is owned by one warp and can be regenerated independently.
#pragma once
#include "training/relic_vector.cuh"

extern "C" __global__ void training_chain_inputs(
    unsigned char* arena, const int* live, const int* worlds, const int* prefixes,
    const unsigned long long* weights, const int* meta, int* allocator, const float* raw,
    const int* cat, int* legal, const int* relics, const float* counters, const float* inputs,
    const int* count, const int* value_mode, const unsigned* masks, float* features, long long* symbols,
    long long* slots, bool* present, long long* queries, int* blocks1, int* blocks2, int* owners,
    long long* starts, long long* lengths, int* query_map, float* scores, int* totals,
    training_battle::RelicHalf* state, const unsigned long long* generation,
    int roots, int tokens, int query_capacity, int first_blocks, int second_blocks) {
    if (allocator[2] & 3) return;
    __shared__ training_battle::RowScratch scratch;
    for (int row = blockIdx.x; row < *count; row += gridDim.x) {
        const int lane = live[row], root = worlds[row] % roots;
        const auto& b = *reinterpret_cast<const sts::BattleContext*>(packed_address(arena, lane));
        training_battle::write_row(training_battle::Block{}, scratch, b, row, prefixes[lane], *value_mode != 0,
            weights, meta, allocator, raw, cat, legal, relics + root*deck_input::RELIC_WIDTH,
            counters + root*deck_input::RELIC_WIDTH, inputs + lane*68, masks, features, symbols,
            slots, present, queries, blocks1, blocks2, owners, starts, lengths, query_map, scores,
            totals, tokens, query_capacity, first_blocks, second_blocks,
            training_battle::ChainRelics{state + 2*lane, generation[root], root});
        __syncthreads();
    }
}
