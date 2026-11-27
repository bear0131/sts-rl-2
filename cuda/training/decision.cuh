#include "training/policy_row.cuh"
// GPU branches end at a decision or a leaf. At a decision, enumerate legal
// actions once, then embed the visible state into its final ragged model row.
extern "C" __global__ void
training_decision(unsigned char *arena, const int *live, const int *prefixes,
                  const unsigned long long *weights, unsigned *bits, int *keys,
                  int *sources, int *targets, int *meta, int *allocator,
                  float *raw, int *cat, int *legal, float *selected,
                  int *remaining, const int *count, const int *value_mode,
                  unsigned *slots, int action_capacity) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= *count)
    return;
  const int lane = live[row], prefix = prefixes[lane];
  const auto &battle = *reinterpret_cast<const sts::BattleContext *>(
      packed_address(arena, lane));
  training_battle::prepare_row(battle, row, prefix, *value_mode != 0, weights,
      bits, keys, sources, targets, meta, allocator, raw, cat, legal, selected,
      remaining, slots, action_capacity);
}

extern "C" __global__ void training_policy_inputs(
    unsigned char *arena, const int *live, const int *worlds,
    const int *prefixes, const unsigned long long *weights, const int *meta,
    int *allocator, const float *raw, const int *cat, int *legal,
    const int *relics, const float *counters, const float *inputs,
    const int *count, const int *value_mode, const unsigned *slot_masks,
    float *features, long long *symbols, long long *slots, bool *present,
    long long *queries, int *blocks1, int *blocks2, int *owners,
    long long *starts, long long *lengths, int *query_map, float *scores,
    int *totals, int roots, int token_capacity, int query_capacity,
    int block1_capacity, int block2_capacity) {
  if (allocator[2] & 3)
    return;
  __shared__ training_battle::RowScratch scratch;
  for (int row = blockIdx.x; row < *count; row += gridDim.x) {
    const int lane = live[row], root = worlds[row] % roots;
    const auto &battle = *reinterpret_cast<const sts::BattleContext *>(packed_address(arena, lane));
    training_battle::write_row(training_battle::Block{}, scratch, battle, row,
        prefixes[lane], *value_mode != 0, weights, meta, allocator, raw, cat,
        legal, relics + root * deck_input::RELIC_WIDTH,
        counters + root * deck_input::RELIC_WIDTH, inputs + lane * 68, slot_masks,
        features, symbols, slots, present, queries, blocks1, blocks2, owners, starts,
        lengths, query_map, scores, totals, token_capacity, query_capacity,
        block1_capacity, block2_capacity);
    __syncthreads();
  }
}
