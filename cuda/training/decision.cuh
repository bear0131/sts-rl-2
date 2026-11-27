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
  auto emit = [&](const auto &actions) {
    deck_input::prepare<true, true>(
        battle, actions, row, prefix, weights, bits, keys, sources, targets,
        nullptr, nullptr, nullptr, meta, nullptr, allocator, action_capacity, 0,
        raw, cat, legal, selected, remaining, *value_mode != 0, slots);
  };
  if (parallel_capable(battle)) {
    const int group = split_target::pending(prefix);
    emit(sts::search::normal_legal(battle, group,
                                   (prefix & split_target::mode) && group < 0));
  } else {
    emit(sts::search::autoregressiveActions(battle,
                                            prefix & split_target::hand_mask));
  }
}

#include "training/flat_inputs.cuh"
