#pragma once
#include "training/policy_writer.cuh"
namespace training_battle {
template<bool scalar_buttons = false, class ActionStore = deck_input::LocalActions>
inline void prepare_row(const sts::BattleContext &battle, int row, int prefix, bool value_mode,
    const unsigned long long *weights, unsigned *bits, int *keys,
    int *sources, int *targets, int *meta, int *allocator, float *raw,
    int *cat, int *legal, float *selected, int *remaining, unsigned *slots,
    int action_capacity, ActionStore store = {}) {
  auto emit = [&](const auto &actions) {
    deck_input::prepare<true, true, scalar_buttons>(
        battle, actions, row, prefix, weights, bits, keys, sources, targets,
        nullptr, nullptr, nullptr, meta, nullptr, allocator, action_capacity, 0,
        raw, cat, legal, selected, remaining, value_mode, slots, store);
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
} // namespace training_battle
