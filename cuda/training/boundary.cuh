// One warp owns a successor. Normal battle actions are emitted in public-button
// order, directly from the card, potion and target slots updated by the rules.
#pragma once
#include "training/policy_row.cuh"

namespace training_battle {
struct BoundaryBuffers {
  const unsigned long long *weights;
  unsigned *bits;
  int *keys, *sources, *targets, *meta, *allocator;
  float *raw;
  int *cat, *legal;
  float *selected;
  int *remaining;
  unsigned *masks;
  const int *relics;
  const float *counters, *inputs;
  float *features;
  long long *symbols, *slots;
  bool *present;
  long long *queries;
  int *blocks1, *blocks2, *owners;
  long long *starts, *lengths;
  int *query_map;
  float *scores;
  int *totals;
};
struct Capacity { int actions, tokens, queries, blocks1, blocks2; };

inline void prepare_normal(const sts::BattleContext &b, int row, int prefix,
                           const BoundaryBuffers &io, int limit) {
  using namespace sts;
  using namespace sts::search;
  constexpr unsigned all = 0xffffffffu;
  const int lane = threadIdx.x & 31, group = lane - 1;
  const int pending = split_target::pending(prefix);
  const bool capped = b.player.cardsPlayedThisTurn >= device_state::TURN_CARD_LIMIT;
  const unsigned enemies = __ballot_sync(all, lane < b.monsters.monsterCount &&
                                        b.monsters.arr[lane].isTargetable());
  const bool may_play = __shfl_sync(all, lane == 0 && !capped && b.isCardPlayAllowed(), 0);
  unsigned candidates = 0;
  if (lane == 0) {
    deck_input::validate_native_turn(b);
    if (pending < 0) candidates = 1;
  } else if (!capped && group < 15 && (pending < 0 || pending == group)) {
    if (group < b.cards.cardsInHand && may_play) {
      const auto &card = b.cards.hand[group];
      if (card.canUseOnAnyTarget(b)) candidates = card.requiresTarget() ? enemies : 32u;
    } else if (group >= 10 && group < 10 + b.potionCapacity) {
      const int slot = group - 10;
      const auto p = b.potions[slot];
      if (p != Potion::INVALID && p != Potion::EMPTY_POTION_SLOT && b.canDrinkPotion(slot))
        candidates = potionRequiresTarget(p) ? enemies : 32u;
    }
    if (pending >= 0) candidates &= 31u;
    else if (prefix & split_target::mode) candidates &= -candidates;
  }

  const int count = __popc(candidates);
  int inclusive = count;
  for (int shift = 1; shift < 32; shift *= 2) {
    int earlier = __shfl_up_sync(all, inclusive, shift);
    if (lane >= shift) inclusive += earlier;
  }
  const int total = __shfl_sync(all, inclusive, 31);
  int start = 0;
  if (!lane) {
    device_state::require(total > 0);
    start = atomicAdd(io.allocator, total);
    atomicMax(io.allocator + 4, total);
    int *m = io.meta + row * 4;
    m[0] = total; m[1] = 0; m[2] = start; m[3] = 0;
    if (start > limit - total) atomicOr(io.allocator + 2, 1);
  }
  start = __shfl_sync(all, start, 0);
  if (start > limit - total) return;

  unsigned buttons[3]{}, requested = 1;
  int at = start + inclusive - count;
  while (candidates) {
    const int t = __ffs(candidates) - 1;
    candidates &= candidates - 1;
    unsigned action = sts::search::Action(ActionType::END_TURN).bits;
    int id = 0, source = -1, target = -1;
    if (lane) {
      const auto type = group < 10 ? ActionType::CARD : ActionType::POTION;
      const int index = group < 10 ? group : group - 10;
      action = (t == 5 ? sts::search::Action(type, index) : sts::search::Action(type, index, t)).bits;
      id = split_target::project(1 + 6 * group + t, prefix, action);
      device_state::require(id > 0 && id <= 90);
      if (pending >= 0) source = 10 + id;
      else {
        source = split_target::source((id - 1) / 6);
        const int projected_target = (id - 1) % 6;
        if (projected_target < 5) target = 11 + projected_target;
      }
    }
    buttons[id / 32] |= 1u << (id % 32);
    if (source >= 0) requested |= 1u << source;
    if (target >= 0) requested |= 1u << target;
    io.bits[at] = action;
    for (int j = 0; j < 10; ++j) {
      io.keys[at * 10 + j] = j ? -1 : id;
      io.sources[at * 10 + j] = j ? -1 : source;
    }
    io.targets[at++] = target;
  }
  for (int j = 0; j < 3; ++j) {
    const unsigned mask = __reduce_or_sync(all, buttons[j]);
    if (lane == j) io.legal[row * 198 + j] = int(mask);
  }
  if (lane >= 3 && lane < 7) io.legal[row * 198 + lane] = 0;
  if (total == 1) {
    if (!lane) io.meta[row * 4 + 3] = 1;
    return;
  }
  const int level = lane < b.cards.cardsInHand ? b.cards.hand[lane].getUpgradeCount() + 1 : 1;
  const int needed = __reduce_max_sync(all, level);
  if (needed > deck_input::upgrade_levels(io.weights)[0]) {
    if (!lane) { atomicMax(io.allocator + 3, needed); atomicOr(io.allocator + 2, 66); }
    return;
  }

  unsigned visible = 1u | (15u << 21);
  if (lane < b.cards.cardsInHand) visible |= 1u << (1 + lane);
  if (lane < b.monsters.monsterCount && b.monsters.arr[lane].id != MonsterId::INVALID &&
      int(b.monsters.arr[lane].id) != 0) visible |= 1u << (11 + lane);
  if (lane < b.potionCapacity && int(b.potions[lane]) > 1) visible |= 1u << (16 + lane);
  if (pending >= 0) visible |= 1u << 25;
  visible = __reduce_or_sync(all, visible);
  requested = __reduce_or_sync(all, requested);
  if (lane < 10) io.selected[row * 10 + lane] = 0;
  if (lane < 8) io.masks[row * 8 + lane] = lane == 0 ? visible : lane == 4 ? requested : 0;
  if (!lane) {
    io.remaining[row] = 0;
    const int entities = __popc(visible | requested);
    io.meta[row * 4 + 1] = entities; io.meta[row * 4 + 3] = 1;
    atomicMax(io.allocator + 3, entities);
  }
}

template<bool separate_normal_features = false>
inline void emit_boundary(const sts::BattleContext &battle, int row, int root, int lane,
                          int prefix, bool value,
                          const BoundaryBuffers &io, Capacity cap, RowScratch &scratch) {
  Warp group;
  if (!value && deck_input::native_turn(battle, prefix, false) && parallel_capable(battle)) {
    prepare_normal(battle, row, prefix, io, cap.actions);
  } else if (group.lane() == 0) {
    prepare_row(battle, row, prefix, value, io.weights, io.bits, io.keys, io.sources,
                io.targets, io.meta, io.allocator, io.raw, io.cat, io.legal, io.selected,
                io.remaining, io.masks, cap.actions);
  }
  group.sync();
  if (!io.meta[row * 4 + 3]) return;
  write_row<separate_normal_features>(group, scratch, battle, row, prefix, value, io.weights, io.meta, io.allocator,
            io.raw, io.cat, io.legal, io.relics + root * deck_input::RELIC_WIDTH,
            io.counters + root * deck_input::RELIC_WIDTH, io.inputs + lane * 68,
            io.masks, io.features, io.symbols, io.slots, io.present, io.queries,
            io.blocks1, io.blocks2, io.owners, io.starts, io.lengths, io.query_map,
            io.scores, io.totals, cap.tokens, cap.queries, cap.blocks1, cap.blocks2);
}
} // namespace training_battle
