// Cooperative writers for one decision, shared by the search frame and the
// rule-to-input path. All lanes in a group must own the same branch.
#pragma once
namespace training_battle {
struct NoChainVectors { static constexpr bool active = false, indexed = false; };
struct Block {
  int lane() const { return threadIdx.x; }
  int width() const { return blockDim.x; }
  void sync() const { __syncthreads(); }
};
struct Warp {
  int lane() const { return threadIdx.x & 31; }
  int width() const { return 32; }
  void sync() const { __syncwarp(); }
};
struct RowScratch {
  deck_input::IntentFields intents[5];
  int token_slot[deck_input::TOKENS];
  int token_base, query_base, block1_base, block2_base, overflow;
};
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

template<bool separate_normal_features = false, bool layout_only = false, bool branch_legal = false, class Group,
         class Carried = NoChainVectors>
inline void write_row(Group group, RowScratch &scratch, const sts::BattleContext &battle,
    int row, int prefix, bool value_mode, const unsigned long long *weights,
    const int *meta, int *allocator, const float *raw, const int *cat, int *legal,
    const int *root_relics, const float *root_counters, const float *input,
    const unsigned *slot_masks, float *features, long long *symbols, long long *slots,
    bool *present, long long *queries, int *blocks1, int *blocks2, int *owners,
    long long *starts, long long *lengths, int *query_map, float *scores, int *totals,
    int token_capacity, int query_capacity, int block1_capacity, int block2_capacity,
    Carried carried = {}) {
  const int tid = group.lane();
  const int actions = meta[row * 4], start = meta[row * 4 + 2];
  for (int a = tid; a < actions; a += group.width())
    owners[start + a] = row;
  if (!branch_legal && tid < 32) {
    int *buttons = legal + row * 198;
    const unsigned word = tid < 7 ? unsigned(buttons[tid]) : 0u;
    __syncwarp();
    for (int w = 0; w < 7; ++w) {
      const unsigned mask = __shfl_sync(0xffffffffu, word, w);
      if (w * 32 + tid < 198)
        buttons[w * 32 + tid] = (mask >> tid) & 1u;
    }
  }
  if (actions == 1 && !value_mode) {
    if (tid < 4)
      starts[row * 4 + tid] = lengths[row * 4 + tid] = 0;
    if (tid == 0)
      scores[start] = 0.f;
    group.sync();
    return;
  }

  const unsigned *visible = slot_masks + row * 8, *requested = visible + 4;
  const int nt = meta[row * 4 + 1];
  const int nq = __popc(requested[0]) + __popc(requested[1]) +
                 __popc(requested[2]) + __popc(requested[3]);
  const int n1 = (nt + 15) / 16, n2 = (nq + 15) / 16;
  if (tid == 0) {
    scratch.token_base = atomicAdd(totals, nt);
    scratch.query_base = atomicAdd(totals + 1, nq);
    scratch.block1_base = atomicAdd(totals + 2, n1);
    scratch.block2_base = atomicAdd(totals + 3, n2);
    atomicAdd(totals + 4, 1);
    scratch.overflow = (scratch.token_base > token_capacity - nt ? 4 : 0) |
               (scratch.query_base > query_capacity - nq ? 8 : 0) |
               (scratch.block1_base > block1_capacity - n1 ? 16 : 0) |
               (scratch.block2_base > block2_capacity - n2 ? 32 : 0);
    if (scratch.overflow)
      atomicOr(allocator + 2, scratch.overflow);
    long long *at = starts + row * 4, *n = lengths + row * 4;
    at[0] = scratch.token_base;
    at[1] = scratch.query_base;
    at[2] = scratch.block1_base;
    at[3] = scratch.block2_base;
    n[0] = nt;
    n[1] = nq;
    n[2] = n1;
    n[3] = n2;
  }
  group.sync();
  if (scratch.overflow) {
    group.sync();
    return;
  }


  const bool native = deck_input::native_turn(battle, prefix, value_mode);
  if (!separate_normal_features && native && tid < 5)
    scratch.intents[tid] = deck_input::normal_intent(battle, tid);
  for (int sl = tid; sl < 161; sl += group.width()) {
    int query = -1;
    if (sl < deck_input::TOKENS) {
      const int w = sl / 32;
      const unsigned bit = 1u << (sl % 32), used = visible[w] | requested[w];
      if (used & bit) {
        int t = __popc(used & (bit - 1)),
            q = __popc(requested[w] & (bit - 1));
        for (int j = 0; j < w; ++j) {
          t += __popc(visible[j] | requested[j]);
          q += __popc(requested[j]);
        }
        scratch.token_slot[t] = sl;
        if constexpr (Carried::indexed) {
          symbols[scratch.token_base + t] = sl < Carried::cached_slots ? carried.offset(sl) : -1;
        } else
          symbols[scratch.token_base + t] = 0;
        slots[scratch.token_base + t] = sl < 33 ? sl : 33;
        present[scratch.token_base + t] = (visible[w] & bit) != 0;
        if (requested[w] & bit) {
          query = q;
          queries[scratch.query_base + q] = scratch.token_base + t;
        }
      }
    }
    query_map[row * 161 + sl] = query;
  }
  if (tid < n1) {
    blocks1[(scratch.block1_base + tid) * 2] = row;
    blocks1[(scratch.block1_base + tid) * 2 + 1] = tid * 16;
  }
  if (tid < n2) {
    blocks2[(scratch.block2_base + tid) * 2] = row;
    blocks2[(scratch.block2_base + tid) * 2 + 1] = tid * 16;
  }
  group.sync();

  if constexpr (layout_only) return;
  if constexpr (separate_normal_features) {
    if (native) return;
  }
  auto embed = [&](auto scalars, auto categories) {
    for (int k = tid; k < nt * 64; k += group.width()) {
      const int t = k / 64, dim = k % 64;
      if constexpr (Carried::indexed) {
        if constexpr (Carried::cached_slots < deck_input::TOKENS) {
          const int slot = scratch.token_slot[t];
          if (slot >= Carried::cached_slots) {
            features[(static_cast<long long>(scratch.token_base) + t) * 128 + dim] =
                deck_input::token<true>(battle, weights, scalars, categories, input,
                                        root_relics, root_counters, prefix, slot, dim);
            continue;
          }
        }
        carried.update(battle, weights, scalars, categories, input, root_relics,
                       root_counters, prefix, scratch.token_slot[t], dim);
        continue;
      }
      float *out = features + (static_cast<long long>(scratch.token_base) + t) * 128;
      if constexpr (Carried::active && !Carried::indexed) {
        if (carried.owns(scratch.token_slot[t])) {
          out[dim] = carried.channel(battle, weights, scalars, categories, input, root_relics,
                                     root_counters, prefix, scratch.token_slot[t], dim);
          out[64 + dim] = 0.f;
          continue;
        }
      }
      out[dim] = deck_input::token<true>(
          battle, weights, scalars, categories, input,
          root_relics,
          root_counters, prefix, scratch.token_slot[t],
          dim);
      out[64 + dim] = 0.f;
    }
  };
  if (native)
    embed(deck_input::NormalScalars{battle, scratch.intents},
          deck_input::NormalCategories{battle, scratch.intents});
  else
    embed(raw + row * deck_input::RAW, cat + row * deck_input::CAT);
}
} // namespace training_battle
