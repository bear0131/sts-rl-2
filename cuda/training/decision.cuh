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
  __shared__ deck_input::IntentFields intents[5];
  __shared__ int token_slot[deck_input::TOKENS];
  __shared__ int token_base, query_base, block1_base, block2_base, overflow;
  const int tid = threadIdx.x;
  for (int row = blockIdx.x; row < *count; row += gridDim.x) {
    const int actions = meta[row * 4], start = meta[row * 4 + 2];
    for (int a = tid; a < actions; a += blockDim.x)
      owners[start + a] = row;
    if (tid < 32) {
      int *buttons = legal + row * 198;
      const unsigned word = tid < 7 ? unsigned(buttons[tid]) : 0u;
      __syncwarp();
      for (int w = 0; w < 7; ++w) {
        const unsigned mask = __shfl_sync(0xffffffffu, word, w);
        if (w * 32 + tid < 198)
          buttons[w * 32 + tid] = (mask >> tid) & 1u;
      }
    }
    if (actions == 1 && !*value_mode) {
      if (tid < 4)
        starts[row * 4 + tid] = lengths[row * 4 + tid] = 0;
      if (tid == 0)
        scores[start] = 0.f;
      __syncthreads();
      continue;
    }

    const unsigned *visible = slot_masks + row * 8, *requested = visible + 4;
    const int nt = meta[row * 4 + 1];
    const int nq = __popc(requested[0]) + __popc(requested[1]) +
                   __popc(requested[2]) + __popc(requested[3]);
    const int n1 = (nt + 15) / 16, n2 = (nq + 15) / 16;
    if (tid == 0) {
      token_base = atomicAdd(totals, nt);
      query_base = atomicAdd(totals + 1, nq);
      block1_base = atomicAdd(totals + 2, n1);
      block2_base = atomicAdd(totals + 3, n2);
      atomicAdd(totals + 4, 1);
      overflow = (token_base > token_capacity - nt ? 4 : 0) |
                 (query_base > query_capacity - nq ? 8 : 0) |
                 (block1_base > block1_capacity - n1 ? 16 : 0) |
                 (block2_base > block2_capacity - n2 ? 32 : 0);
      if (overflow)
        atomicOr(allocator + 2, overflow);
      long long *at = starts + row * 4, *n = lengths + row * 4;
      at[0] = token_base;
      at[1] = query_base;
      at[2] = block1_base;
      at[3] = block2_base;
      n[0] = nt;
      n[1] = nq;
      n[2] = n1;
      n[3] = n2;
    }
    __syncthreads();
    if (overflow) {
      __syncthreads();
      continue;
    }
    const int lane = live[row], prefix = prefixes[lane];
    const auto &battle = *reinterpret_cast<const sts::BattleContext *>(
        packed_address(arena, lane));
    const bool native = deck_input::native_turn(battle, prefix, *value_mode);
    if (native && tid < 5)
      intents[tid] = deck_input::normal_intent(battle, tid);
    for (int sl = tid; sl < 161; sl += blockDim.x) {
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
          token_slot[t] = sl;
          symbols[token_base + t] = 0;
          slots[token_base + t] = sl < 33 ? sl : 33;
          present[token_base + t] = (visible[w] & bit) != 0;
          if (requested[w] & bit) {
            query = q;
            queries[query_base + q] = token_base + t;
          }
        }
      }
      query_map[row * 161 + sl] = query;
    }
    if (tid < n1) {
      blocks1[(block1_base + tid) * 2] = row;
      blocks1[(block1_base + tid) * 2 + 1] = tid * 16;
    }
    if (tid < n2) {
      blocks2[(block2_base + tid) * 2] = row;
      blocks2[(block2_base + tid) * 2 + 1] = tid * 16;
    }
    __syncthreads();
    const int root = worlds[row] % roots;
    auto embed = [&](auto scalars, auto categories) {
      const int dim = tid % 64;
      for (int t = tid / 64; t < nt; t += blockDim.x / 64) {
        float *out = features + (static_cast<long long>(token_base) + t) * 128;
        out[dim] = deck_input::token<true>(
            battle, weights, scalars, categories, inputs + lane * 68,
            relics + root * deck_input::RELIC_WIDTH,
            counters + root * deck_input::RELIC_WIDTH, prefix, token_slot[t],
            dim);
        out[64 + dim] = 0.f;
      }
    };
    if (native)
      embed(deck_input::NormalScalars{battle, intents},
            deck_input::NormalCategories{battle, intents});
    else
      embed(raw + row * deck_input::RAW, cat + row * deck_input::CAT);
    __syncthreads();
  }
}
