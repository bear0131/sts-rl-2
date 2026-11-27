// Allocate the final output slices per decision. A warp publishes a whole
// decision, including its logical-to-packed map, before token encoding starts.
struct TrainingTokenJob { int row, slot; };

extern "C" __global__ void training_plan_inputs(
    const int *meta, int *allocator, int *legal, const int *count,
    const int *value_mode, const unsigned *slot_masks, TrainingTokenJob *jobs,
    long long *symbols, long long *slots, bool *present, long long *queries,
    int *blocks1, int *blocks2, int *owners, long long *starts,
    long long *lengths, int *query_map, float *scores, int *totals,
    int token_capacity, int query_capacity, int block1_capacity, int block2_capacity) {
  if (allocator[2] & 3) return;
  constexpr unsigned all = 0xffffffffu;
  const int lane = threadIdx.x % 32;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (row >= *count) return;
  const int actions = meta[row * 4], start = meta[row * 4 + 2];
  for (int a = lane; a < actions; a += 32) owners[start + a] = row;
  int *buttons = legal + row * 198;
  const unsigned word = lane < 7 ? unsigned(buttons[lane]) : 0;
  __syncwarp();
  for (int w = 0; w < 7; ++w) {
    const unsigned mask = __shfl_sync(all, word, w);
    if (w * 32 + lane < 198) buttons[w * 32 + lane] = (mask >> lane) & 1;
  }
  if (actions == 1 && !*value_mode) {
    if (lane < 4) starts[row * 4 + lane] = lengths[row * 4 + lane] = 0;
    if (lane == 0) scores[start] = 0.f;
    return;
  }

  const unsigned *visible = slot_masks + row * 8, *requested = visible + 4;
  const int nt = meta[row * 4 + 1];
  const int nq = __popc(requested[0]) + __popc(requested[1]) +
                 __popc(requested[2]) + __popc(requested[3]);
  const int n1 = (nt + 15) / 16, n2 = (nq + 15) / 16;
  int base = 0;
  if (lane < 4) {
    const int n = lane == 0 ? nt : lane == 1 ? nq : lane == 2 ? n1 : n2;
    base = atomicAdd(totals + lane, n);
    starts[row * 4 + lane] = base;
    lengths[row * 4 + lane] = n;
  }
  const int t0 = __shfl_sync(all, base, 0), q0 = __shfl_sync(all, base, 1);
  const int b1 = __shfl_sync(all, base, 2), b2 = __shfl_sync(all, base, 3);
  const int overflow = (t0 > token_capacity - nt ? 4 : 0) |
                       (q0 > query_capacity - nq ? 8 : 0) |
                       (b1 > block1_capacity - n1 ? 16 : 0) |
                       (b2 > block2_capacity - n2 ? 32 : 0);
  if (lane == 0) {
    atomicAdd(totals + 4, 1);
    if (overflow) atomicOr(allocator + 2, overflow);
  }
  if (overflow) return;
  int t = t0, q = q0;
  const unsigned bit = 1u << lane;
  for (int w = 0; w < 4; ++w) {
    const int sl = w * 32 + lane;
    const unsigned key = visible[w], ask = requested[w], used = key | ask;
    int result = -1;
    if (used & bit) {
      const int out = t + __popc(used & (bit - 1));
      jobs[out] = {row, sl};
      symbols[out] = 0;
      slots[out] = sl < 33 ? sl : 33;
      present[out] = (key & bit) != 0;
      if (ask & bit) {
        const int at = q + __popc(ask & (bit - 1));
        result = at - q0;
        queries[at] = out;
      }
    }
    query_map[row * 161 + sl] = result;
    t += __popc(used);
    q += __popc(ask);
  }
  for (int sl = 128 + lane; sl < 161; sl += 32) query_map[row * 161 + sl] = -1;
  if (lane < n1) { blocks1[(b1 + lane) * 2] = row; blocks1[(b1 + lane) * 2 + 1] = lane * 16; }
  if (lane < n2) { blocks2[(b2 + lane) * 2] = row; blocks2[(b2 + lane) * 2 + 1] = lane * 16; }
}

// Each warp encodes one final token. A long relic or pile no longer makes
// other tokens in the decision wait at a block barrier.
extern "C" __global__ void training_encode_tokens(
    unsigned char *arena, const int *live, const int *worlds, const int *prefixes,
    const unsigned long long *weights, const int *allocator, const int *totals,
    const TrainingTokenJob *jobs, const float *raw, const int *cat, const int *relics,
    const float *counters, const float *inputs, const int *value_mode,
    float *features, int roots) {
  if (allocator[2]) return;
  const int lane = threadIdx.x % 32;
  for (int t = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
       t < totals[0]; t += gridDim.x * blockDim.x / 32) {
    const TrainingTokenJob job = jobs[t];
    const int row = job.row, slot = job.slot, branch = live[row], prefix = prefixes[branch];
    const auto &battle = *reinterpret_cast<const sts::BattleContext *>(packed_address(arena, branch));
    const int root = worlds[row] % roots;
    auto encode = [&](auto scalars, auto categories) {
      float *out = features + static_cast<long long>(t) * 128;
      for (int dim = lane; dim < 64; dim += 32) {
        out[dim] = deck_input::token<true>(
            battle, weights, scalars, categories, inputs + branch * 68,
            relics + root * deck_input::RELIC_WIDTH, counters + root * deck_input::RELIC_WIDTH,
            prefix, slot, dim);
        out[64 + dim] = 0.f;
      }
    };
    if (deck_input::native_turn(battle, prefix, *value_mode)) {
      const int mon = slot - 11;
      deck_input::IntentFields intent{};
      if (mon >= 0 && mon < 5) {
        if (lane == 0) intent = deck_input::normal_intent(battle, mon);
        intent.kind = __shfl_sync(0xffffffffu, intent.kind, 0);
        intent.damage = __shfl_sync(0xffffffffu, intent.damage, 0);
        intent.hits = __shfl_sync(0xffffffffu, intent.hits, 0);
      }
      encode(deck_input::NormalScalars{battle, &intent, mon},
             deck_input::NormalCategories{battle, &intent, mon});
    } else {
      encode(raw + row * deck_input::RAW, cat + row * deck_input::CAT);
    }
  }
}
