// A branch carries its latest relic input through compaction and frame retries.
// Each 32-channel half is owned by one warp and can be regenerated independently.
#pragma once
namespace training_battle {
struct RelicCounters {
    unsigned long long generation;
    int root, size_plus_one;
    int slots[32];
    float counters[32];
};
struct RelicHalf : RelicCounters { float vector[32]; };
static_assert(sizeof(RelicHalf) == 400);
static_assert(deck_input::LIVE_RELIC_COUNT <= 32);

struct ChainRelics {
    static constexpr bool active = true, indexed = false;
    RelicHalf* halves;
    unsigned long long generation;
    int root;

    bool owns(int slot) const { return slot == 21; }

    template<class Piles, class Scalars, class Categories>
    static void update(RelicCounters& h, float* vector, unsigned long long generation, int root,
                       const Piles& battle, const unsigned long long* weights, Scalars s, Categories c,
                       const float* input, const int* ids, const float* base, int prefix, int dim) {
        constexpr unsigned all = 0xffffffffu;
        const int lane = dim & 31;
        const bool valid = h.size_plus_one && h.generation == generation && h.root == root;
        int n = valid ? h.size_plus_one - 1 : 0;
        if (!valid) {
            for (int j = 0; j < deck_input::RELIC_WIDTH; j += 32) {
                const int slot = j + lane, id = slot < deck_input::RELIC_WIDTH ? ids[slot] : 0;
                bool live = false;
                if (id) {
                    for (int k = 0; k < deck_input::LIVE_RELIC_COUNT; ++k)
                        live |= deck_input::live_relic_ids(weights)[k] == id;
                }
                const unsigned mask = __ballot_sync(all, live);
                const int dest = n + __popc(mask & ((1u << lane) - 1));
                if (live && dest < 32) h.slots[dest] = slot;
                n += __popc(mask);
            }
            __syncwarp();
        }
        // Overflow is possible with repeated dynamic IDs in an extended inventory.
        // Always use the complete encoder for such a row.
        float value = 0.f;
        if (n <= 32 && lane < n) {
            const int slot = h.slots[lane];
            value = deck_input::relic_value(weights, ids[slot], base[slot], s);
        }
        if (valid && n <= 32 && __all_sync(all, lane >= n ||
                    __float_as_uint(value) == __float_as_uint(h.counters[lane])))
            return;
        vector[lane] = deck_input::token<true>(battle, weights, s, c, input, ids, base, prefix, 21, dim);
        if (n <= 32) {
            if (lane < n) h.counters[lane] = value;
            if (!lane) {
                h.generation = generation;
                h.root = root;
                h.size_plus_one = n + 1;
            }
        } else if (!lane) {
            h.size_plus_one = 0;
        }
    }
    template<class Piles, class Scalars, class Categories>
    float channel(const Piles& battle, const unsigned long long* weights, Scalars s, Categories c,
                  const float* input, const int* ids, const float* base, int prefix, int, int dim) const {
        auto& half = halves[dim / 32];
        update(half, half.vector, generation, root, battle, weights, s, c, input, ids, base, prefix, dim);
        return half.vector[dim & 31];
    }
};
} // namespace training_battle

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
