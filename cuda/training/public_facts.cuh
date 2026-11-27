// Decode one public combat state into ordered scalar facts, independent of the
// number of model channels. The scratch belongs to this successor only.
#pragma once
#include "training/boundary.cuh"

namespace training_battle {
namespace facts {
using namespace deck_input;
constexpr int PILE_CAP = 128;
constexpr int RELIC_WORDS = (RELIC_WIDTH + 31) / 32;
constexpr int PLAYER_WORDS = (SCALAR_WIDTH + 31) / 32;
constexpr int BUFF_WORDS = (MONSTER_BUFF_WIDTH + 31) / 32;
struct Relic {
    int id;
    float value, logarithm, remainder[8];
};
struct Pile {
    int size, count, ids[PILE_CAP];
    float magnitude;
};
struct PublicFacts {
    RowScratch row;
    unsigned player_mask[PLAYER_WORDS], buff_mask[5][BUFF_WORDS], relic_mask[RELIC_WORDS];
    float player[SCALAR_WIDTH], buffs[5][MONSTER_BUFF_WIDTH];
    int relic_count;
    Relic relics[RELIC_WIDTH];
    Pile piles[3];
};

inline void decode(const sts::BattleContext& b, const unsigned long long* w, const float* input,
                   const int* ids, const float* counters, int prefix, PublicFacts& f) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const NormalScalars s{b, f.row.intents};
    for (int word = warp; word < PLAYER_WORDS; word += blockDim.x / 32) {
        const int k = word * 32 + lane;
        float v = k < SCALAR_WIDTH ? player_feature(w, s, input, prefix, k) : 0.f;
        const unsigned mask = __ballot_sync(0xffffffffu, v != 0.f);
        if (k < SCALAR_WIDTH) f.player[k] = v;
        if (lane == 0) f.player_mask[word] = mask;
    }
    for (int word = warp; word < 5 * BUFF_WORDS; word += blockDim.x / 32) {
        const int j = word / BUFF_WORDS, u = word % BUFF_WORDS, k = u * 32 + lane;
        const int column = k < MONSTER_BUFF_WIDTH ? monster_status_columns(w)[k] : -1;
        const bool alive = j < b.monsters.monsterCount && b.monsters.arr[j].id != sts::MonsterId::INVALID &&
                           !b.monsters.arr[j].isDeadOrEscaped();
        const float x = alive && column >= 0 ? s[6 + deck_input::PS + 25 + 30 + j * deck_input::MS + column] / BUFF_SCALE : 0.f;
        const unsigned mask = __ballot_sync(0xffffffffu, x != 0.f);
        if (k < MONSTER_BUFF_WIDTH) f.buffs[j][k] = x;
        if (lane == 0) f.buff_mask[j][u] = mask;
    }
    for (int word = warp; word < RELIC_WORDS; word += blockDim.x / 32) {
        const int k = word * 32 + lane;
        const unsigned mask = __ballot_sync(0xffffffffu, k < RELIC_WIDTH && ids[k] != 0);
        if (lane == 0) f.relic_mask[word] = mask;
    }
    for (int p = 0; p < 3; ++p) {
        const auto& pile = p == 0 ? b.cards.drawPile : p == 1 ? b.cards.discardPile : b.cards.exhaustPile;
        const int n = pile.size();
        auto& saved = f.piles[p];
        if (tid == p) saved.size = n;
        if (n > PILE_CAP) continue;
        for (int i = tid; i < n; i += blockDim.x) {
            int id = card(w)[int(pile[i].id)];
            saved.ids[i] = 2 * id + int(pile[i].getUpgradeCount() > 0);
        }
        if (tid == p) {
            float magnitude = 0.f;
            int count = 0;
            for (const auto& c : pile) {
                magnitude += float(c.getUpgradeCount()) / UPGRADE_SCALE;
                count += card(w)[int(c.id)] != 0;
            }
            saved.count = count;
            saved.magnitude = magnitude;
        }
    }
    if (tid < 5) f.row.intents[tid] = normal_intent(b, tid);
    __syncthreads();
    for (int j = tid; j < RELIC_WIDTH; j += blockDim.x) {
        if (!ids[j]) continue;
        const int word = j / 32;
        int at = __popc(f.relic_mask[word] & ((1u << lane) - 1));
        for (int i = 0; i < word; ++i) at += __popc(f.relic_mask[i]);
        auto& relic = f.relics[at];
        relic.id = ids[j];
        const float v = relic_value(w, ids[j], counters[j], s);
        relic.value = v;
        relic.logarithm = copysignf(log1pf(fabsf(v)), v);
        const float count = rintf(v * COUNTER_SCALE);
        constexpr int periods[8] = {2, 3, 4, 5, 6, 7, 8, 10};
        for (int k = 0; k < 8; ++k)
            relic.remainder[k] = count - floorf(count / float(periods[k])) * float(periods[k]);
    }
    if (tid == 0) {
        int n = 0;
        for (int j = 0; j < RELIC_WORDS; ++j) n += __popc(f.relic_mask[j]);
        f.relic_count = n;
    }
    __syncthreads();
}

template<int width>
inline float dot(float acc, const float* weights, const float* values, const unsigned* masks) {
    const float initial = acc;
    for (int i = 0; i < (width + 31) / 32; ++i) {
        unsigned mask = masks[i];
        while (mask) {
            const int k = 32 * i + __ffs(mask) - 1;
            mask &= mask - 1;
            acc += weights[k] * values[k];
        }
    }
    if (acc == 0.f) {
        acc = initial;
        for (int k = 0; k < width; ++k) acc += weights[k] * values[k];
    }
    return acc;
}

inline float project(const sts::BattleContext& b, const unsigned long long* w, const float* input,
                     const int* ids, const float* counters, int prefix, int slot, int dim, const PublicFacts& f) {
    const NormalScalars s{b, f.row.intents};
    const NormalCategories c{b, f.row.intents};
    if (slot == 0) {
        const float p = dot<SCALAR_WIDTH>(player_bias(w)[dim], player_weight(w) + dim * SCALAR_WIDTH,
                                         f.player, f.player_mask);
        const int turn = std::clamp(int(s[4] + 1.f), 0, 31), reason_id = select_context(w)[c[30]];
        return roles(w)[dim] + ((p + turn_bucket(w)[turn * 64 + dim]) + reason(w)[reason_id * 64 + dim]) + input[dim];
    }
    if (slot >= 11 && slot <= 15) {
        const int j = slot - 11, mi = monster(w)[c[10+j]], move_id = move(w)[c[15+j]];
        const bool explosion = move_id == EXPLODER_MOVE;
        const int intent = explosion ? 0 : c[20+j], m = 6 + deck_input::PS + 25 + j * 6;
        const float* weight = monster_weight(w) + dim * (6 + MONSTER_BUFF_WIDTH);
        float total = monster_bias(w)[dim] + monster_id_token(w)[mi*64+dim] +
                      monster_move_token(w)[move_id*64+dim] + monster_intent_token(w)[intent*64+dim];
        const float numeric[] = {s[m], fminf(s[m+1], HP_SCALE)/HP_SCALE, s[m+2] ? s[m+1]/s[m+2] : 0.f,
                                 s[m+3]/BLOCK_SCALE, explosion ? 0.f : s[m+4]/DMG_SCALE,
                                 explosion ? 0.f : s[m+5]/HITS_SCALE};
        for (int k = 0; k < 6; ++k) total += numeric[k] * weight[k];
        return roles(w)[2*64+dim] + dot<MONSTER_BUFF_WIDTH>(total, weight+6, f.buffs[j], f.buff_mask[j]);
    }
    if (slot == 21) {
        float total = 0.f;
        constexpr int periods[8] = {2, 3, 4, 5, 6, 7, 8, 10};
        for (int j = 0; j < f.relic_count; ++j) {
            const auto& r = f.relics[j];
            const float* g = relic_counter(w) + r.id * 640 + dim;
            float term = g[0] * r.value + g[64] * r.logarithm;
            for (int k = 0; k < 8; ++k) term += g[(k+2)*64] * r.remainder[k] / float(periods[k]);
            total += relic_identity(w)[r.id * 64 + dim] + term;
        }
        return roles(w)[4*64+dim] + total;
    }
    if (slot >= 22 && slot <= 24 && f.piles[slot-22].size <= PILE_CAP) {
        const auto& pile = f.piles[slot-22];
        float base = 0.f, up = 0.f;
        for (int i = 0; i < pile.size; ++i) {
            int id = pile.ids[i] >> 1;
            base += pile_base(w)[id * 64 + dim];
            if (pile.ids[i] & 1) up += pile_upgrade(w)[id * 64 + dim];
        }
        float v = ((base + up) + pile.magnitude * pile_magnitude(w)[dim]) / float(max(1, pile.count)) +
                  log1pf(float(pile.count)) * pile_count(w)[dim] + pile_bias(w)[dim];
        return roles(w)[(slot-17)*64+dim] + v;
    }
    return token<true>(b, w, s, c, input, ids, counters, prefix, slot, dim);
}

inline void write_vectors(const sts::BattleContext& b, int prefix, const unsigned long long* weights,
                          const float* input, const int* ids, const float* counters,
                          float* features, int length, PublicFacts& f) {
    decode(b, weights, input, ids, counters, prefix, f);
    for (int k = threadIdx.x; k < length * 64; k += blockDim.x) {
        const int j = k / 64, dim = k % 64;
        float* out = features + (static_cast<long long>(f.row.token_base) + j) * 128;
        out[dim] = project(b, weights, input, ids, counters, prefix, f.row.token_slot[j], dim, f);
        out[64 + dim] = 0.f;
    }
}
} // namespace facts
} // namespace training_battle
