#pragma once

// Part of the checkpoint and replay format. All coordinates name logical
// training decisions. Physical card, arena slot and dispatch order are absent.
namespace sts::rollout {
using U32 = unsigned int;
using U64 = unsigned long long;
static_assert(sizeof(U32) == 4 && sizeof(U64) == 8);
constexpr U32 random_version = 1;
constexpr int public_buttons = 198;

#if defined(__CUDACC__)
#define STS_ROLLOUT_HD __host__ __device__
#else
#define STS_ROLLOUT_HD
#endif

struct Decision {
    U64 lane_key;
    U64 ordinal;
};

// A lane survives episode resets and moves between ranks with its checkpoint.
// mix64 is a permutation. New runs assign distinct logical lane numbers once.
STS_ROLLOUT_HD inline U64 mix64(U64 x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

STS_ROLLOUT_HD inline U64 newLaneKey(U64 run_seed, U64 logical_lane) {
    return mix64(run_seed ^ logical_lane);
}

// Legacy per-game PCG state contains a permanent stream increment. Import it
// once. The checkpoint reader checks that the derived lane keys are distinct.
STS_ROLLOUT_HD inline U64 importLaneKey(U64 increment_lo, U64 increment_hi) {
    return mix64(increment_lo ^ mix64(increment_hi));
}

enum class Draw : U32 { RealAction = 1, RootNonce = 2, ButtonOrder = 3, PairedWorld = 4 };
struct Words { U32 x, y, z, w; };

STS_ROLLOUT_HD inline Words philox(Words c, U32 k0, U32 k1) {
    for (int round = 0; round < 10; ++round) {
        const U64 p0 = U64(0xd2511f53u) * c.x;
        const U64 p1 = U64(0xcd9e8d57u) * c.z;
        c = {U32(p1 >> 32) ^ c.y ^ k0, U32(p1),
             U32(p0 >> 32) ^ c.w ^ k1, U32(p0)};
        k0 += 0x9e3779b9u;
        k1 += 0xbb67ae85u;
    }
    return c;
}

// The high byte of the third counter word names the domain. The low 24 bits
// identify the common search world. A root's search budget is at most 1,024.
STS_ROLLOUT_HD inline Words randomBlock(Decision d, Draw draw, U32 world, U32 block) {
    return philox({U32(d.ordinal), U32(d.ordinal >> 32), (U32(draw) << 24) | world, block},
                  U32(d.lane_key), U32(d.lane_key >> 32));
}

STS_ROLLOUT_HD inline U64 join(U32 lo, U32 hi) { return U64(lo) | (U64(hi) << 32); }

STS_ROLLOUT_HD inline U64 ticket(Decision d, Draw draw) {
    const auto w = randomBlock(d, draw, 0, 0);
    return join(w.x, w.y);
}

class ShuffleDraws {
    Decision decision;
    U32 cursor = 0;
    Words words{};
    STS_ROLLOUT_HD U32 next() {
        const U32 index = cursor++;
        if ((index & 3u) == 0) words = randomBlock(decision, Draw::ButtonOrder, 0, index >> 2);
        switch (index & 3u) {
            case 0: return words.x;
            case 1: return words.y;
            case 2: return words.z;
            default: return words.w;
        }
    }
public:
    STS_ROLLOUT_HD explicit ShuffleDraws(Decision d) : decision(d) {}
    STS_ROLLOUT_HD U32 below(U32 n) {
        U64 product = U64(next()) * n;
        if (U32(product) < n) {
            const U32 threshold = (0u - n) % n;
            while (U32(product) < threshold) product = U64(next()) * n;
        }
        return U32(product >> 32);
    }
};

STS_ROLLOUT_HD inline void shuffleButtons(Decision d, int* buttons, int count) {
    ShuffleDraws draws(d);
    for (int i = count - 1; i > 0; --i) {
        const int j = int(draws.below(U32(i + 1)));
        const int temp = buttons[i];
        buttons[i] = buttons[j];
        buttons[j] = temp;
    }
}

// The existing search kernel reads five consecutive words: hidden world seed,
// PCG state (low, high), then PCG stream increment (odd low, high).
// Each legal candidate in the same world gets exactly these five words.
STS_ROLLOUT_HD inline void writeWorld(Decision d, U32 world, U64* target) {
    const auto a = randomBlock(d, Draw::PairedWorld, world, 0);
    const auto b = randomBlock(d, Draw::PairedWorld, world, 1);
    const auto c = randomBlock(d, Draw::PairedWorld, world, 2);
    target[0] = join(a.x, a.y) >> 1;
    target[1] = join(a.z, a.w);
    target[2] = join(b.x, b.y);
    target[3] = join(b.z, b.w) | 1u;
    target[4] = join(c.x, c.y);
}

#undef STS_ROLLOUT_HD
}
