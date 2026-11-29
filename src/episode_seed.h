#pragma once
#include <array>
#include <cstdint>

namespace sts::train {
// Older journals store the seed passed to reset. The simulator received the
// first bounded PCG64 draw made by that reset. New rollout lanes have their
// own coordinate-based RNG and do not consume this stream.
inline std::uint64_t journalGameSeed(std::uint64_t seed) {
    using U32 = std::uint32_t;
    using U64 = std::uint64_t;
    auto mix = [](U32 value) { return value ^ (value >> 16); };
    U32 hash = 0x43b0d7e5;
    auto addEntropy = [&](U32 value) {
        value ^= hash;
        hash *= 0x931e8875u;
        return mix(value * hash);
    };
    std::array<U32, 4> pool{U32(seed), U32(seed >> 32), 0, 0};
    for (auto &word : pool)
        word = addEntropy(word);
    for (unsigned src = 0; src < pool.size(); ++src)
        for (unsigned dst = 0; dst < pool.size(); ++dst)
            if (src != dst)
                pool[dst] = mix(pool[dst] * 0xca01f9ddu - addEntropy(pool[src]) * 0x4973f715u);
    hash = 0x8b51f9dd;
    std::array<U64, 4> init{};
    for (unsigned i = 0; i < 8; ++i) {
        const U32 value = pool[i % 4] ^ hash;
        hash *= 0x58f38ded;
        init[i / 2] |= U64(mix(value * hash)) << (32 * (i % 2));
    }
    auto highProduct = [](U64 a, U64 b) {
        const U64 low = U64(U32(a)) * U32(b);
        const U64 middle = (a >> 32) * U32(b) + (low >> 32);
        const U64 cross = U64(U32(a)) * (b >> 32) + U32(middle);
        return (a >> 32) * (b >> 32) + (middle >> 32) + (cross >> 32);
    };
    const U64 incHi = init[2] * 2 + (init[3] >> 63), incLo = init[3] * 2 + 1;
    U64 lo = init[1] + incLo, hi = init[0] + incHi + (lo < init[1]);
    auto advance = [&]() {
        constexpr U64 ml = 4865540595714422341ull, mh = 2549297995355413924ull;
        const U64 product = lo * ml, next = product + incLo;
        hi = lo * mh + hi * ml + highProduct(lo, ml) + incHi + (next < product);
        lo = next;
    };
    advance();
    constexpr U64 bound = (U64(1) << 63) - 1;
    for (;;) {
        advance();
        const unsigned rotate = unsigned(hi >> 58);
        const U64 x = hi ^ lo, raw = (x >> rotate) | (x << ((64 - rotate) & 63));
        if (raw * bound >= (-bound) % bound)
            return highProduct(raw, bound);
    }
}
} // namespace sts::train
