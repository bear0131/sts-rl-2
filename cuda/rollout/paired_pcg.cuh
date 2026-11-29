#pragma once
namespace paired_pcg {
inline unsigned long long next(unsigned long long *s) {
    const unsigned long long lo = s[0], hi = s[1], ml = 0x4385df649fccf645ull, mh = 0x2360ed051fc65da4ull;
    const unsigned long long product = lo * ml, next = product + s[2];
    s[0] = next;
    s[1] = hi * ml + lo * mh + __umul64hi(lo, ml) + s[3] + (next < product);
    const unsigned long long x = s[1] ^ s[0];
    const unsigned r = s[1] >> 58;
    return (x >> r) | (x << ((-r) & 63));
}
inline double uniform(unsigned long long *s) { return double(next(s) >> 11) * 0x1.0p-53; }
} // namespace paired_pcg
