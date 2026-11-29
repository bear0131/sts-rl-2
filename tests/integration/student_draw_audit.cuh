// Enabled only for the offline fixed-action experiment. Record each divergent
// decision's entire public distribution and the original random draw.
#pragma once
template<class Key, class Legal>
__device__ void auditDraw(unsigned long long address, int archived, int count, const unsigned long long *original,
                          const float *scores, Key key, Legal legal) {
#ifdef STS_REFERENCE_AUDIT
    if (!selectedDraw(address)) return;
#endif
    unsigned long long rng[4];
    for (int j = 0; j < 4; ++j) rng[j] = original[j];
    const double u = paired_pcg::uniform(rng);
    float high = -__int_as_float(0x7f800000);
    for (int k = 0; k < count; ++k) if (legal(k)) high = fmaxf(high, scores[k]);
    double sum = 0;
    for (int k = 0; k < count; ++k) if (legal(k)) sum += exp(double(scores[k]) - high);
    double total = 0, lower = -1, upper = -1;
    int actual = -1, last = -1;
    for (int k = 0; k < count; ++k) if (legal(k)) {
        const int id = key(k);
        last = id;
        const double prev = total;
        total += exp(double(scores[k]) - high);
        if (actual < 0 && total > u * sum) actual = id;
        if (id == archived) { lower = prev / sum; upper = total / sum; }
    }
    if (actual < 0) actual = last;
#ifndef STS_REFERENCE_AUDIT
    if (actual == archived) return;
#endif
    printf("draw_audit %llu %d %d %.17g %.17g %.17g\n", address, archived, actual, u, lower, upper);
    for (int k = 0; k < count; ++k)
        if (legal(k)) printf("draw_score %llu %d %.9g\n", address, key(k), double(scores[k]));
}
