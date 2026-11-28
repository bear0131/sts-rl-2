#pragma once
#include "random.h"

namespace sts::rollout {
// model_row addresses this inference packet; game addresses the live arena.
// They can differ even when this is the first action for the environment.
struct ReadyPolicy {
    U64 ordinal;
    int game;
    int model_row;
};

// Zero-filled storage at ordinal zero must never advertise model output.
enum class Stage : U64 { WaitingPolicy, Scored, Sampling, Chosen, Applying, ObserveCombat, SettleCombat };

__device__ inline U64 stamp(U64 ordinal, Stage stage) {
    if (ordinal >= (1ull << 61)) asm volatile("trap;");
    return (ordinal << 3) | U64(stage);
}

// A completed game publishes its own result before other blocks in the same
// kernel retire. Other streams can acquire that game independently. The
// mailbox is durable; an unsuccessful claim leaves it for its producer.
__device__ inline bool claim(U64* mailbox, U64 ordinal, Stage expected, Stage acquired) {
    U64 prior;
    const U64 from = stamp(ordinal, expected), to = stamp(ordinal, acquired);
    asm volatile("atom.acq_rel.gpu.global.cas.b64 %0, [%1], %2, %3;"
                 : "=l"(prior) : "l"(mailbox), "l"(from), "l"(to) : "memory");
    return prior == from;
}

__device__ inline void publish(U64* mailbox, U64 ordinal, Stage stage) {
    const U64 value = stamp(ordinal, stage);
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(mailbox), "l"(value) : "memory");
}

// One warp handles one log-probability row. Summation in public-button order
// matches the whole-game collector, including its rounding at the threshold.
__device__ inline int chooseButton(const float* logp, U64 random, double* cdf) {
    const int lane = threadIdx.x & 31;
    for (int b = lane; b < public_buttons; b += 32) cdf[b] = exp(double(logp[b]));
    __syncwarp();
    int choice = -1;
    if (lane == 0) {
        double total = 0.;
        for (int b = 0; b < public_buttons; ++b) {
            total += cdf[b];
            cdf[b] = total;
        }
        const double threshold = (double(random >> 11) * 0x1.0p-53) * total;
        for (int b = 0; b < public_buttons; ++b) {
            if (cdf[b] > threshold) { choice = b; break; }
        }
        if (choice < 0) asm volatile("trap;");
    }
    return choice;
}
}
