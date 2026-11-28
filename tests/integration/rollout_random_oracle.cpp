// Independent serial ordering for the checkpoint comparison harness. The
// sampling implementation consumes ready rows in CUDA (ready_roots.cu).
#include "random.h"
#include <algorithm>

using namespace sts::rollout;

extern "C" void import_lane_keys(const U64* increments, U64* keys, int lanes) {
    for (int i = 0; i < lanes; ++i) keys[i] = importLaneKey(increments[i*2], increments[i*2+1]);
}

extern "C" void real_tickets(const Decision* decisions, U64* out, int lanes) {
    for (int i = 0; i < lanes; ++i) out[i] = ticket(decisions[i], Draw::RealAction);
}

extern "C" int root_tables(const Decision* decisions, const int* game, const int* arena, const int* budgets,
                           const int* legal, int* counts, int* order, U64* nonces, U64* worlds,
                           int ready, int world_capacity) {
    for (int i = 0; i < ready; ++i) {
        if (budgets[i] < 1 || budgets[i] > world_capacity) return 1;
        const Decision d = decisions[game[i]];
        const auto* bits = legal + game[i] * public_buttons;
        int* output = order + arena[i] * public_buttons;
        int count = 0;
        for (int b = 0; b < public_buttons; ++b) if (bits[b] != -1) output[count++] = b;
        if (count < 2) return 2;
        shuffleButtons(d, output, count);
        counts[arena[i]] = count;
        nonces[arena[i]] = ticket(d, Draw::RootNonce) >> 1;
        for (int w = 0; w < (budgets[i] + count - 1) / count; ++w)
            writeWorld(d, w, worlds + (U64(arena[i]) * world_capacity + w) * 5);
    }
    return 0;
}
