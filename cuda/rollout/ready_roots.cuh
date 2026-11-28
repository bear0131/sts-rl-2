#pragma once
#include "random.h"

namespace sts::rollout {
// Issued by the device allocator. The physical slot belongs to this request
// until retirement. One packet can contain games at different ordinals.
struct ReadyRoot {
    Decision decision;
    int game;
    int arena;
    int budget;
};
static_assert(sizeof(ReadyRoot) == 32);

struct RootTables {
    const int* legal_bits; // real game by public button, -1 means illegal
    int* action_count;     // remaining arrays are indexed by arena slot
    int* public_order;
    U32* native_order;
    U64* nonce;
    U64* worlds;
    int budget_capacity;
};

// Use one warp per ready root. Ballots compact the public buttons in their
// canonical order. The single-lane shuffle has no dependency on another root.
// Hidden worlds use all lanes and are generated once per world, not per leaf.
__device__ inline void publishRoot(ReadyRoot root, RootTables out, int* buttons) {
    const int lane = threadIdx.x & 31;
    const int* bits = out.legal_bits + root.game * public_buttons;
    int count = 0;
    for (int base = 0; base < public_buttons; base += 32) {
        const int b = base + lane;
        const bool legal = b < public_buttons && bits[b] != -1;
        const unsigned present = __ballot_sync(0xffffffffu, legal);
        const unsigned lower = (1u << lane) - 1;
        if (legal) buttons[count + __popc(present & lower)] = b;
        count += __popc(present);
    }
    __syncwarp();
    if (count < 2 || root.budget < 1 || root.budget > out.budget_capacity ||
        root.budget > 0x00ffffff) {
        asm volatile("trap;");
        return;
    }
    if (lane == 0) {
        shuffleButtons(root.decision, buttons, count);
        out.action_count[root.arena] = count;
        out.nonce[root.arena] = ticket(root.decision, Draw::RootNonce) >> 1;
    }
    __syncwarp();
    for (int i = lane; i < count; i += 32) {
        const int b = buttons[i];
        out.public_order[root.arena * public_buttons + i] = b;
        out.native_order[root.arena * public_buttons + i] = U32(bits[b]);
    }
    const int worlds = (root.budget + count - 1) / count;
    for (int w = lane; w < worlds; w += 32) {
        writeWorld(root.decision, w, out.worlds + (U64(root.arena) * out.budget_capacity + w) * 5);
    }
}
}
