#pragma once
#include "training/exit_row.h"
#include "training/pile_growth.cuh"

namespace sts::train {
__device__ inline void writeLeafExit(const BattleContext &b, const RunInventory &inv,
                                     int owner, int task, ExitRow &out, int lane) {
    if (!lane) writeExitHeader(b, owner, task, out);
    for (int j = lane; j < inv.relicCount; j += 32)
        out.counters[j] = exitCounter(RelicId(inv.relics[j] - 1), inv.initialCounters[j], b.player);
    for (int j = lane; j < inv.deckCount; j += 32) out.misc[j] = inv.misc[j];
    __syncwarp();
    copyPileGrowth(b.cards.drawPile, b.cards.drawPile.size(), inv.deckCount, out.misc, lane, CardId::RITUAL_DAGGER);
    copyPileGrowth(b.cards.discardPile, b.cards.discardPile.size(), inv.deckCount, out.misc, lane, CardId::RITUAL_DAGGER);
    copyPileGrowth(b.cards.exhaustPile, b.cards.exhaustPile.size(), inv.deckCount, out.misc, lane, CardId::RITUAL_DAGGER);
    copyPileGrowth(b.cards.hand, b.cards.cardsInHand, inv.deckCount, out.misc, lane, CardId::RITUAL_DAGGER);
}
} // namespace sts::train
