#pragma once
namespace sts::train {
// readGrowth visits draw, discard, exhaust and hand in this order. If two
// cards refer to the same deck slot, the last visit owns that slot's value.
template<class Pile, class Id>
__device__ inline void copyPileGrowth(const Pile &pile, int count, int deckCount, int *misc, int lane, Id growingCard) {
    for (int start = 0; start < count; start += 32) {
        const int i = start + lane;
        int uid = -1, value = 0;
        if (i < count) {
            const auto &card = pile[i];
            if (card.id == growingCard && unsigned(card.uniqueId) < unsigned(deckCount)) {
                uid = card.uniqueId;
                value = card.specialData;
            }
        }
        if (__any_sync(~0u, uid >= 0)) {
            const unsigned same = __match_any_sync(~0u, uid);
            if (uid >= 0 && lane == 31 - __clz(same)) misc[uid] = value;
            __syncwarp();
        }
    }
}

} // namespace sts::train
