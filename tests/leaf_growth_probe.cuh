#pragma once
#include "training/pile_growth.cuh"

// Duplicate deck IDs within a tile, between tiles and across piles. The
// physical deck slot must receive the same last write as the scalar rule.
extern "C" __global__ void test_leaf_growth(int *result) {
    struct Card { int id, uniqueId, specialData; };
    __shared__ Card pile[97];
    __shared__ int misc[9];
    const int lane = threadIdx.x;
    for (int i = lane; i < 97; i += 32) pile[i] = {i % 5 == 0 ? 2 : 1, i % 12 - 2, i};
    if (lane < 9) misc[lane] = -1;
    __syncwarp();
    sts::train::copyPileGrowth(pile, 97, 8, misc, lane, 1);
    sts::train::copyPileGrowth(pile + 5, 0, 8, misc, lane, 1);
    sts::train::copyPileGrowth(pile + 5, 7, 8, misc, lane, 1);
    __syncwarp();
    if (lane < 9) result[lane] = misc[lane];
}
