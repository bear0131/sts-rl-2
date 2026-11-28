#pragma once
#include "src/combat/CardInstance.cpp"
#include "src/game/Card.cpp"

// Exercise the generated CardManager copy operations with the device vector,
// including an alias across the 64-slot pool and the vector's own growth.
inline int checkOwnedPiles(int count) {
    sts::CardManager root{};
    for (int i = 0; i < count; ++i) {
        sts::CardInstance card{};
        card.uniqueId = i;
        root.drawPile.push_back(card);
    }
    root.discardPile.push_back(root.drawPile[0]);
    root.drawPile.push_back(root.drawPile.back());
    sts::CardManager child(root), sibling{};
    sibling = root;
    child.exhaustPile = child.drawPile;
    child.drawPile.erase(child.drawPile.begin());
    child.drawPile[0].uniqueId = -1;
    child.exhaustPile.insert(child.exhaustPile.begin() + 1, child.exhaustPile.back());
    if (child.exhaustPile.size() != count + 2 || child.drawPile.size() != count ||
        !root.exhaustPile.empty() || !sibling.exhaustPile.empty()) return 1;
    for (int i = 0; i <= count; ++i) {
        const int expected = i == count ? count - 1 : i;
        if (root.drawPile[i].uniqueId != expected || sibling.drawPile[i].uniqueId != expected) return 2;
        const int afterInsert = i == 0 ? 0 : i + 1;
        if (child.exhaustPile[afterInsert].uniqueId != expected) return 3;
    }
    if (child.exhaustPile[1].uniqueId != count - 1 || child.discardPile[0].uniqueId != 0) return 4;
    child.drawPile = sibling.drawPile;
    sibling.drawPile.clear();
    return child.drawPile.size() == count + 1 && child.drawPile[0].uniqueId == 0 &&
           child.drawPile.back().uniqueId == count - 1 ? 0 : 5;
}

extern "C" __global__ void check_container_growth(int *out) {
    if (threadIdx.x) return;
    constexpr int sizes[] = {1, 63, 64, 65, 128, 257};
    out[blockIdx.x] = checkOwnedPiles(sizes[blockIdx.x]);
}
