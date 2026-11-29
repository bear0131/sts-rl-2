#pragma once
#ifndef __CUDACC_RTC__
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#endif
#include "game/Random.h"
#include "rollout/random.h"
#include "sim/search/Nosl.h"

namespace training_battle {
// Immutable between admission and reduction of one decision. A leaf only
// copies from these records, and owns all of its subsequent RNG draws.
struct PairedBattle {
    struct Seed { sts::rollout::U64 first, second; };
    Seed streams[6];
    sts::rollout::U64 policy[4];
};

struct HiddenWorlds {
    PairedBattle *worlds;
    int *indices;
    int drawCount;

    int *permutation(int world) const {
        return indices + (std::size_t(world) + 1) * drawCount;
    }
    template<class Pile>
    void open(const Pile &pile, int count) {
        drawCount = int(pile.size());
        worlds = new PairedBattle[count];
        // Keep the canonical indices and all permutations in one allocation;
        // empty decks also have valid equal begin/end pointers.
        indices = new int[drawCount ? (std::size_t(count) + 1) * drawCount : 1];
        assert(worlds && indices);
        for (int i = 0; i < drawCount; ++i) indices[i] = i;
        std::sort(indices, indices + drawCount, [&](int a, int b) {
            return pile[a].getUniqueId() < pile[b].getUniqueId();
        });
    }
    void generate(sts::rollout::Decision decision, int world) const {
        sts::rollout::U64 words[5];
        sts::rollout::writeWorld(decision, world, words);
        auto &out = worlds[world];
        auto seed = [&](int stream) {
            using sts::search::noslMix;
            return noslMix(words[0] ^ noslMix(stream));
        };
        for (int i = 0; i < 6; ++i) {
            const sts::Random rng(seed(i + 1));
            out.streams[i] = {rng.seed0, rng.seed1};
        }
        for (int i = 0; i < 4; ++i) out.policy[i] = words[i + 1];
        int *draw = permutation(world);
        for (int i = 0; i < drawCount; ++i) draw[i] = indices[i];
        java::Collections::shuffle(draw, draw + drawCount, java::Random(seed(7)));
    }
    // The native resolver prefers the same pile index if it still represents
    // the selected card. Otherwise it visits legal draw handles in pile order.
    int drawHandle(int world, int original, const sts::rollout::U64 *keys) const {
        const int *draw = permutation(world);
        const auto wanted = keys[original];
        if (keys[draw[original]] == wanted) return original;
        for (int i = 0; i < drawCount; ++i)
            if (keys[draw[i]] == wanted) return i;
        assert(false);
        return -1;
    }
    static void restore(sts::Random &rng, PairedBattle::Seed seed) {
        rng.counter = 0;
        rng.seed0 = seed.first;
        rng.seed1 = seed.second;
    }
    template<class Battle, class Word>
    void deal(Battle &leaf, const Battle &root, int world, Word *policy) const {
        const auto &source = worlds[world];
        restore(leaf.aiRng, source.streams[0]);
        restore(leaf.cardRandomRng, source.streams[1]);
        restore(leaf.miscRng, source.streams[2]);
        restore(leaf.monsterHpRng, source.streams[3]);
        restore(leaf.potionRng, source.streams[4]);
        restore(leaf.shuffleRng, source.streams[5]);
        for (int i = 0; i < 4; ++i) policy[i] = source.policy[i];
        const int *draw = permutation(world);
        for (int i = 0; i < drawCount; ++i)
            leaf.cards.drawPile[i] = root.cards.drawPile[draw[i]];
    }
    void close() {
        delete[] indices;
        delete[] worlds;
        indices = nullptr;
        worlds = nullptr;
    }
};
} // namespace training_battle
