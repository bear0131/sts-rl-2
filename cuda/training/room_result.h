#pragma once
#include "game/Deck.h"
#include "game/Random.h"
#include "constants/Potions.h"

namespace sts::train {
// The room module and the battle module have different device layouts.
// Transfer only the persistent effects of one actual finished battle.
struct RoomResult {
    int hp, maxHp, gold, stolen, potionCount, implanted, omamori, tail, won, escaped;
    int happyFlowerCounter, incenseBurnerCounter, inkBottleCounter, inserterCounter, neowLamentRemaining;
    int nunchakuCounter, penNibCounter, sundialCounter;
    std::array<Potion, 5> potions;
    Random ai, cardRandom, misc, monsterHp, potion, shuffle;
    int dagger[Deck::MAX_SIZE];
    unsigned int changed[(Deck::MAX_SIZE + 31) / 32];
};
struct RoomNotice {
    unsigned long long nextOrdinal;
    int ready, settled, anchor, otherWork;
    int beforeAct, beforeFloor;
    float value;
};
struct EpisodeClock {
    int elapsed{}, limit = 6000;
};
struct TimeLimitValue {
    int truncated{};
    float bootstrap{};
};
struct RoomFlow {
    RoomResult *results;
    RoomNotice *notice;
    int *published, *jobs;
    EpisodeClock *clock;
#ifdef __CUDACC_RTC__
    // Each finished battle publishes exactly once. Producers and the consumer
    // are ordered by the model stream; search rules can continue independently.
    void publish(int game) const {
        notice[game].ready = 1;
        jobs[atomicAdd(published, 1)] = game;
    }
#endif
};
} // namespace sts::train
