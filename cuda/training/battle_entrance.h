#pragma once
#include "game/Deck.h"
#include "game/Random.h"
#include "constants/Events.h"
#include "constants/Rooms.h"
#include "constants/Relics.h"
#include "constants/Potions.h"
#include "constants/MonsterEncounters.h"
#include "constants/Misc.h"
namespace sts::train {
// Device modules exchange values. Neither module dereferences the other's C++
// vector, callback, map, or device heap.
struct BattleEntrance {
    struct {
        fixed_list<Card, Deck::MAX_SIZE> cards;
        std::array<int, 3> bottleIdxs;
        int size() const { return cards.size(); }
    } deck;
    struct OwnedRelic {
        RelicId id;
        int data;
    };
    struct {
        fixed_list<OwnedRelic, 208> relics;
        std::uint64_t relicBits0, relicBits1;
    } relics;
    std::uint64_t seed;
    int floorNum, act, ascension, curHp, maxHp, gold, burningBuff, potionCount, potionCapacity;
    int keys[3];
    Room curRoom;
    Event curEvent;
    MonsterEncounter encounter;
    std::array<Potion, 5> potions;
    Random miscRng, potionRng;
    bool hasRelic(RelicId id) const {
        for (const auto &relic : relics.relics)
            if (relic.id == id)
                return true;
        return false;
    }
};
} // namespace sts::train
