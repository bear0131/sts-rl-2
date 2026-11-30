// The rule handlers use their historical parameter name BattleContext. Its
// native definition is a control record, separate from private branch data
// and from the one encounter definition owned by the live room.
#pragma once
namespace sts {

struct BattleControl {
    Outcome outcome = Outcome::UNDECIDED;
    InputState inputState = InputState::EXECUTING_ACTIONS;
    int monsterTurnIdx = 6, turn = 0, loopCount = 0;
    bool isBattleOver = false, endTurnQueued = false, turnHasEnded = false, skipMonsterTurn = false;
    bool stopAfterEnemyTurn = false, postEnemyTurnBoundary = false;
    int pocketwatchCardsAtBoundary = 0;
    int potionCount = 0, potionCapacity = 3;
    std::array<Potion, 5> potions{};
    CardSelectInfo cardSelectInfo;
    CardQueueItem curCardQueueItem;
    Random aiRng, cardRandomRng, miscRng, monsterHpRng, potionRng, shuffleRng;
    std::bitset<32> miscBits;
    bool haveUsedDiscoveryAction = false, undefinedBehaviorEvoked = false;
    int energyWasted = 0, cardsDrawn = 0;
};

// This storage is constructed only on admission and reclaimed on leaf exit.
// No pointer into another leaf's mutable actors, cards or queues is retained.
struct BattleBranchData {
    Player player;
    MonsterGroup monsters;
    CardManager cards;
    ActionQueue<50> actionQueue;
    CardQueue cardQueue;
};

// Simulator initialization and boundary decoding write this record once per
// real battle. All search leaves retire before the root can change rooms.
struct BattleOrigin {
    std::uint64_t seed = 0;
    int floorNum = 0, ascension = 0;
    MonsterEncounter encounter = MonsterEncounter::INVALID;
    CardUseRelics onUseRelicOrder;
    std::vector<RelicId> onEndTurnRelicOrder, onPostDrawRelicOrder;
};

} // namespace sts
