#pragma once
#include "rollout/random.h"

namespace sts::train {
struct RoomCursor {
    int reviewing = 0, rewardStage = 0, relic = 0, key = 0, gold = 0, potion = 0;
};
enum UpperButton {
    Drink = 11,
    PickCard = 21,
    MapNode = 117,
    RewardGold = 124,
    RewardRelic = 126,
    RewardPotion = 129,
    RewardCard = 134,
    SkipCards = 139,
    Campfire = 140,
    EventChoice = 146,
    NeowChoice = 156,
    OpenChest = 160,
    ChooseBossRelic = 162,
    ShopCard = 165,
    ShopRelic = 172,
    ShopPotion = 175,
    ShopRemove = 178,
    ProceedRoom = 179,
    RewardKey = 181,
    UpperButtons = 182
};
enum RewardStage { RelicStage, KeyStage, GoldStage, PotionStage, ReplaceStage, CardStage, DoneStage };
// All indices are public model indices. Positions within an offer retain their
// physical slot even after the preceding offer was skipped.
struct UpperRow {
    int owner, phase, character, boss, event, arg, zone, context, step;
    float run[3], hp[3], gold, keys[3], menu[11];
    int deck[96], relic[208], potion[5], mapRoom[105], preview[3];
    float upgrades[96], misc[96], counters[208], map[105][12], previewX[3];
    int offer[5], offeredRelic[3], offeredPotion[5], bossRelic[3], select[96], selected[3];
    float offerUp[5], offeredGold[2], offeredKey[2], selectUp[96], selectCost[96], selectedUp[3];
    int shopCard[7], shopRelic[3], shopPotion[3];
    float shopUp[7], cardPrice[7], relicPrice[3], potionPrice[3];
    int bonus[4], drawback[4], option[10], kind[10], eventCard[10], eventRelic[10], eventPotion[10];
    float neowFeatures[4][2], optionFeatures[10][2], detail[10][4], eventUp[10];
    int legal[198];
};
struct UpperLane {
    rollout::Decision decision;
    RoomCursor cursor;
    rollout::U64 first;
    int state, limit;
};
enum RoomWorkState {
    InBattle,
    ReadyRoom,
    PolicyInFlight,
    EnterBattle,
    WindowDone,
    LimitLive,
    LimitAnchor,
    LimitRoom,
    LimitOpening,
    LimitInFlight
};
struct UpperShape {
    int count, screens, state, resources, actions, deck, relic;
};
struct RoomBatch {
    UpperShape policy, battle;
    int expired[LimitOpening - LimitLive + 1];
    UpperShape expiredViews[LimitOpening - LimitRoom + 1];
};
struct UpperReceipt {
    rollout::Decision decision;
    int owner, phase, action, transition, act, floor, newAct, newFloor, outcome;
    float logp, value;
};
} // namespace sts::train
