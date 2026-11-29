#pragma once
#include "training/upper_room.h"
#include "sim/search/GameAction.h"

namespace sts::train {
using RoomAction = search::GameAction;
using Claim = RoomAction::RewardsActionType;
inline void reviewRoom(const GameContext &g, RoomCursor &c) {
    if (g.screenState != ScreenState::REWARDS) {
        if (g.screenState != ScreenState::CARD_SELECT)
            c.reviewing = 0;
        return;
    }
    if (!c.reviewing) {
        c = {};
        c.reviewing = 1;
    }
    const auto &r = g.info.rewardsContainer;
    while (c.rewardStage < DoneStage) {
        switch (c.rewardStage) {
        case RelicStage:
            if (c.relic < r.relicCount)
                return;
            break;
        case KeyStage:
            if (!c.key && (r.emeraldKey || r.sapphireKey))
                return;
            break;
        case GoldStage:
            if (c.gold < r.goldRewardCount)
                return;
            break;
        case PotionStage:
            if (c.potion < r.potionCount)
                return;
            ++c.rewardStage;
            break;
        case ReplaceStage:
            return;
        case CardStage:
            if (r.cardRewardCount)
                return;
            break;
        }
        ++c.rewardStage;
    }
}
inline bool occupied(Potion p) { return p != Potion::EMPTY_POTION_SLOT && p != Potion::INVALID; }
inline void drugButtons(const GameContext &g, int *legal) {
    for (int i = 0; i < g.potionCapacity; ++i)
        if (occupied(g.potions[i]) && RoomAction(0x80000000u | unsigned(i)).isValidAction(g))
            legal[Drink + i] = 1;
}
inline void rewardButtons(const GameContext &g, const RoomCursor &c, int *legal) {
    const auto &r = g.info.rewardsContainer;
    legal[ProceedRoom] = c.rewardStage != CardStage;
    switch (c.rewardStage) {
    case RelicStage:
        legal[RewardRelic + c.relic] = 1;
        legal[RewardKey] = r.sapphireKey && c.relic + 1 == r.relicCount;
        break;
    case KeyStage:
        legal[RewardKey] = 1;
        break;
    case GoldStage:
        legal[RewardGold + c.gold] = 1;
        break;
    case PotionStage:
        legal[RewardPotion + c.potion] = !g.hasRelic(RelicId::SOZU) && g.potionCapacity > 0;
        drugButtons(g, legal);
        break;
    case ReplaceStage:
        for (int i = 0; i < g.potionCapacity; ++i)
            legal[Drink + i] = !g.hasRelic(RelicId::SOZU) && occupied(g.potions[i]);
        break;
    case CardStage:
        // The public inventory enumerates the union of visible card indices.
        for (int j = 0; j < r.cardRewardCount; ++j)
            for (int i = 0; i < r.cardRewards[j].size(); ++i)
                legal[RewardCard + i] = 1;
        legal[SkipCards] = 1;
        break;
    }
}
inline void roomButtons(const GameContext &g, const RoomCursor &c, int *legal) {
    if (g.screenState == ScreenState::REWARDS) {
        rewardButtons(g, c, legal);
        return;
    }
    drugButtons(g, legal);
    if (g.screenState == ScreenState::MAP_SCREEN) {
        for (int col : g.getMapChoices())
            legal[MapNode + col] = 1;
        return;
    }
    for (const auto &a : RoomAction::getAllActionsInState(g)) {
        int i = a.getIdx1();
        switch (g.screenState) {
        case ScreenState::EVENT_SCREEN:
            legal[(g.curEvent == Event::NEOW ? NeowChoice : EventChoice) + i] = 1;
            break;
        case ScreenState::BOSS_RELIC_REWARDS:
            if (i < 3)
                legal[ChooseBossRelic + i] = 1;
            break;
        case ScreenState::CARD_SELECT:
            legal[PickCard + i] = 1;
            break;
        case ScreenState::REST_ROOM:
            legal[i == 6 ? ProceedRoom : Campfire + i] = 1;
            break;
        case ScreenState::TREASURE_ROOM:
            legal[OpenChest + i] = 1;
            break;
        case ScreenState::SHOP_ROOM:
            switch (a.getRewardsActionType()) {
            case Claim::CARD:
                legal[ShopCard + i] = 1;
                break;
            case Claim::POTION:
                legal[ShopPotion + i] = 1;
                break;
            case Claim::RELIC:
                legal[ShopRelic + i] = 1;
                break;
            case Claim::CARD_REMOVE:
                legal[ShopRemove] = 1;
                break;
            case Claim::SKIP:
                legal[ProceedRoom] = 1;
                break;
            default:
                assert(false);
            }
            break;
        default:
            assert(false);
        }
    }
}
inline bool applyReward(GameContext &g, RoomCursor &c, int button) {
    auto &r = g.info.rewardsContainer;
    if (c.rewardStage == DoneStage) {
        RoomAction(Claim::SKIP).execute(g);
        return true;
    }
    if (c.rewardStage == CardStage) {
        const int offer = r.cardRewardCount - 1;
        if (button == SkipCards) {
            if (g.hasRelic(RelicId::SINGING_BOWL))
                g.playerIncreaseMaxHp(2);
        } else {
            const int slot = button - RewardCard;
            assert(unsigned(slot) < unsigned(r.cardRewards[offer].size()));
            const auto card = r.cardRewards[offer][slot];
            g.deck.obtain(g, card);
        }
        r.removeCardReward(offer);
        return true;
    }
    if (button == ProceedRoom) {
        switch (c.rewardStage) {
        case RelicStage:
            if (++c.relic == r.relicCount && r.sapphireKey && !r.emeraldKey)
                c.key = 1;
            break;
        case KeyStage:
            c.key = 1;
            break;
        case GoldStage:
            ++c.gold;
            break;
        case ReplaceStage:
            c.rewardStage = PotionStage; // fall through
        case PotionStage:
            ++c.potion;
            break;
        }
        return false;
    }
    if (button == RewardKey) {
        RoomAction(Claim::KEY).execute(g);
        c.key = 1;
        return true;
    }
    if (c.rewardStage == ReplaceStage) {
        g.discardPotionAtIdx(button - Drink);
        c.rewardStage = PotionStage;
        RoomAction(Claim::POTION, c.potion).execute(g);
    } else if (button >= Drink && button < Drink + 5) {
        RoomAction(0x80000000u | unsigned(button - Drink)).execute(g);
    } else if (c.rewardStage == PotionStage) {
        RoomAction a(Claim::POTION, c.potion);
        if (!a.isValidAction(g)) {
            c.rewardStage = ReplaceStage;
            return false;
        }
        a.execute(g);
    } else if (c.rewardStage == GoldStage)
        RoomAction(Claim::GOLD, c.gold).execute(g);
    else
        RoomAction(Claim::RELIC, c.relic).execute(g);
    return true;
}
inline bool applyRoomButton(GameContext &g, RoomCursor &c, int id) {
    if (g.screenState == ScreenState::REWARDS)
        return applyReward(g, c, id);
    if (id >= Drink && id < Drink + 5) {
        RoomAction(0x80000000u | unsigned(id - Drink)).execute(g);
        return true;
    }
    switch (g.screenState) {
    case ScreenState::EVENT_SCREEN:
        if (g.curEvent == Event::NEOW)
            g.chooseNeowOption(g.info.neowRewards[id - NeowChoice]);
        else
            g.chooseEventOption(id - EventChoice);
        break;
    case ScreenState::MAP_SCREEN:
        g.transitionToMapNode(id - MapNode);
        break;
    case ScreenState::CARD_SELECT:
        g.chooseSelectCardScreenOption(id - PickCard);
        break;
    case ScreenState::BOSS_RELIC_REWARDS:
        g.chooseBossRelic(id - ChooseBossRelic);
        break;
    case ScreenState::TREASURE_ROOM:
        g.chooseTreasureRoomOption(id == OpenChest);
        break;
    case ScreenState::REST_ROOM:
        g.chooseCampfireOption(id == ProceedRoom ? 6 : id - Campfire);
        break;
    case ScreenState::SHOP_ROOM:
        if (id == ProceedRoom)
            RoomAction(Claim::SKIP).execute(g);
        else if (id == ShopRemove)
            RoomAction(Claim::CARD_REMOVE).execute(g);
        else if (id >= ShopPotion)
            RoomAction(Claim::POTION, id - ShopPotion).execute(g);
        else if (id >= ShopRelic)
            RoomAction(Claim::RELIC, id - ShopRelic).execute(g);
        else
            RoomAction(Claim::CARD, id - ShopCard).execute(g);
        break;
    default:
        assert(false);
    }
    return true;
}
} // namespace sts::train
