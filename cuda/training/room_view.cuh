#pragma once
#include "training/room_actions.cuh"
namespace sts::train {
inline int publicPotion(Potion p) { return occupied(p) ? int(p) - 1 : 0; }
inline int publicEvent(Event e) { return e >= Event::NEOW ? int(e) - int(Event::NEOW) + 1 : 0; }
inline void showCard(const Card &c, int &id, float &up) {
    id = int(c.id);
    up = c.getUpgraded() / 5.f;
}
inline void showEvent(const GameContext &g, int i, UpperRow &r) {
    auto &d = r.detail[i];
    const auto &info = g.info;
    int card = -1, relic = -1;
    switch (g.curEvent) {
    case Event::FALLING:
        r.kind[i] = i == 3 ? 1 : 2;
        card = i == 0   ? info.skillCardDeckIdx
               : i == 1 ? info.powerCardDeckIdx
               : i == 2 ? info.attackCardDeckIdx
                        : -1;
        break;
    case Event::NLOTH:
        r.kind[i] = i == 2 ? 1 : 3;
        relic = i == 0 ? info.relicIdx0 : i == 1 ? info.relicIdx1 : -1;
        break;
    case Event::WE_MEET_AGAIN:
        if (i == 0) {
            r.kind[i] = 4;
            r.eventPotion[i] = publicPotion(g.potions[info.potionIdx]);
        }
        if (i == 1) {
            r.kind[i] = 5;
            d[0] = info.gold / 999.f;
        }
        if (i == 2) {
            r.kind[i] = 2;
            card = info.cardIdx;
        }
        if (i == 3)
            r.kind[i] = 1;
        break;
    case Event::NOTE_FOR_YOURSELF:
        r.kind[i] = i == 0 ? 6 : 1;
        if (i == 0)
            showCard(g.noteForYourselfCard, r.eventCard[i], r.eventUp[i]);
        break;
    case Event::DESIGNER_IN_SPIRE: {
        const bool hard = g.ascension >= 15;
        r.kind[i] = 7 + i;
        if (i <= 1)
            d[0] = (hard ? 50 : 40) / 999.f;
        else if (i <= 3)
            d[0] = (hard ? 75 : 60) / 999.f;
        else if (i == 4)
            d[0] = (hard ? 110 : 90) / 999.f;
        else
            d[1] = (hard ? 5 : 3) / 200.f;
        d[2] = i == 1 || i == 3 ? .2f : i == 4 ? .1f : 0.f;
        break;
    }
    default:
        return;
    }
    d[3] = 1.f;
    if (card >= 0)
        showCard(g.deck.cards[card], r.eventCard[i], r.eventUp[i]);
    if (relic >= 0)
        r.eventRelic[i] = int(g.relics.relics[relic].id) + 1;
}
inline void roomView(const GameContext &g, const RoomCursor &c, int owner, UpperRow &r) {
    memset(&r, 0, sizeof(r));
    constexpr int phases[] = {0, 6, 3, 8, 4, 2, 7, 5, 9, 1};
    assert(g.outcome == GameOutcome::UNDECIDED && unsigned(g.screenState) < 10 && g.map);
    r.owner = owner;
    r.phase = phases[int(g.screenState)];
    r.character = int(g.cc) + 1;
    r.boss = int(g.boss);
    r.run[0] = g.ascension / 20.f;
    r.run[1] = g.act / 4.f;
    r.run[2] = g.floorNum / 56.f;
    r.hp[0] = min(g.curHp, 200) / 200.f;
    r.hp[1] = min(g.maxHp, 200) / 200.f;
    r.hp[2] = g.maxHp ? float(g.curHp) / g.maxHp : 0.f;
    r.gold = g.gold / 999.f;
    r.keys[0] = g.redKey;
    r.keys[1] = g.greenKey;
    r.keys[2] = g.blueKey;
    for (int j = 0; j < g.deck.size(); ++j) {
        const auto &card = g.deck.cards[j];
        showCard(card, r.deck[j], r.upgrades[j]);
        r.misc[j] = card.misc / 100.f;
    }
    assert(g.relics.size() <= 208);
    for (int j = 0; j < g.relics.size(); ++j) {
        const auto &v = g.relics.relics[j];
        r.relic[j] = int(v.id) + 1;
        r.counters[j] = v.id == RelicId::ANCIENT_TEA_SET ? 0.f : v.data / 10.f;
    }
    for (int j = 0; j < g.potionCapacity; ++j)
        r.potion[j] = publicPotion(g.potions[j]);
    constexpr int roomId[] = {5, 4, 3, 2, 1, 6, 7, 8, 0, 9};
    const int y0 = g.curMapNodeY, next = min(y0 + 1, 14);
    int preview = 0;
    for (int x : g.getMapChoices()) {
        r.map[next * 7 + x][3] = r.map[next * 7 + x][4] = 1.f;
        if (preview < 3) {
            r.preview[preview] = y0 >= 14 ? roomId[int(Room::BOSS)] : roomId[int(g.map->getNode(x, next).room)];
            r.previewX[preview++] = x / 6.f;
        }
    }
    for (int y = 0; y < 15; ++y)
        for (int x = 0; x < 7; ++x) {
            const auto &node = g.map->getNode(x, y);
            const int i = y * 7 + x;
            if (node.room == Room::NONE) {
                r.map[i][3] = r.map[i][4] = 0.f;
                continue;
            }
            r.mapRoom[i] = roomId[int(node.room)];
            auto &f = r.map[i];
            f[0] = x / 6.f;
            f[1] = y / 14.f;
            f[2] = x == g.curMapNodeX && y == y0;
            if (y < 14)
                for (int j = 0; j < node.edgeCount; ++j) {
                    const int child = node.edges[j];
                    f[5 + child] = 1.f;
                    if (f[4])
                        r.map[(y + 1) * 7 + child][4] = 1.f;
                }
        }
    if (r.phase == 1)
        return;
    roomButtons(g, c, r.legal);
    const auto &info = g.info;
    if (r.phase == 3) {
        const auto &v = info.rewardsContainer;
        r.menu[4 + c.rewardStage] = 1.f;
        switch (c.rewardStage) {
        case RelicStage:
            r.offeredRelic[c.relic] = int(v.relics[c.relic]) + 1;
            r.offeredKey[1] = v.sapphireKey && c.relic + 1 == v.relicCount;
            break;
        case KeyStage:
            r.offeredKey[0] = v.emeraldKey;
            r.offeredKey[1] = v.sapphireKey;
            break;
        case GoldStage:
            r.offeredGold[c.gold] = v.gold[c.gold] / 999.f;
            break;
        case PotionStage:
        case ReplaceStage:
            r.offeredPotion[c.potion] = publicPotion(v.potions[c.potion]);
            break;
        case CardStage: {
            const auto &cards = v.cardRewards[v.cardRewardCount - 1];
            for (int j = 0; j < cards.size(); ++j)
                showCard(cards[j], r.offer[j], r.offerUp[j]);
            break;
        }
        }
    } else if (r.phase == 4) {
        r.arg = 2;
        r.zone = 6;
        r.event = publicEvent(g.curEvent);
        r.context = int(info.selectScreenType) ? 20 + int(info.selectScreenType) : 0;
        r.menu[0] = max(0, int(info.toSelectCount) - int(info.haveSelectedCards.size())) / 10.f;
        for (int j = 0; j < info.toSelectCards.size(); ++j)
            showCard(info.toSelectCards[j].card, r.select[j], r.selectUp[j]);
        for (int j = 0; j < info.haveSelectedCards.size(); ++j)
            showCard(info.haveSelectedCards[j].card, r.selected[j], r.selectedUp[j]);
    } else if (r.phase == 6) {
        if (g.curEvent == Event::NEOW) {
            for (int j = 0; j < 4; ++j) {
                r.bonus[j] = int(info.neowRewards[j].r);
                r.drawback[j] = int(info.neowRewards[j].d);
                r.neowFeatures[j][0] = j / 3.f;
                r.neowFeatures[j][1] = r.drawback[j] > 1;
            }
        } else {
            r.event = publicEvent(g.curEvent);
            for (int j = 0; j < 10; ++j)
                if (r.legal[EventChoice + j]) {
                    r.option[j] = j + 1;
                    r.optionFeatures[j][0] = j / 9.f;
                    r.optionFeatures[j][1] = 1.f;
                    showEvent(g, j, r);
                }
        }
    } else if (r.phase == 8) {
        for (int j = 0; j < 3; ++j)
            r.bossRelic[j] = int(info.bossRelics[j]) + 1;
    } else if (r.phase == 9) {
        const auto &s = info.shop;
        r.menu[3] = max(0, s.removeCost) / 999.f;
        for (int j = 0; j < 7; ++j)
            if (s.cardPrice(j) >= 0) {
                showCard(s.cards[j], r.shopCard[j], r.shopUp[j]);
                r.cardPrice[j] = s.cardPrice(j) / 999.f;
            }
        for (int j = 0; j < 3; ++j) {
            if (s.relicPrice(j) >= 0) {
                r.shopRelic[j] = int(s.relics[j]) + 1;
                r.relicPrice[j] = s.relicPrice(j) / 999.f;
            }
            if (s.potionPrice(j) >= 0) {
                r.shopPotion[j] = publicPotion(s.potions[j]);
                r.potionPrice[j] = s.potionPrice(j) / 999.f;
            }
        }
    }
}
} // namespace sts::train
