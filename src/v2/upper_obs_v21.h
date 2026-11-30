#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "game/GameContext.h"
#include "sim/search/GameAction.h"
#include "v2/obs_v21.h"

namespace sts::v2 {

using RoomAction = sts::search::GameAction;
using Claim = RoomAction::RewardsActionType;

inline void advanceRewardCursor(const GameContext &gc, RewardCursor &c) {
    if (gc.screenState != ScreenState::REWARDS) {
        if (gc.screenState != ScreenState::CARD_SELECT) {
            c.reviewing = 0;
        }
        return;
    }
    if (!c.reviewing) {
        c = {};
        c.reviewing = 1;
    }
    const auto &r = gc.info.rewardsContainer;
    while (c.stage < kStageDone) {
        switch (c.stage) {
            case kStageRelic:
                if (c.relic < r.relicCount) return;
                break;
            case kStageKey:
                if (!c.key && (r.emeraldKey || r.sapphireKey)) return;
                break;
            case kStageGold:
                if (c.gold < r.goldRewardCount) return;
                break;
            case kStagePotion:
                if (c.potion < r.potionCount) return;
                ++c.stage;  // skip kStageReplace
                break;
            case kStageReplace:
                return;
            case kStageCard:
                if (r.cardRewardCount > 0) return;
                break;
        }
        ++c.stage;
    }
}

// Compute which legal Act 3 map column choices can still reach the Burning Elite
// (accounting for normal map edges + Wing Boots charges).
inline void computeBurningEliteSafeMask(const GameContext &gc, bool safeCol[7]) {
    std::memset(safeCol, 0, 7 * sizeof(bool));
    if (!gc.map || gc.act != 3 || gc.greenKey) return;
    const int bx = gc.map->burningEliteX;
    const int by = gc.map->burningEliteY;
    if (bx < 0 || bx >= 7 || by < 0 || by >= 15) return;
    if (gc.curMapNodeY >= by) return;

    const int wingCharges = gc.hasRelic(RelicId::WING_BOOTS)
        ? std::clamp(gc.relics.getRelicValue(RelicId::WING_BOOTS), 0, 3) : 0;

    // dp[y][x][w] = can reach (bx, by) starting at (x, y) with w Wing Boots charges
    bool dp[15][7][4]{};
    for (int w = 0; w <= 3; ++w) dp[by][bx][w] = true;

    for (int y = by - 1; y >= 0; --y) {
        for (int x = 0; x < 7; ++x) {
            const auto &node = gc.map->getNode(x, y);
            if (node.room == Room::NONE || node.room == Room::INVALID || node.edgeCount == 0) continue;
            for (int w = 0; w <= wingCharges; ++w) {
                bool ok = false;
                for (int e = 0; e < node.edgeCount; ++e) {
                    const int nx = node.edges[e];
                    if (nx >= 0 && nx < 7 && dp[y + 1][nx][w]) {
                        ok = true;
                        break;
                    }
                }
                if (!ok && w > 0) {
                    for (int nx = 0; nx < 7; ++nx) {
                        const auto r = gc.map->getNode(nx, y + 1).room;
                        if (r != Room::NONE && r != Room::INVALID && dp[y + 1][nx][w - 1]) {
                            ok = true;
                            break;
                        }
                    }
                }
                dp[y][x][w] = ok;
            }
        }
    }

    const int nextY = gc.curMapNodeY + 1;
    if (nextY < 0 || nextY > by) return;
    for (int col : gc.getMapChoices()) {
        if (col < 0 || col >= 7) continue;
        const int nextW = gc.isNormalMapConnection(col) ? wingCharges : std::max(0, wingCharges - 1);
        if (dp[nextY][col][nextW]) {
            safeCol[col] = true;
        }
    }
}

inline void encodeUpperObs(
    const GameContext &gc,
    const RewardCursor &cur,
    bool forceLastChanceKeys,
    UpperObs &out
) {
    std::memset(&out, 0, sizeof(out));
    encodeStaticPrefix(gc, cur, false, false, out.prefix);
    encodeOverworldResources(gc, out.res);

    int no = 0;
    int nl = 0;

    auto addObj = [&](int kind, int ent1, int ent2, const float flt[kUpperObjFltDim], int actionId) -> int {
        if (no >= kMaxUpperObj) return -1;
        const int idx = no++;
        out.obj_kind[idx] = static_cast<std::int16_t>(kind);
        out.obj_ent1[idx] = static_cast<std::int16_t>(ent1);
        out.obj_ent2[idx] = static_cast<std::int16_t>(ent2);
        if (flt) {
            std::memcpy(out.obj_flt[idx], flt, kUpperObjFltDim * sizeof(float));
        }
        out.obj_action_id[idx] = static_cast<std::int16_t>(actionId);
        if (actionId >= 0 && nl < kMaxUpperLegal) {
            out.legal_action_id[nl] = static_cast<std::int16_t>(actionId);
            out.legal_obj_idx[nl] = static_cast<std::int16_t>(idx);
            ++nl;
        }
        return idx;
    };

    auto addDrinkablePotions = [&]() {
        for (int i = 0; i < std::min(gc.potionCapacity, kMaxPotions); ++i) {
            if (!isOccupiedPotion(gc.potions[i])) continue;
            if (!RoomAction(0x80000000u | static_cast<unsigned>(i)).isValidAction(gc)) continue;
            float flt[kUpperObjFltDim]{};
            flt[0] = static_cast<float>(i) / 5.0f;
            addObj(17, static_cast<int>(gc.potions[i]), 0, flt, kUpperPotion + i);
        }
    };

    if (gc.outcome != GameOutcome::UNDECIDED) {
        out.n_obj = no;
        out.n_legal = nl;
        return;
    }

    switch (gc.screenState) {
        case ScreenState::MAP_SCREEN: {
            addDrinkablePotions();
            const auto choices = gc.getMapChoices();
            bool safeCol[7]{};
            bool applyBurningFilter = false;
            if (forceLastChanceKeys && gc.act == 3 && !gc.greenKey && gc.map &&
                gc.map->burningEliteX >= 0 && gc.curMapNodeY < gc.map->burningEliteY) {
                computeBurningEliteSafeMask(gc, safeCol);
                for (int col : choices) {
                    if (col >= 0 && col < 7 && safeCol[col]) {
                        applyBurningFilter = true;
                        break;
                    }
                }
            }
            const int nextY = std::min(gc.curMapNodeY + 1, 14);
            for (int col : choices) {
                if (applyBurningFilter && !safeCol[col]) continue;
                float flt[kUpperObjFltDim]{};
                int roomId = static_cast<int>(Room::BOSS) + 1;
                if (gc.curMapNodeY < 14 && gc.map) {
                    const auto &node = gc.map->getNode(col, nextY);
                    roomId = static_cast<int>(node.room) + 1;
                    if (col == gc.map->burningEliteX && nextY == gc.map->burningEliteY && !gc.greenKey) {
                        flt[2] = 1.0f;
                        if (gc.map->burningEliteBuff >= 0 && gc.map->burningEliteBuff < 4) {
                            flt[3 + gc.map->burningEliteBuff] = 1.0f;
                        }
                    }
                }
                flt[0] = static_cast<float>(col) / 6.0f;
                flt[1] = static_cast<float>(nextY) / 14.0f;
                flt[7] = gc.isNormalMapConnection(col) ? 0.0f : 1.0f;  // uses Wing Boots
                addObj(1, roomId, 0, flt, kUpperMap + col);
            }
            break;
        }

        case ScreenState::REWARDS: {
            const auto &r = gc.info.rewardsContainer;
            const bool forceAct3Sapphire = forceLastChanceKeys && gc.act == 3 && !gc.blueKey &&
                gc.curMapNodeY >= 8 && r.sapphireKey;
            const bool forceAct3Emerald = forceLastChanceKeys && gc.act == 3 && !gc.greenKey &&
                r.emeraldKey;

            switch (cur.stage) {
                case kStageRelic: {
                    const bool isLinkedSapphire = r.sapphireKey && (cur.relic + 1 == r.relicCount);
                    const bool mustTakeKey = forceAct3Sapphire && isLinkedSapphire;
                    if (cur.relic < r.relicCount) {
                        const int rid = static_cast<int>(r.relics[cur.relic]) + 1;
                        float flt[kUpperObjFltDim]{};
                        flt[0] = isLinkedSapphire ? 1.0f : 0.0f;
                        addObj(3, rid, 0, flt, mustTakeKey ? -1 : (kUpperRewardRelic + cur.relic));
                    }
                    if (isLinkedSapphire) {
                        float flt[kUpperObjFltDim]{};
                        flt[0] = 1.0f;  // sapphire key
                        addObj(6, 2, 0, flt, kUpperRewardKey);
                    }
                    if (!mustTakeKey) {
                        float flt[kUpperObjFltDim]{};
                        addObj(18, 1, 0, flt, kUpperProceed);
                    }
                    break;
                }
                case kStageKey: {
                    const bool isEmerald = r.emeraldKey;
                    const bool mustTake = (isEmerald && forceAct3Emerald) || (!isEmerald && forceAct3Sapphire);
                    float flt[kUpperObjFltDim]{};
                    flt[0] = isEmerald ? 0.0f : 1.0f;
                    addObj(6, isEmerald ? 1 : 2, 0, flt, kUpperRewardKey);
                    if (!mustTake) {
                        float pflt[kUpperObjFltDim]{};
                        addObj(18, 1, 0, pflt, kUpperProceed);
                    }
                    break;
                }
                case kStageGold: {
                    if (cur.gold < r.goldRewardCount) {
                        float flt[kUpperObjFltDim]{};
                        flt[0] = static_cast<float>(r.gold[cur.gold]) / 500.0f;
                        addObj(2, 0, 0, flt, kUpperRewardGold + cur.gold);
                    }
                    float pflt[kUpperObjFltDim]{};
                    addObj(18, 1, 0, pflt, kUpperProceed);
                    break;
                }
                case kStagePotion: {
                    if (cur.potion < r.potionCount) {
                        const bool canClaim = !gc.hasRelic(RelicId::SOZU) && gc.potionCapacity > 0;
                        float flt[kUpperObjFltDim]{};
                        flt[0] = (gc.potionCount < gc.potionCapacity) ? 0.0f : 1.0f;  // belt full?
                        addObj(4, static_cast<int>(r.potions[cur.potion]), 0, flt,
                               canClaim ? (kUpperRewardPotion + cur.potion) : -1);
                    }
                    addDrinkablePotions();
                    float pflt[kUpperObjFltDim]{};
                    addObj(18, 1, 0, pflt, kUpperProceed);
                    break;
                }
                case kStageReplace: {
                    if (cur.potion < r.potionCount) {
                        float flt[kUpperObjFltDim]{};
                        flt[0] = 1.0f;
                        addObj(4, static_cast<int>(r.potions[cur.potion]), 0, flt, -1);  // incoming potion info
                    }
                    if (!gc.hasRelic(RelicId::SOZU)) {
                        for (int i = 0; i < std::min(gc.potionCapacity, kMaxPotions); ++i) {
                            if (!isOccupiedPotion(gc.potions[i])) continue;
                            float flt[kUpperObjFltDim]{};
                            flt[0] = static_cast<float>(i) / 5.0f;
                            flt[1] = 1.0f;  // discard-to-replace
                            addObj(17, static_cast<int>(gc.potions[i]), 0, flt, kUpperPotion + i);
                        }
                    }
                    float pflt[kUpperObjFltDim]{};
                    addObj(18, 1, 0, pflt, kUpperProceed);
                    break;
                }
                case kStageCard: {
                    if (r.cardRewardCount > 0) {
                        const auto &offer = r.cardRewards[r.cardRewardCount - 1];
                        for (int i = 0; i < offer.size(); ++i) {
                            const auto &c = offer[i];
                            float flt[kUpperObjFltDim]{};
                            flt[1] = static_cast<float>(c.getUpgraded()) / 5.0f;
                            flt[2] = (c.id == CardId::RITUAL_DAGGER || c.id == CardId::GENETIC_ALGORITHM)
                                ? static_cast<float>(c.misc) / 50.0f : 0.0f;
                            addObj(5, static_cast<int>(c.id), 0, flt, kUpperRewardCard + i);
                        }
                    }
                    float sflt[kUpperObjFltDim]{};
                    addObj(18, 2, 0, sflt, kUpperRewardSkip);  // plain skip (preserves Max HP)
                    if (gc.hasRelic(RelicId::SINGING_BOWL)) {
                        float bflt[kUpperObjFltDim]{};
                        bflt[0] = 1.0f;
                        addObj(18, 5, 0, bflt, kUpperProceed);  // Singing Bowl (+2 Max HP)
                    }
                    break;
                }
                case kStageDone:
                default: {
                    float pflt[kUpperObjFltDim]{};
                    addObj(18, 0, 0, pflt, kUpperProceed);
                    break;
                }
            }
            break;
        }

        case ScreenState::REST_ROOM: {
            addDrinkablePotions();
            const auto acts = RoomAction::getAllActionsInState(gc);
            bool hasRecall = false;
            for (const auto &a : acts) {
                if (a.getIdx1() == 2) { hasRecall = true; break; }
            }
            const bool forceAct3Ruby = forceLastChanceKeys && gc.act == 3 && !gc.redKey &&
                gc.curMapNodeY == 14 && hasRecall;
            const int restHeal = static_cast<int>(gc.maxHp * 0.30f) +
                (gc.hasRelic(RelicId::REGAL_PILLOW) ? 15 : 0);
            for (const auto &a : acts) {
                const int idx = a.getIdx1();
                if (forceAct3Ruby && idx != 2) continue;
                float flt[kUpperObjFltDim]{};
                if (idx == 0) {
                    flt[0] = static_cast<float>(std::min(restHeal, std::max(0, gc.maxHp - gc.curHp))) / 100.0f;
                } else if (idx == 1) {
                    flt[0] = static_cast<float>(gc.deck.upgradeableCount) / 20.0f;
                }
                const int aid = (idx == 6) ? kUpperProceed : (kUpperCampfire + idx);
                addObj(7, idx + 1, 0, flt, aid);
            }
            break;
        }

        case ScreenState::TREASURE_ROOM: {
            addDrinkablePotions();
            // N'loth's Hungry Face removes the sole chest relic (and its linked Sapphire Key)
            // unless Matryoshka adds an extra relic first. Never force-open a chest that cannot yield the key!
            const bool hungryFaceEatsKey =
                gc.hasRelic(RelicId::NLOTHS_HUNGRY_FACE) &&
                gc.relics.getRelicValue(RelicId::NLOTHS_HUNGRY_FACE) > 0 &&
                !(gc.hasRelic(RelicId::MATRYOSHKA) &&
                  gc.relics.getRelicValue(RelicId::MATRYOSHKA) > 0);
            const bool forceOpen = forceLastChanceKeys && gc.act == 3 && !gc.blueKey &&
                gc.curMapNodeY >= 8 && !hungryFaceEatsKey;
            float fltOpen[kUpperObjFltDim]{};
            fltOpen[0] = gc.info.haveGold ? 1.0f : 0.0f;
            addObj(10, static_cast<int>(gc.info.chestSize) + 1, 0, fltOpen, kUpperChest + 0);
            if (!forceOpen) {
                float fltSkip[kUpperObjFltDim]{};
                addObj(10, 0, 0, fltSkip, kUpperChest + 1);
            }
            break;
        }

        case ScreenState::BOSS_RELIC_REWARDS: {
            addDrinkablePotions();
            for (int i = 0; i < 3; ++i) {
                const int rid = static_cast<int>(gc.info.bossRelics[i]) + 1;
                float flt[kUpperObjFltDim]{};
                addObj(11, rid, 0, flt, kUpperBossRelic + i);
            }
            // Allow boss relic skip (chooseBossRelic(3)) via PROCEED!
            float sflt[kUpperObjFltDim]{};
            addObj(18, 3, 0, sflt, kUpperProceed);
            break;
        }

        case ScreenState::SHOP_ROOM: {
            addDrinkablePotions();
            const auto &shop = gc.info.shop;
            bool legalCard[7]{}, legalRelic[3]{}, legalPot[3]{}, legalRemove = false;
            for (const auto &a : RoomAction::getAllActionsInState(gc)) {
                const int i = a.getIdx1();
                switch (a.getRewardsActionType()) {
                    case Claim::CARD: if (i >= 0 && i < 7) legalCard[i] = true; break;
                    case Claim::RELIC: if (i >= 0 && i < 3) legalRelic[i] = true; break;
                    case Claim::POTION: if (i >= 0 && i < 3) legalPot[i] = true; break;
                    case Claim::CARD_REMOVE: legalRemove = true; break;
                    default: break;
                }
            }
            for (int i = 0; i < 7; ++i) {
                if (shop.cards[i].id == CardId::INVALID) continue;
                float flt[kUpperObjFltDim]{};
                flt[0] = static_cast<float>(shop.cardPrice(i)) / 500.0f;
                flt[1] = static_cast<float>(shop.cards[i].getUpgraded()) / 5.0f;
                flt[2] = legalCard[i] ? 1.0f : 0.0f;
                addObj(12, static_cast<int>(shop.cards[i].id), 0, flt, legalCard[i] ? (kUpperShopCard + i) : -1);
            }
            for (int i = 0; i < 3; ++i) {
                if (shop.relics[i] == RelicId::INVALID) continue;
                float flt[kUpperObjFltDim]{};
                flt[0] = static_cast<float>(shop.relicPrice(i)) / 500.0f;
                flt[2] = legalRelic[i] ? 1.0f : 0.0f;
                addObj(13, static_cast<int>(shop.relics[i]) + 1, 0, flt, legalRelic[i] ? (kUpperShopRelic + i) : -1);
            }
            for (int i = 0; i < 3; ++i) {
                if (!isOccupiedPotion(shop.potions[i])) continue;
                float flt[kUpperObjFltDim]{};
                flt[0] = static_cast<float>(shop.potionPrice(i)) / 500.0f;
                flt[2] = legalPot[i] ? 1.0f : 0.0f;
                addObj(14, static_cast<int>(shop.potions[i]), 0, flt, legalPot[i] ? (kUpperShopPotion + i) : -1);
            }
            if (shop.removeCost >= 0) {
                float flt[kUpperObjFltDim]{};
                flt[0] = static_cast<float>(shop.removeCost) / 500.0f;
                flt[2] = legalRemove ? 1.0f : 0.0f;
                addObj(15, 0, 0, flt, legalRemove ? kUpperShopRemove : -1);
            }
            float pflt[kUpperObjFltDim]{};
            addObj(18, 4, 0, pflt, kUpperProceed);
            break;
        }

        case ScreenState::EVENT_SCREEN: {
            addDrinkablePotions();
            const auto acts = RoomAction::getAllActionsInState(gc);
            if (gc.curEvent == Event::NEOW) {
                for (const auto &a : acts) {
                    const int i = a.getIdx1();
                    if (i < 0 || i >= 4) continue;
                    const auto &opt = gc.info.neowRewards[i];
                    float flt[kUpperObjFltDim]{};
                    flt[0] = static_cast<float>(i) / 4.0f;
                    addObj(9, static_cast<int>(opt.r) + 1, static_cast<int>(opt.d) + 1, flt, kUpperNeow + i);
                }
            } else {
                for (const auto &a : acts) {
                    const int i = a.getIdx1();
                    if (i < 0 || i >= 10) continue;
                    int ent2 = 0;
                    float flt[kUpperObjFltDim]{};
                    flt[0] = static_cast<float>(i) / 10.0f;
                    flt[5] = static_cast<float>(gc.info.eventData) / 10.0f;
                    flt[6] = static_cast<float>(gc.info.phase) / 5.0f;
                    switch (gc.curEvent) {
                        case Event::FALLING: {
                            int cidx = (i == 0) ? gc.info.skillCardDeckIdx
                                     : (i == 1) ? gc.info.powerCardDeckIdx
                                     : (i == 2) ? gc.info.attackCardDeckIdx : -1;
                            if (cidx >= 0 && cidx < gc.deck.size()) {
                                ent2 = static_cast<int>(gc.deck.cards[cidx].id);
                                flt[3] = 1.0f;
                                flt[4] = static_cast<float>(gc.deck.cards[cidx].getUpgraded()) / 5.0f;
                            }
                            break;
                        }
                        case Event::NLOTH: {
                            int ridx = (i == 0) ? gc.info.relicIdx0 : (i == 1) ? gc.info.relicIdx1 : -1;
                            if (ridx >= 0 && ridx < gc.relics.size()) {
                                ent2 = static_cast<int>(gc.relics.relics[ridx].id) + 1;
                                flt[3] = 2.0f;
                            }
                            break;
                        }
                        case Event::WE_MEET_AGAIN: {
                            if (i == 0 && gc.info.potionIdx >= 0 && gc.info.potionIdx < 5) {
                                ent2 = static_cast<int>(gc.potions[gc.info.potionIdx]);
                                flt[3] = 3.0f;
                            } else if (i == 1) {
                                flt[1] = static_cast<float>(gc.info.gold) / 500.0f;
                            } else if (i == 2 && gc.info.cardIdx >= 0 && gc.info.cardIdx < gc.deck.size()) {
                                ent2 = static_cast<int>(gc.deck.cards[gc.info.cardIdx].id);
                                flt[3] = 1.0f;
                                flt[4] = static_cast<float>(gc.deck.cards[gc.info.cardIdx].getUpgraded()) / 5.0f;
                            }
                            break;
                        }
                        case Event::NOTE_FOR_YOURSELF: {
                            if (i == 0) {
                                ent2 = static_cast<int>(gc.noteForYourselfCard.id);
                                flt[3] = 1.0f;
                                flt[4] = static_cast<float>(gc.noteForYourselfCard.getUpgraded()) / 5.0f;
                            }
                            break;
                        }
                        case Event::DESIGNER_IN_SPIRE: {
                            const bool hard = gc.ascension >= 15;
                            if (i <= 1) flt[1] = (hard ? 50.0f : 40.0f) / 500.0f;
                            else if (i <= 3) flt[1] = (hard ? 75.0f : 60.0f) / 500.0f;
                            else if (i == 4) flt[1] = (hard ? 110.0f : 90.0f) / 500.0f;
                            else flt[2] = (hard ? 5.0f : 3.0f) / 100.0f;
                            break;
                        }
                        case Event::KNOWING_SKULL: {
                            if (i == 0) flt[2] = static_cast<float>(gc.info.hpAmount0) / 100.0f;
                            else if (i == 1) flt[2] = static_cast<float>(gc.info.hpAmount1) / 100.0f;
                            else if (i == 2) flt[2] = static_cast<float>(gc.info.hpAmount2) / 100.0f;
                            break;
                        }
                        case Event::WORLD_OF_GOOP: {
                            if (i == 1) flt[1] = static_cast<float>(gc.info.goldLoss) / 500.0f;
                            break;
                        }
                        default:
                            break;
                    }
                    addObj(8, static_cast<int>(gc.curEvent), ent2, flt, kUpperEvent + i);
                }
            }
            break;
        }

        case ScreenState::CARD_SELECT: {
            addDrinkablePotions();
            // Already-selected cards (informational)
            for (int i = 0; i < gc.info.haveSelectedCards.size(); ++i) {
                const auto &sc = gc.info.haveSelectedCards[i];
                float flt[kUpperObjFltDim]{};
                flt[1] = static_cast<float>(sc.card.getUpgraded()) / 5.0f;
                flt[7] = 1.0f;  // already selected
                addObj(16, static_cast<int>(sc.card.id), 0, flt, -1);
            }
            // Selectable candidate cards
            const int n = std::min(static_cast<int>(gc.info.toSelectCards.size()), 96);
            for (int i = 0; i < n; ++i) {
                const auto &sc = gc.info.toSelectCards[i];
                float flt[kUpperObjFltDim]{};
                flt[1] = static_cast<float>(sc.card.getUpgraded()) / 5.0f;
                flt[2] = (sc.card.id == CardId::RITUAL_DAGGER || sc.card.id == CardId::GENETIC_ALGORITHM)
                    ? static_cast<float>(sc.card.misc) / 50.0f : 0.0f;
                if (sc.deckIdx >= 0) {
                    flt[3] = (gc.deck.bottleIdxs[0] == sc.deckIdx) ? 1.0f : 0.0f;
                    flt[4] = (gc.deck.bottleIdxs[1] == sc.deckIdx) ? 1.0f : 0.0f;
                    flt[5] = (gc.deck.bottleIdxs[2] == sc.deckIdx) ? 1.0f : 0.0f;
                }
                addObj(16, static_cast<int>(sc.card.id), 0, flt, kUpperGridPick + i);
            }
            break;
        }

        default:
            break;
    }

    out.n_obj = no;
    out.n_legal = nl;
}

inline void applyUpperAction(GameContext &gc, RewardCursor &cur, int actionId) {
    if (gc.screenState == ScreenState::REWARDS) {
        auto &r = gc.info.rewardsContainer;
        if (cur.stage == kStageDone) {
            RoomAction(Claim::SKIP).execute(gc);
        } else if (cur.stage == kStageCard) {
            const int offer = r.cardRewardCount - 1;
            if (actionId == kUpperRewardSkip) {
                // Plain skip: do not trigger Singing Bowl!
            } else if (actionId == kUpperProceed && gc.hasRelic(RelicId::SINGING_BOWL)) {
                gc.playerIncreaseMaxHp(2);
            } else {
                const int slot = actionId - kUpperRewardCard;
                if (slot < 0 || slot >= r.cardRewards[offer].size()) {
                    throw std::invalid_argument("invalid reward card slot");
                }
                gc.deck.obtain(gc, r.cardRewards[offer][slot]);
            }
            r.removeCardReward(offer);
        } else if (actionId == kUpperProceed) {
            switch (cur.stage) {
                case kStageRelic:
                    if (++cur.relic == r.relicCount && r.sapphireKey && !r.emeraldKey) {
                        cur.key = 1;
                    }
                    break;
                case kStageKey:
                    cur.key = 1;
                    break;
                case kStageGold:
                    ++cur.gold;
                    break;
                case kStageReplace:
                    cur.stage = kStagePotion;
                    ++cur.potion;
                    break;
                case kStagePotion:
                    ++cur.potion;
                    break;
            }
        } else if (actionId == kUpperRewardKey) {
            RoomAction(Claim::KEY).execute(gc);
            cur.key = 1;
        } else if (cur.stage == kStageReplace && actionId >= kUpperPotion && actionId < kUpperPotion + 5) {
            gc.discardPotionAtIdx(actionId - kUpperPotion);
            cur.stage = kStagePotion;
            RoomAction(Claim::POTION, cur.potion).execute(gc);
        } else if (actionId >= kUpperPotion && actionId < kUpperPotion + 5) {
            RoomAction(0x80000000u | static_cast<unsigned>(actionId - kUpperPotion)).execute(gc);
        } else if (cur.stage == kStagePotion) {
            RoomAction a(Claim::POTION, cur.potion);
            if (!a.isValidAction(gc)) {
                cur.stage = kStageReplace;
            } else {
                a.execute(gc);
            }
        } else if (cur.stage == kStageGold) {
            RoomAction(Claim::GOLD, cur.gold).execute(gc);
        } else if (cur.stage == kStageRelic) {
            RoomAction(Claim::RELIC, cur.relic).execute(gc);
        } else {
            throw std::invalid_argument("invalid reward action");
        }
        advanceRewardCursor(gc, cur);
        return;
    }

    if (actionId >= kUpperPotion && actionId < kUpperPotion + 5) {
        RoomAction(0x80000000u | static_cast<unsigned>(actionId - kUpperPotion)).execute(gc);
    } else if (actionId >= kUpperMap && actionId < kUpperMap + 7) {
        gc.transitionToMapNode(actionId - kUpperMap);
    } else if (actionId >= kUpperCampfire && actionId < kUpperCampfire + 6) {
        gc.chooseCampfireOption(actionId - kUpperCampfire);
    } else if (actionId >= kUpperEvent && actionId < kUpperEvent + 10) {
        gc.chooseEventOption(actionId - kUpperEvent);
    } else if (actionId >= kUpperNeow && actionId < kUpperNeow + 4) {
        gc.chooseNeowOption(gc.info.neowRewards[actionId - kUpperNeow]);
    } else if (actionId >= kUpperChest && actionId < kUpperChest + 2) {
        gc.chooseTreasureRoomOption(actionId == kUpperChest);
    } else if (actionId >= kUpperBossRelic && actionId < kUpperBossRelic + 3) {
        gc.chooseBossRelic(actionId - kUpperBossRelic);
    } else if (actionId >= kUpperShopCard && actionId < kUpperShopCard + 7) {
        RoomAction(Claim::CARD, actionId - kUpperShopCard).execute(gc);
    } else if (actionId >= kUpperShopRelic && actionId < kUpperShopRelic + 3) {
        RoomAction(Claim::RELIC, actionId - kUpperShopRelic).execute(gc);
    } else if (actionId >= kUpperShopPotion && actionId < kUpperShopPotion + 3) {
        RoomAction(Claim::POTION, actionId - kUpperShopPotion).execute(gc);
    } else if (actionId == kUpperShopRemove) {
        RoomAction(Claim::CARD_REMOVE).execute(gc);
    } else if (actionId == kUpperProceed) {
        if (gc.screenState == ScreenState::BOSS_RELIC_REWARDS) {
            gc.chooseBossRelic(3);  // Skip boss relic
        } else if (gc.screenState == ScreenState::REST_ROOM) {
            gc.chooseCampfireOption(6);  // Skip campfire when nothing legal
        } else if (gc.screenState == ScreenState::SHOP_ROOM) {
            RoomAction(Claim::SKIP).execute(gc);
        } else {
            throw std::invalid_argument("unexpected PROCEED action");
        }
    } else if (actionId >= kUpperGridPick && actionId < kUpperGridPick + 96) {
        gc.chooseSelectCardScreenOption(actionId - kUpperGridPick);
    } else {
        throw std::invalid_argument("unknown upper action id");
    }
    advanceRewardCursor(gc, cur);
}

}  // namespace sts::v2
