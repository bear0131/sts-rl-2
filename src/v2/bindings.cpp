#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "v2/card_stats.h"
#include "v2/mcts.h"
#include "v2/obs_v21.h"
#include "v2/search_pool.h"
#include "v2/upper_obs_v21.h"
#include "v2/vec_env.h"

namespace py = pybind11;
using namespace sts;
using namespace sts::v2;

namespace {

py::dict inventoryRow(const GameInventory &row, int slot) {
    py::dict d;
    py::list cards, relics;
    for (const auto &[id, upgrade] : row.cards) cards.append(py::make_tuple(getCardStringId(id), upgrade));
    for (const auto id : row.relics) relics.append(getRelicName(id));
    d["deck"] = cards;
    d["relics"] = relics;
    d["slot"] = slot;
    d["seed"] = std::to_string(row.seed);
    d["act"] = row.act;
    d["floor"] = row.floor;
    d["hp"] = row.hp;
    d["max_hp"] = row.maxHp;
    d["gold"] = row.gold;
    d["actions"] = row.actions;
    d["terminal"] = row.terminal;
    d["phase"] = row.terminal ? "game_over" : row.phase == kPhaseCombat ? "combat" :
        row.phase == kPhaseExitAnchor ? "combat_reward" : "upper";
    d["source"] = row.terminal ? "last_completed" : "live";
    d["result"] = row.truncated ? "truncated" : row.won ? "won" : row.terminal ? "lost" : "running";
    if (row.terminal) d["finished_at"] = row.finishedAt;
    if (row.heavenlyPunishmentStartAction >= 0) {
        d["heavenly_punishment_start_action"] = row.heavenlyPunishmentStartAction;
    }
    if (!row.actionHistory.empty()) d["action_history"] = row.actionHistory;
    return d;
}

template <typename T>
py::array_t<T> makeArr(std::vector<py::ssize_t> shape) {
    return py::array_t<T>(shape);
}

py::dict packStaticPrefixBatch(const std::vector<StaticPrefixObs> &items) {
    const int B = static_cast<int>(items.size());
    int maxDeck = 1, maxRelics = 1;
    for (int i = 0; i < B; ++i) {
        maxDeck = std::max(maxDeck, static_cast<int>(items[i].n_deck));
        maxRelics = std::max(maxRelics, static_cast<int>(items[i].n_relics));
    }

    auto run_int = makeArr<std::int32_t>({B, kRunIntDim});
    auto run_flt = makeArr<float>({B, kRunFltDim});
    auto n_deck = makeArr<std::int32_t>({B});
    auto deck_id = makeArr<std::int16_t>({B, maxDeck});
    auto deck_flt = makeArr<float>({B, maxDeck, kDeckFltDim});
    auto n_relics = makeArr<std::int32_t>({B});
    auto relic_id = makeArr<std::int16_t>({B, maxRelics});
    auto map_room = makeArr<std::int16_t>({B, kMapNodes});
    auto map_flt = makeArr<float>({B, kMapNodes, kMapFltDim});

    auto *ri = run_int.mutable_data();
    auto *rf = run_flt.mutable_data();
    auto *nd = n_deck.mutable_data();
    auto *did = deck_id.mutable_data();
    auto *df = deck_flt.mutable_data();
    auto *nr = n_relics.mutable_data();
    auto *rid = relic_id.mutable_data();
    auto *mr = map_room.mutable_data();
    auto *mf = map_flt.mutable_data();

    std::memset(did, 0, static_cast<std::size_t>(B) * maxDeck * sizeof(std::int16_t));
    std::memset(df, 0, static_cast<std::size_t>(B) * maxDeck * kDeckFltDim * sizeof(float));
    std::memset(rid, 0, static_cast<std::size_t>(B) * maxRelics * sizeof(std::int16_t));

    for (int i = 0; i < B; ++i) {
        const auto &it = items[i];
        std::memcpy(ri + i * kRunIntDim, it.run_int, kRunIntDim * sizeof(std::int32_t));
        std::memcpy(rf + i * kRunFltDim, it.run_flt, kRunFltDim * sizeof(float));
        nd[i] = it.n_deck;
        if (it.n_deck > 0) {
            std::memcpy(did + i * maxDeck, it.deck_id, it.n_deck * sizeof(std::int16_t));
            std::memcpy(df + (i * maxDeck) * kDeckFltDim, it.deck_flt,
                        it.n_deck * kDeckFltDim * sizeof(float));
        }
        nr[i] = it.n_relics;
        if (it.n_relics > 0) {
            std::memcpy(rid + i * maxRelics, it.relic_id, it.n_relics * sizeof(std::int16_t));
        }
        std::memcpy(mr + i * kMapNodes, it.map_room, kMapNodes * sizeof(std::int16_t));
        std::memcpy(mf + i * kMapNodes * kMapFltDim, it.map_flt,
                    kMapNodes * kMapFltDim * sizeof(float));
    }

    py::dict d;
    d["run_int"] = run_int;
    d["run_flt"] = run_flt;
    d["n_deck"] = n_deck;
    d["deck_id"] = deck_id;
    d["deck_flt"] = deck_flt;
    d["n_relics"] = n_relics;
    d["relic_id"] = relic_id;
    d["map_room"] = map_room;
    d["map_flt"] = map_flt;
    return d;
}

template <typename Getter>
py::dict packResourcesBatch(int B, Getter &&getRes, ThreadPool *pool = nullptr) {
    int maxRC = 2, maxPot = 2;
    for (int i = 0; i < B; ++i) {
        const ResourcesObs &r = getRes(i);
        maxRC = std::max(maxRC, static_cast<int>(r.n_rcounters));
        maxPot = std::max(maxPot, static_cast<int>(r.n_potions));
    }

    auto hp_cur = makeArr<float>({B, 3});
    auto hp_max = makeArr<float>({B, 3});
    auto res_flt = makeArr<float>({B, kResFltDim});
    auto n_rc = makeArr<std::int32_t>({B});
    auto rc_id = makeArr<std::int16_t>({B, maxRC});
    auto rc_flt = makeArr<float>({B, maxRC, kRCounterFltDim});
    auto n_pot = makeArr<std::int32_t>({B});
    auto pot_id = makeArr<std::int16_t>({B, maxPot});

    auto *hc = hp_cur.mutable_data();
    auto *hm = hp_max.mutable_data();
    auto *rf = res_flt.mutable_data();
    auto *nrc = n_rc.mutable_data();
    auto *rcid = rc_id.mutable_data();
    auto *rcf = rc_flt.mutable_data();
    auto *np = n_pot.mutable_data();
    auto *pid = pot_id.mutable_data();

    auto fillRow = [&](int i) {
        const ResourcesObs &r = getRes(i);
        std::memcpy(hc + i * 3, r.hp_cur_flt, 3 * sizeof(float));
        std::memcpy(hm + i * 3, r.hp_max_flt, 3 * sizeof(float));
        std::memcpy(rf + i * kResFltDim, r.res_flt, kResFltDim * sizeof(float));
        nrc[i] = r.n_rcounters;
        if (r.n_rcounters > 0) {
            std::memcpy(rcid + i * maxRC, r.rcounter_id, r.n_rcounters * sizeof(std::int16_t));
            std::memcpy(rcf + (i * maxRC) * kRCounterFltDim, r.rcounter_flt,
                        r.n_rcounters * kRCounterFltDim * sizeof(float));
        }
        if (r.n_rcounters < maxRC) {
            const int rem = maxRC - r.n_rcounters;
            std::memset(rcid + i * maxRC + r.n_rcounters, 0, rem * sizeof(std::int16_t));
            std::memset(rcf + (i * maxRC + r.n_rcounters) * kRCounterFltDim, 0, rem * kRCounterFltDim * sizeof(float));
        }
        np[i] = r.n_potions;
        if (r.n_potions > 0) {
            std::memcpy(pid + i * maxPot, r.potion_set_id, r.n_potions * sizeof(std::int16_t));
        }
        if (r.n_potions < maxPot) {
            std::memset(pid + i * maxPot + r.n_potions, 0, (maxPot - r.n_potions) * sizeof(std::int16_t));
        }
    };

    if (pool != nullptr && B >= 64) {
        py::gil_scoped_release rel;
        pool->parallelFor(B, [&](int i, int) { fillRow(i); });
    } else {
        for (int i = 0; i < B; ++i) fillRow(i);
    }

    py::dict d;
    d["hp_cur_flt"] = hp_cur;
    d["hp_max_flt"] = hp_max;
    d["res_flt"] = res_flt;
    d["n_rcounters"] = n_rc;
    d["rcounter_id"] = rc_id;
    d["rcounter_flt"] = rc_flt;
    d["n_potions"] = n_pot;
    d["potion_set_id"] = pot_id;
    return d;
}

py::dict packCombatBoardBatch(const std::vector<CombatBoardObs> &items, int count, ThreadPool *pool = nullptr) {
    const int B = count;
    int maxHand = 2, maxEn = 2, maxTop = 2, maxStasis = 2, maxPile = 2, maxSel = 2, maxLeg = 2;
    for (int i = 0; i < B; ++i) {
        const auto &it = items[i];
        maxHand = std::max(maxHand, static_cast<int>(it.n_hand));
        maxEn = std::max(maxEn, static_cast<int>(it.n_enemies));
        maxTop = std::max(maxTop, static_cast<int>(it.n_known_top));
        maxStasis = std::max(maxStasis, static_cast<int>(it.n_stasis));
        maxPile = std::max(maxPile, static_cast<int>(it.n_pile_entries));
        maxSel = std::max(maxSel, static_cast<int>(it.n_select));
        maxLeg = std::max(maxLeg, static_cast<int>(it.n_legal));
    }

    py::dict d = packResourcesBatch(B, [&](int i) -> const ResourcesObs & { return items[i].res; }, pool);

    auto player_flt = makeArr<float>({B, kPlayerFltDim});
    auto n_hand = makeArr<std::int32_t>({B});
    auto hand_id = makeArr<std::int16_t>({B, maxHand});
    auto hand_flt = makeArr<float>({B, maxHand, kHandFltDim});
    auto n_enemies = makeArr<std::int32_t>({B});
    auto enemy_int = makeArr<std::int16_t>({B, maxEn, kEnemyIntDim});
    auto enemy_flt = makeArr<float>({B, maxEn, kEnemyFltDim});
    auto n_known_top = makeArr<std::int32_t>({B});
    auto known_top_id = makeArr<std::int16_t>({B, maxTop});
    auto known_top_flt = makeArr<float>({B, maxTop, kKnownTopFltDim});
    auto n_stasis = makeArr<std::int32_t>({B});
    auto stasis_id = makeArr<std::int16_t>({B, maxStasis});
    auto stasis_flt = makeArr<float>({B, maxStasis, kStasisFltDim});
    auto n_pile = makeArr<std::int32_t>({B});
    auto pile_zone = makeArr<std::int8_t>({B, maxPile});
    auto pile_card_id = makeArr<std::int16_t>({B, maxPile});
    auto pile_flt = makeArr<float>({B, maxPile, kPileFltDim});
    auto pile_totals = makeArr<float>({B, 3});
    auto select_task = makeArr<std::int16_t>({B});
    auto select_zone = makeArr<std::int16_t>({B});
    auto n_select = makeArr<std::int32_t>({B});
    auto select_id = makeArr<std::int16_t>({B, maxSel});
    auto select_flt = makeArr<float>({B, maxSel, kSelectFltDim});
    auto pot_phys = makeArr<std::int16_t>({B, kMaxPotions});
    auto n_legal = makeArr<std::int32_t>({B});
    auto legal_action_id = makeArr<std::int16_t>({B, maxLeg});
    auto legal_verb = makeArr<std::int8_t>({B, maxLeg});
    auto legal_src = makeArr<std::int16_t>({B, maxLeg});
    auto legal_tgt = makeArr<std::int8_t>({B, maxLeg});
    auto legal_act_flt = makeArr<float>({B, maxLeg, kCombatActFltDim});

    auto *pFlt = player_flt.mutable_data();
    auto *pNH = n_hand.mutable_data();
    auto *pHid = hand_id.mutable_data();
    auto *pHFlt = hand_flt.mutable_data();
    auto *pNE = n_enemies.mutable_data();
    auto *pEInt = enemy_int.mutable_data();
    auto *pEFlt = enemy_flt.mutable_data();
    auto *pNT = n_known_top.mutable_data();
    auto *pTid = known_top_id.mutable_data();
    auto *pTFlt = known_top_flt.mutable_data();
    auto *pNS = n_stasis.mutable_data();
    auto *pStid = stasis_id.mutable_data();
    auto *pStFlt = stasis_flt.mutable_data();
    auto *pNP = n_pile.mutable_data();
    auto *pPZ = pile_zone.mutable_data();
    auto *pPCid = pile_card_id.mutable_data();
    auto *pPFlt = pile_flt.mutable_data();
    auto *pPTot = pile_totals.mutable_data();
    auto *pSTask = select_task.mutable_data();
    auto *pSZone = select_zone.mutable_data();
    auto *pNSel = n_select.mutable_data();
    auto *pSelId = select_id.mutable_data();
    auto *pSelFlt = select_flt.mutable_data();
    auto *pPotP = pot_phys.mutable_data();
    auto *pNL = n_legal.mutable_data();
    auto *pLAid = legal_action_id.mutable_data();
    auto *pLVerb = legal_verb.mutable_data();
    auto *pLSrc = legal_src.mutable_data();
    auto *pLTgt = legal_tgt.mutable_data();
    auto *pLActFlt = legal_act_flt.mutable_data();

    auto fillRow = [&](int i) {
        const auto &it = items[i];
        std::memcpy(pFlt + i * kPlayerFltDim, it.player_flt, kPlayerFltDim * sizeof(float));

        pNH[i] = it.n_hand;
        if (it.n_hand > 0) {
            std::memcpy(pHid + i * maxHand, it.hand_id, it.n_hand * sizeof(std::int16_t));
            std::memcpy(pHFlt + (i * maxHand) * kHandFltDim, it.hand_flt, it.n_hand * kHandFltDim * sizeof(float));
        }
        if (it.n_hand < maxHand) {
            const int rem = maxHand - it.n_hand;
            std::memset(pHid + i * maxHand + it.n_hand, 0, rem * sizeof(std::int16_t));
            std::memset(pHFlt + (i * maxHand + it.n_hand) * kHandFltDim, 0, rem * kHandFltDim * sizeof(float));
        }

        pNE[i] = it.n_enemies;
        if (it.n_enemies > 0) {
            std::memcpy(pEInt + (i * maxEn) * kEnemyIntDim, it.enemy_int, it.n_enemies * kEnemyIntDim * sizeof(std::int16_t));
            std::memcpy(pEFlt + (i * maxEn) * kEnemyFltDim, it.enemy_flt, it.n_enemies * kEnemyFltDim * sizeof(float));
        }
        if (it.n_enemies < maxEn) {
            const int rem = maxEn - it.n_enemies;
            std::memset(pEInt + (i * maxEn + it.n_enemies) * kEnemyIntDim, 0, rem * kEnemyIntDim * sizeof(std::int16_t));
            std::memset(pEFlt + (i * maxEn + it.n_enemies) * kEnemyFltDim, 0, rem * kEnemyFltDim * sizeof(float));
        }

        pNT[i] = it.n_known_top;
        if (it.n_known_top > 0) {
            std::memcpy(pTid + i * maxTop, it.known_top_id, it.n_known_top * sizeof(std::int16_t));
            std::memcpy(pTFlt + (i * maxTop) * kKnownTopFltDim, it.known_top_flt, it.n_known_top * kKnownTopFltDim * sizeof(float));
        }
        if (it.n_known_top < maxTop) {
            const int rem = maxTop - it.n_known_top;
            std::memset(pTid + i * maxTop + it.n_known_top, 0, rem * sizeof(std::int16_t));
            std::memset(pTFlt + (i * maxTop + it.n_known_top) * kKnownTopFltDim, 0, rem * kKnownTopFltDim * sizeof(float));
        }

        pNS[i] = it.n_stasis;
        if (it.n_stasis > 0) {
            std::memcpy(pStid + i * maxStasis, it.stasis_id, it.n_stasis * sizeof(std::int16_t));
            std::memcpy(pStFlt + (i * maxStasis) * kStasisFltDim, it.stasis_flt, it.n_stasis * kStasisFltDim * sizeof(float));
        }
        if (it.n_stasis < maxStasis) {
            const int rem = maxStasis - it.n_stasis;
            std::memset(pStid + i * maxStasis + it.n_stasis, 0, rem * sizeof(std::int16_t));
            std::memset(pStFlt + (i * maxStasis + it.n_stasis) * kStasisFltDim, 0, rem * kStasisFltDim * sizeof(float));
        }

        pNP[i] = it.n_pile_entries;
        if (it.n_pile_entries > 0) {
            std::memcpy(pPZ + i * maxPile, it.pile_zone, it.n_pile_entries);
            std::memcpy(pPCid + i * maxPile, it.pile_card_id, it.n_pile_entries * sizeof(std::int16_t));
            std::memcpy(pPFlt + (i * maxPile) * kPileFltDim, it.pile_flt, it.n_pile_entries * kPileFltDim * sizeof(float));
        }
        if (it.n_pile_entries < maxPile) {
            const int rem = maxPile - it.n_pile_entries;
            std::memset(pPZ + i * maxPile + it.n_pile_entries, 0, rem);
            std::memset(pPCid + i * maxPile + it.n_pile_entries, 0, rem * sizeof(std::int16_t));
            std::memset(pPFlt + (i * maxPile + it.n_pile_entries) * kPileFltDim, 0, rem * kPileFltDim * sizeof(float));
        }

        std::memcpy(pPTot + i * 3, it.pile_totals, 3 * sizeof(float));
        pSTask[i] = it.select_task;
        pSZone[i] = it.select_zone;
        pNSel[i] = it.n_select;
        if (it.n_select > 0) {
            std::memcpy(pSelId + i * maxSel, it.select_id, it.n_select * sizeof(std::int16_t));
            std::memcpy(pSelFlt + (i * maxSel) * kSelectFltDim, it.select_flt, it.n_select * kSelectFltDim * sizeof(float));
        }
        if (it.n_select < maxSel) {
            const int rem = maxSel - it.n_select;
            std::memset(pSelId + i * maxSel + it.n_select, 0, rem * sizeof(std::int16_t));
            std::memset(pSelFlt + (i * maxSel + it.n_select) * kSelectFltDim, 0, rem * kSelectFltDim * sizeof(float));
        }

        std::memcpy(pPotP + i * kMaxPotions, it.pot_phys_id, kMaxPotions * sizeof(std::int16_t));
        pNL[i] = it.n_legal;
        if (it.n_legal > 0) {
            std::memcpy(pLAid + i * maxLeg, it.legal_action_id, it.n_legal * sizeof(std::int16_t));
            std::memcpy(pLVerb + i * maxLeg, it.legal_verb, it.n_legal);
            std::memcpy(pLSrc + i * maxLeg, it.legal_src, it.n_legal * sizeof(std::int16_t));
            std::memcpy(pLTgt + i * maxLeg, it.legal_tgt, it.n_legal);
            std::memcpy(pLActFlt + (i * maxLeg) * kCombatActFltDim, it.legal_act_flt, it.n_legal * kCombatActFltDim * sizeof(float));
        }
        if (it.n_legal < maxLeg) {
            const int rem = maxLeg - it.n_legal;
            std::memset(pLAid + i * maxLeg + it.n_legal, 0, rem * sizeof(std::int16_t));
            std::memset(pLVerb + i * maxLeg + it.n_legal, 0, rem);
            std::memset(pLSrc + i * maxLeg + it.n_legal, 0, rem * sizeof(std::int16_t));
            std::memset(pLTgt + i * maxLeg + it.n_legal, 0, rem);
            std::memset(pLActFlt + (i * maxLeg + it.n_legal) * kCombatActFltDim, 0, rem * kCombatActFltDim * sizeof(float));
        }
    };

    if (pool != nullptr && B >= 64) {
        py::gil_scoped_release rel;
        pool->parallelFor(B, [&](int i, int) { fillRow(i); });
    } else {
        for (int i = 0; i < B; ++i) fillRow(i);
    }

    d["player_flt"] = player_flt;
    d["n_hand"] = n_hand;
    d["hand_id"] = hand_id;
    d["hand_flt"] = hand_flt;
    d["n_enemies"] = n_enemies;
    d["enemy_int"] = enemy_int;
    d["enemy_flt"] = enemy_flt;
    d["n_known_top"] = n_known_top;
    d["known_top_id"] = known_top_id;
    d["known_top_flt"] = known_top_flt;
    d["n_stasis"] = n_stasis;
    d["stasis_id"] = stasis_id;
    d["stasis_flt"] = stasis_flt;
    d["n_pile_entries"] = n_pile;
    d["pile_zone"] = pile_zone;
    d["pile_card_id"] = pile_card_id;
    d["pile_flt"] = pile_flt;
    d["pile_totals"] = pile_totals;
    d["select_task"] = select_task;
    d["select_zone"] = select_zone;
    d["n_select"] = n_select;
    d["select_id"] = select_id;
    d["select_flt"] = select_flt;
    d["pot_phys_id"] = pot_phys;
    d["n_legal"] = n_legal;
    d["legal_action_id"] = legal_action_id;
    d["legal_verb"] = legal_verb;
    d["legal_src"] = legal_src;
    d["legal_tgt"] = legal_tgt;
    d["legal_act_flt"] = legal_act_flt;
    return d;
}

py::dict packUpperBatch(const std::vector<UpperObs> &items, ThreadPool *pool = nullptr) {
    const int B = static_cast<int>(items.size());
    std::vector<StaticPrefixObs> prefixes(B);
    int maxObj = 2, maxLeg = 2;
    for (int i = 0; i < B; ++i) {
        prefixes[i] = items[i].prefix;
        maxObj = std::max(maxObj, static_cast<int>(items[i].n_obj));
        maxLeg = std::max(maxLeg, static_cast<int>(items[i].n_legal));
    }
    py::dict d = packStaticPrefixBatch(prefixes);
    py::dict r = packResourcesBatch(B, [&](int i) -> const ResourcesObs & { return items[i].res; }, pool);
    for (auto kv : r) d[kv.first] = kv.second;

    auto n_obj = makeArr<std::int32_t>({B});
    auto obj_kind = makeArr<std::int16_t>({B, maxObj});
    auto obj_ent1 = makeArr<std::int16_t>({B, maxObj});
    auto obj_ent2 = makeArr<std::int16_t>({B, maxObj});
    auto obj_flt = makeArr<float>({B, maxObj, kUpperObjFltDim});
    auto obj_aid = makeArr<std::int16_t>({B, maxObj});
    auto n_legal = makeArr<std::int32_t>({B});
    auto legal_aid = makeArr<std::int16_t>({B, maxLeg});
    auto legal_oidx = makeArr<std::int16_t>({B, maxLeg});

    auto *pNObj = n_obj.mutable_data();
    auto *pOKind = obj_kind.mutable_data();
    auto *pOE1 = obj_ent1.mutable_data();
    auto *pOE2 = obj_ent2.mutable_data();
    auto *pOFlt = obj_flt.mutable_data();
    auto *pOAid = obj_aid.mutable_data();
    auto *pNLeg = n_legal.mutable_data();
    auto *pLAid = legal_aid.mutable_data();
    auto *pLOidx = legal_oidx.mutable_data();

    auto fillRow = [&](int i) {
        const auto &it = items[i];
        pNObj[i] = it.n_obj;
        if (it.n_obj > 0) {
            std::memcpy(pOKind + i * maxObj, it.obj_kind, it.n_obj * sizeof(std::int16_t));
            std::memcpy(pOE1 + i * maxObj, it.obj_ent1, it.n_obj * sizeof(std::int16_t));
            std::memcpy(pOE2 + i * maxObj, it.obj_ent2, it.n_obj * sizeof(std::int16_t));
            std::memcpy(pOFlt + (i * maxObj) * kUpperObjFltDim, it.obj_flt,
                        it.n_obj * kUpperObjFltDim * sizeof(float));
            std::memcpy(pOAid + i * maxObj, it.obj_action_id, it.n_obj * sizeof(std::int16_t));
        }
        if (it.n_obj < maxObj) {
            const int rem = maxObj - it.n_obj;
            std::memset(pOKind + i * maxObj + it.n_obj, 0, rem * sizeof(std::int16_t));
            std::memset(pOE1 + i * maxObj + it.n_obj, 0, rem * sizeof(std::int16_t));
            std::memset(pOE2 + i * maxObj + it.n_obj, 0, rem * sizeof(std::int16_t));
            std::memset(pOFlt + (i * maxObj + it.n_obj) * kUpperObjFltDim, 0, rem * kUpperObjFltDim * sizeof(float));
            std::memset(pOAid + i * maxObj + it.n_obj, -1, rem * sizeof(std::int16_t));
        }
        pNLeg[i] = it.n_legal;
        if (it.n_legal > 0) {
            std::memcpy(pLAid + i * maxLeg, it.legal_action_id, it.n_legal * sizeof(std::int16_t));
            std::memcpy(pLOidx + i * maxLeg, it.legal_obj_idx, it.n_legal * sizeof(std::int16_t));
        }
        if (it.n_legal < maxLeg) {
            const int rem = maxLeg - it.n_legal;
            std::memset(pLAid + i * maxLeg + it.n_legal, 0, rem * sizeof(std::int16_t));
            std::memset(pLOidx + i * maxLeg + it.n_legal, 0, rem * sizeof(std::int16_t));
        }
    };

    if (pool != nullptr && B >= 32) {
        py::gil_scoped_release rel;
        pool->parallelFor(B, [&](int i, int) { fillRow(i); });
    } else {
        for (int i = 0; i < B; ++i) fillRow(i);
    }

    d["n_obj"] = n_obj;
    d["obj_kind"] = obj_kind;
    d["obj_ent1"] = obj_ent1;
    d["obj_ent2"] = obj_ent2;
    d["obj_flt"] = obj_flt;
    d["obj_action_id"] = obj_aid;
    d["n_legal"] = n_legal;
    d["legal_action_id"] = legal_aid;
    d["legal_obj_idx"] = legal_oidx;
    return d;
}

// Persistent scratch buffers inside PyMctsWrapper to avoid reallocations
class PyMctsWrapper {
public:
    explicit PyMctsWrapper(MctsConfig cfg) : engine_(cfg) {}

    void setConfig(MctsConfig cfg) { engine_.setConfig(cfg); }

    void beginSearch(
        VecStsEnv &env,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> slotIds,
        py::array_t<float, py::array::c_style | py::array::forcecast> rootPriors,
        py::array_t<float, py::array::c_style | py::array::forcecast> rootValues,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> worldsPerRoot,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> simsPerWorld,
        std::uint64_t seedNonce
    ) {
        const int nRoots = static_cast<int>(slotIds.size());
        if (rootPriors.ndim() != 2 || rootPriors.shape(0) != nRoots) {
            throw std::invalid_argument("rootPriors shape mismatch");
        }
        const int priorCols = static_cast<int>(rootPriors.shape(1));
        rootObs_.resize(nRoots);
        paddedPriors_.assign(static_cast<std::size_t>(nRoots) * kMaxCombatLegal, 0.0f);
        const float *pIn = rootPriors.data();
        const int copyCols = std::min(priorCols, kMaxCombatLegal);
        for (int r = 0; r < nRoots; ++r) {
            std::memcpy(paddedPriors_.data() + r * kMaxCombatLegal, pIn + r * priorCols,
                        copyCols * sizeof(float));
        }

        const auto *sids = slotIds.data();
        const auto *rvals = rootValues.data();
        const auto *wpr = worldsPerRoot.data();
        const auto *spw = simsPerWorld.data();

        {
            py::gil_scoped_release rel;
            env.encodeCombatBatch(sids, nRoots, rootObs_.data());
            engine_.beginSearch(env, sids, rootObs_.data(), paddedPriors_.data(), rvals,
                                wpr, spw, nRoots, seedNonce);
        }

        const int T = engine_.totalTrees();
        const int maxLeaves = T * std::max(1, engine_.config().vl_batch);
        if (static_cast<int>(midObsBuf_.size()) < maxLeaves) {
            midObsBuf_.resize(maxLeaves);
            midSlotBuf_.resize(maxLeaves);
            exitObsBuf_.resize(maxLeaves);
            exitSlotBuf_.resize(maxLeaves);
        }
    }

    py::tuple selectLeaves(VecStsEnv &env) {
        return selectLeavesRange(env, 0, engine_.totalTrees());
    }

    py::tuple selectLeavesRange(VecStsEnv &env, int tBegin, int tEnd) {
        int nMid = 0, nExit = 0;
        {
            py::gil_scoped_release rel;
            engine_.selectLeavesRange(env, tBegin, tEnd, midObsBuf_.data(), midSlotBuf_.data(), nMid,
                                      exitObsBuf_.data(), exitSlotBuf_.data(), nExit);
        }

        py::object midDict = py::none();
        auto midSlots = makeArr<std::int32_t>({nMid});
        if (nMid > 0) {
            std::memcpy(midSlots.mutable_data(), midSlotBuf_.data(), nMid * sizeof(std::int32_t));
            midDict = packCombatBoardBatch(midObsBuf_, nMid, &env.pool());
        }

        py::object exitDict = py::none();
        auto exitSlots = makeArr<std::int32_t>({nExit});
        if (nExit > 0) {
            std::memcpy(exitSlots.mutable_data(), exitSlotBuf_.data(), nExit * sizeof(std::int32_t));
            exitDict = packResourcesBatch(nExit, [&](int i) -> const ResourcesObs & { return exitObsBuf_[i]; }, &env.pool());
        }
        return py::make_tuple(nMid, midSlots, midDict, nExit, exitSlots, exitDict);
    }

    void backupLeaves(
        VecStsEnv &env,
        py::array_t<float, py::array::c_style | py::array::forcecast> midValues,
        py::array_t<float, py::array::c_style | py::array::forcecast> midPriors,
        py::array_t<float, py::array::c_style | py::array::forcecast> exitValues
    ) {
        backupLeavesRange(env, 0, engine_.totalTrees(), midValues, midPriors, exitValues);
    }

    void backupLeavesRange(
        VecStsEnv &env,
        int tBegin,
        int tEnd,
        py::array_t<float, py::array::c_style | py::array::forcecast> midValues,
        py::array_t<float, py::array::c_style | py::array::forcecast> midPriors,
        py::array_t<float, py::array::c_style | py::array::forcecast> exitValues
    ) {
        const int nMid = static_cast<int>(midValues.size());
        const int nExit = static_cast<int>(exitValues.size());
        const int cols = (nMid > 0 && midPriors.ndim() == 2) ? static_cast<int>(midPriors.shape(1)) : 0;
        const float *pIn = (nMid > 0 && cols > 0) ? midPriors.data() : nullptr;
        const float *mv = nMid > 0 ? midValues.data() : nullptr;
        const float *ev = nExit > 0 ? exitValues.data() : nullptr;
        py::gil_scoped_release rel;
        paddedMidPriors_.assign(static_cast<std::size_t>(nMid) * kMaxCombatLegal, 0.0f);
        if (pIn != nullptr) {
            const int copyCols = std::min(cols, kMaxCombatLegal);
            for (int i = 0; i < nMid; ++i) {
                std::memcpy(paddedMidPriors_.data() + i * kMaxCombatLegal, pIn + i * cols,
                            copyCols * sizeof(float));
            }
        }
        engine_.backupLeavesRange(env, tBegin, tEnd, mv, paddedMidPriors_.data(), nMid, ev, nExit);
    }

    py::tuple backupAndSelectLeavesRange(
        VecStsEnv &env,
        int backupBegin,
        int backupEnd,
        py::array_t<float, py::array::c_style | py::array::forcecast> midValues,
        py::array_t<float, py::array::c_style | py::array::forcecast> midPriors,
        py::array_t<float, py::array::c_style | py::array::forcecast> exitValues,
        int selectBegin,
        int selectEnd
    ) {
        const int nMidIn = static_cast<int>(midValues.size());
        const int nExitIn = static_cast<int>(exitValues.size());
        const int cols = (nMidIn > 0 && midPriors.ndim() == 2) ? static_cast<int>(midPriors.shape(1)) : 0;
        const float *pIn = (nMidIn > 0 && cols > 0) ? midPriors.data() : nullptr;
        const float *mv = nMidIn > 0 ? midValues.data() : nullptr;
        const float *ev = nExitIn > 0 ? exitValues.data() : nullptr;
        int nMid = 0, nExit = 0;
        {
            py::gil_scoped_release rel;
            if (backupEnd > backupBegin) {
                paddedMidPriors_.assign(static_cast<std::size_t>(nMidIn) * kMaxCombatLegal, 0.0f);
                if (pIn != nullptr) {
                    const int copyCols = std::min(cols, kMaxCombatLegal);
                    for (int i = 0; i < nMidIn; ++i) {
                        std::memcpy(paddedMidPriors_.data() + i * kMaxCombatLegal, pIn + i * cols,
                                    copyCols * sizeof(float));
                    }
                }
                engine_.backupLeavesRange(env, backupBegin, backupEnd, mv, paddedMidPriors_.data(), nMidIn, ev, nExitIn);
            }
            if (selectEnd > selectBegin) {
                engine_.selectLeavesRange(env, selectBegin, selectEnd, midObsBuf_.data(), midSlotBuf_.data(), nMid,
                                          exitObsBuf_.data(), exitSlotBuf_.data(), nExit);
            }
        }
        py::object midDict = py::none();
        auto midSlots = makeArr<std::int32_t>({nMid});
        if (nMid > 0) {
            std::memcpy(midSlots.mutable_data(), midSlotBuf_.data(), nMid * sizeof(std::int32_t));
            midDict = packCombatBoardBatch(midObsBuf_, nMid, &env.pool());
        }
        py::object exitDict = py::none();
        auto exitSlots = makeArr<std::int32_t>({nExit});
        if (nExit > 0) {
            std::memcpy(exitSlots.mutable_data(), exitSlotBuf_.data(), nExit * sizeof(std::int32_t));
            exitDict = packResourcesBatch(nExit, [&](int i) -> const ResourcesObs & { return exitObsBuf_[i]; }, &env.pool());
        }
        return py::make_tuple(nMid, midSlots, midDict, nExit, exitSlots, exitDict);
    }

    py::tuple extractRootStats(VecStsEnv &env, int maxLegalCols) {
        const int nRoots = static_cast<int>(rootObs_.size());
        const int cols = std::clamp(maxLegalCols, 1, kMaxCombatLegal);
        std::vector<float> fullFeats(static_cast<std::size_t>(nRoots) * kMaxCombatLegal * kSearchFeatDim);
        std::vector<float> fullQ(static_cast<std::size_t>(nRoots) * kMaxCombatLegal);
        std::vector<std::int32_t> fullN(static_cast<std::size_t>(nRoots) * kMaxCombatLegal);
        {
            py::gil_scoped_release rel;
            engine_.extractRootStats(env, fullFeats.data(), fullQ.data(), fullN.data());
        }

        auto feats = makeArr<float>({nRoots, cols, kSearchFeatDim});
        auto qArr = makeArr<float>({nRoots, cols});
        auto nArr = makeArr<std::int32_t>({nRoots, cols});
        for (int r = 0; r < nRoots; ++r) {
            std::memcpy(feats.mutable_data() + r * cols * kSearchFeatDim,
                        fullFeats.data() + r * kMaxCombatLegal * kSearchFeatDim,
                        cols * kSearchFeatDim * sizeof(float));
            std::memcpy(qArr.mutable_data() + r * cols,
                        fullQ.data() + r * kMaxCombatLegal,
                        cols * sizeof(float));
            std::memcpy(nArr.mutable_data() + r * cols,
                        fullN.data() + r * kMaxCombatLegal,
                        cols * sizeof(std::int32_t));
        }
        return py::make_tuple(feats, qArr, nArr);
    }

    int totalTrees() const { return engine_.totalTrees(); }

private:
    BatchedMctsEngine engine_;
    std::vector<CombatBoardObs> rootObs_;
    std::vector<float> paddedPriors_;
    std::vector<float> paddedMidPriors_;
    std::vector<CombatBoardObs> midObsBuf_;
    std::vector<std::int32_t> midSlotBuf_;
    std::vector<ResourcesObs> exitObsBuf_;
    std::vector<std::int32_t> exitSlotBuf_;
};

}  // namespace

PYBIND11_MODULE(sts_v2_native, m) {
    m.doc() = "Unified C++17 A20+Heart Vectorized Environment, OBS v21 Encoder, and Multi-World Batched MCTS";

    m.attr("OBS_VERSION") = kObsVersion;
    m.attr("CARD_VOCAB") = kCardVocab;
    m.attr("CARD_META_DIM") = 20;
    m.attr("RELIC_VOCAB") = kRelicVocab;
    m.attr("POTION_VOCAB") = kPotionVocab;
    m.attr("MONSTER_VOCAB") = kMonsterVocab;
    m.attr("MOVE_VOCAB") = kMoveVocab;
    m.attr("INTENT_VOCAB") = kIntentVocab;
    m.attr("ENCOUNTER_VOCAB") = kEncounterVocab;
    m.attr("EVENT_VOCAB") = kEventVocab;
    m.attr("ROOM_VOCAB") = kRoomVocab;
    m.attr("SELECT_TASK_VOCAB") = kSelectTaskVocab;
    m.attr("NEOW_BONUS_VOCAB") = kNeowBonusVocab;
    m.attr("NEOW_DRAWBACK_VOCAB") = kNeowDrawbackVocab;
    m.attr("NUM_COMBAT_ACTIONS") = kNumCombatActions;
    m.attr("NUM_UPPER_ACTIONS") = kNumUpperActions;
    m.attr("SEARCH_FEAT_DIM") = kSearchFeatDim;
    m.attr("PHASE_UPPER") = kPhaseUpper;
    m.attr("PHASE_COMBAT") = kPhaseCombat;
    m.attr("PHASE_EXIT_ANCHOR") = kPhaseExitAnchor;
    m.attr("MAP_FLT_DIM") = kMapFltDim;
    m.attr("PLAYER_FLT_DIM") = kPlayerFltDim;
    m.attr("HAND_FLT_DIM") = kHandFltDim;
    m.attr("ENEMY_FLT_DIM") = kEnemyFltDim;
    m.attr("RES_FLT_DIM") = kResFltDim;
    m.attr("RCOUNTER_FLT_DIM") = kRCounterFltDim;
    m.attr("DECK_FLT_DIM") = kDeckFltDim;
    m.attr("RUN_INT_DIM") = kRunIntDim;
    m.attr("RUN_FLT_DIM") = kRunFltDim;
    m.attr("UPPER_OBJ_FLT_DIM") = kUpperObjFltDim;
    m.attr("KNOWN_TOP_FLT_DIM") = kKnownTopFltDim;
    m.attr("STASIS_FLT_DIM") = kStasisFltDim;
    m.attr("PILE_FLT_DIM") = kPileFltDim;
    m.attr("SELECT_FLT_DIM") = kSelectFltDim;
    m.attr("COMBAT_ACT_FLT_DIM") = kCombatActFltDim;
    m.attr("MAX_KNOWN_TOP") = kMaxKnownTop;

    // Action ID constants for tests & diagnostics
    m.attr("COMBAT_END_TURN") = kCombatEndTurn;
    m.attr("COMBAT_PLAY_UNTARGETED") = kCombatPlayUntargeted;
    m.attr("COMBAT_PLAY_TARGETED") = kCombatPlayTargeted;
    m.attr("COMBAT_POT_UNTARGETED") = kCombatPotUntargeted;
    m.attr("COMBAT_POT_TARGETED") = kCombatPotTargeted;
    m.attr("COMBAT_PICK_CARD") = kCombatPickCard;
    m.attr("COMBAT_PICK_CARD_LEGACY_CAP") = kCombatPickCardLegacyCap;
    m.attr("COMBAT_CONFIRM_SELECT") = kCombatConfirmSelect;
    m.attr("COMBAT_PICK_CARD_OVERFLOW") = kCombatPickCardOverflow;
    m.attr("MAX_SELECT") = kMaxSelect;
    m.attr("MAX_COMBAT_LEGAL") = kMaxCombatLegal;
    m.attr("UPPER_MAP") = kUpperMap;
    m.attr("UPPER_REWARD_GOLD") = kUpperRewardGold;
    m.attr("UPPER_REWARD_RELIC") = kUpperRewardRelic;
    m.attr("UPPER_REWARD_POTION") = kUpperRewardPotion;
    m.attr("UPPER_REWARD_CARD") = kUpperRewardCard;
    m.attr("UPPER_REWARD_SKIP") = kUpperRewardSkip;
    m.attr("UPPER_REWARD_KEY") = kUpperRewardKey;
    m.attr("UPPER_CAMPFIRE") = kUpperCampfire;
    m.attr("UPPER_EVENT") = kUpperEvent;
    m.attr("UPPER_NEOW") = kUpperNeow;
    m.attr("UPPER_CHEST") = kUpperChest;
    m.attr("UPPER_BOSS_RELIC") = kUpperBossRelic;
    m.attr("UPPER_PROCEED") = kUpperProceed;
    m.attr("UPPER_POTION") = kUpperPotion;
    m.attr("UPPER_GRID_PICK") = kUpperGridPick;

    // Static printed card-face attribute table: [CARD_VOCAB, 2 (unupg/upg), 20] float32.
    // 100% objective public game-card text (type, rarity, cost, base dmg/block, keywords, AOE).
    m.def("card_static_meta_table", []() {
        constexpr int kMetaDim = 20;
        auto arr = makeArr<float>({kCardVocab, 2, kMetaDim});
        float *p = arr.mutable_data();
        std::memset(p, 0, sizeof(float) * static_cast<std::size_t>(kCardVocab) * 2 * kMetaDim);
        for (int i = 0; i < kCardVocab; ++i) {
            if (i <= 0 || i >= 371) continue;
            const auto cid = static_cast<sts::CardId>(i);
            const auto ctype = sts::cardTypes[i];
            const auto crar = sts::cardRarities[i];
            const bool aoe = sts::v2::cardIsAoeAttack(cid);
            const bool isX = sts::isXCost(cid);
            for (int up = 0; up < 2; ++up) {
                const bool u = (up != 0);
                float *dst = p + (i * 2 + up) * kMetaDim;
                if (ctype == sts::CardType::ATTACK) dst[0] = 1.0f;
                else if (ctype == sts::CardType::SKILL) dst[1] = 1.0f;
                else if (ctype == sts::CardType::POWER) dst[2] = 1.0f;
                else if (ctype == sts::CardType::CURSE) dst[3] = 1.0f;
                else if (ctype == sts::CardType::STATUS) dst[4] = 1.0f;

                if (crar == sts::CardRarity::COMMON) dst[5] = 1.0f;
                else if (crar == sts::CardRarity::UNCOMMON) dst[6] = 1.0f;
                else if (crar == sts::CardRarity::RARE) dst[7] = 1.0f;
                else if (crar == sts::CardRarity::BASIC) dst[8] = 1.0f;
                else dst[9] = 1.0f;

                const int cost = sts::getEnergyCost(cid, u);
                dst[10] = (cost >= 0) ? (static_cast<float>(std::min(cost, 5)) / 4.0f) : 0.0f;
                dst[11] = isX ? 1.0f : 0.0f;
                dst[12] = (cost < 0 && !isX) ? 1.0f : 0.0f;

                const int rawDmg = static_cast<int>(sts::cardBaseDamage[up][i]);
                dst[13] = (rawDmg > 0) ? (static_cast<float>(rawDmg) / 30.0f) : 0.0f;
                const sts::CardInstance ci(cid, u);
                dst[14] = static_cast<float>(sts::v2::cardInstanceBaseBlock(ci)) / 30.0f;
                dst[15] = sts::doesCardExhaust(cid, u) ? 1.0f : 0.0f;
                dst[16] = sts::isCardInnate(cid, u) ? 1.0f : 0.0f;
                dst[17] = sts::isCardEthereal(cid, u) ? 1.0f : 0.0f;
                dst[18] = sts::doesCardSelfRetain(cid, u) ? 1.0f : 0.0f;
                dst[19] = aoe ? 1.0f : 0.0f;
            }
        }
        return arr;
    });

    // Useful enum ID lookup helpers for unit tests
    m.def("card_id_by_name", [](const std::string &name) -> int {
        for (int i = 0; i < 371; ++i) {
            if (name == sts::cardEnumStrings[i]) return i;
        }
        throw std::invalid_argument("unknown CardId: " + name);
    });
    m.def("relic_id_by_name", [](const std::string &name) -> int {
        for (int i = 0; i < 181; ++i) {
            if (name == sts::relicEnumNames[i]) return i;
        }
        throw std::invalid_argument("unknown RelicId: " + name);
    });
    m.def("potion_id_by_name", [](const std::string &name) -> int {
        for (int i = 0; i < 44; ++i) {
            if (name == sts::potionNames[i]) return i;
        }
        throw std::invalid_argument("unknown Potion: " + name);
    });
    m.def("encounter_id_by_name", [](const std::string &name) -> int {
        for (int i = 0; i < 64; ++i) {
            if (name == sts::monsterEncounterEnumNames[i]) return i;
        }
        throw std::invalid_argument("unknown MonsterEncounter: " + name);
    });

    py::class_<RewardConfig>(m, "RewardConfig")
        .def(py::init<>())
        .def_readwrite("floor_reward", &RewardConfig::floor_reward)
        .def_readwrite("act1_bonus", &RewardConfig::act1_bonus)
        .def_readwrite("act2_bonus", &RewardConfig::act2_bonus)
        .def_readwrite("act3_bonus", &RewardConfig::act3_bonus)
        .def_readwrite("key_bonus", &RewardConfig::key_bonus)
        .def_readwrite("act4_entry_bonus", &RewardConfig::act4_entry_bonus)
        .def_readwrite("heart_bonus", &RewardConfig::heart_bonus)
        .def_readwrite("enable_act4", &RewardConfig::enable_act4)
        .def_readwrite("force_last_chance_keys", &RewardConfig::force_last_chance_keys)
        .def_readwrite("heavenly_punishment", &RewardConfig::heavenly_punishment)
        .def_readwrite("max_episode_steps", &RewardConfig::max_episode_steps);

    py::class_<MctsConfig>(m, "MctsConfig")
        .def(py::init<>())
        .def_readwrite("c_puct", &MctsConfig::c_puct)
        .def_readwrite("fpu_reduction", &MctsConfig::fpu_reduction)
        .def_readwrite("root_fpu_reduction", &MctsConfig::root_fpu_reduction)
        .def_readwrite("max_forced_chain", &MctsConfig::max_forced_chain)
        .def_readwrite("max_tree_depth", &MctsConfig::max_tree_depth)
        .def_readwrite("vl_batch", &MctsConfig::vl_batch)
        .def_readwrite("vl_penalty", &MctsConfig::vl_penalty)
        .def_readwrite("robust_q_norm", &MctsConfig::robust_q_norm)
        .def_readwrite("root_prior_mix", &MctsConfig::root_prior_mix);

    py::class_<VecStsEnv>(m, "VecStsEnv")
        .def(py::init([](int numEnvs, int ascension, std::uint64_t baseSeed, int numThreads,
                         RewardConfig cfg, const std::string &character) {
                 CharacterClass cc = CharacterClass::IRONCLAD;
                 if (character == "ironclad" || character == "IRONCLAD") cc = CharacterClass::IRONCLAD;
                 else if (character == "silent" || character == "SILENT") cc = CharacterClass::SILENT;
                 else if (character == "defect" || character == "DEFECT") cc = CharacterClass::DEFECT;
                 else if (character == "watcher" || character == "WATCHER") cc = CharacterClass::WATCHER;
                 else throw std::invalid_argument("unknown character: " + character);
                 return new VecStsEnv(numEnvs, ascension, baseSeed, numThreads, cfg, cc);
             }),
             py::arg("num_envs"), py::arg("ascension") = 20, py::arg("base_seed") = 1,
             py::arg("num_threads") = 8, py::arg("reward_config") = RewardConfig{},
             py::arg("character") = "ironclad")
        .def_property_readonly("num_envs", &VecStsEnv::numEnvs)
        .def_property_readonly("character", [](const VecStsEnv &env) -> std::string {
            switch (env.characterClass()) {
                case CharacterClass::IRONCLAD: return "ironclad";
                case CharacterClass::SILENT:   return "silent";
                case CharacterClass::DEFECT:   return "defect";
                case CharacterClass::WATCHER:  return "watcher";
                default: return "ironclad";
            }
        })
        .def("enable_inventory", &VecStsEnv::enableInventory)
        .def("inventory_rows", [](const VecStsEnv &env) {
            py::list rows;
            for (int i = 0; i < env.numEnvs(); ++i) {
                rows.append(inventoryRow(gameInventory(env.slot(i)), i));
                const auto &last = env.lastInventory(i);
                if (last) rows.append(inventoryRow(*last, i));
            }
            return rows;
        })
        .def("drain_notable_inventories", [](VecStsEnv &env) {
            py::list rows;
            for (const auto &row : env.drainNotableInventories()) {
                rows.append(inventoryRow(row, row.slot));
            }
            return rows;
        })
        .def_property_readonly("ascension", &VecStsEnv::ascension)
        .def_property_readonly("reward_config", &VecStsEnv::config)
        .def("set_reward_config", &VecStsEnv::setRewardConfig, py::arg("reward_config"))
        .def("configure_mid_start", &VecStsEnv::configureMidStart,
             py::arg("num_full_slots"),
             py::arg("max_per_bucket") = 1024,
             py::arg("min_bucket_size") = 16,
             py::arg("max_uses") = 8,
             py::arg("rng_seed") = 1,
             py::arg("w_act2") = 1.0,
             py::arg("w_act3") = 1.0,
             py::arg("w_act4") = 1.0)
        .def("get_slot_start_acts", [](const VecStsEnv &env) {
            const int N = env.numEnvs();
            auto arr = makeArr<std::int8_t>({N});
            auto *ptr = arr.mutable_data();
            for (int i = 0; i < N; ++i) {
                ptr[i] = static_cast<std::int8_t>(env.slot(i).startAct);
            }
            return arr;
        })
        .def("get_mid_start_pool_sizes", [](const VecStsEnv &env) {
            const auto sz = env.midStartPoolSizes();
            return py::make_tuple(sz[0], sz[1], sz[2]);
        })
        .def("reset_slot", [](VecStsEnv &env, int idx, std::uint64_t seed) {
            env.resetSlot(idx, seed);
        }, py::arg("idx"), py::arg("seed") = 0)
        .def("get_phases_and_versions", [](const VecStsEnv &env) {
            const int N = env.numEnvs();
            auto phases = makeArr<std::int8_t>({N});
            auto versions = makeArr<std::uint64_t>({N});
            auto rooms = makeArr<std::int8_t>({N});
            auto acts = makeArr<std::int8_t>({N});
            auto floors = makeArr<std::int16_t>({N});
            for (int i = 0; i < N; ++i) {
                const auto &s = env.slot(i);
                phases.mutable_data()[i] = static_cast<std::int8_t>(s.phase());
                versions.mutable_data()[i] = s.prefixVersion;
                rooms.mutable_data()[i] = static_cast<std::int8_t>(s.gc.curRoom);
                acts.mutable_data()[i] = static_cast<std::int8_t>(s.gc.act);
                floors.mutable_data()[i] = static_cast<std::int16_t>(s.gc.floorNum);
            }
            return py::make_tuple(phases, versions, rooms, acts, floors);
        })
        .def("step_all", [](VecStsEnv &env,
                            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> actions,
                            bool autoReset) {
            const int N = env.numEnvs();
            if (static_cast<int>(actions.size()) != N) {
                throw std::invalid_argument("actions length must equal num_envs");
            }
            auto rewards = makeArr<float>({N});
            auto dones = makeArr<std::int8_t>({N});
            auto truncs = makeArr<std::int8_t>({N});
            auto phases = makeArr<std::int8_t>({N});
            auto versions = makeArr<std::uint64_t>({N});
            const auto *aPtr = actions.data();
            {
                py::gil_scoped_release rel;
                env.stepAll(aPtr, rewards.mutable_data(), dones.mutable_data(),
                            truncs.mutable_data(), phases.mutable_data(),
                            versions.mutable_data(), autoReset);
            }
            return py::make_tuple(rewards, dones, truncs, phases, versions);
        }, py::arg("actions"), py::arg("auto_reset") = true)
        .def("encode_static_prefixes", [](VecStsEnv &env,
                                          py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> slotIds) {
            const int B = static_cast<int>(slotIds.size());
            std::vector<StaticPrefixObs> buf(B);
            const auto *sPtr = slotIds.data();
            {
                py::gil_scoped_release rel;
                env.encodeStaticPrefixes(sPtr, B, buf.data());
            }
            return packStaticPrefixBatch(buf);
        })
        .def("encode_upper_batch", [](VecStsEnv &env,
                                      py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> slotIds) {
            const int B = static_cast<int>(slotIds.size());
            std::vector<UpperObs> buf(B);
            const auto *sPtr = slotIds.data();
            {
                py::gil_scoped_release rel;
                env.encodeUpperBatch(sPtr, B, buf.data());
            }
            return packUpperBatch(buf, &env.pool());
        })
        .def("encode_combat_batch", [](VecStsEnv &env,
                                       py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> slotIds) {
            const int B = static_cast<int>(slotIds.size());
            std::vector<CombatBoardObs> buf(B);
            const auto *sPtr = slotIds.data();
            {
                py::gil_scoped_release rel;
                env.encodeCombatBatch(sPtr, B, buf.data());
            }
            return packCombatBoardBatch(buf, B, &env.pool());
        })
        .def("encode_exit_batch", [](VecStsEnv &env,
                                     py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> slotIds) {
            const int B = static_cast<int>(slotIds.size());
            std::vector<ResourcesObs> buf(B);
            const auto *sPtr = slotIds.data();
            {
                py::gil_scoped_release rel;
                env.encodeExitBatch(sPtr, B, buf.data());
            }
            return packResourcesBatch(B, [&](int i) -> const ResourcesObs & { return buf[i]; }, &env.pool());
        })
        .def("drain_completed", [](VecStsEnv &env) {
            auto recs = env.drainCompleted();
            py::list out;
            for (const auto &r : recs) {
                py::dict d;
                d["seed"] = r.seed;
                d["heart_win"] = r.heart_win;
                d["act3_clear"] = r.act3_clear;
                d["act4_entry"] = r.act4_entry;
                d["start_act"] = r.start_act;
                d["end_act"] = r.end_act;
                d["end_floor"] = r.end_floor;
                d["keys"] = r.keys;
                d["steps"] = r.steps;
                d["truncated"] = r.truncated;
                d["total_reward"] = r.total_reward;
                out.append(d);
            }
            return out;
        })
        .def("drain_behavior_counters", [](VecStsEnv &env) {
            const auto b = env.drainBehaviorCounters();
            py::dict d;
            d["camp_both_opp"] = b.camp_both_opp;
            d["camp_both_smith"] = b.camp_both_smith;
            d["camp_fullhp_opp"] = b.camp_fullhp_opp;
            d["camp_fullhp_smith"] = b.camp_fullhp_smith;
            d["camp_recall_chosen"] = b.camp_recall_chosen;
            d["gold_opp"] = b.gold_opp;
            d["gold_taken"] = b.gold_taken;
            d["relic_opp"] = b.relic_opp;
            d["relic_taken"] = b.relic_taken;
            d["potion_opp"] = b.potion_opp;
            d["potion_taken"] = b.potion_taken;
            d["card_opp"] = b.card_opp;
            d["card_skipped"] = b.card_skipped;
            d["boss_relic_opp"] = b.boss_relic_opp;
            d["boss_relic_skipped"] = b.boss_relic_skipped;
            return d;
        })
        // ----- Test, Verification & Counterfactual Probe API -----
        .def("slot_info", [](const VecStsEnv &env, int idx) {
            const auto &s = env.slot(idx);
            py::dict d;
            d["seed"] = s.gc.seed;
            d["act"] = s.gc.act;
            d["floor"] = s.gc.floorNum;
            d["ascension"] = s.gc.ascension;
            d["hp"] = s.inBattle ? s.bc.player.curHp : s.gc.curHp;
            d["max_hp"] = s.inBattle ? s.bc.player.maxHp : s.gc.maxHp;
            d["gold"] = s.inBattle ? static_cast<int>(s.bc.player.gold) : s.gc.gold;
            d["phase"] = s.phase();
            d["screen"] = static_cast<int>(s.gc.screenState);
            d["outcome"] = static_cast<int>(s.gc.outcome);
            d["in_battle"] = s.inBattle;
            d["at_exit_anchor"] = s.atExitAnchor;
            d["red_key"] = s.gc.redKey;
            d["green_key"] = s.gc.greenKey;
            d["blue_key"] = s.gc.blueKey;
            d["map_x"] = s.gc.curMapNodeX;
            d["map_y"] = s.gc.curMapNodeY;
            d["burning_x"] = s.gc.map ? s.gc.map->burningEliteX : -1;
            d["burning_y"] = s.gc.map ? s.gc.map->burningEliteY : -1;
            d["burning_buff"] = s.gc.map ? s.gc.map->burningEliteBuff : -1;
            d["known_draw_top"] = s.inBattle ? s.bc.cards.knownDrawTop : 0;
            d["deck_size"] = s.gc.deck.size();
            d["prefix_version"] = s.prefixVersion;
            d["start_act"] = s.startAct;
            d["fork_step"] = s.forkStep;
            d["fork_redet_nonce"] = s.forkRedetNonce;
            if (s.inBattle) {
                d["battle_outcome"] = static_cast<int>(s.bc.outcome);
                d["energy"] = s.bc.player.energy;
                d["energy_per_turn"] = static_cast<int>(s.bc.player.energyPerTurn);
                d["pen_nib_counter"] = static_cast<int>(s.bc.player.penNibCounter);
                py::list mhp;
                for (int m = 0; m < s.bc.monsters.monsterCount; ++m) {
                    mhp.append(s.bc.monsters.arr[m].curHp);
                }
                d["monster_hp"] = mhp;
                py::list handIds;
                for (int h = 0; h < s.bc.cards.cardsInHand; ++h) {
                    handIds.append(static_cast<int>(s.bc.cards.hand[h].id));
                }
                d["hand_ids"] = handIds;
                py::list drawIds;
                for (const auto &c : s.bc.cards.drawPile) {
                    drawIds.append(static_cast<int>(c.id));
                }
                d["draw_ids"] = drawIds;
            }
            return d;
        })
        .def("clone_slot", [](VecStsEnv &env, int src, int dst) {
            env.cloneSlot(src, dst);
        })
        .def("test_set_hp", [](VecStsEnv &env, int idx, int curHp, int maxHp) {
            auto &s = env.slot(idx);
            s.gc.curHp = curHp;
            s.gc.maxHp = maxHp;
            if (s.inBattle) {
                s.bc.player.curHp = curHp;
                s.bc.player.maxHp = maxHp;
            }
        })
        .def("test_set_gold", [](VecStsEnv &env, int idx, int gold) {
            auto &s = env.slot(idx);
            s.gc.gold = gold;
            if (s.inBattle) s.bc.player.gold = static_cast<std::int16_t>(gold);
        })
        .def("test_set_potions", [](VecStsEnv &env, int idx, const std::vector<int> &pots, int capacity) {
            auto &s = env.slot(idx);
            s.gc.potionCapacity = capacity;
            s.gc.potionCount = 0;
            for (int i = 0; i < 5; ++i) {
                Potion p = (i < static_cast<int>(pots.size()) && pots[i] > 1)
                    ? static_cast<Potion>(pots[i]) : Potion::EMPTY_POTION_SLOT;
                s.gc.potions[i] = p;
                if (i < capacity && isOccupiedPotion(p)) ++s.gc.potionCount;
            }
            if (s.inBattle) {
                s.bc.potionCapacity = capacity;
                s.bc.potionCount = s.gc.potionCount;
                s.bc.potions = s.gc.potions;
            }
        }, py::arg("idx"), py::arg("potions"), py::arg("capacity") = 2)
        .def("test_add_relic", [](VecStsEnv &env, int idx, int relicId, int counter) {
            auto &s = env.slot(idx);
            const auto rid = static_cast<RelicId>(relicId);
            if (!s.gc.hasRelic(rid)) {
                s.gc.relics.add(RelicInstance{rid, counter});
            } else {
                s.gc.relics.getRelicValueRef(rid) = counter;
            }
            ++s.prefixVersion;
        }, py::arg("idx"), py::arg("relic_id"), py::arg("counter") = 0)
        .def("test_set_relic_counter", [](VecStsEnv &env, int idx, int relicId, int counter) {
            auto &s = env.slot(idx);
            const auto rid = static_cast<RelicId>(relicId);
            if (s.gc.hasRelic(rid)) s.gc.relics.getRelicValueRef(rid) = counter;
            if (s.inBattle) {
                if (rid == RelicId::PEN_NIB) s.bc.player.penNibCounter = static_cast<std::int8_t>(counter);
                else if (rid == RelicId::HAPPY_FLOWER) s.bc.player.happyFlowerCounter = static_cast<std::int8_t>(counter);
                else if (rid == RelicId::INCENSE_BURNER) s.bc.player.incenseBurnerCounter = static_cast<std::int8_t>(counter);
                else if (rid == RelicId::NUNCHAKU) s.bc.player.nunchakuCounter = static_cast<std::int8_t>(counter);
                else if (rid == RelicId::SUNDIAL) s.bc.player.sundialCounter = static_cast<std::int8_t>(counter);
                else if (rid == RelicId::LIZARD_TAIL) {
                    if (counter == 0) s.bc.player.setHasRelic<RelicId::LIZARD_TAIL>(false);
                    else s.bc.player.setHasRelic<RelicId::LIZARD_TAIL>(true);
                }
            }
        })
        .def("test_add_card", [](VecStsEnv &env, int idx, int cardId, int upgraded, int misc) {
            auto &s = env.slot(idx);
            Card c(static_cast<CardId>(cardId), upgraded);
            if (misc != 0) c.misc = static_cast<std::int16_t>(misc);
            s.gc.deck.obtain(s.gc, c);
            ++s.prefixVersion;
            return s.gc.deck.size() - 1;
        }, py::arg("idx"), py::arg("card_id"), py::arg("upgraded") = 0, py::arg("misc") = 0)
        .def("test_bottle_card", [](VecStsEnv &env, int idx, int bottleSlot, int deckIdx) {
            auto &s = env.slot(idx);
            if (bottleSlot < 0 || bottleSlot >= 3) throw std::invalid_argument("bottle_slot must be 0..2");
            s.gc.deck.bottleIdxs[bottleSlot] = deckIdx;
            ++s.prefixVersion;
        })
        .def("test_set_keys", [](VecStsEnv &env, int idx, bool red, bool green, bool blue) {
            auto &s = env.slot(idx);
            s.gc.redKey = red;
            s.gc.greenKey = green;
            s.gc.blueKey = blue;
        })
        .def("test_transition_act", [](VecStsEnv &env, int idx, int targetAct) {
            auto &s = env.slot(idx);
            s.inBattle = false;
            s.atExitAnchor = false;
            s.gc.transitionToAct(targetAct);
            ++s.prefixVersion;
        })
        .def("test_enter_battle", [](VecStsEnv &env, int idx, int encounterId, int roomType) {
            auto &s = env.slot(idx);
            s.gc.curRoom = static_cast<Room>(roomType);
            s.gc.screenState = ScreenState::BATTLE;
            s.gc.info.encounter = static_cast<MonsterEncounter>(encounterId);
            s.battleStartAct = s.gc.act;
            s.battleStartFloor = s.gc.floorNum;
            s.battleStartRed = s.gc.redKey;
            s.battleStartGreen = s.gc.greenKey;
            s.battleStartBlue = s.gc.blueKey;
            s.bc = BattleContext{};
            s.bc.init(s.gc);
            const bool hpActive = (s.heavenlyPunishmentStartAction >= 0) &&
                (s.episodeSteps >= s.heavenlyPunishmentStartAction);
            s.bc.setHeavenlyPunishment(hpActive);
            s.inBattle = true;
            s.atExitAnchor = false;
            s.pendingMultiMask = 0;
            ++s.prefixVersion;
        }, py::arg("idx"), py::arg("encounter_id"), py::arg("room_type") = static_cast<int>(Room::MONSTER))
        .def("test_set_hand", [](VecStsEnv &env, int idx, const std::vector<std::tuple<int, int, int>> &cards) {
            auto &s = env.slot(idx);
            if (!s.inBattle) throw std::logic_error("not in battle");
            s.bc.cards.cardsInHand = 0;
            for (const auto &[cid, up, spec] : cards) {
                if (s.bc.cards.cardsInHand >= 10) break;
                CardInstance ci(static_cast<CardId>(cid), up > 0);
                if (static_cast<CardId>(cid) == CardId::SEARING_BLOW) ci.specialData = static_cast<std::int16_t>(up);
                if (spec != 0) ci.specialData = static_cast<std::int16_t>(spec);
                ci.uniqueId = static_cast<std::int16_t>(s.bc.cards.nextUniqueCardId++);
                s.bc.cards.moveToHand(ci);
            }
        })
        .def("test_set_discard", [](VecStsEnv &env, int idx, const std::vector<std::tuple<int, int>> &cards) {
            auto &s = env.slot(idx);
            if (!s.inBattle) throw std::logic_error("not in battle");
            s.bc.cards.discardPile.clear();
            for (const auto &[cid, up] : cards) {
                CardInstance ci(static_cast<CardId>(cid), up > 0);
                ci.uniqueId = static_cast<std::int16_t>(s.bc.cards.nextUniqueCardId++);
                s.bc.cards.moveToDiscardPile(ci);
            }
        })
        .def("test_set_energy", [](VecStsEnv &env, int idx, int energy) {
            auto &s = env.slot(idx);
            if (!s.inBattle) throw std::logic_error("not in battle");
            s.bc.player.energy = energy;
        })
        .def("test_set_turn_and_block", [](VecStsEnv &env, int idx, int turn, int block) {
            auto &s = env.slot(idx);
            if (!s.inBattle) throw std::logic_error("not in battle");
            s.bc.turn = turn;
            s.bc.player.block = block;
        })
        .def("test_get_heavenly_punishment", [](const VecStsEnv &env, int idx) {
            const auto &s = env.slot(idx);
            return py::make_tuple(
                s.heavenlyPunishmentStartAction,
                s.inBattle ? s.bc.heavenlyPunishmentEnabled() : false
            );
        })
        .def("test_set_monster_hp", [](VecStsEnv &env, int idx, int mIdx, int hp) {
            auto &s = env.slot(idx);
            if (!s.inBattle || mIdx < 0 || mIdx >= s.bc.monsters.monsterCount) {
                throw std::invalid_argument("invalid monster index");
            }
            s.bc.monsters.arr[mIdx].curHp = hp;
        })
        .def("test_set_monster_moves", [](VecStsEnv &env, int idx, int mIdx, int m0, int m1, int m2) {
            auto &s = env.slot(idx);
            if (!s.inBattle || mIdx < 0 || mIdx >= s.bc.monsters.monsterCount) {
                throw std::invalid_argument("invalid monster index");
            }
            auto &mon = s.bc.monsters.arr[mIdx];
            mon.moveHistory[0] = static_cast<MonsterMoveId>(m0);
            mon.moveHistory[1] = static_cast<MonsterMoveId>(m1);
            mon.moveHistory[2] = static_cast<MonsterMoveId>(m2);
            mon.inactiveIntentDamage = -1;
        })
        .def("test_set_map_pos_and_screen", [](VecStsEnv &env, int idx, int x, int y, int screen) {
            auto &s = env.slot(idx);
            s.gc.curMapNodeX = x;
            s.gc.curMapNodeY = y;
            s.gc.screenState = static_cast<ScreenState>(screen);
            s.inBattle = false;
            s.atExitAnchor = false;
        })
        .def("test_redeterminize_slot", [](VecStsEnv &env, int idx, std::uint64_t nonce) {
            auto &s = env.slot(idx);
            if (!s.inBattle) throw std::logic_error("not in battle");
            redeterminizePreserveKnown(s.bc, nonce);
        })
        .def("redeterminize_upper_slot", [](VecStsEnv &env, int idx, std::uint64_t nonce) {
            env.redeterminizeUpperSlot(idx, nonce);
        })
        .def("eval_step_slot", [](VecStsEnv &env, int idx, int actionId) {
            float rew = 0.0f;
            bool done = false;
            bool trunc = false;
            int phase = 0;
            env.stepSingleSlot(idx, actionId, rew, done, trunc, phase);
            return py::make_tuple(rew, done, trunc, phase);
        })
        .def("expand_upper_lookahead", [](
            VecStsEnv &env,
            VecStsEnv &dstEnv,
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> srcSlots,
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> actionIds,
            py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast> nonces,
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> dstSlots
        ) {
            const int M = static_cast<int>(srcSlots.size());
            if (actionIds.size() != M || nonces.size() != M || dstSlots.size() != M) {
                throw std::invalid_argument("expand_upper_lookahead array length mismatch");
            }
            auto rewards = makeArr<float>({M});
            auto dones = makeArr<std::int8_t>({M});
            auto truncs = makeArr<std::int8_t>({M});
            auto phases = makeArr<std::int8_t>({M});
            auto screens = makeArr<std::int32_t>({M});
            const auto *sPtr = srcSlots.data();
            const auto *aPtr = actionIds.data();
            const auto *nPtr = nonces.data();
            const auto *dPtr = dstSlots.data();
            auto *rPtr = rewards.mutable_data();
            auto *dnPtr = dones.mutable_data();
            auto *trPtr = truncs.mutable_data();
            auto *phPtr = phases.mutable_data();
            auto *scPtr = screens.mutable_data();
            {
                py::gil_scoped_release rel;
                env.expandUpperLookahead(dstEnv, sPtr, aPtr, nPtr, dPtr, M, rPtr, dnPtr, trPtr, phPtr, scPtr);
            }
            return py::make_tuple(rewards, dones, truncs, phases, screens);
        })
        .def("get_replay_state", [](const VecStsEnv &env) {
            const int N = env.numEnvs();
            auto epSeeds = makeArr<std::uint64_t>({N});
            auto nxtSeeds = makeArr<std::uint64_t>({N});
            auto offsets = makeArr<std::int32_t>({N + 1});
            auto hpStarts = makeArr<std::int32_t>({N});
            auto epRews = makeArr<float>({N});
            auto forkSteps = makeArr<std::int32_t>({N});
            auto forkNonces = makeArr<std::uint64_t>({N});
            auto forkPrefHp = makeArr<std::int32_t>({N});
            auto startActs = makeArr<std::int8_t>({N});
            auto *epPtr = epSeeds.mutable_data();
            auto *nxPtr = nxtSeeds.mutable_data();
            auto *offPtr = offsets.mutable_data();
            auto *hpPtr = hpStarts.mutable_data();
            auto *erPtr = epRews.mutable_data();
            auto *fsPtr = forkSteps.mutable_data();
            auto *fnPtr = forkNonces.mutable_data();
            auto *fhpPtr = forkPrefHp.mutable_data();
            auto *saPtr = startActs.mutable_data();
            std::int32_t tot = 0;
            offPtr[0] = 0;
            for (int i = 0; i < N; ++i) {
                const auto &s = env.slot(i);
                epPtr[i] = s.episodeStartSeed;
                nxPtr[i] = s.nextSeed;
                hpPtr[i] = s.heavenlyPunishmentStartAction;
                erPtr[i] = s.episodeReward;
                fsPtr[i] = s.forkStep;
                fnPtr[i] = s.forkRedetNonce;
                fhpPtr[i] = s.forkPrefixHpStart;
                saPtr[i] = static_cast<std::int8_t>(s.startAct);
                tot += static_cast<std::int32_t>(env.actionHistory(i).size());
                offPtr[i + 1] = tot;
            }
            auto acts = makeArr<std::int32_t>({tot});
            auto *aPtr = acts.mutable_data();
            std::int32_t pos = 0;
            for (int i = 0; i < N; ++i) {
                const auto &h = env.actionHistory(i);
                if (!h.empty()) {
                    std::memcpy(aPtr + pos, h.data(), h.size() * sizeof(std::int32_t));
                    pos += static_cast<std::int32_t>(h.size());
                }
            }
            const auto &pools = env.actStartPools();
            int poolCount = 0;
            std::int32_t poolTotActs = 0;
            for (int b = 0; b < 3; ++b) {
                poolCount += static_cast<int>(pools[b].size());
                for (const auto &snap : pools[b]) {
                    poolTotActs += static_cast<std::int32_t>(snap.prefixActions.size());
                }
            }
            auto pActs = makeArr<std::int8_t>({poolCount});
            auto pSeeds = makeArr<std::uint64_t>({poolCount});
            auto pHp = makeArr<std::int32_t>({poolCount});
            auto pUses = makeArr<std::int32_t>({poolCount});
            auto pOffs = makeArr<std::int32_t>({poolCount + 1});
            auto pHist = makeArr<std::int32_t>({poolTotActs});
            auto *paPtr = pActs.mutable_data();
            auto *psPtr = pSeeds.mutable_data();
            auto *phpPtr = pHp.mutable_data();
            auto *puPtr = pUses.mutable_data();
            auto *poPtr = pOffs.mutable_data();
            auto *phPtr = pHist.mutable_data();
            poPtr[0] = 0;
            int pIdx = 0;
            std::int32_t pPos = 0;
            for (int b = 0; b < 3; ++b) {
                for (const auto &snap : pools[b]) {
                    paPtr[pIdx] = static_cast<std::int8_t>(snap.act);
                    psPtr[pIdx] = snap.sourceSeed;
                    phpPtr[pIdx] = snap.hpStartAction;
                    puPtr[pIdx] = snap.usesLeft;
                    if (!snap.prefixActions.empty()) {
                        std::memcpy(phPtr + pPos, snap.prefixActions.data(),
                                    snap.prefixActions.size() * sizeof(std::int32_t));
                        pPos += static_cast<std::int32_t>(snap.prefixActions.size());
                    }
                    poPtr[pIdx + 1] = pPos;
                    ++pIdx;
                }
            }
            py::dict d;
            d["format"] = "sts2-v2-env-replay-v1";
            d["num_envs"] = N;
            d["ascension"] = env.ascension();
            const char *ccName = "ironclad";
            if (env.characterClass() == CharacterClass::SILENT) ccName = "silent";
            else if (env.characterClass() == CharacterClass::DEFECT) ccName = "defect";
            else if (env.characterClass() == CharacterClass::WATCHER) ccName = "watcher";
            d["character"] = ccName;
            d["episode_seeds"] = epSeeds;
            d["next_seeds"] = nxtSeeds;
            d["action_offsets"] = offsets;
            d["action_history"] = acts;
            d["heavenly_punishment_start_actions"] = hpStarts;
            d["episode_rewards"] = epRews;
            auto midMask = makeArr<std::uint8_t>({N});
            const auto &mm = env.midStartMask();
            if (static_cast<int>(mm.size()) == N) {
                std::memcpy(midMask.mutable_data(), mm.data(), static_cast<std::size_t>(N));
            } else {
                std::memset(midMask.mutable_data(), 0, static_cast<std::size_t>(N));
            }
            auto midWeights = makeArr<double>({3});
            const auto &mw = env.midStartWeights();
            for (int b = 0; b < 3; ++b) midWeights.mutable_data()[b] = mw[b];

            d["fork_steps"] = forkSteps;
            d["fork_redet_nonces"] = forkNonces;
            d["fork_prefix_hp_starts"] = forkPrefHp;
            d["start_acts"] = startActs;
            d["mid_start_rng_state"] = env.midStartRngState();
            d["mid_start_enabled"] = env.midStartEnabled();
            d["mid_start_mask"] = midMask;
            d["mid_start_max_per_bucket"] = env.actPoolMaxPerBucket();
            d["mid_start_min_bucket"] = env.midStartMinBucket();
            d["mid_start_max_uses"] = env.midStartMaxUses();
            d["mid_start_weights"] = midWeights;
            d["pool_acts"] = pActs;
            d["pool_seeds"] = pSeeds;
            d["pool_hp_starts"] = pHp;
            d["pool_uses_left"] = pUses;
            d["pool_action_offsets"] = pOffs;
            d["pool_action_history"] = pHist;
            return d;
        })
        .def("load_replay_state", [](VecStsEnv &env, const py::dict &d) {
            const int N = py::cast<int>(d["num_envs"]);
            const int asc = py::cast<int>(d["ascension"]);
            if (N != env.numEnvs()) {
                throw std::invalid_argument("replay num_envs mismatch");
            }
            if (asc != env.ascension()) {
                throw std::invalid_argument("replay ascension mismatch");
            }
            if (d.contains("character")) {
                const std::string rc = py::cast<std::string>(d["character"]);
                const char *ec = "ironclad";
                if (env.characterClass() == CharacterClass::SILENT) ec = "silent";
                else if (env.characterClass() == CharacterClass::DEFECT) ec = "defect";
                else if (env.characterClass() == CharacterClass::WATCHER) ec = "watcher";
                if (rc != ec) {
                    throw std::invalid_argument("replay character mismatch: " + rc + " vs " + ec);
                }
            }
            auto epSeeds = py::cast<py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>>(d["episode_seeds"]);
            auto nxtSeeds = py::cast<py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>>(d["next_seeds"]);
            auto offsets = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(d["action_offsets"]);
            auto acts = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(d["action_history"]);
            if (epSeeds.size() != N || nxtSeeds.size() != N || offsets.size() != N + 1) {
                throw std::invalid_argument("replay array shape mismatch");
            }
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> hpStarts;
            const std::int32_t *hpPtr = nullptr;
            if (d.contains("heavenly_punishment_start_actions")) {
                hpStarts = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(
                    d["heavenly_punishment_start_actions"]);
                if (hpStarts.size() != N) {
                    throw std::invalid_argument("replay heavenly_punishment_start_actions shape mismatch");
                }
                hpPtr = hpStarts.data();
            }
            py::array_t<float, py::array::c_style | py::array::forcecast> epRews;
            const float *erPtr = nullptr;
            if (d.contains("episode_rewards")) {
                epRews = py::cast<py::array_t<float, py::array::c_style | py::array::forcecast>>(
                    d["episode_rewards"]);
                if (epRews.size() != N) {
                    throw std::invalid_argument("replay episode_rewards shape mismatch");
                }
                erPtr = epRews.data();
            }
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> forkSteps;
            const std::int32_t *fsPtr = nullptr;
            if (d.contains("fork_steps")) {
                forkSteps = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(
                    d["fork_steps"]);
                if (forkSteps.size() != N) {
                    throw std::invalid_argument("replay fork_steps shape mismatch");
                }
                fsPtr = forkSteps.data();
            }
            py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast> forkNonces;
            const std::uint64_t *fnPtr = nullptr;
            if (d.contains("fork_redet_nonces")) {
                forkNonces = py::cast<py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>>(
                    d["fork_redet_nonces"]);
                if (forkNonces.size() != N) {
                    throw std::invalid_argument("replay fork_redet_nonces shape mismatch");
                }
                fnPtr = forkNonces.data();
            }
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> forkPrefHp;
            const std::int32_t *fhpPtr = nullptr;
            if (d.contains("fork_prefix_hp_starts")) {
                forkPrefHp = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(
                    d["fork_prefix_hp_starts"]);
                if (forkPrefHp.size() != N) {
                    throw std::invalid_argument("replay fork_prefix_hp_starts shape mismatch");
                }
                fhpPtr = forkPrefHp.data();
            }
            int poolCount = 0;
            int totalPoolActions = 0;
            py::array_t<std::int8_t, py::array::c_style | py::array::forcecast> pActs;
            py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast> pSeeds;
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> pHp;
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> pUses;
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> pOffs;
            py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> pHist;
            const std::int8_t *paPtr = nullptr;
            const std::uint64_t *psPtr = nullptr;
            const std::int32_t *phpPtr = nullptr;
            const std::int32_t *puPtr = nullptr;
            const std::int32_t *poPtr = nullptr;
            const std::int32_t *phPtr = nullptr;
            if (d.contains("pool_acts")) {
                pActs = py::cast<py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>>(d["pool_acts"]);
                pSeeds = py::cast<py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>>(d["pool_seeds"]);
                pHp = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(d["pool_hp_starts"]);
                pUses = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(d["pool_uses_left"]);
                pOffs = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(d["pool_action_offsets"]);
                pHist = py::cast<py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>>(d["pool_action_history"]);
                poolCount = static_cast<int>(pActs.size());
                if (pSeeds.size() != poolCount || pHp.size() != poolCount ||
                    pUses.size() != poolCount || pOffs.size() != poolCount + 1) {
                    throw std::invalid_argument("replay pool array shape mismatch");
                }
                totalPoolActions = static_cast<int>(pHist.size());
                paPtr = pActs.data();
                psPtr = pSeeds.data();
                phpPtr = pHp.data();
                puPtr = pUses.data();
                poPtr = pOffs.data();
                phPtr = pHist.data();
            }
            bool hasMidRng = false;
            std::uint64_t savedMidRng = 0;
            if (d.contains("mid_start_rng_state")) {
                hasMidRng = true;
                savedMidRng = py::cast<std::uint64_t>(d["mid_start_rng_state"]);
            }
            bool hasMidCfg = false;
            bool savedMidEnabled = false;
            int savedMaxPerBucket = 1024;
            int savedMinBucket = 16;
            int savedMaxUses = 8;
            py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> savedMidMask;
            py::array_t<double, py::array::c_style | py::array::forcecast> savedMidWeights;
            const std::uint8_t *smmPtr = nullptr;
            const double *smwPtr = nullptr;
            if (d.contains("mid_start_enabled") && d.contains("mid_start_mask") && d.contains("mid_start_weights")) {
                hasMidCfg = true;
                savedMidEnabled = py::cast<bool>(d["mid_start_enabled"]);
                savedMaxPerBucket = py::cast<int>(d["mid_start_max_per_bucket"]);
                savedMinBucket = py::cast<int>(d["mid_start_min_bucket"]);
                savedMaxUses = py::cast<int>(d["mid_start_max_uses"]);
                savedMidMask = py::cast<py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>>(d["mid_start_mask"]);
                savedMidWeights = py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(d["mid_start_weights"]);
                if (savedMidMask.size() != N || savedMidWeights.size() != 3) {
                    throw std::invalid_argument("replay mid_start config array shape mismatch");
                }
                smmPtr = savedMidMask.data();
                smwPtr = savedMidWeights.data();
            }
            const auto *epPtr = epSeeds.data();
            const auto *nxPtr = nxtSeeds.data();
            const auto *offPtr = offsets.data();
            const auto *aPtr = acts.data();
            const int tot = static_cast<int>(acts.size());
            {
                py::gil_scoped_release rel;
                env.loadReplayState(
                    epPtr, nxPtr, offPtr, aPtr, tot, hpPtr, erPtr,
                    fsPtr, fnPtr, fhpPtr,
                    poolCount, paPtr, psPtr, phpPtr, puPtr, poPtr, phPtr, totalPoolActions,
                    hasMidRng, savedMidRng,
                    hasMidCfg, savedMidEnabled, smmPtr, savedMaxPerBucket, savedMinBucket, savedMaxUses, smwPtr
                );
            }
        })
        .def("test_step_slot", [](VecStsEnv &env, int idx, int actionId, bool autoReset) {
            auto &s = env.slot(idx);
            std::vector<std::int32_t> acts(env.numEnvs(), 0);
            // Step only slot `idx` without disturbing others!
            // Re-use internal combat/upper step cleanly:
            if (s.atExitAnchor) {
                s.bc.exitBattle(s.gc);
                s.inBattle = false;
                s.atExitAnchor = false;
                advanceRewardCursor(s.gc, s.cursor);
                if (s.gc.outcome == GameOutcome::UNDECIDED && s.gc.screenState == ScreenState::BATTLE) {
                    s.bc = BattleContext{};
                    s.bc.init(s.gc);
                    s.inBattle = true;
                    ++s.prefixVersion;
                }
            } else if (s.inBattle) {
                executeCombatAction(s.bc, s.pendingMultiMask, actionId);
                if (s.bc.outcome == Outcome::PLAYER_LOSS) {
                    s.bc.exitBattle(s.gc);
                    s.inBattle = false;
                    if (autoReset) env.resetSlot(idx);
                } else if (s.bc.outcome == Outcome::PLAYER_VICTORY || s.bc.outcome == Outcome::PLAYER_ESCAPE) {
                    s.atExitAnchor = true;
                }
            } else {
                applyUpperAction(s.gc, s.cursor, actionId);
                if (s.gc.outcome == GameOutcome::UNDECIDED && s.gc.screenState == ScreenState::BATTLE) {
                    s.bc = BattleContext{};
                    s.bc.init(s.gc);
                    s.inBattle = true;
                    ++s.prefixVersion;
                } else if (s.gc.outcome != GameOutcome::UNDECIDED && autoReset) {
                    env.resetSlot(idx);
                }
            }
        }, py::arg("idx"), py::arg("action_id"), py::arg("auto_reset") = false);

    py::class_<PyMctsWrapper>(m, "BatchedMctsEngine")
        .def(py::init<MctsConfig>(), py::arg("config") = MctsConfig{})
        .def("set_config", &PyMctsWrapper::setConfig)
        .def("begin_search", &PyMctsWrapper::beginSearch,
             py::arg("env"), py::arg("slot_ids"), py::arg("root_priors"), py::arg("root_values"),
             py::arg("worlds_per_root"), py::arg("sims_per_world"), py::arg("seed_nonce"))
        .def("select_leaves", &PyMctsWrapper::selectLeaves)
        .def("select_leaves_range", &PyMctsWrapper::selectLeavesRange)
        .def("backup_leaves", &PyMctsWrapper::backupLeaves)
        .def("backup_leaves_range", &PyMctsWrapper::backupLeavesRange)
        .def("backup_and_select_leaves_range", &PyMctsWrapper::backupAndSelectLeavesRange)
        .def("extract_root_stats", &PyMctsWrapper::extractRootStats,
             py::arg("env"), py::arg("max_legal_cols") = kMaxCombatLegal)
        .def_property_readonly("total_trees", &PyMctsWrapper::totalTrees);

    py::class_<CombatSearchPool>(m, "CombatSearchPool")
        .def(py::init<int, int, int, int>(),
             py::arg("num_envs"),
             py::arg("max_nodes") = 36,
             py::arg("max_worlds") = 6,
             py::arg("max_forced_chain") = 8)
        .def_property_readonly("num_envs", &CombatSearchPool::numEnvs)
        .def_property_readonly("max_nodes", &CombatSearchPool::maxNodes)
        .def_property_readonly("max_worlds", &CombatSearchPool::maxWorlds)
        .def("reset_roots", [](
                CombatSearchPool &pool,
                VecStsEnv &env,
                py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> slotIds,
                py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast> world0Nonces) {
            const int B = static_cast<int>(slotIds.size());
            if (static_cast<int>(world0Nonces.size()) != B) {
                throw std::invalid_argument("reset_roots: world0_nonces length mismatch");
            }
            std::vector<CombatBoardObs> rootObs;
            {
                py::gil_scoped_release rel;
                pool.resetRoots(env, slotIds.data(), world0Nonces.data(), B, rootObs);
            }
            return packCombatBoardBatch(rootObs, B, &env.pool());
        }, py::arg("env"), py::arg("slot_ids"), py::arg("world0_nonces"))
        .def("get_available_edges", [](
                const CombatSearchPool &pool,
                py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> slotIds,
                bool allowNewWorld) {
            const int B = static_cast<int>(slotIds.size());
            AvailableEdgesResult res;
            {
                py::gil_scoped_release rel;
                pool.getAvailableEdges(slotIds.data(), B, allowNewWorld, res);
            }
            const int E = static_cast<int>(res.slotPos.size());
            auto slotPos = makeArr<std::int32_t>({E});
            auto nodeIdx = makeArr<std::int32_t>({E});
            auto legalIdx = makeArr<std::int32_t>({E});
            auto actionId = makeArr<std::int16_t>({E});
            auto worldId = makeArr<std::int32_t>({E});
            auto isNewWorld = makeArr<std::int8_t>({E});
            if (E > 0) {
                std::memcpy(slotPos.mutable_data(), res.slotPos.data(), E * sizeof(std::int32_t));
                std::memcpy(nodeIdx.mutable_data(), res.nodeIdx.data(), E * sizeof(std::int32_t));
                std::memcpy(legalIdx.mutable_data(), res.legalIdx.data(), E * sizeof(std::int32_t));
                std::memcpy(actionId.mutable_data(), res.actionId.data(), E * sizeof(std::int16_t));
                std::memcpy(worldId.mutable_data(), res.worldId.data(), E * sizeof(std::int32_t));
                std::memcpy(isNewWorld.mutable_data(), res.isNewWorld.data(), E * sizeof(std::int8_t));
            }
            py::dict d;
            d["slot_pos"] = slotPos;
            d["node_idx"] = nodeIdx;
            d["legal_idx"] = legalIdx;
            d["action_id"] = actionId;
            d["world_id"] = worldId;
            d["is_new_world"] = isNewWorld;
            return d;
        }, py::arg("slot_ids"), py::arg("allow_new_world") = true)
        .def("expand_batch", [](
                CombatSearchPool &pool,
                VecStsEnv &env,
                py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> slotIds,
                py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> parentNodes,
                py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> legalIndices,
                py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> worldIds,
                py::array_t<std::int8_t, py::array::c_style | py::array::forcecast> openNewWorld,
                py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast> worldNonces,
                int waveIdx) {
            const int Q = static_cast<int>(slotIds.size());
            if (parentNodes.size() != Q || legalIndices.size() != Q || worldIds.size() != Q ||
                openNewWorld.size() != Q || worldNonces.size() != Q) {
                throw std::invalid_argument("expand_batch: input array length mismatch");
            }
            SearchExpandResult res;
            {
                py::gil_scoped_release rel;
                pool.expandBatch(
                    env, slotIds.data(), parentNodes.data(), legalIndices.data(),
                    worldIds.data(), openNewWorld.data(), worldNonces.data(), Q, waveIdx, res
                );
            }
            auto toArr32 = [](const std::vector<std::int32_t> &v) {
                auto a = makeArr<std::int32_t>({static_cast<py::ssize_t>(v.size())});
                if (!v.empty()) std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(std::int32_t));
                return a;
            };
            py::dict d;
            d["new_node_ids"] = toArr32(res.newNodeIds);
            d["node_types"] = toArr32(res.nodeTypes);
            d["parent_nodes"] = toArr32(res.parentNodes);
            d["world_ids"] = toArr32(res.worldIds);
            d["root_action_slots"] = toArr32(res.rootActionSlots);
            d["depths"] = toArr32(res.depths);
            d["atomic_steps"] = toArr32(res.atomicSteps);
            d["mid_query_idx"] = toArr32(res.midQueryIdx);
            d["mid_slots"] = toArr32(res.midSlots);
            d["exit_query_idx"] = toArr32(res.exitQueryIdx);
            d["exit_slots"] = toArr32(res.exitSlots);
            if (!res.midObs.empty()) {
                d["mid_obs"] = packCombatBoardBatch(res.midObs, static_cast<int>(res.midObs.size()), &env.pool());
            } else {
                d["mid_obs"] = py::none();
            }
            if (!res.exitObs.empty()) {
                d["exit_obs"] = packResourcesBatch(
                    static_cast<int>(res.exitObs.size()),
                    [&](int i) -> const ResourcesObs & { return res.exitObs[i]; },
                    &env.pool()
                );
            } else {
                d["exit_obs"] = py::none();
            }
            return d;
        }, py::arg("env"), py::arg("slot_ids"), py::arg("parent_nodes"), py::arg("legal_indices"),
           py::arg("world_ids"), py::arg("open_new_world"), py::arg("world_nonces"), py::arg("wave_idx"))
        .def("match_subtree_after_commit", &CombatSearchPool::matchSubtreeAfterCommit,
             py::arg("env"), py::arg("slot_id"), py::arg("committed_root_action_slot"));
}
