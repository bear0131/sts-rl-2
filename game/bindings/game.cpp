//
// Created by keega on 9/16/2021.
//

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <pybind11/functional.h>

#include <sstream>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>



#include "sim/SimHelpers.h"
#include "sim/PrintHelpers.h"
#include "game/Game.h"



// added for combat bindings (diff testing / RL)
#include <memory>
#include "combat/BattleContext.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "sim/search/GameAction.h"





#include "compact-observation.h"
#include <chrono>
#include "constants/MonsterStatusEffects.h"
#include "constants/PlayerStatusEffects.h"
#include "constants/MonsterIds.h"
#include "constants/MonsterMoves.h"
#include "constants/Cards.h"
#include "constants/MonsterEncounters.h"


#include "game/GameContext.h"
#include "game/SaveFile.h"
namespace sts::py {
    std::vector<Card> getCardReward(GameContext &gc) {
        const bool inValidState = gc.outcome == GameOutcome::UNDECIDED &&
                                  gc.screenState == ScreenState::REWARDS &&
                                  gc.info.rewardsContainer.cardRewardCount > 0;

        if (!inValidState) {
            std::cerr << "GameContext was not in a state with card rewards, check that the game has not completed first." << std::endl;
            return {};
        }

        const auto &r = gc.info.rewardsContainer;
        const auto &cardList = r.cardRewards[r.cardRewardCount-1];
        return std::vector<Card>(cardList.begin(), cardList.end());
    }

    void pickRewardCard(GameContext &gc, Card card) {
        const bool inValidState = gc.outcome == GameOutcome::UNDECIDED &&
                                  gc.screenState == ScreenState::REWARDS &&
                                  gc.info.rewardsContainer.cardRewardCount > 0;
        if (!inValidState) {
            std::cerr << "GameContext was not in a state with card rewards, check that the game has not completed first." << std::endl;
            return;
        }
        auto &r = gc.info.rewardsContainer;
        gc.deck.obtain(gc, card);
        r.removeCardReward(r.cardRewardCount-1);
    }

    void skipRewardCards(GameContext &gc) {
        const bool inValidState = gc.outcome == GameOutcome::UNDECIDED &&
                                  gc.screenState == ScreenState::REWARDS &&
                                  gc.info.rewardsContainer.cardRewardCount > 0;
        if (!inValidState) {
            std::cerr << "GameContext was not in a state with card rewards, check that the game has not completed first." << std::endl;
            return;
        }

        if (gc.hasRelic(RelicId::SINGING_BOWL)) {
            gc.playerIncreaseMaxHp(2);
        }

        auto &r = gc.info.rewardsContainer;
        r.removeCardReward(r.cardRewardCount-1);
    }



    // BEGIN MAP THINGS ****************************

    std::vector<int> getNNMapRepresentation(const Map &map) {
        std::vector<int> ret;

        // 7 bits
        // push edges to first row
        for (int x = 0; x < 7; ++x) {
            if (map.getNode(x,0).edgeCount > 0) {
                ret.push_back(true);
            } else {
                ret.push_back(false);
            }
        }

        // for each node in a row, push valid edges to next row, 3 bits per node, 21 bits per row
        // skip 14th row because it is invariant
        // 21 * 13 == 273 bits
        for (int y = 0; y < 14; ++y) {
            for (int x = 0; x < 7; ++x) {

                bool localEdgeValues[3] {false, false, false};
                auto node = map.getNode(x,y);
                for (int i = 0; i < node.edgeCount; ++i) {
                    auto edge = node.edges[i];
                    if (edge < x) {
                        localEdgeValues[0] = true;
                    } else if (edge == x) {
                        localEdgeValues[1] = true;
                    } else {
                        localEdgeValues[2] = true;
                    }
                }
                ret.insert(ret.end(), localEdgeValues, localEdgeValues+3);
            }
        }

        // room types - for each node there are 6 possible rooms,
        // the first row is always monster, the 8th row is always treasure, 14th is always rest
        // this gives 14-3 valid rows == 11
        // 11 * 6 * 7 = 462 bits
        for (int y = 1; y < 14; ++y) {
            if (y == 8) {
                continue;
            }
            for (int x = 0; x < 7; ++x) {
                auto roomType = map.getNode(x,y).room;
                for (int i = 0; i < 6; ++i) {
                    ret.push_back(static_cast<int>(roomType) == i);
                }
            }
        }

        return ret;
    };

    Room getRoomType(const Map &map, int x, int y) {
        if (x < 0 || x > 6 || y < 0 || y > 14) {
            return Room::INVALID;
        }

        return map.getNode(x,y).room;
    }

    bool hasEdge(const Map &map, int x, int y, int x2) {
        if (x == -1) {
            return map.getNode(x2,0).edgeCount > 0;
        }

        if (x < 0 || x > 6 || y < 0 || y > 14) {
            return false;
        }


        auto node = map.getNode(x,y);
        for (int i = 0; i < node.edgeCount; ++i) {
            if (node.edges[i] == x2) {
                return true;
            }
        }
        return false;
    }

}
using namespace sts;

// ===== combat-state export + action helpers (added for diff testing / RL) =====
// The C++ side only emits structured RAW data keyed by the sim's own enum-name
// strings; mapping those to the real game's ids is done in Python (schemas/),
// symmetric with the real-game normalizer. Keeps the binding minimal.
namespace {
namespace py = pybind11;

void setRulePlayerStatusByName(BattleContext &bc, const std::string &name, int amount);
void setRulePlayerStatusByNameExact(
    BattleContext &bc, const std::string &name, int amount,
    bool initializeAuxiliary);
void setRuleMonsterStatusByName(BattleContext &bc, int target, const std::string &name, int amount);
sts::CardId cardIdFromEnum(const std::string &name);
sts::RelicId relicIdFromString(const std::string &name);

Potion potionFromNameOrId(const std::string &value) {
    const auto count = sizeof(potionNames) / sizeof(potionNames[0]);
    static_assert(count == sizeof(potionIds) / sizeof(potionIds[0]));
    for (std::size_t i = 1; i < count; ++i) {
        if (value == potionNames[i] || value == potionIds[i]) {
            return static_cast<Potion>(i);
        }
    }
    throw std::invalid_argument("unknown custom potion name or id: " + value);
}

template <typename Pile>
py::list cardPileToList(const Pile &pile) {
    py::list out;
    for (const auto &c : pile) {
        out.append(py::make_tuple(sts::cardEnumStrings[static_cast<int>(c.getId())], c.getUpgradeCount()));
    }
    return out;
}

py::dict combatSelectInfo(const sts::BattleContext &bc);

py::dict combatCardRecord(const sts::CardInstance &card) {
    py::dict row;
    row["id"] = sts::cardEnumStrings[static_cast<int>(card.id)];
    row["upgrades"] = card.getUpgradeCount();
    row["uid"] = card.uniqueId;
    row["special_data"] = card.specialData;
    if (card.id == sts::CardId::MIND_BLAST) row["cached_base_damage"] = card.cachedBaseDamage;
    else row["cached_base_damage"] = py::none();
    row["base_cost"] = card.cost;
    row["cost"] = card.costForTurn;
    row["free_to_play_once"] = card.freeToPlayOnce;
    row["retain"] = card.retain;
    row["exhausts"] = card.exhaust;
    return row;
}

py::dict combatCardState(const sts::BattleContext &bc) {
    py::dict out;
    out["version"] = 3;
    out["next_uid"] = bc.cards.nextUniqueCardId;
    py::list hand;
    for (int i = 0; i < bc.cards.cardsInHand; ++i) hand.append(combatCardRecord(bc.cards.hand[i]));
    out["hand"] = hand;
    auto pile = [](const auto &cards) {
        py::list rows;
        for (const auto &card : cards) rows.append(combatCardRecord(card));
        return rows;
    };
    out["draw"] = pile(bc.cards.drawPile);
    out["discard"] = pile(bc.cards.discardPile);
    out["exhaust"] = pile(bc.cards.exhaustPile);
    py::list stasis;
    for (const auto &card : bc.cards.stasisCards) {
        if (card.id == sts::CardId::INVALID) stasis.append(py::none());
        else stasis.append(combatCardRecord(card));
    }
    out["stasis"] = stasis;
    return out;
}

int snapshotInteger(const py::dict &row, const char *key, int low, int high) {
    if (!row.contains(key) || !py::isinstance<py::int_>(row[key]) || py::isinstance<py::bool_>(row[key]))
        throw std::invalid_argument(std::string("snapshot requires explicit integer ") + key);
    const auto value = row[key].cast<std::int64_t>();
    if (value < low || value > high)
        throw std::invalid_argument(std::string("snapshot integer outside native domain: ") + key);
    return static_cast<int>(value);
}

void restoreCombatCardState(sts::BattleContext &bc, const py::dict &state) {
    static constexpr const char *fields[] = {
        "version", "next_uid", "hand", "draw", "discard", "exhaust", "stasis",
    };
    if (state.size() != std::size(fields)) throw std::invalid_argument("combat card snapshot has incomplete or unknown fields");
    for (auto key : fields) if (!state.contains(key)) throw std::invalid_argument("combat card snapshot has incomplete or unknown fields");
    if (snapshotInteger(state, "version", 3, 3) != 3) throw std::invalid_argument("unsupported combat card snapshot version");
    const int nextUid = snapshotInteger(state, "next_uid", 0, 32767);
    std::set<int> identities;
    auto parse = [&](const py::handle &value) {
        if (!py::isinstance<py::dict>(value)) throw std::invalid_argument("combat card snapshot needs complete records");
        const auto row = value.cast<py::dict>();
        static constexpr const char *cardFields[] = {
            "id", "upgrades", "uid", "special_data", "cached_base_damage", "base_cost", "cost", "free_to_play_once", "retain", "exhausts",
        };
        if (row.size() != std::size(cardFields)) throw std::invalid_argument("combat card record has incomplete or unknown fields");
        for (auto key : cardFields) if (!row.contains(key)) throw std::invalid_argument("combat card record has incomplete or unknown fields");
        if (!py::isinstance<py::str>(row["id"])) throw std::invalid_argument("combat card identity must be a native string");
        const auto id = cardIdFromEnum(row["id"].cast<std::string>());
        const int up = snapshotInteger(row, "upgrades", 0, id == sts::CardId::SEARING_BLOW ? 32767 : 1);
        if (id == sts::CardId::INVALID) throw std::invalid_argument("a physical combat card cannot be INVALID");
        sts::CardInstance card(id, up != 0);
        card.uniqueId = snapshotInteger(row, "uid", 0, 32767);
        if (card.uniqueId >= nextUid || !identities.insert(card.uniqueId).second)
            throw std::invalid_argument("combat card identities must be unique and below next_uid");
        card.specialData = snapshotInteger(row, "special_data", 0, 32767);
        if (id == sts::CardId::MIND_BLAST)
            card.cachedBaseDamage = snapshotInteger(row, "cached_base_damage", 0, 2147483647);
        else if (!row["cached_base_damage"].is_none())
            throw std::invalid_argument("cached_base_damage is only applicable to Mind Blast");
        if (id == sts::CardId::SEARING_BLOW && card.specialData != up)
            throw std::invalid_argument("Searing Blow special_data must equal the complete upgrade count");
        card.cost = snapshotInteger(row, "base_cost", -3, 127);
        card.costForTurn = snapshotInteger(row, "cost", -3, 127);
        for (auto key : {"free_to_play_once", "retain", "exhausts"})
            if (!py::isinstance<py::bool_>(row[key])) throw std::invalid_argument("combat card flags must be explicit booleans");
        card.freeToPlayOnce = row["free_to_play_once"].cast<bool>();
        card.retain = row["retain"].cast<bool>();
        card.exhaust = row["exhausts"].cast<bool>();
        return card;
    };
    // Validate the whole replacement before changing any live card or cache.
    auto replacement = bc.cards;
    replacement.cardsInHand = 0;
    replacement.hand = {};
    auto rows = [&](const char *key) {
        if (!py::isinstance<py::list>(state[key])) throw std::invalid_argument("combat card piles must be explicit lists");
        return state[key].cast<py::list>();
    };
    const auto hand = rows("hand");
    if (hand.size() > sts::CardManager::MAX_HAND_SIZE) throw std::invalid_argument("combat hand exceeds native capacity");
    for (auto value : hand) replacement.hand[replacement.cardsInHand++] = parse(value);
    auto replacePile = [&](const char *key, auto &pile) {
        pile.clear();
        const auto values = rows(key);
#ifdef sts_card_manager_use_fixed_list
        if (values.size() > sts::CardManager::MAX_GROUP_SIZE) throw std::invalid_argument("combat pile exceeds fixed native capacity");
#endif
        for (auto value : values) pile.push_back(parse(value));
    };
    replacePile("draw", replacement.drawPile);
    replacePile("discard", replacement.discardPile);
    replacePile("exhaust", replacement.exhaustPile);
    const auto stasis = rows("stasis");
    if (stasis.size() != replacement.stasisCards.size()) throw std::invalid_argument("combat stasis snapshot must retain both physical slots");
    for (int i = 0; i < static_cast<int>(stasis.size()); ++i)
        replacement.stasisCards[i] = stasis[i].is_none() ? sts::CardInstance() : parse(stasis[i]);
    replacement.nextUniqueCardId = nextUid;
    replacement.recomputeDerivedState();
    bc.cards = std::move(replacement);
}

int playerPowerObservation(const sts::Player &p, PlayerStatus status) {
    return compact_leaf::playerPowerObservation(p, status);
}

py::list playerPowersToList(const sts::Player &p) {
    py::list out;
    for (int i = 1; i <= static_cast<int>(PlayerStatus::THE_BOMB); ++i) {
        const int amount = playerPowerObservation(p, static_cast<PlayerStatus>(i));
        if (amount != 0) out.append(py::make_tuple(playerStatusStrings[i], amount));
    }
    return out;
}

py::list monsterPowersToList(const sts::Monster &m) {
    py::list out;
    for (int s = 0; s < static_cast<int>(sts::MonsterStatus::INVALID); ++s) {
        const auto status = static_cast<sts::MonsterStatus>(s);
        const int v = m.getStatusInternal(status);
        // Time Warp and Slow are presence-bearing counters. They are active
        // at zero before the first card, and dropping that zero removes the
        // trigger that advances the counter after cards are played.
        const bool zeroCounter = (status == sts::MonsterStatus::TIME_WARP
            || status == sts::MonsterStatus::SLOW) && m.hasStatusInternal(status);
        if (v != 0 || zeroCounter) {
            out.append(py::make_tuple(sts::enemyStatusStrings[s], v));
        }
    }
    return out;
}

pybind11::dict permanentCardMisc(const BattleContext &bc);

py::dict rawCombatState(const sts::BattleContext &bc, bool includeJointActions = false) {
    py::dict d;
    d["permanent_misc"] = permanentCardMisc(bc);
    d["turn"] = bc.turn;
    // Search-only marker: true only after the complete enemy phase and its
    // deterministic end-of-round cleanup have finished.
    d["post_enemy_turn_boundary"] = bc.postEnemyTurnBoundary;
    d["pocketwatch_cards_at_boundary"] = bc.pocketwatchCardsAtBoundary;
    d["outcome"] = static_cast<int>(bc.outcome);
    d["escaped"] = bc.outcome == sts::Outcome::PLAYER_ESCAPE;
    d["input_state"] = static_cast<int>(bc.inputState);
    py::list onUseRelics;
    for (const auto relic : bc.onUseRelicOrder)
        onUseRelics.append(sts::relicIds[static_cast<int>(relic)]);
    d["on_use_relic_order"] = onUseRelics;
    py::list onEndTurnRelics;
    for (const auto relic : bc.onEndTurnRelicOrder)
        onEndTurnRelics.append(sts::relicIds[static_cast<int>(relic)]);
    d["on_end_turn_relic_order"] = onEndTurnRelics;
    py::list onPostDrawRelics;
    for (const auto relic : bc.onPostDrawRelicOrder)
        onPostDrawRelics.append(sts::relicIds[static_cast<int>(relic)]);
    d["on_post_draw_relic_order"] = onPostDrawRelics;

    py::dict player;
    player["hp"] = bc.player.curHp;
    player["max_hp"] = bc.player.maxHp;
    player["block"] = bc.player.block;
    player["energy"] = bc.player.energy;
    player["gold"] = bc.player.gold;
    py::dict counters;
    counters["bloodied"] = bc.player.bloodied;
    counters["red_skull_active"] = bc.player.redSkullActive;
    counters["centennial_puzzle_active"] =
        bc.player.hasRelicRuntime(sts::RelicId::CENTENNIAL_PUZZLE);
    counters["happy_flower"] = bc.player.happyFlowerCounter;
    counters["incense_burner"] = bc.player.incenseBurnerCounter;
    counters["ink_bottle"] = bc.player.inkBottleCounter;
    counters["inserter"] = bc.player.inserterCounter;
    counters["lizard_tail_active"] =
        bc.player.hasRelicRuntime(sts::RelicId::LIZARD_TAIL);
    counters["nunchaku"] = bc.player.nunchakuCounter;
    counters["pen_nib"] = bc.player.penNibCounter;
    counters["sundial"] = bc.player.sundialCounter;
    counters["neow_lament"] = bc.player.neowLamentRemaining;
    counters["necronomicon_used"] = bc.player.haveUsedNecronomiconThisTurn;
    counters["cards_played"] = bc.player.cardsPlayedThisTurn;
    counters["attacks_played"] = bc.player.attacksPlayedThisTurn;
    counters["skills_played"] = bc.player.skillsPlayedThisTurn;
    counters["orange_attack"] = bc.player.orangePelletsCardTypesPlayed.test(0);
    counters["orange_skill"] = bc.player.orangePelletsCardTypesPlayed.test(1);
    counters["orange_power"] = bc.player.orangePelletsCardTypesPlayed.test(2);
    counters["combust_hp_loss"] = bc.player.combustHpLoss;
    counters["deva_form_energy_per_turn"] = bc.player.devaFormEnergyPerTurn;
    counters["echo_form_cards_doubled"] = bc.player.echoFormCardsDoubled;
    counters["panache_counter"] = bc.player.panacheCounter;
    counters["cards_discarded"] = bc.player.cardsDiscardedThisTurn;
    counters["times_damaged"] = bc.player.timesDamagedThisCombat;
    counters["bomb_1"] = bc.player.bombDamage(1);
    counters["bomb_2"] = bc.player.bombDamage(2);
    counters["bomb_3"] = bc.player.bombDamage(3);
    counters["last_attack_unblocked_damage"] = bc.player.lastAttackUnblockedDamage;
    player["combat_counters"] = counters;
    player["powers"] = playerPowersToList(bc.player);
    py::list exhaustPowers;
    if (bc.player.feelNoPainBeforeDarkEmbrace && bc.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>())
        exhaustPowers.append(playerStatusStrings[static_cast<int>(PlayerStatus::FEEL_NO_PAIN)]);
    if (bc.player.hasStatus<PlayerStatus::DARK_EMBRACE>())
        exhaustPowers.append(playerStatusStrings[static_cast<int>(PlayerStatus::DARK_EMBRACE)]);
    if (!bc.player.feelNoPainBeforeDarkEmbrace && bc.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>())
        exhaustPowers.append(playerStatusStrings[static_cast<int>(PlayerStatus::FEEL_NO_PAIN)]);
    player["on_exhaust_power_order"] = exhaustPowers;
    py::list endTurnPowers;
    for (const auto status : bc.player.endTurnPowerOrder)
        endTurnPowers.append(playerStatusStrings[static_cast<int>(status)]);
    player["on_end_turn_power_order"] = endTurnPowers;
    player["energy_per_turn"] = static_cast<int>(bc.player.energyPerTurn);
    player["card_draw_per_turn"] = static_cast<int>(bc.player.cardDrawPerTurn);
    if (bc.player.hasStatus<PlayerStatus::DRAW_REDUCTION>())
        player["draw_reduction_just_applied"] = bc.player.wasJustApplied<PlayerStatus::DRAW_REDUCTION>();
    else player["draw_reduction_just_applied"] = py::none();
    py::list bombs;
    for (const auto &bomb : bc.player.bombs) {
        py::dict record;
        record["turns"] = bomb.turns;
        record["damage"] = bomb.damage;
        bombs.append(record);
    }
    player["bombs"] = bombs;
    d["player"] = player;

    py::list monsters;
    for (int i = 0; i < bc.monsters.monsterCount; ++i) {
        const auto &m = bc.monsters.arr[i];
        py::dict md;
        md["id"] = sts::monsterIdStrings[static_cast<int>(m.id)];
        md["hp"] = m.curHp;
        md["max_hp"] = m.maxHp;
        md["block"] = m.block;
        md["gone"] = m.isDeadOrEscaped();
        md["half_dead"] = m.halfDead;
        md["is_dying"] = m.isDyingB;
        md["is_dead"] = m.isDeadB;
        md["is_escaping"] = m.isEscapingB;
        md["escape_next"] = m.escapeNext;
        if (m.id == sts::MonsterId::LOOTER || m.id == sts::MonsterId::MUGGER) {
            py::dict thief;
            thief["stolen_gold"] = m.miscInfo;
            thief["slash_count"] = m.thiefSlashCount;
            thief["gold_amount"] = m.thiefGoldAmount;
            md["thief_state"] = thief;
        } else {
            md["thief_state"] = py::none();
        }
        if (m.id == sts::MonsterId::LAGAVULIN) {
            py::dict sleep;
            sleep["sleeping"] = m.hasStatus<sts::MonsterStatus::ASLEEP>();
            sleep["idle_count"] = m.miscInfo;
            md["lagavulin_state"] = sleep;
        } else {
            md["lagavulin_state"] = py::none();
        }
        md["wizard_charge"] = m.id == sts::MonsterId::GREMLIN_WIZARD
            ? py::cast(m.miscInfo) : py::none();
        md["writhing_mass_used_implant"] = m.id == sts::MonsterId::WRITHING_MASS
            ? py::cast(m.miscInfo != sts::Monster::IMPLANT_NOT_USED) : py::none();
        py::dict moveState;
        switch (m.id) {
            case sts::MonsterId::TIME_EATER:
                moveState["used_haste"] = m.miscInfo != 0;
                break;
            case sts::MonsterId::RED_SLAVER:
                moveState["used_entangle"] = m.miscInfo != 0;
                break;
            case sts::MonsterId::BRONZE_ORB:
                moveState["used_stasis"] = m.miscInfo != 0;
                break;
            case sts::MonsterId::SPIKER:
                moveState["thorns_count"] = m.miscInfo;
                break;
            case sts::MonsterId::THE_CHAMP:
                moveState["forge_times"] = m.miscInfo & 3;
                moveState["threshold_reached"] = (m.miscInfo & 4) != 0;
                moveState["num_turns"] = m.miscInfo >> 3;
                break;
            case sts::MonsterId::BRONZE_AUTOMATON:
                moveState["num_turns"] = m.miscInfo;
                break;
            case sts::MonsterId::BOOK_OF_STABBING:
                moveState["stab_count"] = m.miscInfo;
                break;
            case sts::MonsterId::GREEN_LOUSE:
            case sts::MonsterId::RED_LOUSE:
                moveState["bite_damage"] = m.miscInfo;
                break;
            case sts::MonsterId::DARKLING:
                moveState["nip_damage"] = m.miscInfo;
                break;
            case sts::MonsterId::THE_GUARDIAN:
                moveState["damage_threshold"] = m.miscInfo;
                break;
            case sts::MonsterId::GIANT_HEAD:
                moveState["count"] = m.miscInfo;
                break;
            case sts::MonsterId::HEXAGHOST:
                moveState["activated"] = (m.miscInfo & sts::Monster::HEXAGHOST_ACTIVATED) != 0;
                moveState["burn_upgraded"] = (m.miscInfo & sts::Monster::HEXAGHOST_BURN_UPGRADED) != 0;
                moveState["orb_active_count"] = m.miscInfo & sts::Monster::HEXAGHOST_ORB_MASK;
                moveState["divider_damage"] = m.hexaghostDividerDamage;
                break;
            default:
                break;
        }
        md["move_state"] = moveState.empty() ? py::object(py::none()) : py::object(moveState);
        // This is the first-life death protection, not UnawakenedPower's
        // presence: Java removes that power before REBIRTH finishes.
        md["unawakened"] =
            m.id == sts::MonsterId::AWAKENED_ONE && !m.miscInfo;
        // Java's CompulsivePower is the persistent presence marker for
        // Writhing Mass's Reactive behavior. The numeric REACTIVE storage is
        // also a transient queued-hit counter, so expose presence separately
        // instead of converting a settled root into a pending reroll.
        md["reactive"] =
            m.id == sts::MonsterId::WRITHING_MASS
            && m.hasStatus<sts::MonsterStatus::REACTIVE>();
        // current intent: the move the monster has rolled for this turn. setMove
        // shifts the previous move to moveHistory[1] and stores the new one in
        // moveHistory[0], so [0] is the *current* intent (the obs MOVE_VOCAB id).
        const auto curMove = m.moveHistory[0];
        const auto previousMove = m.moveHistory[1];
        const auto secondPreviousMove = m.moveHistory[2];
        md["move_id"] = static_cast<int>(curMove);
        md["move"] = sts::monsterMoveStrings[static_cast<int>(curMove)];
        md["last_move_id"] = static_cast<int>(previousMove);
        md["last_move"] = sts::monsterMoveStrings[static_cast<int>(previousMove)];
        md["second_last_move_id"] = static_cast<int>(secondPreviousMove);
        md["second_last_move"] =
            sts::monsterMoveStrings[static_cast<int>(secondPreviousMove)];
        const auto dmg = m.getMoveBaseDamage(bc);
        md["base_damage"] = dmg.damage;
        // Use the simulator's actual damage pipeline for the displayed intent.
        // This includes Strength, Weak/Paper Krane, player Vulnerable/Odd
        // Mushroom, Surrounded, Wrath, Intangible, and the game's rounding.
        md["adjusted_damage"] = m.getIntentDamage(bc, dmg.damage);
        md["hits"] = dmg.attackCount;
        md["powers"] = monsterPowersToList(m);
        monsters.append(md);
    }
    d["monsters"] = monsters;

    py::list hand;
    for (int i = 0; i < bc.cards.cardsInHand; ++i) {
        const auto &c = bc.cards.hand[i];
        const int currentCost = c.freeToPlayOnce ? 0 : c.costForTurn;
        hand.append(py::make_tuple(
            sts::cardEnumStrings[static_cast<int>(c.getId())],
            c.getUpgradeCount(),
            currentCost
        ));
    }
    d["hand"] = hand;
    d["draw"] = cardPileToList(bc.cards.drawPile);
    d["discard"] = cardPileToList(bc.cards.discardPile);
    d["exhaust"] = cardPileToList(bc.cards.exhaustPile);
    py::list potions;
    for (int i = 0; i < bc.potionCapacity; ++i) {
        potions.append(std::string(sts::getPotionName(bc.potions[i])));
    }
    d["potions"] = potions;
    d["select"] = combatSelectInfo(bc);
    if (includeJointActions) d["joint_action_ids"] = sts::search::jointActionIds(bc);
    return d;
}

// Native compact leaf transport.  The old binding converted every hypothetical
// BattleContext into a deeply nested Python dict.  Neural search only needs the
// numeric combat tensors, so keep the hot path as two flat POD buffers and let
// Python perform one vectorized vocab remap per batch.  The layout is versioned
// in env/core/run_env.py and intentionally contains native enum ids, not model
// vocab ids; this keeps the C++ simulator independent of Python's canonical
// naming aliases.


// Apply a deliberately small, data-only combat override.  This is used by the
// dashboard's custom-state editor; it never advances the simulator or touches
// RNG streams.  Card piles are rebuilt with normal CardInstance bookkeeping so
// subsequent draws/discards remain authoritative.
void applyCustomCombatStateImpl(sts::BattleContext &bc, const py::dict &spec) {
    const bool strictComplete = spec.contains("strict_complete")
        && spec["strict_complete"].cast<bool>();
    if (strictComplete) {
        static constexpr const char *kRequired[] = {
            "turn", "player", "monsters", "card_state", "potions", "on_use_relic_order",
            "on_end_turn_relic_order",
            "on_post_draw_relic_order",
        };
        for (const auto *key : kRequired) {
            if (!spec.contains(key)) {
                throw std::invalid_argument(
                    std::string("strict combat state missing ") + key);
            }
        }
    }
    if (spec.contains("on_use_relic_order")) {
        if (!py::isinstance<py::list>(spec["on_use_relic_order"]))
            throw std::invalid_argument("onUseCard relic order requires an explicit list");
        std::vector<sts::RelicId> order;
        std::set<sts::RelicId> seen;
        for (auto item : spec["on_use_relic_order"].cast<py::list>()) {
            if (!py::isinstance<py::str>(item))
                throw std::invalid_argument("onUseCard relic order requires stable string identities");
            const auto relic = relicIdFromString(item.cast<std::string>());
            if (!sts::BattleContext::hasOnUseCardHook(relic)
                    || !bc.player.hasRelicRuntime(relic) || !seen.insert(relic).second)
                throw std::invalid_argument("onUseCard relic order contains an absent, unsupported or duplicate relic");
            order.push_back(relic);
        }
        constexpr int count = sizeof(sts::relicIds) / sizeof(sts::relicIds[0]);
        for (int i = 0; i < count; ++i) {
            const auto relic = static_cast<sts::RelicId>(i);
            if (sts::BattleContext::hasOnUseCardHook(relic)
                    && bc.player.hasRelicRuntime(relic) && !seen.count(relic))
                throw std::invalid_argument("onUseCard relic order omits an owned callback");
        }
        bc.onUseRelicOrder = std::move(order);
    }
    if (spec.contains("on_end_turn_relic_order")) {
        if (!py::isinstance<py::list>(spec["on_end_turn_relic_order"]))
            throw std::invalid_argument("onPlayerEndTurn relic order requires an explicit list");
        std::vector<sts::RelicId> order;
        std::set<sts::RelicId> seen;
        for (auto item : spec["on_end_turn_relic_order"].cast<py::list>()) {
            if (!py::isinstance<py::str>(item))
                throw std::invalid_argument("onPlayerEndTurn relic order requires stable string identities");
            const auto relic = relicIdFromString(item.cast<std::string>());
            if (!sts::BattleContext::hasOnPlayerEndTurnHook(relic)
                    || !bc.player.hasRelicRuntime(relic) || !seen.insert(relic).second)
                throw std::invalid_argument("onPlayerEndTurn relic order contains an absent, unsupported or duplicate relic");
            order.push_back(relic);
        }
        constexpr int count = sizeof(sts::relicIds) / sizeof(sts::relicIds[0]);
        for (int i = 0; i < count; ++i) {
            const auto relic = static_cast<sts::RelicId>(i);
            if (sts::BattleContext::hasOnPlayerEndTurnHook(relic)
                    && bc.player.hasRelicRuntime(relic) && !seen.count(relic))
                throw std::invalid_argument("onPlayerEndTurn relic order omits an owned callback");
        }
        bc.onEndTurnRelicOrder = std::move(order);
    }
    if (spec.contains("on_post_draw_relic_order")) {
        if (!py::isinstance<py::list>(spec["on_post_draw_relic_order"]))
            throw std::invalid_argument("post-draw relic order requires an explicit list");
        std::vector<sts::RelicId> order;
        std::set<sts::RelicId> seen;
        for (auto item : spec["on_post_draw_relic_order"].cast<py::list>()) {
            if (!py::isinstance<py::str>(item))
                throw std::invalid_argument("post-draw relic order requires stable string identities");
            const auto relic = relicIdFromString(item.cast<std::string>());
            if (!sts::BattleContext::hasOnPostDrawHook(relic)
                    || !bc.player.hasRelicRuntime(relic) || !seen.insert(relic).second)
                throw std::invalid_argument("post-draw relic order contains an absent, unsupported or duplicate relic");
            order.push_back(relic);
        }
        constexpr int count = sizeof(sts::relicIds) / sizeof(sts::relicIds[0]);
        for (int i = 0; i < count; ++i) {
            const auto relic = static_cast<sts::RelicId>(i);
            if (sts::BattleContext::hasOnPostDrawHook(relic)
                    && bc.player.hasRelicRuntime(relic) && !seen.count(relic))
                throw std::invalid_argument("post-draw relic order omits an owned callback");
        }
        bc.onPostDrawRelicOrder = std::move(order);
    }
    if (spec.contains("card_state")) {
        for (const auto *key : {"hand", "draw", "discard", "exhaust",
                                "draw_pile", "discard_pile", "exhaust_pile"}) {
            if (spec.contains(key)) throw std::invalid_argument(
                "complete card_state cannot be mixed with fresh card piles");
        }
        // Validate before changing any other state. The replacement is committed
        // below instead of constructing fresh cards and renumbering their IDs.
        auto validation = bc;
        restoreCombatCardState(validation, spec["card_state"].cast<py::dict>());
    }
    if (!strictComplete) {
        bool hasEdits = false;
        for (auto item : spec) {
            const auto name = item.first.cast<std::string>();
            if (name == "strict_complete") continue;
            if (name == "player" && item.second.cast<py::dict>().empty()) continue;
            if (name == "monsters") {
                for (auto monster : item.second.cast<py::list>()) {
                    if (!monster.cast<py::dict>().empty()) hasEdits = true;
                }
            } else hasEdits = true;
        }
        // An empty partial edit must not reset selection/turn lifecycle either.
        if (!hasEdits) return;
    }
    if (spec.contains("potions")) {
        const auto names = spec["potions"].cast<std::vector<std::string>>();
        if (names.size() > static_cast<std::size_t>(bc.potionCapacity))
            throw std::invalid_argument("custom potions exceed potion capacity");
        if (strictComplete
            && names.size() != static_cast<std::size_t>(bc.potionCapacity)) {
            throw std::invalid_argument(
                "strict potion state must contain every physical slot");
        }
        auto potions = bc.potions;
        std::fill(potions.begin(), potions.end(), Potion::EMPTY_POTION_SLOT);
        int count = 0;
        for (std::size_t slot = 0; slot < names.size(); ++slot) {
            potions[slot] = potionFromNameOrId(names[slot]);
            if (potions[slot] != Potion::EMPTY_POTION_SLOT) ++count;
        }
        bc.potions = potions;
        bc.potionCount = count;
    }
    auto getInt = [](const py::dict &d, const char *key, int current) {
        return d.contains(key) ? d[key].cast<int>() : current;
    };
    auto getBoundedInt = [&](const py::dict &d, const char *key, int current,
                             int lower, int upper) {
        const int value = getInt(d, key, current);
        if (strictComplete && (value < lower || value > upper)) {
            throw std::invalid_argument(
                std::string("strict combat integer outside native range: ")
                + key + "=" + std::to_string(value));
        }
        return std::clamp(value, lower, upper);
    };
    auto getBool = [&](const py::dict &d, const char *key, bool current) {
        if (!d.contains(key)) return current;
        if (!py::isinstance<py::bool_>(d[key])) {
            throw std::invalid_argument(std::string("monster flag must be a boolean: ") + key);
        }
        return d[key].cast<bool>();
    };
    if (spec.contains("player")) {
        auto p = spec["player"].cast<py::dict>();
        if (strictComplete) {
            static constexpr const char *kPlayerKeys[] = {
                "max_hp", "hp", "block", "energy", "energy_per_turn",
                "card_draw_per_turn", "draw_reduction_just_applied",
                "gold", "counters", "powers", "bombs",
            };
            for (const auto *key : kPlayerKeys) {
                if (!p.contains(key)) {
                    throw std::invalid_argument(
                        std::string("strict player state missing ") + key);
                }
            }
        }
        bc.player.maxHp = getBoundedInt(
            p, "max_hp", bc.player.maxHp, 1, std::numeric_limits<int>::max());
        bc.player.curHp = getBoundedInt(
            p, "hp", bc.player.curHp, 0, bc.player.maxHp);
        bc.player.block = getBoundedInt(
            p, "block", bc.player.block, 0, std::numeric_limits<int>::max());
        bc.player.energy = getBoundedInt(
            p, "energy", bc.player.energy, 0, std::numeric_limits<int>::max());
        bc.player.energyPerTurn = static_cast<std::int8_t>(
            getBoundedInt(p, "energy_per_turn", bc.player.energyPerTurn, 0, 127));
        bc.player.cardDrawPerTurn = static_cast<std::int8_t>(
            getBoundedInt(p, "card_draw_per_turn", bc.player.cardDrawPerTurn, 0, 127));
        bc.player.gold = getBoundedInt(
            p, "gold", bc.player.gold, 0, std::numeric_limits<std::int16_t>::max());
        if (p.contains("bombs")) {
            std::vector<sts::Player::Bomb> bombs;
            for (auto item : p["bombs"].cast<py::list>()) {
                const auto record = item.cast<py::dict>();
                if (record.size() != 2 || !record.contains("turns") || !record.contains("damage")) {
                    throw std::invalid_argument("bomb instance must contain exactly turns and damage");
                }
                if (!py::isinstance<py::int_>(record["turns"]) || py::isinstance<py::bool_>(record["turns"])
                        || !py::isinstance<py::int_>(record["damage"]) || py::isinstance<py::bool_>(record["damage"])) {
                    throw std::invalid_argument("bomb countdown/damage must be integers, not booleans");
                }
                const int turns = record["turns"].cast<int>();
                const int damage = record["damage"].cast<int>();
                if (turns < 1 || turns > 3 || damage < 0) {
                    throw std::invalid_argument("bomb instance countdown/damage outside native range");
                }
                bombs.push_back({turns, damage});
            }
            bc.player.bombs = std::move(bombs);
        }
        if (p.contains("counters")) {
            auto c = p["counters"].cast<py::dict>();
            if (strictComplete) {
                static constexpr const char *kCounterKeys[] = {
                    "bloodied", "red_skull_active",
                    "happy_flower", "incense_burner", "ink_bottle", "inserter",
                    "nunchaku", "pen_nib", "sundial", "necronomicon_used",
                    "cards_played", "attacks_played", "skills_played",
                    "orange_attack", "orange_skill", "orange_power",
                    "combust_hp_loss", "deva_form_energy_per_turn",
                    "echo_form_cards_doubled", "panache_counter",
                    "cards_discarded", "times_damaged",
                    "bomb_1", "bomb_2", "bomb_3", "last_attack_unblocked_damage",
                    "centennial_puzzle_active", "lizard_tail_active",
                    "neow_lament",
                };
                for (const auto *key : kCounterKeys) {
                    if (!c.contains(key)) {
                        throw std::invalid_argument(
                            std::string("strict combat counters missing ") + key);
                    }
                }
            }
            bc.player.bloodied = getBoundedInt(c, "bloodied", bc.player.bloodied, 0, 1) != 0;
            bc.player.redSkullActive = getBoundedInt(c, "red_skull_active", bc.player.redSkullActive, 0, 1) != 0;
            if (bc.player.redSkullActive && !bc.player.hasRelicRuntime(sts::RelicId::RED_SKULL))
                throw std::invalid_argument("active Red Skull requires the actual owned relic");
            bc.player.happyFlowerCounter = static_cast<std::int8_t>(
                getBoundedInt(c, "happy_flower", bc.player.happyFlowerCounter, 0, 127));
            bc.player.incenseBurnerCounter = static_cast<std::int8_t>(
                getBoundedInt(c, "incense_burner", bc.player.incenseBurnerCounter, 0, 127));
            bc.player.inkBottleCounter = static_cast<std::int8_t>(
                getBoundedInt(c, "ink_bottle", bc.player.inkBottleCounter, 0, 127));
            bc.player.inserterCounter = static_cast<std::int8_t>(
                getBoundedInt(c, "inserter", bc.player.inserterCounter, 0, 127));
            bc.player.nunchakuCounter = static_cast<std::int8_t>(
                getBoundedInt(c, "nunchaku", bc.player.nunchakuCounter, 0, 127));
            bc.player.penNibCounter = static_cast<std::int8_t>(
                getBoundedInt(c, "pen_nib", bc.player.penNibCounter, -1, 8));
            bc.player.sundialCounter = static_cast<std::int8_t>(
                getBoundedInt(c, "sundial", bc.player.sundialCounter, 0, 127));
            bc.player.haveUsedNecronomiconThisTurn =
                getInt(c, "necronomicon_used", bc.player.haveUsedNecronomiconThisTurn) != 0;
            bc.player.cardsPlayedThisTurn = static_cast<std::int16_t>(
                getBoundedInt(c, "cards_played", bc.player.cardsPlayedThisTurn, 0, 32767));
            bc.player.attacksPlayedThisTurn = static_cast<std::int16_t>(
                getBoundedInt(c, "attacks_played", bc.player.attacksPlayedThisTurn, 0, 32767));
            bc.player.skillsPlayedThisTurn = static_cast<std::int16_t>(
                getBoundedInt(c, "skills_played", bc.player.skillsPlayedThisTurn, 0, 32767));
            bc.player.orangePelletsCardTypesPlayed.set(
                0, getInt(c, "orange_attack", 0) != 0);
            bc.player.orangePelletsCardTypesPlayed.set(
                1, getInt(c, "orange_skill", 0) != 0);
            bc.player.orangePelletsCardTypesPlayed.set(
                2, getInt(c, "orange_power", 0) != 0);
            bc.player.combustHpLoss = static_cast<std::int8_t>(
                getBoundedInt(c, "combust_hp_loss", bc.player.combustHpLoss, 0, 127));
            bc.player.devaFormEnergyPerTurn = static_cast<std::int16_t>(
                getBoundedInt(c, "deva_form_energy_per_turn", bc.player.devaFormEnergyPerTurn, 0, 32767));
            bc.player.echoFormCardsDoubled = static_cast<std::int8_t>(
                getBoundedInt(c, "echo_form_cards_doubled", bc.player.echoFormCardsDoubled, 0, 127));
            bc.player.panacheCounter = static_cast<std::int8_t>(
                getBoundedInt(c, "panache_counter", bc.player.panacheCounter, 0, 127));
            bc.player.cardsDiscardedThisTurn = static_cast<std::int16_t>(
                getBoundedInt(c, "cards_discarded", bc.player.cardsDiscardedThisTurn, 0, 32767));
            bc.player.timesDamagedThisCombat = static_cast<std::int16_t>(
                getBoundedInt(c, "times_damaged", bc.player.timesDamagedThisCombat, 0, 32767));
            for (int turns = 1; turns <= 3; ++turns) {
                const auto key = std::string("bomb_") + std::to_string(turns);
                if (c.contains(key.c_str()) && c[key.c_str()].cast<int>() != bc.player.bombDamage(turns)) {
                    throw std::invalid_argument("bomb counter differs from explicit bomb instances");
                }
            }
            bc.player.lastAttackUnblockedDamage = static_cast<std::int16_t>(
                getBoundedInt(c, "last_attack_unblocked_damage", bc.player.lastAttackUnblockedDamage, 0, 32767));
            bc.player.setHasRelic<sts::RelicId::CENTENNIAL_PUZZLE>(
                getBoundedInt(c, "centennial_puzzle_active",
                    bc.player.hasRelicRuntime(sts::RelicId::CENTENNIAL_PUZZLE), 0, 1) != 0);
            bc.player.setHasRelic<sts::RelicId::LIZARD_TAIL>(
                getBoundedInt(c, "lizard_tail_active",
                    bc.player.hasRelicRuntime(sts::RelicId::LIZARD_TAIL), 0, 1) != 0);
            bc.player.neowLamentRemaining = static_cast<int8_t>(getBoundedInt(
                c, "neow_lament", bc.player.neowLamentRemaining, 0, 3));
        }
        if (p.contains("powers")) {
            // Clear the complete enum.  A shadow battle is random state; leaving
            // even one absent real power behind corrupts the mirrored root.
            for (int status = 1;
                 status <= static_cast<int>(PlayerStatus::THE_BOMB);
                 ++status) {
                setRulePlayerStatusByNameExact(
                    bc, playerStatusEnumStrings[status], 0, false);
            }
            for (auto item : p["powers"].cast<py::list>()) {
                auto pair = item.cast<py::tuple>();
                if (pair.size() != 2) {
                    throw std::invalid_argument(
                        "player power row must contain exactly name and amount");
                }
                const auto name = pair[0].cast<std::string>();
                const int amount = pair[1].cast<int>();
                // Auxiliary counters are exported separately and were already
                // restored above.  Never manufacture them from the power value.
                setRulePlayerStatusByNameExact(bc, name, amount, false);
            }
        }
        const bool darkEmbraceActive = bc.player.hasStatus<PlayerStatus::DARK_EMBRACE>();
        const bool feelNoPainActive = bc.player.hasStatus<PlayerStatus::FEEL_NO_PAIN>();
        if (p.contains("on_exhaust_power_order")) {
            if (!py::isinstance<py::list>(p["on_exhaust_power_order"]))
                throw std::invalid_argument("onExhaust power order requires an explicit list");
            const std::string darkEmbraceName = playerStatusStrings[static_cast<int>(PlayerStatus::DARK_EMBRACE)];
            const std::string feelNoPainName = playerStatusStrings[static_cast<int>(PlayerStatus::FEEL_NO_PAIN)];
            std::vector<std::string> order;
            std::set<std::string> seen;
            for (auto item : p["on_exhaust_power_order"].cast<py::list>()) {
                if (!py::isinstance<py::str>(item))
                    throw std::invalid_argument("onExhaust power order requires stable string identities");
                const auto name = item.cast<std::string>();
                if (!((name == darkEmbraceName && darkEmbraceActive)
                        || (name == feelNoPainName && feelNoPainActive))
                        || !seen.insert(name).second)
                    throw std::invalid_argument("onExhaust power order contains an absent, unsupported or duplicate power");
                order.push_back(name);
            }
            if (order.size() != static_cast<size_t>(darkEmbraceActive + feelNoPainActive))
                throw std::invalid_argument("onExhaust power order is incomplete");
            bc.player.feelNoPainBeforeDarkEmbrace = order.size() == 2 && order.front() == feelNoPainName;
        } else if (strictComplete && darkEmbraceActive && feelNoPainActive) {
            // With zero/one hook the actual owned set uniquely fixes its order.
            // With both, a complete root must never guess the acquisition order.
            throw std::invalid_argument("strict player state missing on_exhaust_power_order");
        }
        size_t expectedEndPowers = bc.player.bombs.size();
        for (int i = 1; i <= static_cast<int>(PlayerStatus::THE_BOMB); ++i) {
            const auto status = static_cast<PlayerStatus>(i);
            if (status != PlayerStatus::THE_BOMB && sts::Player::endTurnPowerPriority(status) >= 0
                    && bc.player.hasStatusRuntime(status)) ++expectedEndPowers;
        }
        if (p.contains("on_end_turn_power_order")) {
            if (!py::isinstance<py::list>(p["on_end_turn_power_order"]))
                throw std::invalid_argument("end-turn power order requires an explicit list");
            std::vector<PlayerStatus> order;
            std::set<PlayerStatus> seen;
            size_t bombCount = 0;
            int previousPriority = -1;
            for (auto item : p["on_end_turn_power_order"].cast<py::list>()) {
                if (!py::isinstance<py::str>(item))
                    throw std::invalid_argument("end-turn power order requires stable identities");
                const auto name = item.cast<std::string>();
                auto status = PlayerStatus::INVALID;
                for (int i = 1; i <= static_cast<int>(PlayerStatus::THE_BOMB); ++i)
                    if (name == playerStatusStrings[i]) { status = static_cast<PlayerStatus>(i); break; }
                const int priority = sts::Player::endTurnPowerPriority(status);
                if (priority < 0 || priority < previousPriority)
                    throw std::invalid_argument("end-turn power identity/priority is unsupported");
                if (status == PlayerStatus::THE_BOMB) {
                    if (++bombCount > bc.player.bombs.size())
                        throw std::invalid_argument("end-turn order duplicates a bomb instance");
                } else if (!bc.player.hasStatusRuntime(status) || !seen.insert(status).second) {
                    throw std::invalid_argument("end-turn order has an absent or duplicate power");
                }
                previousPriority = priority;
                order.push_back(status);
            }
            if (order.size() != expectedEndPowers || bombCount != bc.player.bombs.size())
                throw std::invalid_argument("end-turn power order is incomplete");
            bc.player.endTurnPowerOrder = std::move(order);
        } else if (strictComplete) {
            if (expectedEndPowers > 1)
                throw std::invalid_argument("strict player state missing on_end_turn_power_order");
            bc.player.endTurnPowerOrder.clear();
            for (int i = 1; i <= static_cast<int>(PlayerStatus::THE_BOMB); ++i) {
                const auto status = static_cast<PlayerStatus>(i);
                if (status != PlayerStatus::THE_BOMB && sts::Player::endTurnPowerPriority(status) >= 0
                        && bc.player.hasStatusRuntime(status)) bc.player.addEndTurnPower(status);
            }
            if (!bc.player.bombs.empty()) bc.player.addEndTurnPower(PlayerStatus::THE_BOMB);
        } else if (p.contains("bombs")) {
            if (expectedEndPowers == bc.player.bombs.size()) {
                // With no ordinary hooks, ordered bomb instances have a unique placement.
                bc.player.endTurnPowerOrder.assign(bc.player.bombs.size(), PlayerStatus::THE_BOMB);
            } else if (std::count(bc.player.endTurnPowerOrder.begin(), bc.player.endTurnPowerOrder.end(),
                                 PlayerStatus::THE_BOMB) != static_cast<int>(bc.player.bombs.size())) {
                throw std::invalid_argument("changing bomb count among other hooks requires explicit order");
            }
        }
        if (p.contains("draw_reduction_just_applied")) {
            const auto flag = p["draw_reduction_just_applied"];
            if (bc.player.hasStatus<PlayerStatus::DRAW_REDUCTION>()) {
                if (!py::isinstance<py::bool_>(flag))
                    throw std::invalid_argument("Draw Reduction requires actual boolean justApplied");
                bc.player.setJustApplied<PlayerStatus::DRAW_REDUCTION>(flag.cast<bool>());
            } else {
                if (!flag.is_none())
                    throw std::invalid_argument("absent Draw Reduction requires null justApplied");
                bc.player.setJustApplied<PlayerStatus::DRAW_REDUCTION>(false);
            }
        }
    }
    if (spec.contains("monsters")) {
        auto mons = spec["monsters"].cast<py::list>();
        if (strictComplete && static_cast<int>(mons.size()) != bc.monsters.monsterCount) {
            throw std::invalid_argument(
                "strict monster state length does not match native encounter slots");
        }
        const int n = std::min<int>(static_cast<int>(mons.size()), bc.monsters.monsterCount);
        for (int i = 0; i < n; ++i) {
            auto m = mons[i].cast<py::dict>();
            auto &monster = bc.monsters.arr[i];
            // Partial editors use {} to leave a physical slot unchanged.
            // In particular an absent summon slot must keep maxHp == 0.
            // Strict wire snapshots still require explicit present=false.
            if (!strictComplete && m.empty()) continue;
            if (m.contains("present") && !getBool(m, "present", true)) {
                if (m.size() != 1) throw std::invalid_argument(
                    "absent monster slot must contain only present=false");
                monster = sts::Monster();
                monster.idx = i;
                continue;
            }
            if (strictComplete && !m.contains("gone")) {
                throw std::invalid_argument("strict monster state missing gone");
            }
            if (strictComplete) {
                static constexpr const char *kMonsterKeys[] = {
                    "id", "max_hp", "hp", "block", "half_dead",
                    "is_dying", "is_dead", "is_escaping", "escape_next",
                    "unawakened", "reactive", "move_history", "powers", "adjusted_damage",
                    "thief_state",
                    "lagavulin_state",
                    "wizard_charge",
                    "writhing_mass_used_implant",
                    "move_state",
                };
                for (const auto *key : kMonsterKeys) {
                    if (!m.contains(key)) {
                        throw std::invalid_argument(
                            std::string("strict monster state missing ") + key);
                    }
                }
            }
            if (m.contains("id")) {
                const auto requestedId = sts::SimHelpers::getMonsterIdForString(
                    m["id"].cast<std::string>());
                if (requestedId == sts::MonsterId::INVALID) {
                    throw std::invalid_argument("unknown custom monster id");
                }
                if (monster.id != requestedId) {
                    // These summon species have no independent gameplay
                    // state beyond the complete public snapshot and Wizard's
                    // explicitly restored charge. Never run construct()/RNG.
                    const bool supportedSummon = requestedId == sts::MonsterId::MAD_GREMLIN
                        || requestedId == sts::MonsterId::SNEAKY_GREMLIN
                        || requestedId == sts::MonsterId::FAT_GREMLIN
                        || requestedId == sts::MonsterId::SHIELD_GREMLIN
                        || requestedId == sts::MonsterId::GREMLIN_WIZARD
                        || requestedId == sts::MonsterId::TORCH_HEAD
                        || requestedId == sts::MonsterId::DAGGER;
                    if (strictComplete && !supportedSummon) throw std::invalid_argument(
                        "monster species replacement requires complete private state (BRIDGE37)");
                    // Restoring an entity is not spawning one. Do not sample
                    // HP/hidden values and advance RNG while injecting a root.
                    monster = sts::Monster();
                    monster.id = requestedId;
                    monster.idx = i;
                    monster.isDyingB = false;
                }
            }
            if (monster.id == sts::MonsterId::INVALID) {
                throw std::invalid_argument("cannot edit an absent monster without an explicit species");
            }
            if (m.contains("thief_state")) {
                const bool isThief = monster.id == sts::MonsterId::LOOTER
                    || monster.id == sts::MonsterId::MUGGER;
                if (!isThief) {
                    if (!m["thief_state"].is_none()) throw std::invalid_argument(
                        "non-thief cannot have thief private state");
                } else {
                    if (!py::isinstance<py::dict>(m["thief_state"]))
                        throw std::invalid_argument("thief requires an explicit private state object");
                    const auto thief = m["thief_state"].cast<py::dict>();
                    if (thief.size() != 3 || !thief.contains("stolen_gold")
                        || !thief.contains("slash_count") || !thief.contains("gold_amount"))
                        throw std::invalid_argument("thief private state requires exactly three fields");
                    const int stolen = snapshotInteger(thief, "stolen_gold", 0, std::numeric_limits<int>::max());
                    const int slashes = snapshotInteger(thief, "slash_count", 0, 3);
                    const int amount = snapshotInteger(thief, "gold_amount", 15, 20);
                    if (amount != 15 && amount != 20)
                        throw std::invalid_argument("thief private state outside stock/native domain");
                    monster.miscInfo = stolen;
                    monster.thiefSlashCount = slashes;
                    monster.thiefGoldAmount = amount;
                }
            } else if ((monster.id == sts::MonsterId::LOOTER || monster.id == sts::MonsterId::MUGGER)
                       && monster.thiefGoldAmount == 0) {
                throw std::invalid_argument("new custom thief requires explicit private state");
            }
            monster.maxHp = getBoundedInt(
                m, "max_hp", monster.maxHp, 1, std::numeric_limits<int>::max());
            monster.curHp = getBoundedInt(
                m, "hp", monster.curHp, 0, monster.maxHp);
            monster.block = getBoundedInt(
                m, "block", monster.block, 0, std::numeric_limits<int>::max());
            monster.halfDead = getBool(m, "half_dead", monster.halfDead);
            monster.isDyingB = getBool(m, "is_dying", monster.isDyingB);
            monster.isDeadB = getBool(m, "is_dead", monster.isDeadB);
            monster.isEscapingB = getBool(m, "is_escaping", monster.isEscapingB);
            monster.escapeNext = getBool(m, "escape_next", monster.escapeNext);
            if (!strictComplete && !m.contains("is_dying") && m.contains("hp")) {
                // The non-strict dashboard editor requests fresh HP edits,
                // not real-game snapshot restoration. Strict roots never infer
                // lifecycle from HP (halfDead may have positive HP).
                monster.isDyingB = monster.curHp == 0 && !monster.halfDead;
            }
            if (m.contains("gone") && getBool(m, "gone", false) != monster.isDeadOrEscaped()) {
                throw std::invalid_argument("monster gone disagrees with explicit lifecycle flags");
            }
            if (m.contains("unawakened")) {
                if (monster.id != sts::MonsterId::AWAKENED_ONE
                    && getBool(m, "unawakened", false)) {
                    throw std::invalid_argument(
                        "unawakened phase is only valid for Awakened One");
                }
                if (monster.id == sts::MonsterId::AWAKENED_ONE) {
                    monster.miscInfo = getBool(m, "unawakened", false) ? 0 : 1;
                }
            }
            if (m.contains("move_history")) {
                const auto moves = m["move_history"].cast<std::vector<std::string>>();
                if (moves.size() > 3) {
                    throw std::invalid_argument("custom monster move history exceeds capacity");
                }
                if (strictComplete && moves.size() != 3) {
                    throw std::invalid_argument(
                        "strict monster move history must contain current and two previous moves");
                }
                std::fill(
                    std::begin(monster.moveHistory),
                    std::end(monster.moveHistory),
                    sts::MonsterMoveId::INVALID);
                for (std::size_t history = 0; history < moves.size(); ++history) {
                    const auto move = sts::SimHelpers::getMonsterMoveForString(moves[history]);
                    if (move == sts::MonsterMoveId::INVALID && moves[history] != "INVALID") {
                        throw std::invalid_argument(
                            "unknown custom monster move: " + moves[history]);
                    }
                    monster.moveHistory[history] = move;
                }
            } else if (m.contains("move")) {
                const auto moveName = m["move"].cast<std::string>();
                const auto move = sts::SimHelpers::getMonsterMoveForString(moveName);
                if (move == sts::MonsterMoveId::INVALID && moveName != "INVALID") {
                    throw std::invalid_argument("unknown custom monster move: " + moveName);
                }
                monster.moveHistory[0] = move;
            }
            // Restore actual AI counters before checking the visible intent.
            // In particular, a Book's single stab does not reveal stabCount.
            if (m.contains("move_state")) {
                const char *singleField = nullptr;
                switch (monster.id) {
                    case sts::MonsterId::TIME_EATER: singleField = "used_haste"; break;
                    case sts::MonsterId::RED_SLAVER: singleField = "used_entangle"; break;
                    case sts::MonsterId::BRONZE_ORB: singleField = "used_stasis"; break;
                    case sts::MonsterId::SPIKER: singleField = "thorns_count"; break;
                    case sts::MonsterId::BRONZE_AUTOMATON: singleField = "num_turns"; break;
                    case sts::MonsterId::BOOK_OF_STABBING: singleField = "stab_count"; break;
                    case sts::MonsterId::GREEN_LOUSE:
                    case sts::MonsterId::RED_LOUSE: singleField = "bite_damage"; break;
                    case sts::MonsterId::DARKLING: singleField = "nip_damage"; break;
                    case sts::MonsterId::THE_GUARDIAN: singleField = "damage_threshold"; break;
                    case sts::MonsterId::GIANT_HEAD: singleField = "count"; break;
                    default: break;
                }
                if (singleField || monster.id == sts::MonsterId::THE_CHAMP
                    || monster.id == sts::MonsterId::HEXAGHOST) {
                    if (!py::isinstance<py::dict>(m["move_state"]))
                        throw std::invalid_argument("monster requires explicit move state");
                    const auto state = m["move_state"].cast<py::dict>();
                    if (singleField) {
                        if (state.size() != 1 || !state.contains(singleField))
                            throw std::invalid_argument("wrong species-specific move state fields");
                        if (monster.id == sts::MonsterId::SPIKER) {
                            monster.miscInfo = snapshotInteger(state, singleField, 0, 6);
                        } else if (monster.id == sts::MonsterId::BRONZE_AUTOMATON) {
                            monster.miscInfo = snapshotInteger(state, singleField, 0, 4);
                        } else if (monster.id == sts::MonsterId::BOOK_OF_STABBING) {
                            monster.miscInfo = snapshotInteger(
                                state, singleField, 1, std::numeric_limits<int>::max());
                        } else if (monster.id == sts::MonsterId::GREEN_LOUSE
                                   || monster.id == sts::MonsterId::RED_LOUSE) {
                            monster.miscInfo = snapshotInteger(
                                state, singleField, bc.ascension >= 2 ? 6 : 5, bc.ascension >= 2 ? 8 : 7);
                        } else if (monster.id == sts::MonsterId::DARKLING) {
                            monster.miscInfo = snapshotInteger(
                                state, singleField, bc.ascension >= 2 ? 9 : 7, bc.ascension >= 2 ? 13 : 11);
                        } else if (monster.id == sts::MonsterId::THE_GUARDIAN) {
                            monster.miscInfo = snapshotInteger(
                                state, singleField, 30, std::numeric_limits<int>::max());
                        } else if (monster.id == sts::MonsterId::GIANT_HEAD) {
                            monster.miscInfo = snapshotInteger(state, singleField, -6, 5);
                        } else {
                            monster.miscInfo = getBool(state, singleField, false) ? 1 : 0;
                        }
                    } else if (monster.id == sts::MonsterId::HEXAGHOST) {
                        if (state.size() != 4 || !state.contains("activated")
                            || !state.contains("burn_upgraded") || !state.contains("orb_active_count")
                            || !state.contains("divider_damage"))
                            throw std::invalid_argument("incomplete Hexaghost move state");
                        const int count = snapshotInteger(state, "orb_active_count", 0, 6);
                        const bool activated = getBool(state, "activated", false);
                        const bool upgraded = getBool(state, "burn_upgraded", false);
                        monster.hexaghostDividerDamage = snapshotInteger(
                            state, "divider_damage", -1, std::numeric_limits<int>::max());
                        monster.miscInfo = count | (activated ? sts::Monster::HEXAGHOST_ACTIVATED : 0)
                            | (upgraded ? sts::Monster::HEXAGHOST_BURN_UPGRADED : 0);
                    } else {
                        if (state.size() != 3 || !state.contains("num_turns")
                            || !state.contains("forge_times") || !state.contains("threshold_reached"))
                            throw std::invalid_argument("incomplete Champ move state");
                        const int turns = snapshotInteger(state, "num_turns", 0, 268435455);
                        const int forges = snapshotInteger(state, "forge_times", 0, 2);
                        const bool threshold = getBool(state, "threshold_reached", false);
                        monster.miscInfo = (turns << 3) | (threshold ? 4 : 0) | forges;
                    }
                } else if (!m["move_state"].is_none()) {
                    throw std::invalid_argument("unexpected species-specific move state");
                }
            }
            if (m.contains("base_damage") || m.contains("hits")) {
                const auto current = monster.getMoveBaseDamage(bc);
                const int requestedDamage = getInt(m, "base_damage", current.damage);
                const int requestedHits = getInt(m, "hits", current.attackCount);
                // Several monsters roll an encounter-local value that Java keeps
                // outside the public move id.  CommunicationMod exposes the
                // realized intent damage/hit count, so restore the equivalent
                // native hidden field before search.  Fixed-damage moves must
                // already agree; accepting arbitrary overrides would make the
                // simulator transition disagree with the displayed root intent.
                switch (monster.moveHistory[0]) {
                    case sts::MonsterMoveId::GREEN_LOUSE_BITE:
                    case sts::MonsterMoveId::RED_LOUSE_BITE:
                    case sts::MonsterMoveId::DARKLING_NIP:
                        if (!m.contains("move_state")) monster.miscInfo = requestedDamage;
                        break;
                    case sts::MonsterMoveId::HEXAGHOST_DIVIDER:
                        if (!m.contains("move_state")) monster.hexaghostDividerDamage = requestedDamage;
                        break;
                    case sts::MonsterMoveId::BOOK_OF_STABBING_MULTI_STAB:
                        // Legacy non-strict custom states may explicitly edit
                        // hits alone. Strict real roots always carry move_state.
                        if (!m.contains("move_state")) monster.miscInfo = requestedHits;
                        break;
                    default:
                        break;
                }
                const auto synchronized = monster.getMoveBaseDamage(bc);
                if (synchronized.damage != requestedDamage
                    || synchronized.attackCount != requestedHits) {
                    throw std::invalid_argument(
                        "custom monster move damage does not match native move semantics");
                }
            }
            if (m.contains("powers")) {
                static constexpr const char *kStatuses[] = {
                    "ARTIFACT", "BLOCK_RETURN", "CHOKED", "CORPSE_EXPLOSION",
                    "LOCK_ON", "MARK", "METALLICIZE", "PLATED_ARMOR",
                    "POISON", "REGEN", "SHACKLED", "STRENGTH",
                    "VULNERABLE", "WEAK", "ANGRY", "BEAT_OF_DEATH",
                    "CURIOSITY", "CURL_UP", "ENRAGE", "FADING", "FLIGHT",
                    "GENERIC_STRENGTH_UP", "INTANGIBLE", "MALLEABLE",
                    "MODE_SHIFT", "RITUAL", "SPORE_CLOUD",
                    "THIEVERY", "THORNS", "INVINCIBLE",
                    "REACTIVE", "SHARP_HIDE", "ASLEEP", "BARRICADE",
                    "MINION", "MINION_LEADER", "PAINFUL_STABS", "REGROW",
                    "SHIFTING", "STASIS",
                };
                // The ordinary setter deliberately treats TIME_WARP/SLOW=0 as an
                // active counter.  Clear its presence explicitly before the
                // incoming real-game power list is applied.
                monster.setStatus<sts::MonsterStatus::TIME_WARP>(0);
                monster.setHasStatus<sts::MonsterStatus::TIME_WARP>(false);
                monster.setStatus<sts::MonsterStatus::SLOW>(0);
                monster.setHasStatus<sts::MonsterStatus::SLOW>(false);
                for (const auto *name : kStatuses) {
                    setRuleMonsterStatusByName(bc, i, name, 0);
                }
                for (auto item : m["powers"].cast<py::list>()) {
                    auto pair = item.cast<py::tuple>();
                    if (pair.size() != 2) {
                        throw std::invalid_argument(
                            "monster power row must contain exactly name and amount");
                    }
                    const auto name = pair[0].cast<std::string>();
                    const int amount = pair[1].cast<int>();
                    setRuleMonsterStatusByName(bc, i, name, amount);
                }
            }
            // Apply after powers: ASLEEP is gameplay state, not a Java power.
            if (m.contains("lagavulin_state")) {
                if (monster.id != sts::MonsterId::LAGAVULIN) {
                    if (!m["lagavulin_state"].is_none()) throw std::invalid_argument(
                        "non-Lagavulin cannot carry sleep state");
                } else {
                    if (!py::isinstance<py::dict>(m["lagavulin_state"]))
                        throw std::invalid_argument("Lagavulin requires explicit gameplay state");
                    const auto sleep = m["lagavulin_state"].cast<py::dict>();
                    if (sleep.size() != 2 || !sleep.contains("sleeping") || !sleep.contains("idle_count"))
                        throw std::invalid_argument("incomplete Lagavulin gameplay state");
                    monster.setHasStatus<sts::MonsterStatus::ASLEEP>(getBool(sleep, "sleeping", false));
                    monster.miscInfo = snapshotInteger(sleep, "idle_count", 0, 3);
                }
            }
            if (m.contains("wizard_charge")) {
                if (monster.id == sts::MonsterId::GREMLIN_WIZARD) {
                    monster.miscInfo = snapshotInteger(m, "wizard_charge", 0, 3);
                } else if (!m["wizard_charge"].is_none()) {
                    throw std::invalid_argument("non-wizard cannot carry charge state");
                }
            }
            if (m.contains("writhing_mass_used_implant")) {
                if (monster.id == sts::MonsterId::WRITHING_MASS) {
                    // Strict real roots load the actual master deck before
                    // restoring combat state; never obtain the same curse twice.
                    monster.miscInfo = getBool(m, "writhing_mass_used_implant", false)
                        ? sts::Monster::IMPLANT_SETTLED : sts::Monster::IMPLANT_NOT_USED;
                } else if (!m["writhing_mass_used_implant"].is_none()) {
                    throw std::invalid_argument("non-WrithingMass cannot carry an implant flag");
                }
            }
            if (m.contains("reactive")) {
                const bool reactive = getBool(m, "reactive", false);
                if (reactive && monster.id != sts::MonsterId::WRITHING_MASS) {
                    throw std::invalid_argument(
                        "reactive root state is only valid for Writhing Mass");
                }
                // REACTIVE shares uniquePower1 with Sharp Hide/Invincible.
                // A false generic field must not erase another monster's power.
                if (monster.id == sts::MonsterId::WRITHING_MASS) {
                    monster.setStatus<sts::MonsterStatus::REACTIVE>(0);
                    monster.setHasStatus<sts::MonsterStatus::REACTIVE>(reactive);
                }
            }
            if (m.contains("adjusted_damage")) {
                const int displayedDamage = getBoundedInt(
                    m, "adjusted_damage", 0, 0, std::numeric_limits<int>::max());
                monster.inactiveIntentDamage =
                    (monster.isDeadOrEscaped() || monster.isDeadB) ? displayedDamage : -1;
                // Live damage is still derived, and checked after every slot
                // and player field has been restored (e.g. Surrounded targets).
            } else if (!monster.isDeadOrEscaped() && !monster.isDeadB) {
                monster.inactiveIntentDamage = -1;
            }
        }
        bc.monsters.monstersAlive = 0;
        bool hasStolenGold = false;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            const auto &monster = bc.monsters.arr[i];
            if (monster.isTargetable()) ++bc.monsters.monstersAlive;
            if ((monster.id == sts::MonsterId::LOOTER || monster.id == sts::MonsterId::MUGGER)
                && monster.miscInfo > 0) hasStolenGold = true;
        }
        bc.setRequiresStolenGoldCheck(hasStolenGold);
    }
    if (spec.contains("card_state")) {
        restoreCombatCardState(bc, spec["card_state"].cast<py::dict>());
    } else {
    int nextUid = 0;
    auto applyVectorPile = [&](const char *key, auto &pile) {
        if (!spec.contains(key)) return;
        pile.clear();
        for (auto item : spec[key].cast<py::list>()) {
            std::string name;
            int up = 0;
            if (py::isinstance<py::str>(item)) {
                if (strictComplete) {
                    throw std::invalid_argument(
                        std::string("strict ") + key
                        + " card row must contain exactly id and upgrades");
                }
                name = item.cast<std::string>();
            }
            else {
                auto pair = item.cast<py::tuple>();
                if (strictComplete && pair.size() != 2) {
                    throw std::invalid_argument(
                        std::string("strict ") + key
                        + " card row must contain exactly id and upgrades");
                }
                if (pair.empty() || pair.size() > 2) {
                    throw std::invalid_argument(
                        std::string(key) + " card row has invalid width");
                }
                name = pair[0].cast<std::string>();
                up = pair.size() > 1 ? pair[1].cast<int>() : 0;
            }
            if (up < 0) {
                throw std::invalid_argument(
                    std::string(key) + " card upgrades must be non-negative");
            }
            const auto id = sts::SimHelpers::getCardIdForString(name);
            if (id == sts::CardId::INVALID) throw std::invalid_argument("unknown card: " + name);
            sts::Card source(id);
            for (int k = 0; k < up; ++k) source.upgrade();
            sts::CardInstance card(source); // Carries Searing Blow's count, not just its bit.
            card.uniqueId = static_cast<std::int16_t>(nextUid++);
            pile.push_back(card);
        }
    };
    if (spec.contains("hand")) {
        bc.cards.cardsInHand = 0;
        for (auto item : spec["hand"].cast<py::list>()) {
            std::string name;
            int up = 0;
            std::optional<int> cost;
            if (py::isinstance<py::str>(item)) {
                if (strictComplete) {
                    throw std::invalid_argument(
                        "strict hand card row must contain exactly id, upgrades, and cost");
                }
                name = item.cast<std::string>();
            }
            else {
                auto pair = item.cast<py::tuple>();
                if (strictComplete && pair.size() != 3) {
                    throw std::invalid_argument(
                        "strict hand card row must contain exactly id, upgrades, and cost");
                }
                if (pair.empty() || pair.size() > 3) {
                    throw std::invalid_argument("hand card row has invalid width");
                }
                name = pair[0].cast<std::string>();
                up = pair.size() > 1 ? pair[1].cast<int>() : 0;
                if (pair.size() > 2 && !pair[2].is_none()) cost = pair[2].cast<int>();
            }
            if (up < 0) {
                throw std::invalid_argument("hand card upgrades must be non-negative");
            }
            auto id = sts::SimHelpers::getCardIdForString(name);
            if (id == sts::CardId::INVALID) throw std::invalid_argument("unknown card: " + name);
            sts::Card source(id);
            for (int k = 0; k < up; ++k) source.upgrade();
            sts::CardInstance card(source);
            if (cost.has_value()) {
                if (strictComplete && (*cost < -3 || *cost > 127)) {
                    throw std::invalid_argument(
                        "strict hand card cost is outside native range");
                }
                card.costForTurn = static_cast<std::int8_t>(
                    std::clamp(*cost, -3, 127));
                card.freeToPlayOnce = false;
            }
            card.uniqueId = static_cast<std::int16_t>(nextUid++);
            if (bc.cards.cardsInHand >= sts::CardManager::MAX_HAND_SIZE) {
                throw std::invalid_argument("custom hand exceeds native hand capacity");
            }
            bc.cards.hand[bc.cards.cardsInHand++] = card;
        }
    }
    if (spec.contains("draw")) applyVectorPile("draw", bc.cards.drawPile);
    else applyVectorPile("draw_pile", bc.cards.drawPile);
    if (spec.contains("draw") || spec.contains("draw_pile")) bc.cards.knownDrawTop = 0;
    if (spec.contains("discard")) applyVectorPile("discard", bc.cards.discardPile);
    else applyVectorPile("discard_pile", bc.cards.discardPile);
    if (spec.contains("exhaust")) applyVectorPile("exhaust", bc.cards.exhaustPile);
    else applyVectorPile("exhaust_pile", bc.cards.exhaustPile);
    bc.cards.recomputeDerivedState();
    bc.cards.nextUniqueCardId = std::max(bc.cards.nextUniqueCardId, nextUid);
    }
    if (spec.contains("turn")) {
        const int turn = spec["turn"].cast<int>();
        if (strictComplete && turn < 0) {
            throw std::invalid_argument("strict combat turn must be non-negative");
        }
        bc.turn = std::max(0, turn);
    }
    bc.inputState = sts::InputState::PLAYER_NORMAL;
    bc.outcome = sts::Outcome::UNDECIDED;
    bc.isBattleOver = false;
    bc.endTurnQueued = false;
    bc.turnHasEnded = false;
    bc.stopAfterEnemyTurn = false;
    bc.postEnemyTurnBoundary = false;
    bc.monsterTurnIdx = bc.monsters.monsterCount;
}

void applyCustomCombatState(sts::BattleContext &bc, const py::dict &spec) {
    // A malformed late monster/card field must not leave a partially replaced
    // player, potion set, or RNG state behind.
    auto replacement = bc;
    applyCustomCombatStateImpl(replacement, spec);
    bc = std::move(replacement);
}

void initializeCombatSelectionRoot(sts::BattleContext &bc, const py::dict &spec) {
    using namespace sts;
    const auto &select = bc.cardSelectInfo;
    const bool gamble = select.cardSelectTask == CardSelectTask::GAMBLE
        && bc.player.hasRelicRuntime(RelicId::GAMBLING_CHIP)
        && select.canPickZero && select.canPickAnyNumber;
    const bool toolbox = select.cardSelectTask == CardSelectTask::DISCOVERY
        && bc.player.hasRelicRuntime(RelicId::TOOLBOX)
        && select.data0 == 1 && !select.discoveryFreeForTurn;
    if (bc.inputState != InputState::CARD_SELECT || bc.outcome != Outcome::UNDECIDED
            || bc.turn != 0 || bc.player.cardsPlayedThisTurn != 0 || bc.player.cardsDiscardedThisTurn != 0
            || bc.turnHasEnded || bc.endTurnQueued || bc.stopAfterEnemyTurn
            || bc.postEnemyTurnBoundary || !bc.cardQueue.isEmpty()
            || select.selectedCount != 0 || (!gamble && !toolbox))
        throw std::invalid_argument("initial selection root requires an untouched opening Gambling Chip or Toolbox");
    if (!spec.contains("strict_complete") || !py::isinstance<py::bool_>(spec["strict_complete"])
            || !spec["strict_complete"].cast<bool>() || !spec.contains("turn")
            || spec["turn"].cast<int>() != 0)
        throw std::invalid_argument("initial selection root requires the complete actual first-turn state");
    const auto player = spec["player"].cast<py::dict>();
    const auto counters = player["counters"].cast<py::dict>();
    if (counters["cards_played"].cast<int>() != 0 || counters["cards_discarded"].cast<int>() != 0)
        throw std::invalid_argument("initial selection root cannot resume an already played/discarded-card action");
    auto replacement = bc;
    applyCustomCombatStateImpl(replacement, spec);
    // The initial draw is sampled only to construct the native encounter. Its
    // visible piles now come from the actual game, while the live selection,
    // queued post-draw callbacks, captured actions and RNG streams stay intact.
    replacement.inputState = InputState::CARD_SELECT;
    replacement.cardSelectInfo = select;
    replacement.monsterTurnIdx = bc.monsterTurnIdx;
    if (gamble) replacement.cardSelectInfo.pickCount = replacement.cards.cardsInHand;
    bc = std::move(replacement);
}

std::vector<sts::search::Action> legalCombatActions(const sts::BattleContext &bc) {
    using SA = sts::search::Action;
    using AT = sts::search::ActionType;
    std::vector<SA> out;
    if (bc.outcome != sts::Outcome::UNDECIDED) {
        return out;
    }
    switch (bc.inputState) {
        case sts::InputState::PLAYER_NORMAL:
            if (bc.isCardPlayAllowed()) {
                for (int h = 0; h < bc.cards.cardsInHand; ++h) {
                    const auto &c = bc.cards.hand[h];
                    if (!c.canUseOnAnyTarget(bc)) {
                        continue;
                    }
                    if (c.requiresTarget()) {
                        for (int t = 0; t < bc.monsters.monsterCount; ++t) {
                            if (bc.monsters.arr[t].isTargetable()) {
                                out.push_back(SA(AT::CARD, h, t));
                            }
                        }
                    } else {
                        out.push_back(SA(AT::CARD, h));
                    }
                }
            }
            out.push_back(SA(AT::END_TURN));
            break;
        case sts::InputState::CARD_SELECT:
            for (const auto &a : SA::enumerateCardSelectActions(bc)) {
                out.push_back(a);
            }
            break;
        default:
            break;
    }
    return out;
}

// Return the fixed combat-only action mask without crossing the Python
// boundary once per Action. The Python environment's 71-id combat layout is
// intentionally mirrored here. Consume the same legalCombatActions result as
// the binding below so this optimization cannot silently change the existing
// Action -> id convention (including its default target sentinel behavior).
py::array_t<bool> legalCombatMask(const sts::BattleContext &bc) {
    constexpr int HAND_SLOTS = 10;
    constexpr int MAX_MONSTERS = 5;
    constexpr int SELECT_BASE = 1 + HAND_SLOTS * MAX_MONSTERS + HAND_SLOTS;
    constexpr int N_ACTIONS = SELECT_BASE + HAND_SLOTS;
    py::array_t<bool> out(static_cast<py::ssize_t>(N_ACTIONS));
    auto mask = out.mutable_unchecked<1>();
    for (int i = 0; i < N_ACTIONS; ++i) {
        mask(i) = false;
    }

    if (bc.outcome != sts::Outcome::UNDECIDED) {
        return out;
    }

    for (const auto &a : legalCombatActions(bc)) {
        switch (a.getActionType()) {
            case sts::search::ActionType::END_TURN:
                mask(0) = true;
                break;
            case sts::search::ActionType::CARD: {
                const int source = a.getSourceIdx();
                if (source < 0 || source >= HAND_SLOTS) {
                    break;
                }
                int target = a.getTargetIdx();
                if (target < 0 || target >= MAX_MONSTERS) {
                    target = -1;
                }
                const int id = target >= 0
                    ? 1 + source * MAX_MONSTERS + target
                    : 1 + HAND_SLOTS * MAX_MONSTERS + source;
                mask(id) = true;
                break;
            }
            case sts::search::ActionType::SINGLE_CARD_SELECT: {
                const int source = a.getSourceIdx();
                if (source >= 0 && source < HAND_SLOTS) {
                    mask(SELECT_BASE + source) = true;
                }
                break;
            }
            case sts::search::ActionType::MULTI_CARD_SELECT:
                // The thin layer represents the simulator's single forced
                // multi-select action as SELECT slot 0.
                mask(SELECT_BASE) = true;
                break;
            default:
                break;
        }
    }
    return out;
}

// Authoritative legal IN-COMBAT potion actions, from the sim's own per-Action
// validator (search::Action::isValidAction -> isValidPotionAction). We don't
// hand-roll potion legality: we probe each held slot with the exact POTION
// Action the env would later execute and keep only the ones the sim accepts.
// Returns a list of {slot, requires_target, targets} dicts:
//   * requires_target == false -> drink in one step (drink_potion(slot)); targets
//     is empty.
//   * requires_target == true  -> the potion needs a monster target (Fire/Fear/
//     Poison/Weak); targets lists the monster indices the sim accepts (each probed
//     with the real POTION Action, so it already excludes dead/untargetable foes).
//     The thin layer runs its PICK_TARGET substep over exactly these, then calls
//     drink_potion(slot, target). potionRequiresTarget() (Potions.h) is the sim's
//     own notion of targeting, so we surface it rather than re-deriving it.
// Discard-only potions (Fairy etc., or a no-effect drink) are intentionally NOT
// offered: in combat the only valid drink is what isValidPotionAction accepts.
py::list legalCombatPotions(const sts::BattleContext &bc) {
    using SA = sts::search::Action;
    using AT = sts::search::ActionType;
    py::list out;
    if (bc.outcome != sts::Outcome::UNDECIDED ||
        bc.inputState != sts::InputState::PLAYER_NORMAL) {
        return out;
    }
    for (int slot = 0; slot < bc.potionCapacity; ++slot) {
        const auto p = bc.potions[slot];
        if (p == sts::Potion::INVALID || p == sts::Potion::EMPTY_POTION_SLOT) {
            continue;
        }
        const bool needsTarget = sts::potionRequiresTarget(p);
        py::list targets;
        if (needsTarget) {
            // a targeted potion (Fire/Fear/Poison/Weak): the env enumerates one
            // action per accepted monster, mirroring the targeted card-play path,
            // so we list exactly the monster indices the sim's validator accepts.
            for (int t = 0; t < bc.monsters.monsterCount; ++t) {
                if (SA(AT::POTION, slot, t).isValidAction(bc)) {
                    targets.append(t);
                }
            }
            if (py::len(targets) == 0) continue;   // no legal target -> not usable
        } else if (!SA(AT::POTION, slot, 0).isValidAction(bc)) {
            // untargeted but the sim rejects drinking it (e.g. Fairy in Battle,
            // or a potion with no in-combat drink effect) -> not offered.
            continue;
        }
        py::dict d;
        d["slot"] = slot;
        d["requires_target"] = needsTarget;
        d["targets"] = targets;
        out.append(d);
    }
    return out;
}

// Authoritative legal OUT-OF-COMBAT (overworld) potion actions, from the sim's
// own GameAction potion validator (isValidPotionAction). Only a handful of
// potions do anything outside combat (Blood/Entropic Brew/Fruit Juice drink;
// the rest are discard-only and we do NOT surface a discard verb to the agent).
// A targeted potion never applies out of combat (no monsters), so every
// overworld entry is single-step (requires_target is always false here). We
// construct the GameAction with the potion bit set (0x80000000) so isValidAction
// routes to isValidPotionAction; the discard bit (0x40000000) is left clear so we
// probe the DRINK path specifically.
py::list legalOverworldPotions(const sts::GameContext &gc) {
    py::list out;
    if (gc.outcome != sts::GameOutcome::UNDECIDED) {
        return out;
    }
    for (int slot = 0; slot < gc.potionCapacity; ++slot) {
        const auto p = gc.potions[slot];
        if (p == sts::Potion::INVALID || p == sts::Potion::EMPTY_POTION_SLOT) {
            continue;
        }
        // bits: potion-action flag | idx1=slot. discard bit clear == DRINK probe.
        sts::search::GameAction a(0x80000000U | (slot & 0xFF));
        if (!a.isValidAction(gc)) {
            continue;
        }
        py::dict d;
        d["slot"] = slot;
        d["requires_target"] = false;   // no targets exist out of combat
        d["targets"] = py::list();
        out.append(d);
    }
    return out;
}

std::unique_ptr<sts::BattleContext> createBattle(const sts::GameContext &gc, const std::string &encounterName) {
    auto enc = sts::MonsterEncounter::INVALID;
    constexpr int n = sizeof(sts::monsterEncounterStrings) / sizeof(sts::monsterEncounterStrings[0]);
    for (int i = 1; i < n; ++i) {
        if (encounterName == sts::monsterEncounterStrings[i]) {
            enc = static_cast<sts::MonsterEncounter>(i);
            break;
        }
    }
    if (enc == sts::MonsterEncounter::INVALID) {
        throw std::invalid_argument("unknown combat encounter name: " + encounterName);
    }
    auto bc = std::make_unique<sts::BattleContext>();
    bc->init(gc, enc);
    return bc;
}

std::vector<std::string> encounterNames() {
    std::vector<std::string> v;
    constexpr int n = sizeof(sts::monsterEncounterStrings) / sizeof(sts::monsterEncounterStrings[0]);
    for (int i = 1; i < n; ++i) {  // skip INVALID
        v.emplace_back(sts::monsterEncounterStrings[i]);
    }
    return v;
}

// ===== out-of-combat introspection (added for full-run replay / diff) =====
// Symmetric with the combat side: emit raw data keyed by the sim's own enum
// strings (cards) or the game's stable ids (relics), mapped in Python.

py::list deckIds(const sts::GameContext &gc) {
    py::list out;
    for (const auto &c : gc.deck.cards) {
        out.append(py::make_tuple(sts::cardEnumStrings[static_cast<int>(c.getId())], c.getUpgraded()));
    }
    return out;
}

// sts::relicIds[] holds the game's stable ids (e.g. "Art of War"), matching the
// real CommunicationMod relic `id` field -- not relicNames[] (display strings).
py::list gcRelicIds(const sts::GameContext &gc) {
    py::list out;
    for (const auto &r : gc.relics.relics) {
        out.append(std::string(sts::relicIds[static_cast<int>(r.id)]));
    }
    return out;
}

py::list gcRelics(const sts::GameContext &gc) {
    py::list out;
    for (const auto &r : gc.relics.relics) {
        py::dict item;
        item["id"] = std::string(sts::relicIds[static_cast<int>(r.id)]);
        item["counter"] = r.data;
        out.append(item);
    }
    return out;
}

std::vector<sts::search::Action> legalRuleCombatActions(const sts::BattleContext &bc) {
    using SA = sts::search::Action;
    using AT = sts::search::ActionType;
    if (bc.inputState != sts::InputState::CARD_SELECT
        || !bc.cardSelectInfo.isMultiSelection()) {
        return legalCombatActions(bc);
    }

    std::vector<SA> out;
    const int combinationCount = 1 << bc.cards.cardsInHand;
    for (int selectedBits = 0; selectedBits < combinationCount; ++selectedBits) {
        int selectedCount = 0;
        for (int bits = selectedBits; bits; bits >>= 1) {
            selectedCount += bits & 1;
        }
        if (bc.cardSelectInfo.cardSelectTask == sts::CardSelectTask::EXHAUST_MANY
            && selectedCount > bc.cardSelectInfo.pickCount) {
            continue;
        }
        out.emplace_back(AT::MULTI_CARD_SELECT, selectedBits);
    }
    return out;
}

template <PlayerStatus status>
void setRulePlayerStatus(Player &player, int amount, bool initializeAuxiliary) {
    player.setStatusValueNoChecks<status>(amount);
    player.setHasStatus<status>(amount != 0);
    if (player.getStatus<status>() != amount) {
        throw std::invalid_argument(
            "player status amount cannot be represented by native storage");
    }
    if constexpr (status == PlayerStatus::COMBUST) {
        // Combust stores its HP payment outside statusMap. A directly injected
        // power must initialize both pieces just as playing the card does.
        if (initializeAuxiliary) player.combustHpLoss = amount != 0 ? 1 : 0;
    }
    if constexpr (status == PlayerStatus::DEVA) {
        if (initializeAuxiliary) player.devaFormEnergyPerTurn = amount;
    }
    if constexpr (status == PlayerStatus::ECHO_FORM) {
        if (initializeAuxiliary) player.echoFormCardsDoubled = 0;
    }
    if constexpr (status == PlayerStatus::PANACHE) {
        if (initializeAuxiliary) player.panacheCounter = amount != 0 ? 5 : 0;
    }
    if constexpr (
        status == PlayerStatus::DOUBLE_DAMAGE
        || status == PlayerStatus::FRAIL
        || status == PlayerStatus::INTANGIBLE
        || status == PlayerStatus::VULNERABLE
        || status == PlayerStatus::WEAK
    ) {
        player.setJustApplied<status>(false);
    }
}

void setRulePlayerStatusByNameExact(
    BattleContext &bc, const std::string &name, int amount,
    bool initializeAuxiliary
) {
    if (amount < 0 && name != "STRENGTH" && name != "DEXTERITY"
        && name != "FOCUS") {
        throw std::invalid_argument("player status amount must be non-negative");
    }
    if (name == "THE_BOMB" && amount != 0) {
        throw std::invalid_argument(
            "THE_BOMB requires explicit ordered player.bombs instances, not a scalar power");
    }
#define SET_PLAYER_STATUS(value) \
    if (name == #value) { \
        setRulePlayerStatus<PlayerStatus::value>( \
            bc.player, amount, initializeAuxiliary); \
        return; \
    }
    SET_PLAYER_STATUS(DOUBLE_DAMAGE)
    SET_PLAYER_STATUS(DRAW_REDUCTION)
    SET_PLAYER_STATUS(FRAIL)
    SET_PLAYER_STATUS(INTANGIBLE)
    SET_PLAYER_STATUS(VULNERABLE)
    SET_PLAYER_STATUS(WEAK)
    SET_PLAYER_STATUS(BIAS)
    SET_PLAYER_STATUS(CONFUSED)
    SET_PLAYER_STATUS(CONSTRICTED)
    SET_PLAYER_STATUS(ENTANGLED)
    SET_PLAYER_STATUS(FASTING)
    SET_PLAYER_STATUS(HEX)
    SET_PLAYER_STATUS(LOSE_STRENGTH)
    SET_PLAYER_STATUS(LOSE_DEXTERITY)
    SET_PLAYER_STATUS(NO_BLOCK)
    SET_PLAYER_STATUS(NO_DRAW)
    SET_PLAYER_STATUS(WRAITH_FORM)
    SET_PLAYER_STATUS(BARRICADE)
    SET_PLAYER_STATUS(BLASPHEMER)
    SET_PLAYER_STATUS(CORRUPTION)
    SET_PLAYER_STATUS(ELECTRO)
    SET_PLAYER_STATUS(SURROUNDED)
    SET_PLAYER_STATUS(MASTER_REALITY)
    SET_PLAYER_STATUS(PEN_NIB)
    SET_PLAYER_STATUS(WRATH_NEXT_TURN)
    SET_PLAYER_STATUS(AMPLIFY)
    SET_PLAYER_STATUS(BLUR)
    SET_PLAYER_STATUS(BUFFER)
    SET_PLAYER_STATUS(COLLECT)
    SET_PLAYER_STATUS(DOUBLE_TAP)
    SET_PLAYER_STATUS(DUPLICATION)
    SET_PLAYER_STATUS(ECHO_FORM)
    SET_PLAYER_STATUS(FREE_ATTACK_POWER)
    SET_PLAYER_STATUS(REBOUND)
    SET_PLAYER_STATUS(MANTRA)
    SET_PLAYER_STATUS(ACCURACY)
    SET_PLAYER_STATUS(AFTER_IMAGE)
    SET_PLAYER_STATUS(BATTLE_HYMN)
    SET_PLAYER_STATUS(BRUTALITY)
    SET_PLAYER_STATUS(BURST)
    SET_PLAYER_STATUS(COMBUST)
    SET_PLAYER_STATUS(CREATIVE_AI)
    SET_PLAYER_STATUS(DARK_EMBRACE)
    SET_PLAYER_STATUS(DEMON_FORM)
    SET_PLAYER_STATUS(DEVA)
    SET_PLAYER_STATUS(DEVOTION)
    SET_PLAYER_STATUS(DRAW_CARD_NEXT_TURN)
    SET_PLAYER_STATUS(ENERGIZED)
    SET_PLAYER_STATUS(ENVENOM)
    SET_PLAYER_STATUS(ESTABLISHMENT)
    SET_PLAYER_STATUS(EVOLVE)
    SET_PLAYER_STATUS(FEEL_NO_PAIN)
    SET_PLAYER_STATUS(FIRE_BREATHING)
    SET_PLAYER_STATUS(FLAME_BARRIER)
    SET_PLAYER_STATUS(FOCUS)
    SET_PLAYER_STATUS(FORESIGHT)
    SET_PLAYER_STATUS(HELLO_WORLD)
    SET_PLAYER_STATUS(INFINITE_BLADES)
    SET_PLAYER_STATUS(JUGGERNAUT)
    SET_PLAYER_STATUS(LIKE_WATER)
    SET_PLAYER_STATUS(LOOP)
    SET_PLAYER_STATUS(MAGNETISM)
    SET_PLAYER_STATUS(MAYHEM)
    SET_PLAYER_STATUS(METALLICIZE)
    SET_PLAYER_STATUS(NEXT_TURN_BLOCK)
    SET_PLAYER_STATUS(NOXIOUS_FUMES)
    SET_PLAYER_STATUS(OMEGA)
    SET_PLAYER_STATUS(PANACHE)
    SET_PLAYER_STATUS(PHANTASMAL)
    SET_PLAYER_STATUS(PLATED_ARMOR)
    SET_PLAYER_STATUS(RAGE)
    SET_PLAYER_STATUS(REGEN)
    SET_PLAYER_STATUS(RITUAL)
    SET_PLAYER_STATUS(RUPTURE)
    SET_PLAYER_STATUS(SADISTIC)
    SET_PLAYER_STATUS(STATIC_DISCHARGE)
    SET_PLAYER_STATUS(THORNS)
    SET_PLAYER_STATUS(THOUSAND_CUTS)
    SET_PLAYER_STATUS(TOOLS_OF_THE_TRADE)
    SET_PLAYER_STATUS(VIGOR)
    SET_PLAYER_STATUS(WAVE_OF_THE_HAND)
    SET_PLAYER_STATUS(EQUILIBRIUM)
    SET_PLAYER_STATUS(ARTIFACT)
    SET_PLAYER_STATUS(DEXTERITY)
    SET_PLAYER_STATUS(STRENGTH)
    SET_PLAYER_STATUS(THE_BOMB)
#undef SET_PLAYER_STATUS
    throw std::invalid_argument("unsupported player status for rule data: " + name);
}

void setRulePlayerStatusByName(
    BattleContext &bc, const std::string &name, int amount
) {
    setRulePlayerStatusByNameExact(bc, name, amount, true);
}

template <MonsterStatus status>
void setRuleMonsterStatus(Monster &monster, int amount) {
    monster.setStatus<status>(amount);
    if constexpr (status == MonsterStatus::TIME_WARP || status == MonsterStatus::SLOW) {
        // Zero is the initial public clock value, not absence of the power.
        monster.setHasStatus<status>(true);
    } else {
        monster.setHasStatus<status>(amount != 0);
    }
    if (monster.getStatus<status>() != amount) {
        throw std::invalid_argument(
            "monster status amount cannot be represented by native storage");
    }
    if constexpr (
        status == MonsterStatus::VULNERABLE
        || status == MonsterStatus::WEAK
        || status == MonsterStatus::RITUAL
    ) {
        monster.setJustApplied<status>(false);
    }
}

void setRuleMonsterStatusByName(
    BattleContext &bc, int target, const std::string &name, int amount
) {
    if (target < 0 || target >= bc.monsters.monsterCount) {
        throw std::out_of_range("monster target is out of range");
    }
    if (amount < 0 && name != "STRENGTH") {
        throw std::invalid_argument("monster status amount must be non-negative");
    }
    auto &monster = bc.monsters.arr[target];
#define SET_MONSTER_STATUS(value) \
    if (name == #value) { \
        setRuleMonsterStatus<MonsterStatus::value>(monster, amount); \
        return; \
    }
    SET_MONSTER_STATUS(STRENGTH)
    SET_MONSTER_STATUS(VULNERABLE)
    SET_MONSTER_STATUS(WEAK)
    SET_MONSTER_STATUS(ARTIFACT)
    SET_MONSTER_STATUS(METALLICIZE)
    SET_MONSTER_STATUS(PLATED_ARMOR)
    SET_MONSTER_STATUS(POISON)
    SET_MONSTER_STATUS(BLOCK_RETURN)
    SET_MONSTER_STATUS(CHOKED)
    SET_MONSTER_STATUS(CORPSE_EXPLOSION)
    SET_MONSTER_STATUS(LOCK_ON)
    SET_MONSTER_STATUS(MARK)
    SET_MONSTER_STATUS(REGEN)
    SET_MONSTER_STATUS(SHACKLED)
    SET_MONSTER_STATUS(ANGRY)
    SET_MONSTER_STATUS(BEAT_OF_DEATH)
    SET_MONSTER_STATUS(CURIOSITY)
    SET_MONSTER_STATUS(CURL_UP)
    SET_MONSTER_STATUS(ENRAGE)
    SET_MONSTER_STATUS(FADING)
    SET_MONSTER_STATUS(FLIGHT)
    SET_MONSTER_STATUS(GENERIC_STRENGTH_UP)
    SET_MONSTER_STATUS(INTANGIBLE)
    SET_MONSTER_STATUS(MALLEABLE)
    SET_MONSTER_STATUS(MODE_SHIFT)
    SET_MONSTER_STATUS(RITUAL)
    SET_MONSTER_STATUS(SLOW)
    SET_MONSTER_STATUS(SPORE_CLOUD)
    SET_MONSTER_STATUS(THIEVERY)
    SET_MONSTER_STATUS(THORNS)
    SET_MONSTER_STATUS(TIME_WARP)
    SET_MONSTER_STATUS(INVINCIBLE)
    SET_MONSTER_STATUS(REACTIVE)
    SET_MONSTER_STATUS(SHARP_HIDE)
    SET_MONSTER_STATUS(ASLEEP)
    SET_MONSTER_STATUS(BARRICADE)
    SET_MONSTER_STATUS(MINION)
    SET_MONSTER_STATUS(MINION_LEADER)
    SET_MONSTER_STATUS(PAINFUL_STABS)
    SET_MONSTER_STATUS(REGROW)
    SET_MONSTER_STATUS(SHIFTING)
    SET_MONSTER_STATUS(STASIS)
#undef SET_MONSTER_STATUS
    throw std::invalid_argument("unsupported monster status for rule data: " + name);
}

// the cards offered on a CARD_SELECT (grid) screen, in the sim's order
py::list selectCards(const sts::GameContext &gc) {
    py::list out;
    for (const auto &sc : gc.info.toSelectCards) {
        out.append(py::make_tuple(sts::cardEnumStrings[static_cast<int>(sc.card.getId())], sc.card.getUpgraded()));
    }
    return out;
}

// reverse lookups: real-side strings -> sim enums (for force-syncing gc state
// to a real-run snapshot before a combat, decoupled from out-of-combat RNG).
sts::CardId cardIdFromEnum(const std::string &name) {
    constexpr int n = sizeof(sts::cardEnumStrings) / sizeof(sts::cardEnumStrings[0]);
    for (int i = 0; i < n; ++i) {
        if (name == sts::cardEnumStrings[i]) return static_cast<sts::CardId>(i);
    }
    throw std::runtime_error("unknown card enum: " + name);
}

sts::RelicId relicIdFromString(const std::string &name) {
    constexpr int n = sizeof(sts::relicIds) / sizeof(sts::relicIds[0]);
    for (int i = 0; i < n; ++i) {
        if (name == sts::relicIds[i]) {
            if (static_cast<sts::RelicId>(i) == sts::RelicId::INVALID)
                throw std::invalid_argument("INVALID is not a live relic identity");
            return static_cast<sts::RelicId>(i);
        }
    }
    throw std::runtime_error("unknown relic id: " + name);
}

sts::Card snapshotCard(const py::handle &name, const py::handle &upgrades) {
    if (!py::isinstance<py::str>(name) || !py::isinstance<py::int_>(upgrades) || py::isinstance<py::bool_>(upgrades))
        throw std::invalid_argument("deck card requires string id and integer upgrades");
    const auto id = cardIdFromEnum(name.cast<std::string>());
    const auto up = upgrades.cast<int>();
    if (id == sts::CardId::INVALID || up < 0 || up > 32767 || (id != sts::CardId::SEARING_BLOW && up > 1))
        throw std::invalid_argument("deck card identity/upgrades cannot be represented exactly");
    return sts::Card(id, up);
}

void setDeck(sts::GameContext &gc, const py::list &cards) {
    if (cards.size() > sts::Deck::MAX_SIZE) throw std::invalid_argument("deck exceeds native capacity");
    sts::Deck replacement;
    for (auto item : cards) {
        if (!py::isinstance<py::tuple>(item) || py::len(item) != 2)
            throw std::invalid_argument("fresh deck requires exactly (native id, upgrades) tuples");
        const auto row = item.cast<py::tuple>();
        replacement.obtainRaw(snapshotCard(row[0], row[1]));
    }
    // A fresh deck has no bottled cards. In particular old bottle indices
    // must not attach themselves to unrelated replacement cards.
    gc.deck = std::move(replacement);
}

void setDeckState(sts::GameContext &gc, const py::list &cards) {
    if (cards.size() > sts::Deck::MAX_SIZE) throw std::invalid_argument("deck exceeds native capacity");
    sts::Deck replacement;
    for (auto item : cards) {
        if (!py::isinstance<py::dict>(item)) throw std::invalid_argument("deck snapshot requires complete records");
        const auto row = item.cast<py::dict>();
        if (row.size() != 4 || !row.contains("id") || !row.contains("upgrades") ||
            !row.contains("misc") || !row.contains("bottle"))
            throw std::invalid_argument("deck snapshot requires exactly id/upgrades/misc/bottle");
        auto card = snapshotCard(row["id"], row["upgrades"]);
        if (!py::isinstance<py::int_>(row["misc"]) || py::isinstance<py::bool_>(row["misc"]) ||
            !py::isinstance<py::str>(row["bottle"]))
            throw std::invalid_argument("deck snapshot requires integer misc and explicit bottle kind");
        const auto misc = row["misc"].cast<int>();
        if (misc < 0 || misc > 32767 || (card.id == sts::CardId::SEARING_BLOW && misc != card.getUpgraded()))
            throw std::invalid_argument("deck snapshot misc is outside its native domain or differs from Searing Blow upgrades");
        card.misc = static_cast<std::int16_t>(misc);
        const auto bottle = row["bottle"].cast<std::string>();
        int bottleType = -1;
        if (bottle == "ATTACK") bottleType = 0;
        else if (bottle == "SKILL") bottleType = 1;
        else if (bottle == "POWER") bottleType = 2;
        else if (bottle != "NONE") throw std::invalid_argument("unknown deck bottle kind");
        if (card.getType() == sts::CardType::STATUS)
            throw std::invalid_argument("stock master-deck snapshots cannot contain status cards");
        if (bottleType >= 0 && (static_cast<int>(card.getType()) != bottleType || replacement.bottleIdxs[bottleType] != -1))
            throw std::invalid_argument("bottle type mismatches card or has multiple physical slots");
        const auto index = replacement.size();
        replacement.obtainRaw(card);
        if (bottleType >= 0) replacement.bottleCard(index, card.getType());
    }
    gc.deck = std::move(replacement);
}

py::list deckState(const sts::GameContext &gc) {
    py::list out;
    for (int index = 0; index < gc.deck.size(); ++index) {
        const auto &card = gc.deck.cards[index];
        const auto kind = card.getType();
        if (gc.deck.isCardBottled(index) && kind != sts::CardType::ATTACK && kind != sts::CardType::SKILL && kind != sts::CardType::POWER)
            throw std::invalid_argument("native bottle slot points to an invalid card type");
        const auto bottle = gc.deck.isCardBottled(index) ?
            (kind == sts::CardType::ATTACK ? "ATTACK" : kind == sts::CardType::SKILL ? "SKILL" : "POWER") : "NONE";
        py::dict row;
        row["id"] = sts::cardEnumStrings[static_cast<int>(card.id)];
        row["upgrades"] = card.getUpgraded();
        row["misc"] = card.misc;
        row["bottle"] = bottle;
        out.append(row);
    }
    return out;
}

void setRelics(sts::GameContext &gc, const std::vector<std::string> &ids) {
    sts::RelicContainer replacement;
    for (const auto &id : ids) {
        const auto relicId = relicIdFromString(id);
        if (replacement.has(relicId)) throw std::invalid_argument("duplicate fresh relic identity");
        replacement.add({relicId, relicId == sts::RelicId::DU_VU_DOLL
            ? gc.deck.getCurseCount() : sts::RelicInstance::initialData(relicId)});
    }
    gc.relics = std::move(replacement);
}

void setRelicState(sts::GameContext &gc, const py::list &items) {
    sts::RelicContainer replacement;
    for (auto item : items) {
        if (!py::isinstance<py::dict>(item))
            throw std::invalid_argument("native relic snapshot requires explicit {id, counter} records");
        auto d = item.cast<py::dict>();
        if (!d.contains("id") || !d.contains("counter") || d.size() != 2 ||
            !py::isinstance<py::str>(d["id"]) || !py::isinstance<py::int_>(d["counter"]) ||
            py::isinstance<py::bool_>(d["counter"])) {
            throw std::invalid_argument("native relic snapshot requires only string id and integer counter");
        }
        const auto relicId = relicIdFromString(d["id"].cast<std::string>());
        const int data = d["counter"].cast<int>();
        if (data < 0) throw std::invalid_argument("native relic counter must be nonnegative; translate Java sentinels first");
        if (replacement.has(relicId)) throw std::invalid_argument("duplicate relic snapshot identity");
        replacement.add({relicId, data});
    }
    gc.relics = std::move(replacement);
}

// The sim's OWN out-of-combat action enumerator (search::GameAction) already
// solves legality for every overworld screen -- events (incl. phase-dependent
// ones like Golden Idol / Cursed Tome), campfires (relic/key-gated), shop,
// rewards, card-select -- with the same relic/gold/deck awareness the search
// agent uses. We expose just the option *indices* the model needs per screen,
// keyed the same way the thick layer already dispatches (chooseEventOption(i),
// chooseCampfireOption(i)). This is the out-of-combat analog of the bound
// combat `legalCombatActions`, and the authoritative fix for the event stub.

// valid event-option indices for the CURRENT event (getIdx1 of each action).
py::list legalEventOptions(const sts::GameContext &gc) {
    py::list out;
    for (const auto &a : sts::search::GameAction::getAllActionsInState(gc)) {
        out.append(a.getIdx1());
    }
    return out;
}

// Public, action-aligned details shown on event buttons whose exact sacrifice
// or service is selected when the event is created.  These values are already
// displayed by ConsoleSimulator; exporting them here keeps Python policies
// from having to guess an entity from the option index.  Other events return
// an empty list because their stable event id + option index is sufficient.
py::list eventOptionDetails(const sts::GameContext &gc) {
    py::list out;
    if (gc.screenState != sts::ScreenState::EVENT_SCREEN) {
        return out;
    }

    const auto cardTuple = [](const sts::Card &card) {
        return py::make_tuple(
            sts::cardEnumStrings[static_cast<int>(card.getId())],
            card.getUpgraded()
        );
    };
    const bool unfavorable = gc.ascension >= 15;
    for (const auto &action : sts::search::GameAction::getAllActionsInState(gc)) {
        const int idx = action.getIdx1();
        py::dict detail;
        detail["index"] = idx;
        switch (gc.curEvent) {
            case sts::Event::FALLING: {
                const int deckIdx = idx == 0 ? gc.info.skillCardDeckIdx
                                  : idx == 1 ? gc.info.powerCardDeckIdx
                                  : idx == 2 ? gc.info.attackCardDeckIdx : -1;
                if (idx == 3) {
                    detail["kind"] = "leave";
                } else if (deckIdx >= 0 && deckIdx < gc.deck.size()) {
                    detail["kind"] = "lose_card";
                    detail["card"] = cardTuple(gc.deck.cards[deckIdx]);
                } else {
                    throw std::runtime_error("Falling option has no displayed card");
                }
                break;
            }
            case sts::Event::NLOTH: {
                const int relicIdx = idx == 0 ? gc.info.relicIdx0
                                   : idx == 1 ? gc.info.relicIdx1 : -1;
                if (idx == 2) {
                    detail["kind"] = "leave";
                } else if (relicIdx >= 0 && relicIdx < gc.relics.size()) {
                    detail["kind"] = "lose_relic";
                    detail["relic"] = std::string(sts::relicIds[
                        static_cast<int>(gc.relics.relics[relicIdx].id)]);
                } else {
                    throw std::runtime_error("N'loth option has no displayed relic");
                }
                break;
            }
            case sts::Event::WE_MEET_AGAIN:
                if (idx == 0 && gc.info.potionIdx >= 0 &&
                        gc.info.potionIdx < gc.potionCapacity) {
                    detail["kind"] = "lose_potion";
                    detail["potion"] = std::string(
                        sts::getPotionName(gc.potions[gc.info.potionIdx]));
                } else if (idx == 1 && gc.info.gold >= 0) {
                    detail["kind"] = "lose_gold";
                    detail["gold"] = gc.info.gold;
                } else if (idx == 2 && gc.info.cardIdx >= 0 &&
                        gc.info.cardIdx < gc.deck.size()) {
                    detail["kind"] = "lose_card";
                    detail["card"] = cardTuple(gc.deck.cards[gc.info.cardIdx]);
                } else if (idx == 3) {
                    detail["kind"] = "leave";
                } else {
                    throw std::runtime_error("We Meet Again option is missing displayed details");
                }
                break;
            case sts::Event::NOTE_FOR_YOURSELF:
                if (idx == 0) {
                    detail["kind"] = "gain_card_then_remove";
                    detail["card"] = cardTuple(gc.noteForYourselfCard);
                } else if (idx == 1) {
                    detail["kind"] = "leave";
                } else {
                    throw std::runtime_error("Note For Yourself has an invalid option");
                }
                break;
            case sts::Event::DESIGNER_IN_SPIRE:
                if (idx == 0) {
                    detail["kind"] = "upgrade_card";
                    detail["gold"] = unfavorable ? 50 : 40;
                } else if (idx == 1) {
                    detail["kind"] = "upgrade_random_cards";
                    detail["gold"] = unfavorable ? 50 : 40;
                    detail["count"] = 2;
                } else if (idx == 2) {
                    detail["kind"] = "remove_card";
                    detail["gold"] = unfavorable ? 75 : 60;
                } else if (idx == 3) {
                    detail["kind"] = "transform_cards";
                    detail["gold"] = unfavorable ? 75 : 60;
                    detail["count"] = 2;
                } else if (idx == 4) {
                    detail["kind"] = "remove_card_upgrade_random";
                    detail["gold"] = unfavorable ? 110 : 90;
                    detail["count"] = 1;
                } else if (idx == 5) {
                    detail["kind"] = "lose_hp";
                    detail["hp"] = unfavorable ? 5 : 3;
                } else {
                    throw std::runtime_error("Designer has an invalid option");
                }
                break;
            default:
                continue;
        }
        out.append(detail);
    }
    return out;
}

// valid campfire-option indices (0=rest,1=smith,2=recall,3=lift,4=toke,5=dig,
// 6=skip) for the current REST_ROOM, gated by relics/keys exactly as the sim's
// own chooseCampfireOption expects.
py::list legalCampfireOptions(const sts::GameContext &gc) {
    py::list out;
    for (const auto &a : sts::search::GameAction::getAllActionsInState(gc)) {
        out.append(a.getIdx1());
    }
    return out;
}

// what is claimable on the current combat-reward screen
py::dict rewardInfo(const sts::GameContext &gc) {
    const auto &r = gc.info.rewardsContainer;
    py::dict d;
    py::list gold, relics, potions, keys;
    for (int i = 0; i < r.goldRewardCount; ++i) gold.append(r.gold[i]);
    for (int i = 0; i < r.relicCount; ++i) relics.append(std::string(sts::relicIds[static_cast<int>(r.relics[i])]));
    for (int i = 0; i < r.potionCount; ++i) potions.append(std::string(sts::getPotionName(r.potions[i])));
    if (r.emeraldKey) keys.append("EMERALD_KEY");
    if (r.sapphireKey) keys.append("SAPPHIRE_KEY");
    d["gold"] = gold;
    d["relics"] = relics;
    d["potions"] = potions;
    d["keys"] = keys;
    d["card_count"] = r.cardRewardCount;
    return d;
}

// Bindings must reject stale screens and raw indices before the 8-bit codec
// can alias them to a different valid action.
void executeRewardClaim(sts::GameContext &gc, sts::search::GameAction::RewardsActionType type,
                        int idx, const char *operation) {
    if (gc.screenState != sts::ScreenState::REWARDS || idx < 0 || idx > 0xff) {
        throw std::invalid_argument(std::string(operation) + " requires a valid reward index on the REWARDS screen");
    }
    const sts::search::GameAction action(type, idx);
    if (!action.isValidAction(gc)) {
        throw std::invalid_argument(std::string(operation) + " is not a legal reward action");
    }
    action.execute(gc);
}

// Full simulator-authoritative action list for a REWARDS screen.  Keep the
// reward-group and item indices intact: several callers need to distinguish
// multiple gold/card/potion entries rather than treating the kind as unique.
py::list legalRewardOptions(const sts::GameContext &gc) {
    using RAT = sts::search::GameAction::RewardsActionType;
    py::list out;
    if (gc.screenState != sts::ScreenState::REWARDS) return out;
    for (const auto &action : sts::search::GameAction::getAllActionsInState(gc)) {
        const char *kind;
        switch (action.getRewardsActionType()) {
            case RAT::CARD:   kind = action.getIdx2() == 5 ? "skip_card" : "card"; break;
            case RAT::GOLD:   kind = "gold"; break;
            case RAT::KEY:    kind = "key"; break;
            case RAT::POTION: kind = "potion"; break;
            case RAT::RELIC:  kind = "relic"; break;
            case RAT::SKIP:   kind = "skip"; break;
            default:          continue;
        }
        out.append(py::make_tuple(kind, action.getIdx1(), action.getIdx2()));
    }
    return out;
}

// The current shop's shelf, read POSITIONALLY (slot index is the buy key the
// shop_buy_* methods expect): cards[7], relics[3], potions[3]. A price of -1
// marks a sold/empty slot (Shop::cardPrice etc. return -1 after a purchase).
// Ids match the rest of the bindings: cardEnumStrings / relicIds / getPotionName.
py::dict shopContents(const sts::GameContext &gc) {
    const auto &s = gc.info.shop;
    py::dict d;
    py::list cards, relics, potions;
    for (int i = 0; i < 7; ++i) {
        py::dict c;
        c["id"] = std::string(sts::cardEnumStrings[static_cast<int>(s.cards[i].getId())]);
        c["upgrades"] = s.cards[i].getUpgraded();
        c["price"] = s.cardPrice(i);
        cards.append(c);
    }
    for (int i = 0; i < 3; ++i) {
        py::dict r;
        r["id"] = std::string(sts::relicIds[static_cast<int>(s.relics[i])]);
        r["price"] = s.relicPrice(i);
        relics.append(r);
    }
    for (int i = 0; i < 3; ++i) {
        py::dict p;
        p["id"] = std::string(sts::getPotionName(s.potions[i]));
        p["price"] = s.potionPrice(i);
        potions.append(p);
    }
    d["cards"] = cards;
    d["relics"] = relics;
    d["potions"] = potions;
    d["remove_cost"] = s.removeCost;
    return d;
}

// Validate the public operation before encoding its index or accessing shop data.
void executeShopPurchase(sts::GameContext &gc, sts::search::GameAction::RewardsActionType type,
                         int idx, const char *operation) {
    using RAT = sts::search::GameAction::RewardsActionType;
    const int count = type == RAT::CARD ? 7 : (type == RAT::RELIC || type == RAT::POTION ? 3 : 1);
    if (gc.screenState != sts::ScreenState::SHOP_ROOM || idx < 0 || idx >= count) {
        throw std::invalid_argument(std::string(operation) + " requires a valid shop index on the SHOP_ROOM screen");
    }
    const sts::search::GameAction action(type, idx);
    if (!action.isValidAction(gc)) {
        // Preserve SHOP01's public no-op for an otherwise affordable, in-stock
        // potion blocked only by Sozu/capacity. Invalid slots/screens still fail.
        if (gc.outcome == sts::GameOutcome::UNDECIDED && type == RAT::POTION &&
            gc.info.shop.potionPrice(idx) >= 0 && gc.gold >= gc.info.shop.potionPrice(idx) &&
            (gc.hasRelic(sts::RelicId::SOZU) || gc.potionCount >= gc.potionCapacity)) return;
        throw std::invalid_argument(std::string(operation) + " is not a legal shop action");
    }
    action.execute(gc);
}

// Authoritative legal shop options, from the sim's own getAllShopActions (gold,
// sold-out, Sozu, and potion-capacity gated). Unlike legalEventOptions, idx1
// COLLIDES across kinds
// (card#0 / relic#0 / potion#0 all have idx1==0), so we return (kind, idx)
// pairs. kind is a stable string keyed to shop_buy_*/shop_remove/shop_proceed:
// "card"/"relic"/"potion"/"remove"/"skip". "skip" always present.
py::list legalShopOptions(const sts::GameContext &gc) {
    using RAT = sts::search::GameAction::RewardsActionType;
    py::list out;
    if (gc.screenState != sts::ScreenState::SHOP_ROOM) return out;
    for (const auto &a : sts::search::GameAction::getAllActionsInState(gc)) {
        const char *kind;
        switch (a.getRewardsActionType()) {
            case RAT::CARD:        kind = "card";   break;
            case RAT::RELIC:       kind = "relic";  break;
            case RAT::POTION:      kind = "potion"; break;
            case RAT::CARD_REMOVE: kind = "remove"; break;
            case RAT::SKIP:        kind = "skip";   break;
            default:               continue;
        }
        out.append(py::make_tuple(kind, a.getIdx1()));
    }
    return out;
}

// The OVERWORLD card-select (grid) screen's semantics + progress, for the obs
// select_context / pick_remaining / selected fields (obs_design §4.1). Read off
// gc.info (ScreenStateInfo): selectScreenType says WHAT this grid is for
// (TRANSFORM/UPGRADE/REMOVE/...), toSelectCount is how many must be picked, and
// haveSelectedCards are the ones already picked THIS screen (the sim removes a
// picked card from toSelectCards and pushes it here, so already-picked cards are
// NOT in get_select_cards() anymore -- we surface their ids here instead).
const char *selectScreenTypeStr(sts::CardSelectScreenType t) {
    using T = sts::CardSelectScreenType;
    switch (t) {
        case T::TRANSFORM:         return "TRANSFORM";
        case T::TRANSFORM_UPGRADE: return "TRANSFORM_UPGRADE";
        case T::UPGRADE:           return "UPGRADE";
        case T::REMOVE:            return "REMOVE";
        case T::DUPLICATE:         return "DUPLICATE";
        case T::OBTAIN:            return "OBTAIN";
        case T::BOTTLE:            return "BOTTLE";
        case T::BONFIRE_SPIRITS:   return "BONFIRE_SPIRITS";
        case T::INVALID:
        default:                   return "INVALID";
    }
}

py::dict selectScreenInfo(const sts::GameContext &gc) {
    const auto &info = gc.info;
    py::dict d;
    d["context"] = std::string(selectScreenTypeStr(info.selectScreenType));
    d["pick_count"] = info.toSelectCount;
    d["have_selected"] = static_cast<int>(info.haveSelectedCards.size());
    py::list sel;
    for (const auto &sc : info.haveSelectedCards) {
        sel.append(py::make_tuple(
            sts::cardEnumStrings[static_cast<int>(sc.card.getId())],
            sc.card.getUpgraded()
        ));
    }
    d["selected"] = sel;
    return d;
}

// The COMBAT card-select sub-screen's semantics + progress (bc.cardSelectInfo),
// for the same obs fields while in combat (Armaments/Headbutt/Gamble/...).
//
// Two structurally different combat card-selects exist:
//   * SINGLE/GRID -- candidates use PICK_CARD ids; mandatory GRID prompts can
//     stage physical selections across actions before any pile is changed.
//   * MULTI  (Exhaust Many / Gamble)  -- the sim resolves the WHOLE screen with
//     one Action whose low 10 bits are a hand-index bitset (getSelectedIdxs() ->
//     chooseExhaustCards/chooseGambleCards). The thin layer therefore TOGGLES
//     hand indices across env steps and CONFIRMs once, building that bitset.
// `multi` lets the thin layer pick which machine to drive. For a MULTI screen we
// also expose `cards_in_hand` (the toggleable indices 0..n-1) and `pick_max`
// (the cap: Exhaust Many = pickCount limit; Gamble = the whole hand). pickCount
// is explicit for every selection task.
py::dict combatSelectInfo(const sts::BattleContext &bc) {
    const auto &csi = bc.cardSelectInfo;
    const auto task = csi.cardSelectTask;
    const bool multi = csi.isMultiSelection();
    py::dict d;
    d["context"] = std::string(
        sts::cardSelectTaskStrings[static_cast<int>(task)]);
    d["pick_count"] = csi.pickCount;
    d["can_pick_zero"] = csi.canPickZero;
    d["can_pick_any"] = csi.canPickAnyNumber;
    d["multi"] = multi;
    d["cards_in_hand"] = bc.cards.cardsInHand;
    d["generated_count"] = task == sts::CardSelectTask::DISCOVERY
        ? py::cast(csi.data0) : py::none();
    d["generated_free_for_turn"] = task == sts::CardSelectTask::DISCOVERY
        ? py::cast(csi.discoveryFreeForTurn) : py::none();
    py::list selected;
    for (const auto &card : sts::search::combatSelectedCards(bc))
        selected.append(py::make_tuple(sts::cardEnumStrings[static_cast<int>(card.id)], card.getUpgradeCount()));
    d["selected"] = selected;
    // pick_max: hand indices a MULTI screen may toggle. Exhaust Many caps at its
    // limit (pickCount); Gamble has no limit beyond the hand. SINGLE/GRID use
    // the explicit total number of mandatory picks.
    int pickMax = csi.pickCount;
    if (task == sts::CardSelectTask::EXHAUST_MANY) {
        pickMax = csi.pickCount;
    } else if (multi) {
        pickMax = bc.cards.cardsInHand;
    }
    d["pick_max"] = pickMax;
    // Public choices on generated-card screens, in the action's source order.
    // Never read this array off-screen: it can contain uninitialized ids.
    py::list generated;
    if (bc.inputState == sts::InputState::CARD_SELECT &&
        (task == sts::CardSelectTask::CODEX || task == sts::CardSelectTask::DISCOVERY)) {
        for (auto id : csi.cards) {
            generated.append(py::make_tuple(sts::cardEnumStrings[static_cast<int>(id)], 0));
        }
    }
    d["generated_cards"] = generated;
    const auto choices = sts::search::combatChoices(bc);
    const char *zones[] = {"none", "hand", "draw", "discard", "exhaust", "generated", "grid"};
    d["zone"] = zones[choices.zone];
    py::list candidates;
    for (const auto &choice : choices.cards) {
        py::dict item;
        item["native_index"] = choice.nativeIndex;
        item["skip"] = choice.skip;
        item["card"] = py::make_tuple(sts::cardEnumStrings[static_cast<int>(choice.id)],
                                     choice.upgrades, choice.cost);
        candidates.append(item);
    }
    d["candidates"] = candidates;
    return d;
}

py::list combatSelectionCardState(const sts::BattleContext &bc) {
    if (bc.inputState != sts::InputState::CARD_SELECT)
        throw std::invalid_argument("selection card state requires a live selection");
    const auto choices = sts::search::combatChoices(bc);
    py::list result;
    for (const auto &choice : choices.cards) {
        if (choice.skip) {
            result.append(py::none());
        } else {
            auto record = combatCardRecord(sts::search::combatChoiceCard(
                bc, choices.zone, choice.nativeIndex));
            // Generated options are templates, not assigned combat instances.
            if (choices.zone == 5) record["uid"] = py::none();
            result.append(record);
        }
    }
    return result;
}

py::list combatSelectedCardState(const sts::BattleContext &bc) {
    if (bc.inputState != sts::InputState::CARD_SELECT)
        throw std::invalid_argument("selected card state requires a live selection");
    py::list result;
    for (const auto &card : sts::search::combatSelectedCards(bc))
        result.append(combatCardRecord(card));
    return result;
}

void setGeneratedCombatSelectionCards(
    sts::BattleContext &bc, const std::vector<std::string> &names
) {
    if (bc.inputState != sts::InputState::CARD_SELECT ||
        (bc.cardSelectInfo.cardSelectTask != sts::CardSelectTask::CODEX &&
         bc.cardSelectInfo.cardSelectTask != sts::CardSelectTask::DISCOVERY)) {
        throw std::invalid_argument(
            "generated combat choices require a live CODEX or DISCOVERY screen");
    }
    if (names.size() != bc.cardSelectInfo.cards.size()) {
        throw std::invalid_argument("generated combat choices require exactly three cards");
    }
    auto cards = bc.cardSelectInfo.cards;
    for (std::size_t i = 0; i < names.size(); ++i) {
        cards[i] = cardIdFromEnum(names[i]);
        if (cards[i] == sts::CardId::INVALID)
            throw std::invalid_argument("unknown generated selection card: " + names[i]);
    }
    bc.cardSelectInfo.cards = cards;
}

std::uint32_t remapDrawSelection(const sts::BattleContext &sampled,
                                const sts::BattleContext &source,
                                std::uint32_t actionBits) {
    return sts::search::Action::remapDrawSelection(sampled, source, actionBits);
}

pybind11::dict permanentCardMisc(const BattleContext &bc) {
    // Master-deck identity, never hidden pile order. Temporary upgrades are not
    // permanent. Keep this aligned with BattleContext::updateCardsOnExit.
    pybind11::dict changes;
    const auto add = [&changes](const CardInstance &card) {
        if (card.getId() == CardId::RITUAL_DAGGER && card.uniqueId < Deck::MAX_SIZE)
            changes[pybind11::int_(card.uniqueId)] = card.specialData;
    };
    for (const auto &card : bc.cards.drawPile) add(card);
    for (const auto &card : bc.cards.discardPile) add(card);
    for (const auto &card : bc.cards.exhaustPile) add(card);
    for (int i = 0; i < bc.cards.cardsInHand; ++i) add(bc.cards.hand[i]);
    return changes;
}

std::vector<search::Action> completeRuleCombatActions(const BattleContext &bc) {
    auto out=legalRuleCombatActions(bc);
    if (bc.outcome==Outcome::UNDECIDED && bc.inputState==InputState::PLAYER_NORMAL) {
        for (int slot=0;slot<bc.potionCapacity;++slot) {
            const auto potion=bc.potions[slot];
            if (potion==Potion::INVALID || potion==Potion::EMPTY_POTION_SLOT) continue;
            const int targets=potionRequiresTarget(potion) ? bc.monsters.monsterCount:1;
            for (int target=0;target<targets;++target) {
                search::Action a(search::ActionType::POTION,slot,target);
                if (a.isValidAction(bc)) out.push_back(a);
            }
        }
    }
    std::vector<search::Action> unique;
    for (auto a:out) if (std::find(unique.begin(),unique.end(),a)==unique.end()) unique.push_back(a);
    return unique;
}

} // namespace
void bind_anchor_cache(pybind11::module_ &module);
PYBIND11_MODULE(slaythespire, m) {
    bind_anchor_cache(m);
    m.def("upgraded_pile_rows", [](const pybind11::list &battles) {
        pybind11::list rows;
        for (auto item : battles) {
            const auto &cards = item.cast<const BattleContext &>().cards;
            pybind11::list entries;
            auto append = [&](int zone, const auto &pile) {
                for (const auto &card : pile) {
                    const int upgrades = card.getUpgradeCount();
                    if (upgrades) {
                        const auto name = sts::cardEnumStrings[static_cast<int>(card.getId())];
                        entries.append(pybind11::make_tuple(zone, name, upgrades));
                    }
                }
            };
            append(0, cards.drawPile);
            append(1, cards.discardPile);
            append(2, cards.exhaustPile);
            rows.append(entries);
        }
        return rows;
    }, "Upgraded (pile, card, count) entries per battle in draw, discard, exhaust order");
    m.def("card_instance_traits", [](const std::string &name, int upgrades) {
        const auto id = cardIdFromEnum(name);
        if (id == CardId::INVALID || upgrades < 0 || upgrades > 32767 ||
            (id != CardId::SEARING_BLOW && upgrades > 1))
            throw std::invalid_argument("invalid card traits identity/upgrades");
        const CardInstance card(Card(id, upgrades));
        pybind11::dict out;
        out["base_cost"] = card.cost;
        out["exhausts"] = card.doesExhaust();
        out["ethereal"] = card.isEthereal();
        out["self_retain"] = card.hasSelfRetain();
        return out;
    }, "printed card-instance traits used to validate real snapshot representability; never a current-state fallback");
    m.def("boss_opening_route_version", []() { return 1; });
    m.def("get_seed_str", &SeedHelper::getString, "gets the integral representation of seed string used in the game ui");
    m.def("get_seed_long", &SeedHelper::getLong, "gets the seed string representation of an integral seed");
    m.def("nosl_compact_layout", []() {
        // Names are exported once so the Python adapter can build native-id
        // -> canonical-vocab LUTs without asking C++ to serialize each leaf.
        pybind11::dict out;
        pybind11::list player_status;
        for (int i = 1; i <= compact_leaf::kPlayerStatus; ++i) {
            player_status.append(playerStatusStrings[i]);
        }
        pybind11::list monster_status;
        for (int i = 0; i < compact_leaf::kMonsterStatus; ++i) {
            monster_status.append(sts::enemyStatusStrings[i]);
        }
        pybind11::list monsters;
        for (int i = 0; i < compact_leaf::kNativeMonsters; ++i) {
            monsters.append(sts::monsterIdStrings[i]);
        }
        pybind11::list moves;
        pybind11::list moveIntentCategories;
        for (int i = 0; i < compact_leaf::kNativeMoves; ++i) {
            moves.append(sts::monsterMoveStrings[i]);
            moveIntentCategories.append(
                compact_leaf::intentCategoryFromName(sts::monsterMoveStrings[i]));
        }
        pybind11::list potions;
        for (int i = 0; i < compact_leaf::kNativePotions; ++i) {
            potions.append(sts::potionNames[i]);
        }
        pybind11::list cards;
        for (int i = 0; i < compact_leaf::kCardIds; ++i) {
            cards.append(sts::cardEnumStrings[i]);
        }
        pybind11::list selectContexts;
        for (const char *name : sts::cardSelectTaskStrings) {
            selectContexts.append(name);
        }
        out["player_status_names"] = player_status;
        out["monster_status_names"] = monster_status;
        out["monster_names"] = monsters;
        out["move_names"] = moves;
        out["move_intent_categories"] = moveIntentCategories;
        out["potion_names"] = potions;
        out["card_names"] = cards;
        out["select_context_names"] = selectContexts;
        out["player_status_count"] = compact_leaf::kPlayerStatus;
        out["monster_status_count"] = compact_leaf::kMonsterStatus;
        out["card_count"] = compact_leaf::kCardIds;
        out["live_relic_names"] = pybind11::make_tuple("Centennial Puzzle", "Lizard Tail");
        out["version"] = 9;
        out["grid_selection_slots"] = compact_leaf::kGridPickSlots;
        out["player_scalar_fields"] = pybind11::make_tuple("hp", "max_hp", "block", "energy", "turn", "gold");
        // Transport v9 carries pending GRID choices in existing OBS20 selected
        // slots; it does not add model features or change policy dimensions.
        out["observation_version"] = 20;
        out["language_slots"] = compact_leaf::kLanguageSlots;
        out["candidate_capacity"] = 96;
        out["candidate_overflow_contract"] = "overflow-equivalent-v1";
        out["joint_policy_size"] = sts::search::kJointSize;
        out["autoregressive_policy_size"] = sts::search::kAutoregressiveSize;
        out["categorical_width"] = compact_leaf::kCatSize;
        out["scalar_width"] = compact_leaf::kFloatSize;
        return out;
    }, "return the versioned native NOSL compact-observation layout");
    m.def("java_relic_counter", [](const std::string &id, int value) {
        return sts::RelicInstance::fromJavaCounter(relicIdFromString(id), value);
    }, "translate a Java relic counter to native persistent data");

    pybind11::class_<GameContext> gameContext(m, "GameContext");
    gameContext.def(pybind11::init<CharacterClass, std::uint64_t, int>())
        .def("clone", &GameContext::clone,
             "copy complete run state with independent map and value-owned continuations")
        .def("fork_combat_for_search", &GameContext::forkCombatForSearch,
             pybind11::arg("worldline"),
             "sample hidden continuation independently, conditional on the observed combat")
        .def("pick_reward_card", &sts::py::pickRewardCard, "choose to obtain the card at the specified index in the card reward list")
        .def("skip_reward_cards", &sts::py::skipRewardCards, "choose to skip the card reward (increases max_hp by 2 with singing bowl)")
        .def("get_card_reward", &sts::py::getCardReward, "return the current card reward list")
        .def("choose_neow_option",
             [](GameContext &gc, int idx) { gc.chooseNeowOption(gc.info.neowRewards[idx]); },
             "apply the Neow reward option at the given index (0-3)")
        .def("get_neow_options", [](const GameContext &gc) {
            pybind11::list out;
            for (std::size_t idx = 0; idx < gc.info.neowRewards.size(); ++idx) {
                const auto &option = gc.info.neowRewards[idx];
                pybind11::dict item;
                item["index"] = idx;
                item["bonus_id"] = static_cast<int>(option.r);
                item["drawback_id"] = static_cast<int>(option.d);
                item["bonus"] = Neow::bonusStrings[static_cast<int>(option.r)];
                item["drawback"] = Neow::drawbackStrings[static_cast<int>(option.d)];
                out.append(item);
            }
            return out;
        }, "return the four generated Neow rewards and their drawbacks")
        .def("transition_to_map_node",
             [](GameContext &gc, int x) { gc.transitionToMapNode(x); },
             "advance to the map node at column x on the next row (enters that room)")
        .def("legal_map_options", &GameContext::getMapChoices,
             "next map columns, including charged Wing Boots choices; boss uses the current column")
        .def("_dbg_set_card_rng", [](GameContext &gc, int n) { gc.cardRng = sts::Random(gc.seed, n); })
        .def("_dbg_card_reward", [](GameContext &gc) {
            auto cr = gc.createCardReward(sts::Room::MONSTER);
            std::vector<std::pair<std::string,int>> out;
            for (auto &c : cr) out.emplace_back(sts::cardEnumStrings[(int)c.getId()], c.getUpgraded());
            return out;
        })
        .def_property_readonly("encounter", [](const GameContext &gc) { return gc.info.encounter; })
        .def_property_readonly("deck",
               [](const GameContext &gc) { return std::vector(gc.deck.cards.begin(), gc.deck.cards.end());},
               "returns a copy of the list of cards in the deck"
        )
        .def("obtain_card",
             [](GameContext &gc, Card card) { gc.deck.obtain(gc, card); },
             "add a card to the deck"
        )
        .def("remove_card",
            [](GameContext &gc, int idx) {
                if (idx < 0 || idx >= gc.deck.size()) {
                    std::cerr << "invalid remove deck remove idx" << std::endl;
                    return;
                }
                gc.deck.remove(gc, idx);
            },
             "remove a card at a idx in the deck"
        )
        .def_property_readonly("relics",
               [] (const GameContext &gc) { return std::vector(gc.relics.relics); },
               "returns a copy of the list of relics"
        )
        // ----- out-of-combat replay/diff (added for full-run replay) -----
        .def("deck_ids", &deckIds, "deck as [(sim_card_enum, upgrade_count), ...]")
        .def("relic_ids", &gcRelicIds, "relics as [stable_id_string, ...]")
        .def("relic_state", &gcRelics, "relics as [{id, counter}, ...]")
        .def("set_deck", &setDeck, "atomically create fresh cards from [(sim_card_enum, upgrades), ...]; clears old bottle slots")
        .def("set_deck_state", &setDeckState, "atomically restore complete native id/upgrades/misc/bottle records without on-obtain effects")
        .def("deck_state", &deckState, "export complete native master-deck id/upgrades/misc/bottle records in physical order")
        .def("set_relics", &setRelics, "replace with fresh unique relic IDs and initial counters, without replaying on-equip effects")
        .def("set_relic_state", &setRelicState, "atomically replace complete native [{id, counter}, ...] snapshots; never accepts Java sentinels")
        .def("set_potion_state", [](GameContext &gc, const std::vector<std::string> &names) {
            if (names.size() > static_cast<std::size_t>(gc.potionCapacity)) {
                throw std::invalid_argument("custom potions exceed potion capacity");
            }
            std::array<Potion, 5> replacement;
            replacement.fill(Potion::EMPTY_POTION_SLOT);
            int count = 0;
            for (std::size_t slot = 0; slot < names.size(); ++slot) {
                replacement[slot] = potionFromNameOrId(names[slot]);
                if (replacement[slot] != Potion::EMPTY_POTION_SLOT) ++count;
            }
            gc.potions = replacement;
            gc.potionCount = count;
        }, "replace held potion slots by simulator name or stable game id without advancing the run")
        .def_property("potion_capacity", [](const GameContext &gc) { return gc.potionCapacity; },
            [](GameContext &gc, int capacity) {
                if (capacity < 2 || capacity > static_cast<int>(gc.potions.size()))
                    throw std::invalid_argument("native potion capacity must be in 2..5");
                for (int slot = capacity; slot < gc.potionCapacity; ++slot)
                    if (gc.potions[slot] != Potion::EMPTY_POTION_SLOT)
                        throw std::invalid_argument("cannot shrink potion capacity over a held potion");
                gc.potionCapacity = capacity;
            })
        .def_property_readonly("screen_state_name",
               [](const GameContext &gc) { return std::string(pybind11::str(pybind11::cast(gc.screenState))); })
        .def_property_readonly("cur_event_name",
               [](const GameContext &gc) { return std::string(sts::eventIdStrings[static_cast<int>(gc.curEvent)]); })
        .def_property_readonly("burning_elite_x", [](const GameContext &gc) { return gc.map ? gc.map->burningEliteX : -1; })
        .def_property_readonly("burning_elite_y", [](const GameContext &gc) { return gc.map ? gc.map->burningEliteY : -1; })
        // decision dispatch (mirrors GameContext's own screen state machine)
        .def("choose_event_option", [](GameContext &gc, int i) { gc.chooseEventOption(i); })
        .def("choose_campfire_option", [](GameContext &gc, int i) { gc.chooseCampfireOption(i); })
        .def("legal_event_options", &legalEventOptions,
             "valid option indices for the current event (sim-authoritative, phase/relic aware)")
        .def("event_option_details", &eventOptionDetails,
             "public action-aligned details for event buttons with dynamic displayed candidates")
        .def("legal_campfire_options", &legalCampfireOptions,
             "valid campfire option indices (0=rest,1=smith,2=recall,3=lift,4=toke,5=dig,6=skip)")
        .def("choose_select_card_option", [](GameContext &gc, int i) { gc.chooseSelectCardScreenOption(i); })
        .def("choose_treasure_room", [](GameContext &gc, bool open) { gc.chooseTreasureRoomOption(open); })
        .def("choose_boss_relic", [](GameContext &gc, int i) { gc.chooseBossRelic(i); })
        .def("get_select_cards", &selectCards, "cards offered on the current CARD_SELECT/grid screen")
        .def("select_screen_info", &selectScreenInfo,
             "overworld card-select screen semantics+progress: {context (CardSelectScreenType "
             "name), pick_count, have_selected, selected:[card ids already picked this screen]}")
        // combat-reward screen
        .def("get_reward_info", &rewardInfo, "claimable items on the current REWARDS screen")
        .def("legal_reward_options", &legalRewardOptions,
             "authoritative REWARDS actions as (kind, reward_idx, item_idx); kind in "
             "{card,skip_card,gold,key,potion,relic,skip}")
        .def("claim_gold", [](GameContext &gc, int idx) {
            executeRewardClaim(gc, search::GameAction::RewardsActionType::GOLD, idx, "claim_gold");
        })
        .def("claim_relic", [](GameContext &gc, int idx) {
            executeRewardClaim(gc, search::GameAction::RewardsActionType::RELIC, idx, "claim_relic");
        })
        .def("claim_potion", [](GameContext &gc, int idx) {
            executeRewardClaim(gc, search::GameAction::RewardsActionType::POTION, idx, "claim_potion");
        })
        .def("claim_key", [](GameContext &gc) {
            executeRewardClaim(gc, search::GameAction::RewardsActionType::KEY, 0, "claim_key");
        })
        .def("discard_potion", [](GameContext &gc, int slot) {
            if (slot >= 0 && slot < gc.potionCapacity && gc.potions[slot] != sts::Potion::EMPTY_POTION_SLOT) {
                gc.potions[slot] = sts::Potion::EMPTY_POTION_SLOT;
                --gc.potionCount;
            }
        }, "discard the held potion in slot idx (0-based), out of combat")
        .def("drink_potion", [](GameContext &gc, int slot) { gc.drinkPotionAtIdx(slot); },
             pybind11::arg("idx"),
             "drink the held potion in slot idx (0-based) OUT OF COMBAT (Blood/Entropic "
             "Brew/Fruit Juice etc.); use BattleContext.drink_potion in combat")
        .def("legal_overworld_potions", &legalOverworldPotions,
             "authoritative legal out-of-combat potion DRINKS as [{slot, requires_target}]; "
             "requires_target is always false out of combat (no targets). sim-gated by "
             "GameAction::isValidPotionAction (only a few potions drink outside combat)")
        .def_property_readonly("overworld_potions", [](const GameContext &gc) {
            pybind11::list lst;
            for (int i = 0; i < gc.potionCapacity; ++i) lst.append(std::string(sts::getPotionName(gc.potions[i])));
            return lst;
        }, "held potion slots out of combat")
        .def("reward_proceed", [](GameContext &gc) {
            executeRewardClaim(gc, search::GameAction::RewardsActionType::SKIP, 0, "reward_proceed");
        })
        // shop
        .def("shop_buy_card", [](GameContext &gc, int idx) {
            executeShopPurchase(gc, search::GameAction::RewardsActionType::CARD, idx, "shop_buy_card");
        })
        .def("shop_buy_relic", [](GameContext &gc, int idx) {
            executeShopPurchase(gc, search::GameAction::RewardsActionType::RELIC, idx, "shop_buy_relic");
        })
        .def("shop_buy_potion", [](GameContext &gc, int idx) {
            executeShopPurchase(gc, search::GameAction::RewardsActionType::POTION, idx, "shop_buy_potion");
        })
        .def("shop_remove", [](GameContext &gc) {
            executeShopPurchase(gc, search::GameAction::RewardsActionType::CARD_REMOVE, 0, "shop_remove");
        })
        .def("shop_proceed", [](GameContext &gc) {
            executeShopPurchase(gc, search::GameAction::RewardsActionType::SKIP, 0, "shop_proceed");
        })
        .def("shop_contents", &shopContents,
             "the current shop shelf, positional: {cards:[{id,upgrades,price}x7], "
             "relics:[{id,price}x3], potions:[{id,price}x3], remove_cost}. price -1 == sold/empty")
        .def("legal_shop_options", &legalShopOptions,
             "authoritative legal shop actions as (kind, idx) pairs; kind in "
             "{card,relic,potion,remove,skip} (sim-gated by gold, sold-out, "
             "Sozu, and potion capacity)")
        // obs globals: character + ascension are construction-time, boss_relic_ids
        // are the 3 choices offered on a BOSS_RELIC_REWARDS screen (info.bossRelics).
        .def_property_readonly("character",
            [](const GameContext &gc) {
                switch (gc.cc) {
                    case CharacterClass::IRONCLAD: return "IRONCLAD";
                    case CharacterClass::SILENT:   return "SILENT";
                    case CharacterClass::DEFECT:   return "DEFECT";
                    case CharacterClass::WATCHER:  return "WATCHER";
                    default:                       return "INVALID";
                }
            }, "the player's character class as a stable enum-name string")
        .def_readwrite("ascension", &GameContext::ascension)
        .def_readwrite("skip_battles", &GameContext::skipBattles)
        .def("boss_relic_ids", [](const GameContext &gc) {
            pybind11::list out;
            for (int i = 0; i < 3; ++i)
                out.append(std::string(sts::relicIds[static_cast<int>(gc.info.bossRelics[i])]));
            return out;
        }, "the 3 boss relics offered on the current boss-relic screen, as stable ids")
        .def("__repr__", [](const GameContext &gc) {
            std::ostringstream oss;
            oss << "<" << gc << ">";
            return oss.str();
        }, "returns a string representation of the GameContext");

    gameContext.def_readwrite("outcome", &GameContext::outcome)
        .def_readwrite("act", &GameContext::act)
        .def_readwrite("floor_num", &GameContext::floorNum)
        .def_readwrite("screen_state", &GameContext::screenState)

        .def_readwrite("seed", &GameContext::seed)
        .def_readwrite("cur_map_node_x", &GameContext::curMapNodeX)
        .def_readwrite("cur_map_node_y", &GameContext::curMapNodeY)
        .def_readwrite("cur_room", &GameContext::curRoom)
//        .def_readwrite("cur_event", &GameContext::curEvent) // todo standardize event names
        .def_readwrite("boss", &GameContext::boss)
        .def_readwrite("second_boss", &GameContext::secondBoss)

        .def_readwrite("cur_hp", &GameContext::curHp)
        .def_readwrite("max_hp", &GameContext::maxHp)
        .def_readwrite("gold", &GameContext::gold)

        .def_readwrite("blue_key", &GameContext::blueKey)
        .def_readwrite("green_key", &GameContext::greenKey)
        .def_readwrite("red_key", &GameContext::redKey)

        .def_readwrite("card_rarity_factor", &GameContext::cardRarityFactor)
        .def_readwrite("potion_chance", &GameContext::potionChance)
        .def_readwrite("monster_chance", &GameContext::monsterChance)
        .def_readwrite("shop_chance", &GameContext::shopChance)
        .def_readwrite("treasure_chance", &GameContext::treasureChance)

        .def_readwrite("shop_remove_count", &GameContext::shopRemoveCount)
        .def_readwrite("speedrun_pace", &GameContext::speedrunPace)
        .def_readwrite("note_for_yourself_card", &GameContext::noteForYourselfCard);

    pybind11::class_<RelicInstance> relic(m, "Relic");
    relic.def_readwrite("id", &RelicInstance::id)
        .def_readwrite("data", &RelicInstance::data);

    pybind11::class_<Map> map(m, "SpireMap");
    map.def(pybind11::init<std::uint64_t, int,int,bool>());
    map.def("get_room_type", &sts::py::getRoomType);
    map.def("has_edge", &sts::py::hasEdge);
    map.def("get_nn_rep", &sts::py::getNNMapRepresentation);
    map.def("__repr__", [](const Map &m) {
        return m.toString(true);
    });

    pybind11::class_<Card> card(m, "Card");
    card.def(pybind11::init<CardId>())
        .def("__repr__", [](const Card &c) {
            std::string s("<slaythespire.Card ");
            s += c.getName();
            if (c.isUpgraded()) {
                s += '+';
                if (c.id == sts::CardId::SEARING_BLOW) {
                    s += std::to_string(c.getUpgraded());
                }
            }
            return s += ">";
        }, "returns a string representation of a Card")
        .def("upgrade", &Card::upgrade)
        .def_readwrite("misc", &Card::misc, "value internal to the simulator used for things like ritual dagger damage");

    card.def_property_readonly("id", &Card::getId)
        .def_property_readonly("upgraded", &Card::isUpgraded)
        .def_property_readonly("upgrade_count", &Card::getUpgraded)
        .def_property_readonly("innate", &Card::isInnate)
        .def_property_readonly("transformable", &Card::canTransform)
        .def_property_readonly("upgradable", &Card::canUpgrade)
        .def_property_readonly("is_strikeCard", &Card::isStrikeCard)
        .def_property_readonly("is_starter_strike_or_defend", &Card::isStarterStrikeOrDefend)
        .def_property_readonly("rarity", &Card::getRarity)
        .def_property_readonly("type", &Card::getType);

    pybind11::enum_<GameOutcome> gameOutcome(m, "GameOutcome");
    gameOutcome.value("UNDECIDED", GameOutcome::UNDECIDED)
        .value("PLAYER_VICTORY", GameOutcome::PLAYER_VICTORY)
        .value("PLAYER_LOSS", GameOutcome::PLAYER_LOSS);

    pybind11::enum_<ScreenState> screenState(m, "ScreenState");
    screenState.value("INVALID", ScreenState::INVALID)
        .value("EVENT_SCREEN", ScreenState::EVENT_SCREEN)
        .value("REWARDS", ScreenState::REWARDS)
        .value("BOSS_RELIC_REWARDS", ScreenState::BOSS_RELIC_REWARDS)
        .value("CARD_SELECT", ScreenState::CARD_SELECT)
        .value("MAP_SCREEN", ScreenState::MAP_SCREEN)
        .value("TREASURE_ROOM", ScreenState::TREASURE_ROOM)
        .value("REST_ROOM", ScreenState::REST_ROOM)
        .value("SHOP_ROOM", ScreenState::SHOP_ROOM)
        .value("BATTLE", ScreenState::BATTLE);

    pybind11::enum_<CharacterClass> characterClass(m, "CharacterClass");
    characterClass.value("IRONCLAD", CharacterClass::IRONCLAD)
            .value("SILENT", CharacterClass::SILENT)
            .value("DEFECT", CharacterClass::DEFECT)
            .value("WATCHER", CharacterClass::WATCHER)
            .value("INVALID", CharacterClass::INVALID);

    pybind11::enum_<Room> roomEnum(m, "Room");
    roomEnum.value("SHOP", Room::SHOP)
        .value("REST", Room::REST)
        .value("EVENT", Room::EVENT)
        .value("ELITE", Room::ELITE)
        .value("MONSTER", Room::MONSTER)
        .value("TREASURE", Room::TREASURE)
        .value("BOSS", Room::BOSS)
        .value("BOSS_TREASURE", Room::BOSS_TREASURE)
        .value("NONE", Room::NONE)
        .value("INVALID", Room::INVALID);

    pybind11::enum_<CardRarity>(m, "CardRarity")
        .value("COMMON", CardRarity::COMMON)
        .value("UNCOMMON", CardRarity::UNCOMMON)
        .value("RARE", CardRarity::RARE)
        .value("BASIC", CardRarity::BASIC)
        .value("SPECIAL", CardRarity::SPECIAL)
        .value("CURSE", CardRarity::CURSE)
        .value("INVALID", CardRarity::INVALID);

    pybind11::enum_<CardColor>(m, "CardColor")
        .value("RED", CardColor::RED)
        .value("GREEN", CardColor::GREEN)
        .value("PURPLE", CardColor::PURPLE)
        .value("COLORLESS", CardColor::COLORLESS)
        .value("CURSE", CardColor::CURSE)
        .value("INVALID", CardColor::INVALID);

    pybind11::enum_<CardType>(m, "CardType")
        .value("ATTACK", CardType::ATTACK)
        .value("SKILL", CardType::SKILL)
        .value("POWER", CardType::POWER)
        .value("CURSE", CardType::CURSE)
        .value("STATUS", CardType::STATUS)
        .value("INVALID", CardType::INVALID);

    pybind11::enum_<CardId>(m, "CardId")
        .value("INVALID", CardId::INVALID)
        .value("ACCURACY", CardId::ACCURACY)
        .value("ACROBATICS", CardId::ACROBATICS)
        .value("ADRENALINE", CardId::ADRENALINE)
        .value("AFTER_IMAGE", CardId::AFTER_IMAGE)
        .value("AGGREGATE", CardId::AGGREGATE)
        .value("ALCHEMIZE", CardId::ALCHEMIZE)
        .value("ALL_FOR_ONE", CardId::ALL_FOR_ONE)
        .value("ALL_OUT_ATTACK", CardId::ALL_OUT_ATTACK)
        .value("ALPHA", CardId::ALPHA)
        .value("AMPLIFY", CardId::AMPLIFY)
        .value("ANGER", CardId::ANGER)
        .value("APOTHEOSIS", CardId::APOTHEOSIS)
        .value("APPARITION", CardId::APPARITION)
        .value("ARMAMENTS", CardId::ARMAMENTS)
        .value("ASCENDERS_BANE", CardId::ASCENDERS_BANE)
        .value("AUTO_SHIELDS", CardId::AUTO_SHIELDS)
        .value("A_THOUSAND_CUTS", CardId::A_THOUSAND_CUTS)
        .value("BACKFLIP", CardId::BACKFLIP)
        .value("BACKSTAB", CardId::BACKSTAB)
        .value("BALL_LIGHTNING", CardId::BALL_LIGHTNING)
        .value("BANDAGE_UP", CardId::BANDAGE_UP)
        .value("BANE", CardId::BANE)
        .value("BARRAGE", CardId::BARRAGE)
        .value("BARRICADE", CardId::BARRICADE)
        .value("BASH", CardId::BASH)
        .value("BATTLE_HYMN", CardId::BATTLE_HYMN)
        .value("BATTLE_TRANCE", CardId::BATTLE_TRANCE)
        .value("BEAM_CELL", CardId::BEAM_CELL)
        .value("BECOME_ALMIGHTY", CardId::BECOME_ALMIGHTY)
        .value("BERSERK", CardId::BERSERK)
        .value("BETA", CardId::BETA)
        .value("BIASED_COGNITION", CardId::BIASED_COGNITION)
        .value("BITE", CardId::BITE)
        .value("BLADE_DANCE", CardId::BLADE_DANCE)
        .value("BLASPHEMY", CardId::BLASPHEMY)
        .value("BLIND", CardId::BLIND)
        .value("BLIZZARD", CardId::BLIZZARD)
        .value("BLOODLETTING", CardId::BLOODLETTING)
        .value("BLOOD_FOR_BLOOD", CardId::BLOOD_FOR_BLOOD)
        .value("BLUDGEON", CardId::BLUDGEON)
        .value("BLUR", CardId::BLUR)
        .value("BODY_SLAM", CardId::BODY_SLAM)
        .value("BOOT_SEQUENCE", CardId::BOOT_SEQUENCE)
        .value("BOUNCING_FLASK", CardId::BOUNCING_FLASK)
        .value("BOWLING_BASH", CardId::BOWLING_BASH)
        .value("BRILLIANCE", CardId::BRILLIANCE)
        .value("BRUTALITY", CardId::BRUTALITY)
        .value("BUFFER", CardId::BUFFER)
        .value("BULLET_TIME", CardId::BULLET_TIME)
        .value("BULLSEYE", CardId::BULLSEYE)
        .value("BURN", CardId::BURN)
        .value("BURNING_PACT", CardId::BURNING_PACT)
        .value("BURST", CardId::BURST)
        .value("CALCULATED_GAMBLE", CardId::CALCULATED_GAMBLE)
        .value("CALTROPS", CardId::CALTROPS)
        .value("CAPACITOR", CardId::CAPACITOR)
        .value("CARNAGE", CardId::CARNAGE)
        .value("CARVE_REALITY", CardId::CARVE_REALITY)
        .value("CATALYST", CardId::CATALYST)
        .value("CHAOS", CardId::CHAOS)
        .value("CHARGE_BATTERY", CardId::CHARGE_BATTERY)
        .value("CHILL", CardId::CHILL)
        .value("CHOKE", CardId::CHOKE)
        .value("CHRYSALIS", CardId::CHRYSALIS)
        .value("CLASH", CardId::CLASH)
        .value("CLAW", CardId::CLAW)
        .value("CLEAVE", CardId::CLEAVE)
        .value("CLOAK_AND_DAGGER", CardId::CLOAK_AND_DAGGER)
        .value("CLOTHESLINE", CardId::CLOTHESLINE)
        .value("CLUMSY", CardId::CLUMSY)
        .value("COLD_SNAP", CardId::COLD_SNAP)
        .value("COLLECT", CardId::COLLECT)
        .value("COMBUST", CardId::COMBUST)
        .value("COMPILE_DRIVER", CardId::COMPILE_DRIVER)
        .value("CONCENTRATE", CardId::CONCENTRATE)
        .value("CONCLUDE", CardId::CONCLUDE)
        .value("CONJURE_BLADE", CardId::CONJURE_BLADE)
        .value("CONSECRATE", CardId::CONSECRATE)
        .value("CONSUME", CardId::CONSUME)
        .value("COOLHEADED", CardId::COOLHEADED)
        .value("CORE_SURGE", CardId::CORE_SURGE)
        .value("CORPSE_EXPLOSION", CardId::CORPSE_EXPLOSION)
        .value("CORRUPTION", CardId::CORRUPTION)
        .value("CREATIVE_AI", CardId::CREATIVE_AI)
        .value("CRESCENDO", CardId::CRESCENDO)
        .value("CRIPPLING_CLOUD", CardId::CRIPPLING_CLOUD)
        .value("CRUSH_JOINTS", CardId::CRUSH_JOINTS)
        .value("CURSE_OF_THE_BELL", CardId::CURSE_OF_THE_BELL)
        .value("CUT_THROUGH_FATE", CardId::CUT_THROUGH_FATE)
        .value("DAGGER_SPRAY", CardId::DAGGER_SPRAY)
        .value("DAGGER_THROW", CardId::DAGGER_THROW)
        .value("DARKNESS", CardId::DARKNESS)
        .value("DARK_EMBRACE", CardId::DARK_EMBRACE)
        .value("DARK_SHACKLES", CardId::DARK_SHACKLES)
        .value("DASH", CardId::DASH)
        .value("DAZED", CardId::DAZED)
        .value("DEADLY_POISON", CardId::DEADLY_POISON)
        .value("DECAY", CardId::DECAY)
        .value("DECEIVE_REALITY", CardId::DECEIVE_REALITY)
        .value("DEEP_BREATH", CardId::DEEP_BREATH)
        .value("DEFEND_BLUE", CardId::DEFEND_BLUE)
        .value("DEFEND_GREEN", CardId::DEFEND_GREEN)
        .value("DEFEND_PURPLE", CardId::DEFEND_PURPLE)
        .value("DEFEND_RED", CardId::DEFEND_RED)
        .value("DEFLECT", CardId::DEFLECT)
        .value("DEFRAGMENT", CardId::DEFRAGMENT)
        .value("DEMON_FORM", CardId::DEMON_FORM)
        .value("DEUS_EX_MACHINA", CardId::DEUS_EX_MACHINA)
        .value("DEVA_FORM", CardId::DEVA_FORM)
        .value("DEVOTION", CardId::DEVOTION)
        .value("DIE_DIE_DIE", CardId::DIE_DIE_DIE)
        .value("DISARM", CardId::DISARM)
        .value("DISCOVERY", CardId::DISCOVERY)
        .value("DISTRACTION", CardId::DISTRACTION)
        .value("DODGE_AND_ROLL", CardId::DODGE_AND_ROLL)
        .value("DOOM_AND_GLOOM", CardId::DOOM_AND_GLOOM)
        .value("DOPPELGANGER", CardId::DOPPELGANGER)
        .value("DOUBLE_ENERGY", CardId::DOUBLE_ENERGY)
        .value("DOUBLE_TAP", CardId::DOUBLE_TAP)
        .value("DOUBT", CardId::DOUBT)
        .value("DRAMATIC_ENTRANCE", CardId::DRAMATIC_ENTRANCE)
        .value("DROPKICK", CardId::DROPKICK)
        .value("DUALCAST", CardId::DUALCAST)
        .value("DUAL_WIELD", CardId::DUAL_WIELD)
        .value("ECHO_FORM", CardId::ECHO_FORM)
        .value("ELECTRODYNAMICS", CardId::ELECTRODYNAMICS)
        .value("EMPTY_BODY", CardId::EMPTY_BODY)
        .value("EMPTY_FIST", CardId::EMPTY_FIST)
        .value("EMPTY_MIND", CardId::EMPTY_MIND)
        .value("ENDLESS_AGONY", CardId::ENDLESS_AGONY)
        .value("ENLIGHTENMENT", CardId::ENLIGHTENMENT)
        .value("ENTRENCH", CardId::ENTRENCH)
        .value("ENVENOM", CardId::ENVENOM)
        .value("EQUILIBRIUM", CardId::EQUILIBRIUM)
        .value("ERUPTION", CardId::ERUPTION)
        .value("ESCAPE_PLAN", CardId::ESCAPE_PLAN)
        .value("ESTABLISHMENT", CardId::ESTABLISHMENT)
        .value("EVALUATE", CardId::EVALUATE)
        .value("EVISCERATE", CardId::EVISCERATE)
        .value("EVOLVE", CardId::EVOLVE)
        .value("EXHUME", CardId::EXHUME)
        .value("EXPERTISE", CardId::EXPERTISE)
        .value("EXPUNGER", CardId::EXPUNGER)
        .value("FAME_AND_FORTUNE", CardId::FAME_AND_FORTUNE)
        .value("FASTING", CardId::FASTING)
        .value("FEAR_NO_EVIL", CardId::FEAR_NO_EVIL)
        .value("FEED", CardId::FEED)
        .value("FEEL_NO_PAIN", CardId::FEEL_NO_PAIN)
        .value("FIEND_FIRE", CardId::FIEND_FIRE)
        .value("FINESSE", CardId::FINESSE)
        .value("FINISHER", CardId::FINISHER)
        .value("FIRE_BREATHING", CardId::FIRE_BREATHING)
        .value("FISSION", CardId::FISSION)
        .value("FLAME_BARRIER", CardId::FLAME_BARRIER)
        .value("FLASH_OF_STEEL", CardId::FLASH_OF_STEEL)
        .value("FLECHETTES", CardId::FLECHETTES)
        .value("FLEX", CardId::FLEX)
        .value("FLURRY_OF_BLOWS", CardId::FLURRY_OF_BLOWS)
        .value("FLYING_KNEE", CardId::FLYING_KNEE)
        .value("FLYING_SLEEVES", CardId::FLYING_SLEEVES)
        .value("FOLLOW_UP", CardId::FOLLOW_UP)
        .value("FOOTWORK", CardId::FOOTWORK)
        .value("FORCE_FIELD", CardId::FORCE_FIELD)
        .value("FOREIGN_INFLUENCE", CardId::FOREIGN_INFLUENCE)
        .value("FORESIGHT", CardId::FORESIGHT)
        .value("FORETHOUGHT", CardId::FORETHOUGHT)
        .value("FTL", CardId::FTL)
        .value("FUSION", CardId::FUSION)
        .value("GENETIC_ALGORITHM", CardId::GENETIC_ALGORITHM)
        .value("GHOSTLY_ARMOR", CardId::GHOSTLY_ARMOR)
        .value("GLACIER", CardId::GLACIER)
        .value("GLASS_KNIFE", CardId::GLASS_KNIFE)
        .value("GOOD_INSTINCTS", CardId::GOOD_INSTINCTS)
        .value("GO_FOR_THE_EYES", CardId::GO_FOR_THE_EYES)
        .value("GRAND_FINALE", CardId::GRAND_FINALE)
        .value("HALT", CardId::HALT)
        .value("HAND_OF_GREED", CardId::HAND_OF_GREED)
        .value("HAVOC", CardId::HAVOC)
        .value("HEADBUTT", CardId::HEADBUTT)
        .value("HEATSINKS", CardId::HEATSINKS)
        .value("HEAVY_BLADE", CardId::HEAVY_BLADE)
        .value("HEEL_HOOK", CardId::HEEL_HOOK)
        .value("HELLO_WORLD", CardId::HELLO_WORLD)
        .value("HEMOKINESIS", CardId::HEMOKINESIS)
        .value("HOLOGRAM", CardId::HOLOGRAM)
        .value("HYPERBEAM", CardId::HYPERBEAM)
        .value("IMMOLATE", CardId::IMMOLATE)
        .value("IMPATIENCE", CardId::IMPATIENCE)
        .value("IMPERVIOUS", CardId::IMPERVIOUS)
        .value("INDIGNATION", CardId::INDIGNATION)
        .value("INFERNAL_BLADE", CardId::INFERNAL_BLADE)
        .value("INFINITE_BLADES", CardId::INFINITE_BLADES)
        .value("INFLAME", CardId::INFLAME)
        .value("INJURY", CardId::INJURY)
        .value("INNER_PEACE", CardId::INNER_PEACE)
        .value("INSIGHT", CardId::INSIGHT)
        .value("INTIMIDATE", CardId::INTIMIDATE)
        .value("IRON_WAVE", CardId::IRON_WAVE)
        .value("JAX", CardId::JAX)
        .value("JACK_OF_ALL_TRADES", CardId::JACK_OF_ALL_TRADES)
        .value("JUDGMENT", CardId::JUDGMENT)
        .value("JUGGERNAUT", CardId::JUGGERNAUT)
        .value("JUST_LUCKY", CardId::JUST_LUCKY)
        .value("LEAP", CardId::LEAP)
        .value("LEG_SWEEP", CardId::LEG_SWEEP)
        .value("LESSON_LEARNED", CardId::LESSON_LEARNED)
        .value("LIKE_WATER", CardId::LIKE_WATER)
        .value("LIMIT_BREAK", CardId::LIMIT_BREAK)
        .value("LIVE_FOREVER", CardId::LIVE_FOREVER)
        .value("LOOP", CardId::LOOP)
        .value("MACHINE_LEARNING", CardId::MACHINE_LEARNING)
        .value("MADNESS", CardId::MADNESS)
        .value("MAGNETISM", CardId::MAGNETISM)
        .value("MALAISE", CardId::MALAISE)
        .value("MASTERFUL_STAB", CardId::MASTERFUL_STAB)
        .value("MASTER_OF_STRATEGY", CardId::MASTER_OF_STRATEGY)
        .value("MASTER_REALITY", CardId::MASTER_REALITY)
        .value("MAYHEM", CardId::MAYHEM)
        .value("MEDITATE", CardId::MEDITATE)
        .value("MELTER", CardId::MELTER)
        .value("MENTAL_FORTRESS", CardId::MENTAL_FORTRESS)
        .value("METALLICIZE", CardId::METALLICIZE)
        .value("METAMORPHOSIS", CardId::METAMORPHOSIS)
        .value("METEOR_STRIKE", CardId::METEOR_STRIKE)
        .value("MIND_BLAST", CardId::MIND_BLAST)
        .value("MIRACLE", CardId::MIRACLE)
        .value("MULTI_CAST", CardId::MULTI_CAST)
        .value("NECRONOMICURSE", CardId::NECRONOMICURSE)
        .value("NEUTRALIZE", CardId::NEUTRALIZE)
        .value("NIGHTMARE", CardId::NIGHTMARE)
        .value("NIRVANA", CardId::NIRVANA)
        .value("NORMALITY", CardId::NORMALITY)
        .value("NOXIOUS_FUMES", CardId::NOXIOUS_FUMES)
        .value("OFFERING", CardId::OFFERING)
        .value("OMEGA", CardId::OMEGA)
        .value("OMNISCIENCE", CardId::OMNISCIENCE)
        .value("OUTMANEUVER", CardId::OUTMANEUVER)
        .value("OVERCLOCK", CardId::OVERCLOCK)
        .value("PAIN", CardId::PAIN)
        .value("PANACEA", CardId::PANACEA)
        .value("PANACHE", CardId::PANACHE)
        .value("PANIC_BUTTON", CardId::PANIC_BUTTON)
        .value("PARASITE", CardId::PARASITE)
        .value("PERFECTED_STRIKE", CardId::PERFECTED_STRIKE)
        .value("PERSEVERANCE", CardId::PERSEVERANCE)
        .value("PHANTASMAL_KILLER", CardId::PHANTASMAL_KILLER)
        .value("PIERCING_WAIL", CardId::PIERCING_WAIL)
        .value("POISONED_STAB", CardId::POISONED_STAB)
        .value("POMMEL_STRIKE", CardId::POMMEL_STRIKE)
        .value("POWER_THROUGH", CardId::POWER_THROUGH)
        .value("PRAY", CardId::PRAY)
        .value("PREDATOR", CardId::PREDATOR)
        .value("PREPARED", CardId::PREPARED)
        .value("PRESSURE_POINTS", CardId::PRESSURE_POINTS)
        .value("PRIDE", CardId::PRIDE)
        .value("PROSTRATE", CardId::PROSTRATE)
        .value("PROTECT", CardId::PROTECT)
        .value("PUMMEL", CardId::PUMMEL)
        .value("PURITY", CardId::PURITY)
        .value("QUICK_SLASH", CardId::QUICK_SLASH)
        .value("RAGE", CardId::RAGE)
        .value("RAGNAROK", CardId::RAGNAROK)
        .value("RAINBOW", CardId::RAINBOW)
        .value("RAMPAGE", CardId::RAMPAGE)
        .value("REACH_HEAVEN", CardId::REACH_HEAVEN)
        .value("REAPER", CardId::REAPER)
        .value("REBOOT", CardId::REBOOT)
        .value("REBOUND", CardId::REBOUND)
        .value("RECKLESS_CHARGE", CardId::RECKLESS_CHARGE)
        .value("RECURSION", CardId::RECURSION)
        .value("RECYCLE", CardId::RECYCLE)
        .value("REFLEX", CardId::REFLEX)
        .value("REGRET", CardId::REGRET)
        .value("REINFORCED_BODY", CardId::REINFORCED_BODY)
        .value("REPROGRAM", CardId::REPROGRAM)
        .value("RIDDLE_WITH_HOLES", CardId::RIDDLE_WITH_HOLES)
        .value("RIP_AND_TEAR", CardId::RIP_AND_TEAR)
        .value("RITUAL_DAGGER", CardId::RITUAL_DAGGER)
        .value("RUPTURE", CardId::RUPTURE)
        .value("RUSHDOWN", CardId::RUSHDOWN)
        .value("SADISTIC_NATURE", CardId::SADISTIC_NATURE)
        .value("SAFETY", CardId::SAFETY)
        .value("SANCTITY", CardId::SANCTITY)
        .value("SANDS_OF_TIME", CardId::SANDS_OF_TIME)
        .value("SASH_WHIP", CardId::SASH_WHIP)
        .value("SCRAPE", CardId::SCRAPE)
        .value("SCRAWL", CardId::SCRAWL)
        .value("SEARING_BLOW", CardId::SEARING_BLOW)
        .value("SECOND_WIND", CardId::SECOND_WIND)
        .value("SECRET_TECHNIQUE", CardId::SECRET_TECHNIQUE)
        .value("SECRET_WEAPON", CardId::SECRET_WEAPON)
        .value("SEEING_RED", CardId::SEEING_RED)
        .value("SEEK", CardId::SEEK)
        .value("SELF_REPAIR", CardId::SELF_REPAIR)
        .value("SENTINEL", CardId::SENTINEL)
        .value("SETUP", CardId::SETUP)
        .value("SEVER_SOUL", CardId::SEVER_SOUL)
        .value("SHAME", CardId::SHAME)
        .value("SHIV", CardId::SHIV)
        .value("SHOCKWAVE", CardId::SHOCKWAVE)
        .value("SHRUG_IT_OFF", CardId::SHRUG_IT_OFF)
        .value("SIGNATURE_MOVE", CardId::SIGNATURE_MOVE)
        .value("SIMMERING_FURY", CardId::SIMMERING_FURY)
        .value("SKEWER", CardId::SKEWER)
        .value("SKIM", CardId::SKIM)
        .value("SLICE", CardId::SLICE)
        .value("SLIMED", CardId::SLIMED)
        .value("SMITE", CardId::SMITE)
        .value("SNEAKY_STRIKE", CardId::SNEAKY_STRIKE)
        .value("SPIRIT_SHIELD", CardId::SPIRIT_SHIELD)
        .value("SPOT_WEAKNESS", CardId::SPOT_WEAKNESS)
        .value("STACK", CardId::STACK)
        .value("STATIC_DISCHARGE", CardId::STATIC_DISCHARGE)
        .value("STEAM_BARRIER", CardId::STEAM_BARRIER)
        .value("STORM", CardId::STORM)
        .value("STORM_OF_STEEL", CardId::STORM_OF_STEEL)
        .value("STREAMLINE", CardId::STREAMLINE)
        .value("STRIKE_BLUE", CardId::STRIKE_BLUE)
        .value("STRIKE_GREEN", CardId::STRIKE_GREEN)
        .value("STRIKE_PURPLE", CardId::STRIKE_PURPLE)
        .value("STRIKE_RED", CardId::STRIKE_RED)
        .value("STUDY", CardId::STUDY)
        .value("SUCKER_PUNCH", CardId::SUCKER_PUNCH)
        .value("SUNDER", CardId::SUNDER)
        .value("SURVIVOR", CardId::SURVIVOR)
        .value("SWEEPING_BEAM", CardId::SWEEPING_BEAM)
        .value("SWIFT_STRIKE", CardId::SWIFT_STRIKE)
        .value("SWIVEL", CardId::SWIVEL)
        .value("SWORD_BOOMERANG", CardId::SWORD_BOOMERANG)
        .value("TACTICIAN", CardId::TACTICIAN)
        .value("TALK_TO_THE_HAND", CardId::TALK_TO_THE_HAND)
        .value("TANTRUM", CardId::TANTRUM)
        .value("TEMPEST", CardId::TEMPEST)
        .value("TERROR", CardId::TERROR)
        .value("THE_BOMB", CardId::THE_BOMB)
        .value("THINKING_AHEAD", CardId::THINKING_AHEAD)
        .value("THIRD_EYE", CardId::THIRD_EYE)
        .value("THROUGH_VIOLENCE", CardId::THROUGH_VIOLENCE)
        .value("THUNDERCLAP", CardId::THUNDERCLAP)
        .value("THUNDER_STRIKE", CardId::THUNDER_STRIKE)
        .value("TOOLS_OF_THE_TRADE", CardId::TOOLS_OF_THE_TRADE)
        .value("TRANQUILITY", CardId::TRANQUILITY)
        .value("TRANSMUTATION", CardId::TRANSMUTATION)
        .value("TRIP", CardId::TRIP)
        .value("TRUE_GRIT", CardId::TRUE_GRIT)
        .value("TURBO", CardId::TURBO)
        .value("TWIN_STRIKE", CardId::TWIN_STRIKE)
        .value("UNLOAD", CardId::UNLOAD)
        .value("UPPERCUT", CardId::UPPERCUT)
        .value("VAULT", CardId::VAULT)
        .value("VIGILANCE", CardId::VIGILANCE)
        .value("VIOLENCE", CardId::VIOLENCE)
        .value("VOID", CardId::VOID)
        .value("WALLOP", CardId::WALLOP)
        .value("WARCRY", CardId::WARCRY)
        .value("WAVE_OF_THE_HAND", CardId::WAVE_OF_THE_HAND)
        .value("WEAVE", CardId::WEAVE)
        .value("WELL_LAID_PLANS", CardId::WELL_LAID_PLANS)
        .value("WHEEL_KICK", CardId::WHEEL_KICK)
        .value("WHIRLWIND", CardId::WHIRLWIND)
        .value("WHITE_NOISE", CardId::WHITE_NOISE)
        .value("WILD_STRIKE", CardId::WILD_STRIKE)
        .value("WINDMILL_STRIKE", CardId::WINDMILL_STRIKE)
        .value("WISH", CardId::WISH)
        .value("WORSHIP", CardId::WORSHIP)
        .value("WOUND", CardId::WOUND)
        .value("WRAITH_FORM", CardId::WRAITH_FORM)
        .value("WREATH_OF_FLAME", CardId::WREATH_OF_FLAME)
        .value("WRITHE", CardId::WRITHE)
        .value("ZAP", CardId::ZAP);

    pybind11::enum_<MonsterEncounter> meEnum(m, "MonsterEncounter");
    meEnum.value("INVALID", ME::INVALID)
        .value("CULTIST", ME::CULTIST)
        .value("JAW_WORM", ME::JAW_WORM)
        .value("TWO_LOUSE", ME::TWO_LOUSE)
        .value("SMALL_SLIMES", ME::SMALL_SLIMES)
        .value("BLUE_SLAVER", ME::BLUE_SLAVER)
        .value("GREMLIN_GANG", ME::GREMLIN_GANG)
        .value("LOOTER", ME::LOOTER)
        .value("LARGE_SLIME", ME::LARGE_SLIME)
        .value("LOTS_OF_SLIMES", ME::LOTS_OF_SLIMES)
        .value("EXORDIUM_THUGS", ME::EXORDIUM_THUGS)
        .value("EXORDIUM_WILDLIFE", ME::EXORDIUM_WILDLIFE)
        .value("RED_SLAVER", ME::RED_SLAVER)
        .value("THREE_LOUSE", ME::THREE_LOUSE)
        .value("TWO_FUNGI_BEASTS", ME::TWO_FUNGI_BEASTS)
        .value("GREMLIN_NOB", ME::GREMLIN_NOB)
        .value("LAGAVULIN", ME::LAGAVULIN)
        .value("THREE_SENTRIES", ME::THREE_SENTRIES)
        .value("SLIME_BOSS", ME::SLIME_BOSS)
        .value("THE_GUARDIAN", ME::THE_GUARDIAN)
        .value("HEXAGHOST", ME::HEXAGHOST)
        .value("SPHERIC_GUARDIAN", ME::SPHERIC_GUARDIAN)
        .value("CHOSEN", ME::CHOSEN)
        .value("SHELL_PARASITE", ME::SHELL_PARASITE)
        .value("THREE_BYRDS", ME::THREE_BYRDS)
        .value("TWO_THIEVES", ME::TWO_THIEVES)
        .value("CHOSEN_AND_BYRDS", ME::CHOSEN_AND_BYRDS)
        .value("SENTRY_AND_SPHERE", ME::SENTRY_AND_SPHERE)
        .value("SNAKE_PLANT", ME::SNAKE_PLANT)
        .value("SNECKO", ME::SNECKO)
        .value("CENTURION_AND_HEALER", ME::CENTURION_AND_HEALER)
        .value("CULTIST_AND_CHOSEN", ME::CULTIST_AND_CHOSEN)
        .value("THREE_CULTIST", ME::THREE_CULTIST)
        .value("SHELLED_PARASITE_AND_FUNGI", ME::SHELLED_PARASITE_AND_FUNGI)
        .value("GREMLIN_LEADER", ME::GREMLIN_LEADER)
        .value("SLAVERS", ME::SLAVERS)
        .value("BOOK_OF_STABBING", ME::BOOK_OF_STABBING)
        .value("AUTOMATON", ME::AUTOMATON)
        .value("COLLECTOR", ME::COLLECTOR)
        .value("CHAMP", ME::CHAMP)
        .value("THREE_DARKLINGS", ME::THREE_DARKLINGS)
        .value("ORB_WALKER", ME::ORB_WALKER)
        .value("THREE_SHAPES", ME::THREE_SHAPES)
        .value("SPIRE_GROWTH", ME::SPIRE_GROWTH)
        .value("TRANSIENT", ME::TRANSIENT)
        .value("FOUR_SHAPES", ME::FOUR_SHAPES)
        .value("MAW", ME::MAW)
        .value("SPHERE_AND_TWO_SHAPES", ME::SPHERE_AND_TWO_SHAPES)
        .value("JAW_WORM_HORDE", ME::JAW_WORM_HORDE)
        .value("WRITHING_MASS", ME::WRITHING_MASS)
        .value("GIANT_HEAD", ME::GIANT_HEAD)
        .value("NEMESIS", ME::NEMESIS)
        .value("REPTOMANCER", ME::REPTOMANCER)
        .value("AWAKENED_ONE", ME::AWAKENED_ONE)
        .value("TIME_EATER", ME::TIME_EATER)
        .value("DONU_AND_DECA", ME::DONU_AND_DECA)
        .value("SHIELD_AND_SPEAR", ME::SHIELD_AND_SPEAR)
        .value("THE_HEART", ME::THE_HEART)
        .value("LAGAVULIN_EVENT", ME::LAGAVULIN_EVENT)
        .value("COLOSSEUM_EVENT_SLAVERS", ME::COLOSSEUM_EVENT_SLAVERS)
        .value("COLOSSEUM_EVENT_NOBS", ME::COLOSSEUM_EVENT_NOBS)
        .value("MASKED_BANDITS_EVENT", ME::MASKED_BANDITS_EVENT)
        .value("MUSHROOMS_EVENT", ME::MUSHROOMS_EVENT)
        .value("MYSTERIOUS_SPHERE_EVENT", ME::MYSTERIOUS_SPHERE_EVENT);

    pybind11::enum_<RelicId> relicEnum(m, "RelicId");
    relicEnum.value("AKABEKO", RelicId::AKABEKO)
        .value("ART_OF_WAR", RelicId::ART_OF_WAR)
        .value("BIRD_FACED_URN", RelicId::BIRD_FACED_URN)
        .value("BLOODY_IDOL", RelicId::BLOODY_IDOL)
        .value("BLUE_CANDLE", RelicId::BLUE_CANDLE)
        .value("BRIMSTONE", RelicId::BRIMSTONE)
        .value("CALIPERS", RelicId::CALIPERS)
        .value("CAPTAINS_WHEEL", RelicId::CAPTAINS_WHEEL)
        .value("CENTENNIAL_PUZZLE", RelicId::CENTENNIAL_PUZZLE)
        .value("CERAMIC_FISH", RelicId::CERAMIC_FISH)
        .value("CHAMPION_BELT", RelicId::CHAMPION_BELT)
        .value("CHARONS_ASHES", RelicId::CHARONS_ASHES)
        .value("CHEMICAL_X", RelicId::CHEMICAL_X)
        .value("CLOAK_CLASP", RelicId::CLOAK_CLASP)
        .value("DARKSTONE_PERIAPT", RelicId::DARKSTONE_PERIAPT)
        .value("DEAD_BRANCH", RelicId::DEAD_BRANCH)
        .value("DUALITY", RelicId::DUALITY)
        .value("ECTOPLASM", RelicId::ECTOPLASM)
        .value("EMOTION_CHIP", RelicId::EMOTION_CHIP)
        .value("FROZEN_CORE", RelicId::FROZEN_CORE)
        .value("FROZEN_EYE", RelicId::FROZEN_EYE)
        .value("GAMBLING_CHIP", RelicId::GAMBLING_CHIP)
        .value("GINGER", RelicId::GINGER)
        .value("GOLDEN_EYE", RelicId::GOLDEN_EYE)
        .value("GREMLIN_HORN", RelicId::GREMLIN_HORN)
        .value("HAND_DRILL", RelicId::HAND_DRILL)
        .value("HAPPY_FLOWER", RelicId::HAPPY_FLOWER)
        .value("HORN_CLEAT", RelicId::HORN_CLEAT)
        .value("HOVERING_KITE", RelicId::HOVERING_KITE)
        .value("ICE_CREAM", RelicId::ICE_CREAM)
        .value("INCENSE_BURNER", RelicId::INCENSE_BURNER)
        .value("INK_BOTTLE", RelicId::INK_BOTTLE)
        .value("INSERTER", RelicId::INSERTER)
        .value("KUNAI", RelicId::KUNAI)
        .value("LETTER_OPENER", RelicId::LETTER_OPENER)
        .value("LIZARD_TAIL", RelicId::LIZARD_TAIL)
        .value("MAGIC_FLOWER", RelicId::MAGIC_FLOWER)
        .value("MARK_OF_THE_BLOOM", RelicId::MARK_OF_THE_BLOOM)
        .value("MEDICAL_KIT", RelicId::MEDICAL_KIT)
        .value("MELANGE", RelicId::MELANGE)
        .value("MERCURY_HOURGLASS", RelicId::MERCURY_HOURGLASS)
        .value("MUMMIFIED_HAND", RelicId::MUMMIFIED_HAND)
        .value("NECRONOMICON", RelicId::NECRONOMICON)
        .value("NILRYS_CODEX", RelicId::NILRYS_CODEX)
        .value("NUNCHAKU", RelicId::NUNCHAKU)
        .value("ODD_MUSHROOM", RelicId::ODD_MUSHROOM)
        .value("OMAMORI", RelicId::OMAMORI)
        .value("ORANGE_PELLETS", RelicId::ORANGE_PELLETS)
        .value("ORICHALCUM", RelicId::ORICHALCUM)
        .value("ORNAMENTAL_FAN", RelicId::ORNAMENTAL_FAN)
        .value("PAPER_KRANE", RelicId::PAPER_KRANE)
        .value("PAPER_PHROG", RelicId::PAPER_PHROG)
        .value("PEN_NIB", RelicId::PEN_NIB)
        .value("PHILOSOPHERS_STONE", RelicId::PHILOSOPHERS_STONE)
        .value("POCKETWATCH", RelicId::POCKETWATCH)
        .value("RED_SKULL", RelicId::RED_SKULL)
        .value("RUNIC_CUBE", RelicId::RUNIC_CUBE)
        .value("RUNIC_DOME", RelicId::RUNIC_DOME)
        .value("RUNIC_PYRAMID", RelicId::RUNIC_PYRAMID)
        .value("SACRED_BARK", RelicId::SACRED_BARK)
        .value("SELF_FORMING_CLAY", RelicId::SELF_FORMING_CLAY)
        .value("SHURIKEN", RelicId::SHURIKEN)
        .value("SNECKO_EYE", RelicId::SNECKO_EYE)
        .value("SNECKO_SKULL", RelicId::SNECKO_SKULL)
        .value("SOZU", RelicId::SOZU)
        .value("STONE_CALENDAR", RelicId::STONE_CALENDAR)
        .value("STRANGE_SPOON", RelicId::STRANGE_SPOON)
        .value("STRIKE_DUMMY", RelicId::STRIKE_DUMMY)
        .value("SUNDIAL", RelicId::SUNDIAL)
        .value("THE_ABACUS", RelicId::THE_ABACUS)
        .value("THE_BOOT", RelicId::THE_BOOT)
        .value("THE_SPECIMEN", RelicId::THE_SPECIMEN)
        .value("TINGSHA", RelicId::TINGSHA)
        .value("TOOLBOX", RelicId::TOOLBOX)
        .value("TORII", RelicId::TORII)
        .value("TOUGH_BANDAGES", RelicId::TOUGH_BANDAGES)
        .value("TOY_ORNITHOPTER", RelicId::TOY_ORNITHOPTER)
        .value("TUNGSTEN_ROD", RelicId::TUNGSTEN_ROD)
        .value("TURNIP", RelicId::TURNIP)
        .value("TWISTED_FUNNEL", RelicId::TWISTED_FUNNEL)
        .value("UNCEASING_TOP", RelicId::UNCEASING_TOP)
        .value("VELVET_CHOKER", RelicId::VELVET_CHOKER)
        .value("VIOLET_LOTUS", RelicId::VIOLET_LOTUS)
        .value("WARPED_TONGS", RelicId::WARPED_TONGS)
        .value("WRIST_BLADE", RelicId::WRIST_BLADE)
        .value("BLACK_BLOOD", RelicId::BLACK_BLOOD)
        .value("BURNING_BLOOD", RelicId::BURNING_BLOOD)
        .value("MEAT_ON_THE_BONE", RelicId::MEAT_ON_THE_BONE)
        .value("FACE_OF_CLERIC", RelicId::FACE_OF_CLERIC)
        .value("ANCHOR", RelicId::ANCHOR)
        .value("ANCIENT_TEA_SET", RelicId::ANCIENT_TEA_SET)
        .value("BAG_OF_MARBLES", RelicId::BAG_OF_MARBLES)
        .value("BAG_OF_PREPARATION", RelicId::BAG_OF_PREPARATION)
        .value("BLOOD_VIAL", RelicId::BLOOD_VIAL)
        .value("BOTTLED_FLAME", RelicId::BOTTLED_FLAME)
        .value("BOTTLED_LIGHTNING", RelicId::BOTTLED_LIGHTNING)
        .value("BOTTLED_TORNADO", RelicId::BOTTLED_TORNADO)
        .value("BRONZE_SCALES", RelicId::BRONZE_SCALES)
        .value("BUSTED_CROWN", RelicId::BUSTED_CROWN)
        .value("CLOCKWORK_SOUVENIR", RelicId::CLOCKWORK_SOUVENIR)
        .value("COFFEE_DRIPPER", RelicId::COFFEE_DRIPPER)
        .value("CRACKED_CORE", RelicId::CRACKED_CORE)
        .value("CURSED_KEY", RelicId::CURSED_KEY)
        .value("DAMARU", RelicId::DAMARU)
        .value("DATA_DISK", RelicId::DATA_DISK)
        .value("DU_VU_DOLL", RelicId::DU_VU_DOLL)
        .value("ENCHIRIDION", RelicId::ENCHIRIDION)
        .value("FOSSILIZED_HELIX", RelicId::FOSSILIZED_HELIX)
        .value("FUSION_HAMMER", RelicId::FUSION_HAMMER)
        .value("GIRYA", RelicId::GIRYA)
        .value("GOLD_PLATED_CABLES", RelicId::GOLD_PLATED_CABLES)
        .value("GREMLIN_VISAGE", RelicId::GREMLIN_VISAGE)
        .value("HOLY_WATER", RelicId::HOLY_WATER)
        .value("LANTERN", RelicId::LANTERN)
        .value("MARK_OF_PAIN", RelicId::MARK_OF_PAIN)
        .value("MUTAGENIC_STRENGTH", RelicId::MUTAGENIC_STRENGTH)
        .value("NEOWS_LAMENT", RelicId::NEOWS_LAMENT)
        .value("NINJA_SCROLL", RelicId::NINJA_SCROLL)
        .value("NUCLEAR_BATTERY", RelicId::NUCLEAR_BATTERY)
        .value("ODDLY_SMOOTH_STONE", RelicId::ODDLY_SMOOTH_STONE)
        .value("PANTOGRAPH", RelicId::PANTOGRAPH)
        .value("PRESERVED_INSECT", RelicId::PRESERVED_INSECT)
        .value("PURE_WATER", RelicId::PURE_WATER)
        .value("RED_MASK", RelicId::RED_MASK)
        .value("RING_OF_THE_SERPENT", RelicId::RING_OF_THE_SERPENT)
        .value("RING_OF_THE_SNAKE", RelicId::RING_OF_THE_SNAKE)
        .value("RUNIC_CAPACITOR", RelicId::RUNIC_CAPACITOR)
        .value("SLAVERS_COLLAR", RelicId::SLAVERS_COLLAR)
        .value("SLING_OF_COURAGE", RelicId::SLING_OF_COURAGE)
        .value("SYMBIOTIC_VIRUS", RelicId::SYMBIOTIC_VIRUS)
        .value("TEARDROP_LOCKET", RelicId::TEARDROP_LOCKET)
        .value("THREAD_AND_NEEDLE", RelicId::THREAD_AND_NEEDLE)
        .value("VAJRA", RelicId::VAJRA)
        .value("ASTROLABE", RelicId::ASTROLABE)
        .value("BLACK_STAR", RelicId::BLACK_STAR)
        .value("CALLING_BELL", RelicId::CALLING_BELL)
        .value("CAULDRON", RelicId::CAULDRON)
        .value("CULTIST_HEADPIECE", RelicId::CULTIST_HEADPIECE)
        .value("DOLLYS_MIRROR", RelicId::DOLLYS_MIRROR)
        .value("DREAM_CATCHER", RelicId::DREAM_CATCHER)
        .value("EMPTY_CAGE", RelicId::EMPTY_CAGE)
        .value("ETERNAL_FEATHER", RelicId::ETERNAL_FEATHER)
        .value("FROZEN_EGG", RelicId::FROZEN_EGG)
        .value("GOLDEN_IDOL", RelicId::GOLDEN_IDOL)
        .value("JUZU_BRACELET", RelicId::JUZU_BRACELET)
        .value("LEES_WAFFLE", RelicId::LEES_WAFFLE)
        .value("MANGO", RelicId::MANGO)
        .value("MATRYOSHKA", RelicId::MATRYOSHKA)
        .value("MAW_BANK", RelicId::MAW_BANK)
        .value("MEAL_TICKET", RelicId::MEAL_TICKET)
        .value("MEMBERSHIP_CARD", RelicId::MEMBERSHIP_CARD)
        .value("MOLTEN_EGG", RelicId::MOLTEN_EGG)
        .value("NLOTHS_GIFT", RelicId::NLOTHS_GIFT)
        .value("NLOTHS_HUNGRY_FACE", RelicId::NLOTHS_HUNGRY_FACE)
        .value("OLD_COIN", RelicId::OLD_COIN)
        .value("ORRERY", RelicId::ORRERY)
        .value("PANDORAS_BOX", RelicId::PANDORAS_BOX)
        .value("PEACE_PIPE", RelicId::PEACE_PIPE)
        .value("PEAR", RelicId::PEAR)
        .value("POTION_BELT", RelicId::POTION_BELT)
        .value("PRAYER_WHEEL", RelicId::PRAYER_WHEEL)
        .value("PRISMATIC_SHARD", RelicId::PRISMATIC_SHARD)
        .value("QUESTION_CARD", RelicId::QUESTION_CARD)
        .value("REGAL_PILLOW", RelicId::REGAL_PILLOW)
        .value("SSSERPENT_HEAD", RelicId::SSSERPENT_HEAD)
        .value("SHOVEL", RelicId::SHOVEL)
        .value("SINGING_BOWL", RelicId::SINGING_BOWL)
        .value("SMILING_MASK", RelicId::SMILING_MASK)
        .value("SPIRIT_POOP", RelicId::SPIRIT_POOP)
        .value("STRAWBERRY", RelicId::STRAWBERRY)
        .value("THE_COURIER", RelicId::THE_COURIER)
        .value("TINY_CHEST", RelicId::TINY_CHEST)
        .value("TINY_HOUSE", RelicId::TINY_HOUSE)
        .value("TOXIC_EGG", RelicId::TOXIC_EGG)
        .value("WAR_PAINT", RelicId::WAR_PAINT)
        .value("WHETSTONE", RelicId::WHETSTONE)
        .value("WHITE_BEAST_STATUE", RelicId::WHITE_BEAST_STATUE)
        .value("WING_BOOTS", RelicId::WING_BOOTS)
        .value("CIRCLET", RelicId::CIRCLET)
        .value("RED_CIRCLET", RelicId::RED_CIRCLET)
        .value("INVALID", RelicId::INVALID);

    // ===== combat bindings (added for diff testing / RL) =====
    pybind11::enum_<search::ActionType>(m, "ActionType")
        .value("CARD", search::ActionType::CARD)
        .value("POTION", search::ActionType::POTION)
        .value("SINGLE_CARD_SELECT", search::ActionType::SINGLE_CARD_SELECT)
        .value("MULTI_CARD_SELECT", search::ActionType::MULTI_CARD_SELECT)
        .value("END_TURN", search::ActionType::END_TURN);

    pybind11::class_<search::Action>(m, "Action")
        .def(pybind11::init<search::ActionType>())
        .def(pybind11::init<search::ActionType, int>())
        .def(pybind11::init<search::ActionType, int, int>())
        .def(pybind11::init<std::uint32_t>())
        .def_property_readonly("action_type", &search::Action::getActionType)
        .def_property_readonly("source_idx", &search::Action::getSourceIdx)
        .def_property_readonly("target_idx", &search::Action::getTargetIdx)
        .def_property_readonly("selected_indices", [](const search::Action &a) {
            const auto selected = a.getSelectedIdxs();
            return std::vector<int>(selected.begin(), selected.end());
        })
        .def("__repr__", [](const search::Action &a) {
            std::ostringstream oss;
            oss << "<Action type=" << static_cast<int>(a.getActionType())
                << " src=" << a.getSourceIdx() << " tgt=" << a.getTargetIdx() << ">";
            return oss.str();
        });
    pybind11::class_<BattleContext>(m, "BattleContext")
        .def_property("heavenly_punishment", &BattleContext::heavenlyPunishmentEnabled,
                      &BattleContext::setHeavenlyPunishment)
        .def("equivalent_play_slots", &search::Action::equivalentPlaySlots,
             "representative hand slots for equal complete card plays; no state or RNG changes")
        .def("clone", [](const BattleContext &bc) {
            auto copy = std::make_unique<BattleContext>(bc);
#ifdef STS_ENABLE_RULE_TRACE
            copy->atomicStepObserver = {};
#endif
            return copy;
        }, "return an independent deep copy of the complete combat state")
        .def("remap_draw_selection_from", &remapDrawSelection,
             pybind11::arg("source"), pybind11::arg("action_bits"),
             "map a public draw selection to this sampled clone by stable card identity; returns legal complete action bits without executing")
        .def("execute_to_enemy_boundary", [](BattleContext &bc,
                                             std::uint32_t actionBits) {
            const search::Action action(actionBits);
            if (bc.outcome != Outcome::UNDECIDED || bc.postEnemyTurnBoundary ||
                !action.isValidAction(bc)) {
                throw std::invalid_argument("boundary execution requires a legal live action before the enemy boundary");
            }
            bc.stopAfterEnemyTurn = true;
            action.execute(bc);
            return rawCombatState(bc);
        }, pybind11::arg("action_bits"),
           "mutate one legal action and pump until input, terminal, or the post-enemy boundary; preserve the boundary stop across pending selections")
        .def("preview_end_turn_result", [](const BattleContext &bc,
                                           std::uint32_t actionBits) {
            const search::Action action(actionBits);
            if (bc.outcome != Outcome::UNDECIDED ||
                action.getActionType() != search::ActionType::END_TURN ||
                !action.isValidAction(bc)) {
                throw std::invalid_argument("end-turn preview requires a legal live END_TURN action");
            }
            BattleContext boundary(bc);
#ifdef STS_ENABLE_RULE_TRACE
            boundary.atomicStepObserver = {};
#endif
            boundary.stopAfterEnemyTurn = true;
            action.execute(boundary);
            return rawCombatState(boundary);
        }, pybind11::arg("action_bits"),
           "execute END once on a clone and return pending-choice, post-enemy-boundary, or terminal raw state; never mutates the source")
        .def("preview_end_turn_boundary", [](const BattleContext &bc,
                                               std::uint32_t actionBits) {
            const search::Action action(actionBits);
            if (action.getActionType() != search::ActionType::END_TURN ||
                !action.isValidAction(bc)) {
                return pybind11::object(pybind11::none());
            }
            BattleContext boundary(bc);
#ifdef STS_ENABLE_RULE_TRACE
            boundary.atomicStepObserver = {};
#endif
            boundary.stopAfterEnemyTurn = true;
            action.execute(boundary);
            if (!boundary.postEnemyTurnBoundary) {
                // A terminal outcome (normally player death) is valued by its
                // objective HP directly and has no non-terminal boundary leaf.
                return pybind11::object(pybind11::none());
            }
            return pybind11::object(rawCombatState(boundary));
        }, pybind11::arg("action_bits"),
           "preview the stable post-enemy-turn value boundary for End Turn")
        .def("is_targeted_action", [](const BattleContext &bc,
                                       std::uint32_t action_bits) {
            const search::Action action(action_bits);
            switch (action.getActionType()) {
                case search::ActionType::CARD:
                    return action.getSourceIdx() >= 0 &&
                           action.getSourceIdx() < bc.cards.cardsInHand &&
                           bc.cards.hand[action.getSourceIdx()].requiresTarget();
                case search::ActionType::POTION:
                    return action.getSourceIdx() >= 0 &&
                           action.getSourceIdx() < bc.potionCapacity &&
                           potionRequiresTarget(bc.potions[action.getSourceIdx()]);
                default:
                    return false;
            }
        }, pybind11::arg("action_bits"),
           "whether a complete action uses an enemy target in this state")
        .def("permanent_card_misc", &permanentCardMisc, "public permanent card growth by master-deck slot")
        .def("projected_exit_hp", [](const BattleContext &bc, const GameContext &gc) {
            GameContext projected = gc;
            projected.curHp = bc.player.curHp;
            projected.maxHp = bc.player.maxHp;
            bc.updateRelicsOnExit(projected);
            return projected.curHp;
        }, "HP after applying combat-exit relic healing to a temporary GameContext")
        .def("to_dict", [](const BattleContext &bc) { return rawCombatState(bc, false); }, "export the combat state as a raw dict (sim-side, normalized to canonical in Python)")
        .def("player_power_flags", [](const BattleContext &bc) {
            // Display metadata only. Existing checkpoints consume the numeric
            // powers/packed observation contract, which is intentionally unchanged.
            pybind11::list flags;
            for (auto status : {PlayerStatus::CONFUSED, PlayerStatus::BARRICADE,
                    PlayerStatus::BLASPHEMER, PlayerStatus::CORRUPTION,
                    PlayerStatus::ELECTRO, PlayerStatus::SURROUNDED,
                    PlayerStatus::MASTER_REALITY, PlayerStatus::PEN_NIB,
                    PlayerStatus::WRATH_NEXT_TURN}) {
                if (bc.player.hasStatusRuntime(status)) {
                    flags.append(playerStatusStrings[static_cast<int>(status)]);
                }
            }
            return flags;
        }, "active boolean player powers for display, independent of numeric observations")
        .def("compact_leaf_arrays", [](const BattleContext &bc) {
            // Diagnostic endpoint for packed-vs-legacy contract tests. The
            // search hot path uses next_batch_packed(), which does not expose
            // this per-state call.
            const auto packed = compact_leaf::pack(bc);
            pybind11::array_t<std::int32_t> categorical(
                std::vector<pybind11::ssize_t>{compact_leaf::kCatSize});
            pybind11::array_t<float> scalars(
                std::vector<pybind11::ssize_t>{compact_leaf::kFloatSize});
            auto cat = categorical.mutable_unchecked<1>();
            auto scalar = scalars.mutable_unchecked<1>();
            for (int i = 0; i < compact_leaf::kCatSize; ++i) {
                cat(i) = packed.categorical[static_cast<std::size_t>(i)];
            }
            for (int i = 0; i < compact_leaf::kFloatSize; ++i) {
                scalar(i) = packed.scalars[static_cast<std::size_t>(i)];
            }
            pybind11::dict out;
            out["categorical"] = categorical;
            out["scalars"] = scalars;
            return out;
        }, "export the current state in the native compact leaf layout")
        .def("autoregressive_policy_actions", [](const BattleContext &bc, int selected) {
            pybind11::list out;
            for (const auto &action : sts::search::autoregressiveActions(bc, selected)) {
                const int id = sts::search::jointActionId(action, bc) - sts::search::kJointEnd;
                if (id >= 0) out.append(pybind11::make_tuple(id, action.bits));
            }
            return out;
        }, pybind11::arg("selected") = 0, "legal next-card/STOP actions without enumerating subsets")
        .def("joint_policy_actions", [](const BattleContext &bc) {
            pybind11::list out;
            for (const auto &action : sts::search::Action::enumerateCombatActions(bc)) {
                const int id = sts::search::jointActionId(action, bc);
                if (id >= 0) out.append(pybind11::make_tuple(id, action.bits));
            }
            return out;
        }, "complete joint-v2 policy IDs paired with current native action bits")
        .def("apply_custom_state", &applyCustomCombatState,
             pybind11::arg("state"),
             "apply a data-only custom combat state without advancing RNG or simulation")
        .def("initialize_selection_root", &initializeCombatSelectionRoot,
             pybind11::arg("state"),
             "initialize a fresh opening Gambling Chip/Toolbox with complete actual public state; preserve pending task, queued continuation and RNG")
        .def("card_state", &combatCardState,
             "explicit current native card instances in all four piles and both stasis slots")
        .def("set_card_state", [](BattleContext &bc, const pybind11::dict &state) {
            if (bc.inputState != InputState::PLAYER_NORMAL || bc.actionQueue.size != 0 || bc.cardQueue.size != 0) {
                throw std::invalid_argument("card snapshot restore requires a settled player turn without pending actions");
            }
            restoreCombatCardState(bc, state);
        }, pybind11::arg("state"),
             "atomically restore complete native instance IDs, costs, growth, flags and allocation cursor; does not advance RNG")
        .def("legal_actions", &legalCombatActions, "list the legal actions in the current state")
        .def("legal_combat_mask", &legalCombatMask,
             "return the fixed 71-id combat mask, constructed in C++")
        .def("rule_actions", &legalRuleCombatActions,
             "legal complete actions for rule collection, including multi-card subsets")
        .def("legal_potions", &legalCombatPotions,
             "authoritative legal in-combat potion uses as [{slot, requires_target, targets}]; "
             "requires_target true == needs a monster target (Fire/Fear/Poison/Weak) and targets "
             "lists the accepted monster idxs (drink via drink_potion(slot, target)); false == "
             "drink in one step (targets empty). sim-gated by search::Action::isValidPotionAction")
        .def("select_info", &combatSelectInfo,
             "combat card-select sub-screen semantics+progress: {context (CardSelectTask name), "
             "pick_count, can_pick_zero, can_pick_any}")
        .def("selection_card_state", &combatSelectionCardState,
             "complete live candidate instances in policy order; generated templates have null uid")
        .def("selected_card_state", &combatSelectedCardState,
             "complete pending GRID instances in selection order, still in their source pile")
        .def("set_generated_selection_cards", &setGeneratedCombatSelectionCards,
             pybind11::arg("cards"),
             "replace the three public CODEX/DISCOVERY candidates without advancing the battle")
        .def("execute", [](BattleContext &bc, const search::Action &a) { a.execute(bc); }, "apply an action and pump to the next input state")
#ifdef STS_ENABLE_RULE_TRACE
        .def("exhaust_hand_card_with_hint", [](BattleContext &bc, int cardIndex, int indexHint) {
            if (cardIndex < 0 || cardIndex >= bc.cards.cardsInHand) {
                throw std::out_of_range("card index is out of range");
            }
            const auto uniqueId = bc.cards.hand[cardIndex].uniqueId;
            bc.exhaustSpecificCardInHand(indexHint, uniqueId);
        }, pybind11::arg("card_index"), pybind11::arg("index_hint"),
           "rule fixture: exhaust a card by identity with a possibly stale index hint")
        .def("set_player_strength", [](BattleContext &bc, int amount) {
            if (amount < 0) {
                throw std::invalid_argument("strength must be non-negative");
           }
           bc.player.setStatusValueNoChecks<PlayerStatus::STRENGTH>(amount);
        }, pybind11::arg("amount"),
           "set player Strength for controlled rule-model experiments")
        .def("set_player_block", [](BattleContext &bc, int amount) {
            if (amount < 0) {
                throw std::invalid_argument("player block must be non-negative");
            }
            bc.player.block = amount;
        }, pybind11::arg("amount"),
           "set player Block for controlled rule-model experiments")
        .def("set_player_energy", [](BattleContext &bc, int amount) {
            if (amount < 0) {
                throw std::invalid_argument("player energy must be non-negative");
            }
            bc.player.energy = amount;
        }, pybind11::arg("amount"),
           "set player Energy for controlled rule-model experiments")
        .def("set_player_status", &setRulePlayerStatusByName,
             pybind11::arg("status"), pybind11::arg("amount"),
             "set a supported player status by enum name for rule data")
        .def("set_monster_block", [](BattleContext &bc, int target, int amount) {
            if (target < 0 || target >= bc.monsters.monsterCount) {
                throw std::out_of_range("monster target is out of range");
            }
            if (amount < 0) {
                throw std::invalid_argument("monster block must be non-negative");
            }
            bc.monsters.arr[target].block = amount;
        }, pybind11::arg("target"), pybind11::arg("amount"),
           "set monster Block for controlled rule-model experiments")
        .def("set_monster_vulnerable", [](BattleContext &bc, int target, int amount) {
            if (target < 0 || target >= bc.monsters.monsterCount) {
                throw std::out_of_range("monster target is out of range");
            }
            if (amount < 0) {
                throw std::invalid_argument("monster Vulnerable must be non-negative");
            }
            auto &monster = bc.monsters.arr[target];
            monster.setStatus<MonsterStatus::VULNERABLE>(amount);
            monster.setHasStatus<MonsterStatus::VULNERABLE>(amount > 0);
        }, pybind11::arg("target"), pybind11::arg("amount"),
           "set monster Vulnerable for controlled rule-model experiments")
        .def("set_monster_status", &setRuleMonsterStatusByName,
             pybind11::arg("target"), pybind11::arg("status"),
             pybind11::arg("amount"),
             "set a supported monster status by enum name for rule data")
        .def("execute_with_trace", [](BattleContext &bc, const search::Action &a) {
            pybind11::dict result;
            result["before"] = rawCombatState(bc);
            pybind11::list steps;
            bc.atomicStepObserver = [&steps](const BattleContext &step) {
                steps.append(rawCombatState(step));
            };
            try {
                a.execute(bc);
            } catch (...) {
                bc.atomicStepObserver = {};
                throw;
            }
            bc.atomicStepObserver = {};
            pybind11::dict after = rawCombatState(bc);
            steps.append(after);
            result["steps"] = steps;
            result["after"] = after;
            return result;
        }, "apply an action and return state snapshots after each atomic simulator step")
#endif
        .def_property_readonly("turn", [](const BattleContext &bc) { return bc.turn; })
        .def_property_readonly("outcome", [](const BattleContext &bc) { return static_cast<int>(bc.outcome); })
        .def_property_readonly("input_state", [](const BattleContext &bc) { return static_cast<int>(bc.inputState); })
        .def_property_readonly("is_battle_over", [](const BattleContext &bc) { return bc.outcome != Outcome::UNDECIDED; })
        .def("exit_battle", [](const BattleContext &bc, GameContext &gc) { bc.exitBattle(gc); },
             "write combat results back into the GameContext (hp/gold/deck/rng) and open the reward screen on victory")
        .def("drink_potion", [](BattleContext &bc, int idx, int target) { bc.drinkPotion(idx, target); },
             pybind11::arg("idx"), pybind11::arg("target") = 0, "use the potion in slot idx (0-based) on target monster idx")
        .def("discard_potion", [](BattleContext &bc, int idx) { bc.discardPotion(idx); }, "discard the potion in slot idx (0-based)")
        .def_property_readonly("potions", [](const BattleContext &bc) {
            pybind11::list lst;
            for (int i = 0; i < bc.potionCapacity; ++i) lst.append(std::string(sts::getPotionName(bc.potions[i])));
            return lst;
        }, "combat potion slots");

    m.def("create_battle", &createBattle, "construct a combat from a GameContext + encounter name (forces the encounter)");
    m.def("encounter_names", &encounterNames, "list valid encounter names for create_battle");

}
