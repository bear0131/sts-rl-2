#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "combat/BattleContext.h"
#include "constants/Cards.h"
#include "constants/Events.h"
#include "constants/MonsterEncounters.h"
#include "constants/MonsterIds.h"
#include "constants/MonsterMoves.h"
#include "constants/MonsterStatusEffects.h"
#include "constants/PlayerStatusEffects.h"
#include "constants/Potions.h"
#include "constants/Relics.h"
#include "constants/Rooms.h"
#include "game/GameContext.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "sim/search/GameAction.h"
#include "v2/card_stats.h"

namespace sts::v2 {

constexpr int kObsVersion = 23;

// Vocab sizes (matching native C++ enums with room for PAD=0)
constexpr int kCardVocab = 372;
constexpr int kRelicVocab = 182;       // 0=PAD, 1..180=RelicId+1
constexpr int kPotionVocab = 45;       // 0=PAD, 1=EMPTY, 2..43=potions
constexpr int kMonsterVocab = 67;
constexpr int kMoveVocab = 198;
constexpr int kIntentVocab = 10;
constexpr int kEncounterVocab = 65;
constexpr int kEventVocab = 58;
constexpr int kRoomVocab = 11;
constexpr int kSelectTaskVocab = 28;
constexpr int kNeowBonusVocab = 21;
constexpr int kNeowDrawbackVocab = 8;

// Tensor capacities
constexpr int kMaxDeck = 96;
constexpr int kMaxRelics = 96;
constexpr int kMapNodes = 105;         // 15 * 7
constexpr int kMapFltDim = 17;         // x,y,cur,choice,reach, 7 edges, burning, 4 buffs
constexpr int kMaxRelicCounters = 32;
constexpr int kMaxPotions = 5;
constexpr int kMaxHand = 10;
constexpr int kMaxEnemies = 5;
constexpr int kMaxKnownTop = 16;
constexpr int kMaxStasis = 2;
constexpr int kMaxPileEntries = 96;
constexpr int kMaxSelect = 384;
constexpr int kMaxCombatLegal = 385;
constexpr int kMaxUpperObj = 112;
constexpr int kMaxUpperLegal = 100;

constexpr int kRunIntDim = 8;
constexpr int kRunFltDim = 12;
constexpr int kDeckFltDim = 5;
constexpr int kResFltDim = 9;
constexpr int kRCounterFltDim = 4;
constexpr int kPlayerFltDim = 228;     // 0..119 v21 + 120..219 multi-char + 220..227 combat damage/pellets/incoming/dome
constexpr int kHandFltDim = 22;        // 0..13 base + 14..21 effDmg/effBlock/hits/aoe/cardType4
constexpr int kEnemyIntDim = 5;
constexpr int kEnemyFltDim = 63;       // 17 scalars + 43 statuses + 3 (escapeNext/thiefSlash/totalIntentDmg)
constexpr int kKnownTopFltDim = 5;
constexpr int kStasisFltDim = 3;
constexpr int kPileFltDim = 3;
constexpr int kSelectFltDim = 8;       // 0..4 base + 5..7 effDmg/effBlock/specialData
constexpr int kCombatActFltDim = 6;    // [effDmgPerHit/50, effTotalDmg/100, effHpDmg/100, effBlock/50, effEnergy/5, isAoe]
constexpr int kUpperObjFltDim = 8;

// Atomic Combat Action IDs (0..187 legacy, 188+ overflow select picks)
constexpr int kCombatEndTurn = 0;
constexpr int kCombatPlayUntargeted = 1;    // + h (0..9) -> 1..10
constexpr int kCombatPlayTargeted = 11;     // + h*5 + t -> 11..60
constexpr int kCombatPotUntargeted = 61;    // + p (0..4) -> 61..65
constexpr int kCombatPotTargeted = 66;      // + p*5 + t -> 66..90
constexpr int kCombatPickCard = 91;         // + idx (0..95) -> 91..186
constexpr int kCombatPickCardLegacyCap = 96;
constexpr int kCombatConfirmSelect = 187;   // Fixed for backward-compatible action_history replay!
constexpr int kCombatPickCardOverflow = 188;  // + (idx - 96) for idx in [96, kMaxSelect)
constexpr int kNumCombatActions = kCombatPickCardOverflow + (kMaxSelect - kCombatPickCardLegacyCap);

inline constexpr int combatPickCardActionId(int idx) {
    return (idx < kCombatPickCardLegacyCap)
        ? (kCombatPickCard + idx)
        : (kCombatPickCardOverflow + (idx - kCombatPickCardLegacyCap));
}

inline constexpr int combatPickCardIndexFromActionId(int actionId) {
    if (actionId >= kCombatPickCard && actionId < kCombatPickCard + kCombatPickCardLegacyCap) {
        return actionId - kCombatPickCard;
    }
    if (actionId >= kCombatPickCardOverflow &&
        actionId < kCombatPickCardOverflow + (kMaxSelect - kCombatPickCardLegacyCap)) {
        return kCombatPickCardLegacyCap + (actionId - kCombatPickCardOverflow);
    }
    return -1;
}

// Upper Action IDs (0..164)
constexpr int kUpperMap = 0;                // + col (0..6) -> 0..6
constexpr int kUpperRewardGold = 7;         // + i (0..1) -> 7..8
constexpr int kUpperRewardRelic = 9;        // + i (0..2) -> 9..11
constexpr int kUpperRewardPotion = 12;      // + i (0..4) -> 12..16
constexpr int kUpperRewardCard = 17;        // + i (0..4) -> 17..21
constexpr int kUpperRewardSkip = 22;
constexpr int kUpperRewardKey = 23;
constexpr int kUpperCampfire = 24;          // + i (0..5) -> 24..29
constexpr int kUpperEvent = 30;             // + i (0..9) -> 30..39
constexpr int kUpperNeow = 40;              // + i (0..3) -> 40..43
constexpr int kUpperChest = 44;             // + i (0..1) -> 44..45
constexpr int kUpperBossRelic = 46;         // + i (0..2) -> 46..48
constexpr int kUpperShopCard = 49;          // + i (0..6) -> 49..55
constexpr int kUpperShopRelic = 56;         // + i (0..2) -> 56..58
constexpr int kUpperShopPotion = 59;        // + i (0..2) -> 59..61
constexpr int kUpperShopRemove = 62;
constexpr int kUpperProceed = 63;
constexpr int kUpperPotion = 64;            // + i (0..4) -> 64..68
constexpr int kUpperGridPick = 69;          // + i (0..95) -> 69..164
constexpr int kNumUpperActions = 165;

// Reward cursor matching SequentialRewardFlow
enum RewardStageV2 : int {
    kStageRelic = 0,
    kStageKey = 1,
    kStageGold = 2,
    kStagePotion = 3,
    kStageReplace = 4,
    kStageCard = 5,
    kStageDone = 6,
};

struct RewardCursor {
    int reviewing = 0;
    int stage = kStageRelic;
    int relic = 0;
    int key = 0;
    int gold = 0;
    int potion = 0;
};

// Static prefix observation (computed once per combat room / per upper step)
struct StaticPrefixObs {
    std::int32_t run_int[kRunIntDim]{};
    float run_flt[kRunFltDim]{};
    std::int32_t n_deck = 0;
    std::int16_t deck_id[kMaxDeck]{};
    float deck_flt[kMaxDeck][kDeckFltDim]{};
    std::int32_t n_relics = 0;
    std::int16_t relic_id[kMaxRelics]{};
    std::int16_t map_room[kMapNodes]{};
    float map_flt[kMapNodes][kMapFltDim]{};
};

// Dynamic resource observation (100% shared schema across Upper, Live Combat, Combat Exit Anchor)
struct ResourcesObs {
    float hp_cur_flt[3]{};    // [cur/100, log1p(cur)/5, cur/max]
    float hp_max_flt[3]{};    // [max/100, log1p(max)/5, cur/max]
    float res_flt[kResFltDim]{};
    std::int32_t n_rcounters = 0;
    std::int16_t rcounter_id[kMaxRelicCounters]{};
    float rcounter_flt[kMaxRelicCounters][kRCounterFltDim]{};
    std::int32_t n_potions = 0;
    std::int16_t potion_set_id[kMaxPotions]{};  // Sorted occupied potion IDs (slot-invariant!)
};

// Combat dynamic board observation (shared by Teacher live combat + SearchNet)
struct CombatBoardObs {
    ResourcesObs res{};
    float player_flt[kPlayerFltDim]{};
    std::int32_t n_hand = 0;
    std::int16_t hand_id[kMaxHand]{};
    float hand_flt[kMaxHand][kHandFltDim]{};
    std::int32_t n_enemies = 0;
    std::int16_t enemy_int[kMaxEnemies][kEnemyIntDim]{};
    float enemy_flt[kMaxEnemies][kEnemyFltDim]{};
    std::int32_t n_known_top = 0;
    std::int16_t known_top_id[kMaxKnownTop]{};
    float known_top_flt[kMaxKnownTop][kKnownTopFltDim]{};
    std::int32_t n_stasis = 0;
    std::int16_t stasis_id[kMaxStasis]{};
    float stasis_flt[kMaxStasis][kStasisFltDim]{};
    std::int32_t n_pile_entries = 0;
    std::int8_t pile_zone[kMaxPileEntries]{};
    std::int16_t pile_card_id[kMaxPileEntries]{};
    float pile_flt[kMaxPileEntries][kPileFltDim]{};
    float pile_totals[3]{};
    std::int16_t select_task = 0;
    std::int16_t select_zone = 0;
    std::int32_t n_select = 0;
    std::int16_t select_id[kMaxSelect]{};
    float select_flt[kMaxSelect][kSelectFltDim]{};
    std::int16_t pot_phys_id[kMaxPotions]{};  // Physical slots for action tokens only
    std::int32_t n_legal = 0;
    std::int16_t legal_action_id[kMaxCombatLegal]{};
    std::int8_t legal_verb[kMaxCombatLegal]{};
    std::int16_t legal_src[kMaxCombatLegal]{};
    std::int8_t legal_tgt[kMaxCombatLegal]{};
    float legal_act_flt[kMaxCombatLegal][kCombatActFltDim]{};
};

// Upper screen observation (for non-combat steps)
struct UpperObs {
    StaticPrefixObs prefix{};
    ResourcesObs res{};
    std::int32_t n_obj = 0;
    std::int16_t obj_kind[kMaxUpperObj]{};
    std::int16_t obj_ent1[kMaxUpperObj]{};
    std::int16_t obj_ent2[kMaxUpperObj]{};
    float obj_flt[kMaxUpperObj][kUpperObjFltDim]{};
    std::int16_t obj_action_id[kMaxUpperObj]{};
    std::int32_t n_legal = 0;
    std::int16_t legal_action_id[kMaxUpperLegal]{};
    std::int16_t legal_obj_idx[kMaxUpperLegal]{};
};

// ---------- Helper functions ----------

inline bool isOccupiedPotion(Potion p) {
    return p != Potion::EMPTY_POTION_SLOT && p != Potion::INVALID;
}

inline int intentCategoryFromName(const char *cname) {
    if (!cname) return 0;
    const std::string name(cname);
    auto has = [&name](const char *tok) { return name.find(tok) != std::string::npos; };
    if (has("STUNNED")) return 7;
    if (has("SLEEP") || has("ASLEEP") || has("DORMANT")) return 6;
    if (has("ESCAPE") || has("SMOKE_BOMB")) return 8;
    if (has("MEGA_DEBUFF") || has("HEX") || has("DEBILITATE")) return 5;
    if (has("DEBUFF") || has("ENTANGLE") || has("SPORES") || has("ENFEEBL") ||
        has("CONSTRICT") || has("SPIT_WEB") || has("GLARE") || has("MOCK") ||
        has("TAUNT") || has("SCREAM") || has("WITHER") || has("PERPLEXING") ||
        has("RIPPLE") || has("SIPHON_SOUL") || has("GOOP_SPRAY") || has("BOLT") ||
        has("DRAIN") || has("STASIS") || has("_LICK") || has("BEAR_HUG") ||
        has("REPULSE") || has("IMPLANT")) return 4;
    if (has("DEFEND") || has("HARDEN") || has("PROTECT") || has("FORTIFY") ||
        has("DEFENSIVE") || has("STANCE") || has("SUPPORT_BEAM")) return 2;
    if (has("BUFF") || has("BELLOW") || has("INCANTATION") || has("RITUAL") ||
        has("GROW") || has("BOOST") || has("CHARG") || has("RALLY") ||
        has("ENCOURAGE") || has("PREPARING") || has("ACTIVATE") || has("REGROW") ||
        has("REINCARNATE") || has("REBIRTH") || has("SPLIT") || has("SPAWN") ||
        has("SUMMON") || has("HEAL") || has("HASTE") || has("ANGER") ||
        has("GLOAT") || has("FURY") || has("CIRCLE_OF_POWER") ||
        has("SQUARE_OF_PROTECTION") || has("VENT_STEAM") || has("COUNT") ||
        has("IT_IS_TIME") || has("ROAR") || has("DROOL") || has("FLY") ||
        has("CAW") || has("ECHO") || has("PIERCER") ||
        has("SPIKER_SPIKE")) return 3;
    return 0;
}

inline int getIntentCategory(const Monster &m, int baseDamage) {
    if (baseDamage > 0) return 1;
    const int mid = static_cast<int>(m.moveHistory[0]);
    if (mid <= 0 || mid >= kMoveVocab - 1) return 0;
    static const auto table = [] {
        std::array<int, kMoveVocab> t{};
        for (int i = 1; i < kMoveVocab - 1; ++i) {
            t[i] = intentCategoryFromName(sts::monsterMoveStrings[i]);
        }
        return t;
    }();
    return table[mid];
}

inline int playerStatusValue(const Player &p, int idx) {
    const auto s = static_cast<PlayerStatus>(idx);
    switch (s) {
        case PlayerStatus::ARTIFACT: return p.artifact;
        case PlayerStatus::DEXTERITY: return p.dexterity;
        case PlayerStatus::FOCUS: return p.focus;
        case PlayerStatus::STRENGTH: return p.strength;
        case PlayerStatus::CONFUSED:
        case PlayerStatus::HEX:
        case PlayerStatus::BARRICADE:
        case PlayerStatus::BLASPHEMER:
        case PlayerStatus::CORRUPTION:
        case PlayerStatus::ELECTRO:
        case PlayerStatus::SURROUNDED:
        case PlayerStatus::MASTER_REALITY:
        case PlayerStatus::PEN_NIB:
        case PlayerStatus::WRATH_NEXT_TURN:
        case PlayerStatus::NO_DRAW:
            return p.hasStatusRuntime(s) ? 1 : 0;
        default:
            return p.getStatusRuntime(s);
    }
}

inline int monsterStatusVal(const Monster &m, int statusIdx) {
    const auto s = static_cast<MonsterStatus>(statusIdx);
    if (s == MonsterStatus::STRENGTH) return m.strength;
    if (statusIdx < 0 || statusIdx >= 64 || !(m.statusBits & (1ULL << statusIdx))) return 0;
    switch (s) {
        case MonsterStatus::ARTIFACT: return m.artifact;
        case MonsterStatus::BLOCK_RETURN: return m.blockReturn;
        case MonsterStatus::CHOKED: return m.choked;
        case MonsterStatus::CORPSE_EXPLOSION: return m.corpseExplosion;
        case MonsterStatus::LOCK_ON: return m.lockOn;
        case MonsterStatus::MARK: return m.mark;
        case MonsterStatus::METALLICIZE: return m.metallicize;
        case MonsterStatus::PLATED_ARMOR: return m.platedArmor;
        case MonsterStatus::POISON: return m.poison;
        case MonsterStatus::REGEN: return m.regen;
        case MonsterStatus::SHACKLED: return m.shackled;
        case MonsterStatus::VULNERABLE: return m.vulnerable;
        case MonsterStatus::WEAK: return m.weak;
        case MonsterStatus::ANGRY:
        case MonsterStatus::BEAT_OF_DEATH:
        case MonsterStatus::CURIOSITY:
        case MonsterStatus::CURL_UP:
        case MonsterStatus::ENRAGE:
        case MonsterStatus::FADING:
        case MonsterStatus::FLIGHT:
        case MonsterStatus::GENERIC_STRENGTH_UP:
        case MonsterStatus::INTANGIBLE:
        case MonsterStatus::MALLEABLE:
        case MonsterStatus::MODE_SHIFT:
        case MonsterStatus::RITUAL:
        case MonsterStatus::SLOW:
        case MonsterStatus::SPORE_CLOUD:
        case MonsterStatus::THIEVERY:
        case MonsterStatus::THORNS:
        case MonsterStatus::TIME_WARP:
            return m.uniquePower0;
        case MonsterStatus::INVINCIBLE:
        case MonsterStatus::REACTIVE:
        case MonsterStatus::SHARP_HIDE:
            return m.uniquePower1;
        default:
            return 1;
    }
}

// Compute reachable mask [15][7] from current position on map (normal edges + wing boots)
inline void computeMapReachable(const GameContext &gc, bool reachable[15][7]) {
    std::memset(reachable, 0, 15 * 7 * sizeof(bool));
    if (!gc.map) return;
    const int y0 = gc.curMapNodeY;
    if (y0 < 0) {
        for (int x : gc.getMapChoices()) {
            if (x >= 0 && x < 7) reachable[0][x] = true;
        }
    } else if (y0 < 14) {
        for (int x : gc.getMapChoices()) {
            if (x >= 0 && x < 7) reachable[y0 + 1][x] = true;
        }
    }
    for (int y = std::max(0, y0 + 1); y < 14; ++y) {
        for (int x = 0; x < 7; ++x) {
            if (!reachable[y][x]) continue;
            const auto &node = gc.map->getNode(x, y);
            for (int e = 0; e < node.edgeCount; ++e) {
                const int nx = node.edges[e];
                if (nx >= 0 && nx < 7) reachable[y + 1][nx] = true;
            }
        }
    }
}

// ---------- Encoders ----------

inline void encodeStaticPrefix(
    const GameContext &gc,
    const RewardCursor &cur,
    bool inCombat,
    bool isCombatBoss,
    StaticPrefixObs &out
) {
    std::memset(&out, 0, sizeof(out));

    // Never leak A20 secondBoss before entering it!
    MonsterEncounter visibleBoss = gc.boss;
    if (inCombat && gc.curRoom == Room::BOSS && gc.info.encounter == gc.secondBoss &&
        gc.secondBoss != MonsterEncounter::INVALID) {
        visibleBoss = gc.secondBoss;
    }

    out.run_int[0] = inCombat ? 1 : 0;
    out.run_int[1] = static_cast<int>(gc.cc) + 1;
    out.run_int[2] = std::clamp(static_cast<int>(visibleBoss), 0, kEncounterVocab - 1);
    out.run_int[3] = static_cast<int>(gc.screenState);
    out.run_int[4] = (!inCombat && gc.screenState == ScreenState::EVENT_SCREEN)
        ? std::clamp(static_cast<int>(gc.curEvent), 0, kEventVocab - 1) : 0;
    out.run_int[5] = (!inCombat && gc.screenState == ScreenState::REWARDS) ? cur.stage : 0;
    out.run_int[6] = (!inCombat && gc.screenState == ScreenState::CARD_SELECT)
        ? static_cast<int>(gc.info.selectScreenType) : 0;
    out.run_int[7] = (gc.act == 4) ? 1 : 0;

    out.run_flt[0] = static_cast<float>(gc.ascension) / 20.0f;
    out.run_flt[1] = static_cast<float>(gc.act) / 4.0f;
    out.run_flt[2] = static_cast<float>(gc.floorNum) / 56.0f;
    out.run_flt[3] = static_cast<float>(gc.potionCapacity) / 5.0f;
    out.run_flt[4] = (!inCombat && gc.screenState == ScreenState::SHOP_ROOM)
        ? static_cast<float>(gc.info.shop.removeCost) / 200.0f : 0.0f;
    if (!inCombat && gc.screenState == ScreenState::EVENT_SCREEN) {
        out.run_flt[5] = static_cast<float>(gc.info.eventData) / 10.0f;
        out.run_flt[6] = static_cast<float>(gc.info.hpAmount0) / 100.0f;
        out.run_flt[7] = static_cast<float>(gc.info.hpAmount1) / 100.0f;
        out.run_flt[8] = static_cast<float>(gc.info.hpAmount2) / 100.0f;
        out.run_flt[9] = static_cast<float>(gc.info.phase) / 5.0f;
        out.run_flt[10] = static_cast<float>(gc.info.goldLoss) / 200.0f;
    }
    out.run_flt[11] = isCombatBoss ? 1.0f : 0.0f;

    // Master deck with permanent misc + Bottled Flame/Lightning/Tornado bindings (OBS-1015.5)
    const int dsz = std::min(static_cast<int>(gc.deck.size()), kMaxDeck);
    out.n_deck = dsz;
    for (int i = 0; i < dsz; ++i) {
        const auto &c = gc.deck.cards[i];
        out.deck_id[i] = static_cast<std::int16_t>(std::clamp(static_cast<int>(c.id), 0, kCardVocab - 1));
        out.deck_flt[i][0] = static_cast<float>(c.getUpgraded()) / 5.0f;
        const float misc = (c.id == CardId::RITUAL_DAGGER || c.id == CardId::GENETIC_ALGORITHM)
            ? static_cast<float>(c.misc) / 50.0f : 0.0f;
        out.deck_flt[i][1] = misc;
        out.deck_flt[i][2] = (gc.deck.bottleIdxs[0] == i) ? 1.0f : 0.0f;
        out.deck_flt[i][3] = (gc.deck.bottleIdxs[1] == i) ? 1.0f : 0.0f;
        out.deck_flt[i][4] = (gc.deck.bottleIdxs[2] == i) ? 1.0f : 0.0f;
    }

    // Held relic identities
    const int rsz = std::min(static_cast<int>(gc.relics.size()), kMaxRelics);
    out.n_relics = rsz;
    for (int i = 0; i < rsz; ++i) {
        const int rid = static_cast<int>(gc.relics.relics[i].id);
        out.relic_id[i] = static_cast<std::int16_t>(std::clamp(rid + 1, 1, kRelicVocab - 1));
    }

    // Full 15x7 map grid including Burning Elite & its buff type!
    if (gc.map) {
        bool reachable[15][7];
        computeMapReachable(gc, reachable);
        bool isChoice[7]{};
        const int nextY = gc.curMapNodeY + 1;
        if (!inCombat && gc.screenState == ScreenState::MAP_SCREEN && nextY >= 0 && nextY < 15) {
            for (int x : gc.getMapChoices()) {
                if (x >= 0 && x < 7) isChoice[x] = true;
            }
        }
        const int bx = gc.map->burningEliteX;
        const int by = gc.map->burningEliteY;
        const int bbuff = gc.map->burningEliteBuff;

        for (int y = 0; y < 15; ++y) {
            for (int x = 0; x < 7; ++x) {
                const auto &node = gc.map->getNode(x, y);
                const int idx = y * 7 + x;
                if (node.room == Room::NONE || node.room == Room::INVALID) {
                    out.map_room[idx] = 0;
                    continue;
                }
                out.map_room[idx] = static_cast<std::int16_t>(static_cast<int>(node.room) + 1);
                auto &f = out.map_flt[idx];
                f[0] = static_cast<float>(x) / 6.0f;
                f[1] = static_cast<float>(y) / 14.0f;
                f[2] = (x == gc.curMapNodeX && y == gc.curMapNodeY) ? 1.0f : 0.0f;
                f[3] = (y == nextY && isChoice[x]) ? 1.0f : 0.0f;
                f[4] = reachable[y][x] ? 1.0f : 0.0f;
                for (int e = 0; e < node.edgeCount; ++e) {
                    const int ex = node.edges[e];
                    if (ex >= 0 && ex < 7) f[5 + ex] = 1.0f;
                }
                if (x == bx && y == by && !gc.greenKey) {
                    f[12] = 1.0f;
                    if (bbuff >= 0 && bbuff < 4) f[13 + bbuff] = 1.0f;
                }
            }
        }
    }
}

inline void fillHpAndBaseResources(
    int curHp,
    int maxHp,
    int gold,
    const GameContext &gc,
    const std::array<Potion, 5> &potions,
    int potionCapacity,
    bool isExitVictory,
    bool isExitEscape,
    ResourcesObs &out
) {
    const float hp = static_cast<float>(std::max(0, curHp));
    const float mhp = static_cast<float>(std::max(1, maxHp));
    const float ratio = hp / mhp;

    // OBS-1015.1: independent unclamped curHp and maxHp tokens with true ratio!
    out.hp_cur_flt[0] = hp / 100.0f;
    out.hp_cur_flt[1] = std::log1p(hp) / 5.0f;
    out.hp_cur_flt[2] = ratio;

    out.hp_max_flt[0] = mhp / 100.0f;
    out.hp_max_flt[1] = std::log1p(mhp) / 5.0f;
    out.hp_max_flt[2] = ratio;

    const float g = static_cast<float>(std::max(0, gold));
    int occupiedCount = 0;
    std::array<std::int16_t, kMaxPotions> sortedPots{};
    for (int i = 0; i < std::min(potionCapacity, kMaxPotions); ++i) {
        if (isOccupiedPotion(potions[i])) {
            sortedPots[occupiedCount++] = static_cast<std::int16_t>(
                std::clamp(static_cast<int>(potions[i]), 0, kPotionVocab - 1));
        }
    }
    // OBS-1015.6: strictly permutation-invariant potion set for state/exit valuation!
    std::sort(sortedPots.begin(), sortedPots.begin() + occupiedCount);
    out.n_potions = occupiedCount;
    for (int i = 0; i < occupiedCount; ++i) {
        out.potion_set_id[i] = sortedPots[i];
    }

    out.res_flt[0] = g / 500.0f;
    out.res_flt[1] = std::log1p(g) / 7.0f;
    out.res_flt[2] = gc.redKey ? 1.0f : 0.0f;
    out.res_flt[3] = gc.greenKey ? 1.0f : 0.0f;
    out.res_flt[4] = gc.blueKey ? 1.0f : 0.0f;
    out.res_flt[5] = isExitVictory ? 1.0f : 0.0f;
    out.res_flt[6] = isExitEscape ? 1.0f : 0.0f;
    out.res_flt[7] = static_cast<float>(potionCapacity) / 5.0f;
    out.res_flt[8] = static_cast<float>(std::max(0, potionCapacity - occupiedCount)) / 5.0f;
}

inline void encodeOverworldResources(const GameContext &gc, ResourcesObs &out) {
    std::memset(&out, 0, sizeof(out));
    fillHpAndBaseResources(gc.curHp, gc.maxHp, gc.gold, gc, gc.potions, gc.potionCapacity,
                           false, false, out);
    int n = 0;
    for (const auto &r : gc.relics.relics) {
        if (n >= kMaxRelicCounters) break;
        const auto c = overworldRelicCounter(r);
        if (!c.emit) continue;
        out.rcounter_id[n] = static_cast<std::int16_t>(std::clamp(static_cast<int>(r.id) + 1, 1, kRelicVocab - 1));
        out.rcounter_flt[n][0] = c.value / 10.0f;
        out.rcounter_flt[n][1] = std::log1p(std::max(0.0f, c.value)) / 4.0f;
        out.rcounter_flt[n][2] = c.ready;
        out.rcounter_flt[n][3] = (c.value == 0.0f) ? 1.0f : 0.0f;
        ++n;
    }
    out.n_rcounters = n;
}

inline void encodeCombatResources(
    const GameContext &gc,
    const BattleContext &bc,
    bool isExit,
    ResourcesObs &out
) {
    std::memset(&out, 0, sizeof(out));
    int curHp = bc.player.curHp;
    int maxHp = bc.player.maxHp;
    int gold = bc.player.gold;
    bool exitVic = false;
    bool exitEsc = false;
    if (isExit) {
        const auto prev = previewPostCombatResources(gc, bc);
        curHp = prev.hp;
        maxHp = prev.maxHp;
        gold = prev.gold;
        exitVic = (bc.outcome == Outcome::PLAYER_VICTORY);
        exitEsc = (bc.outcome == Outcome::PLAYER_ESCAPE);
    }
    fillHpAndBaseResources(curHp, maxHp, gold, gc, bc.potions, bc.potionCapacity,
                           exitVic, exitEsc, out);
    int n = 0;
    for (const auto &r : gc.relics.relics) {
        if (n >= kMaxRelicCounters) break;
        const auto c = combatRelicCounter(r, bc, isExit);
        if (!c.emit) continue;
        out.rcounter_id[n] = static_cast<std::int16_t>(std::clamp(static_cast<int>(r.id) + 1, 1, kRelicVocab - 1));
        out.rcounter_flt[n][0] = c.value / 10.0f;
        out.rcounter_flt[n][1] = std::log1p(std::max(0.0f, c.value)) / 4.0f;
        out.rcounter_flt[n][2] = c.ready;
        out.rcounter_flt[n][3] = (c.value == 0.0f) ? 1.0f : 0.0f;
        ++n;
    }
    out.n_rcounters = n;
}

// Compute legal atomic combat actions + write into CombatBoardObs (also used by MCTS!)
inline void encodeCombatBoard(
    const GameContext &gc,
    const BattleContext &bc,
    std::uint16_t pendingMultiMask,
    CombatBoardObs &out
) {
    std::memset(&out, 0, sizeof(out));
    encodeCombatResources(gc, bc, false, out.res);

    const auto &p = bc.player;
    const bool hasDome = p.hasRelic<RelicId::RUNIC_DOME>();
    const bool inSelect = (bc.inputState == InputState::CARD_SELECT);
    const bool isMulti = inSelect && bc.cardSelectInfo.isMultiSelection();
    int selectedCount = 0;
    if (isMulti) {
        for (int i = 0; i < 16; ++i) {
            if (pendingMultiMask & (1u << i)) ++selectedCount;
        }
    }

    // Player scalars (28) + statuses (86) + just_applied (6) = 120
    float *pf = out.player_flt;
    pf[0] = static_cast<float>(p.block) / 50.0f;
    pf[1] = std::log1p(static_cast<float>(std::max(0, p.block))) / 5.0f;
    pf[2] = static_cast<float>(p.energy) / 10.0f;
    pf[3] = static_cast<float>(p.energyPerTurn) / 10.0f;   // Exposes Berserk!
    pf[4] = static_cast<float>(p.cardDrawPerTurn) / 10.0f;
    pf[5] = static_cast<float>(bc.turn) / 20.0f;
    pf[6] = static_cast<float>(p.cardsPlayedThisTurn) / 10.0f;
    pf[7] = static_cast<float>(p.attacksPlayedThisTurn) / 10.0f;
    pf[8] = static_cast<float>(p.skillsPlayedThisTurn) / 10.0f;
    pf[9] = static_cast<float>(p.cardsDiscardedThisTurn) / 10.0f;
    pf[10] = static_cast<float>(p.timesDamagedThisCombat) / 10.0f;
    pf[11] = static_cast<float>(p.lastAttackUnblockedDamage) / 50.0f;
    pf[12] = static_cast<float>(p.bombDamage(1)) / 50.0f;
    pf[13] = static_cast<float>(p.bombDamage(2)) / 50.0f;
    pf[14] = static_cast<float>(p.bombDamage(3)) / 50.0f;
    pf[15] = static_cast<float>(p.combustHpLoss) / 5.0f;
    pf[16] = static_cast<float>(p.panacheCounter) / 5.0f;
    pf[17] = static_cast<float>(p.orangePelletsCardTypesPlayed.count()) / 3.0f;
    pf[18] = (gc.curRoom == Room::BOSS) ? 1.0f : 0.0f;
    pf[19] = (gc.curRoom == Room::ELITE) ? 1.0f : 0.0f;
    pf[20] = p.bloodied ? 1.0f : 0.0f;
    pf[21] = p.redSkullActive ? 1.0f : 0.0f;
    pf[22] = p.hasStatus<PlayerStatus::SURROUNDED>()
        ? static_cast<float>(std::clamp<int>(p.lastTargetedMonster, 0, 4)) / 4.0f : -1.0f;
    pf[23] = (p.hasRelic<RelicId::PEN_NIB>() && (p.penNibCounter == -1 || p.penNibCounter >= 9))
        ? 1.0f : 0.0f;
    pf[24] = inSelect ? 1.0f : 0.0f;
    pf[25] = inSelect ? static_cast<float>(bc.cardSelectInfo.pickCount) / 10.0f : 0.0f;
    pf[26] = (inSelect && bc.cardSelectInfo.canPickZero) ? 1.0f : 0.0f;
    pf[27] = (inSelect && bc.cardSelectInfo.canPickAnyNumber) ? 1.0f : 0.0f;

    for (int s = 1; s <= 86; ++s) {
        pf[28 + (s - 1)] = static_cast<float>(playerStatusValue(p, s)) / 10.0f;
    }
    // First 6 PlayerStatus enums (1..6) are justApplied debuffs/turn statuses
    for (int s = 1; s <= 6; ++s) {
        pf[28 + 86 + (s - 1)] = (p.justAppliedBits & (1u << s)) ? 1.0f : 0.0f;
    }

    // --- v22 multi-character extension (indices 120..219; indices 0..119 remain v21 bit-exact!) ---
    // 120..129: new PlayerStatus enums 87..96
    for (int s = 87; s <= 96; ++s) {
        pf[120 + (s - 87)] = static_cast<float>(playerStatusValue(p, s)) / 10.0f;
    }
    // 130..133: Watcher stance one-hot [NEUTRAL, CALM, WRATH, DIVINITY]
    const int stanceIdx = static_cast<int>(p.stance);
    if (stanceIdx >= 0 && stanceIdx < 4) pf[130 + stanceIdx] = 1.0f;
    // 134..149: Class-specific combat counters
    pf[134] = static_cast<float>(p.totalMantraGained) / 20.0f;
    if (p.lastCardTypePlayed == CardType::ATTACK) pf[135] = 1.0f;
    else if (p.lastCardTypePlayed == CardType::SKILL) pf[136] = 1.0f;
    else if (p.lastCardTypePlayed == CardType::POWER) pf[137] = 1.0f;
    else if (p.lastCardTypePlayed != CardType::INVALID) pf[138] = 1.0f;
    pf[139] = static_cast<float>(p.devaFormEnergyPerTurn) / 10.0f;
    pf[140] = static_cast<float>(p.echoFormCardsDoubled) / 5.0f;
    pf[141] = static_cast<float>(p.orbSlots) / 10.0f;
    pf[142] = static_cast<float>(p.orbsChanneledThisCombat) / 20.0f;
    pf[143] = static_cast<float>(p.frostChanneledThisCombat) / 10.0f;
    pf[144] = static_cast<float>(p.lightningChanneledThisCombat) / 10.0f;
    pf[145] = static_cast<float>(p.clawBonus) / 20.0f;
    pf[146] = static_cast<float>(p.powersPlayedThisCombat) / 10.0f;
    pf[147] = p.hoveringKiteTriggeredThisTurn ? 1.0f : 0.0f;
    pf[148] = p.emotionChipTriggered ? 1.0f : 0.0f;
    pf[149] = static_cast<float>(p.nightmareCards.size()) / 5.0f;
    // 150..219: 10 ordered Orb slots x 7 floats [slot_active, lightning, frost, dark, plasma, passive/20, evoke/20]
    for (int oi = 0; oi < Player::MAX_ORB_SLOTS; ++oi) {
        float *of = pf + 150 + oi * 7;
        if (oi < p.orbSlots) {
            of[0] = 1.0f;
            if (oi < p.orbCount) {
                const auto &orb = p.orbs[oi];
                if (orb.type == Orb::LIGHTNING) of[1] = 1.0f;
                else if (orb.type == Orb::FROST) of[2] = 1.0f;
                else if (orb.type == Orb::DARK) of[3] = 1.0f;
                else if (orb.type == Orb::FUSION) of[4] = 1.0f;
                of[5] = static_cast<float>(orb.passiveAmount(p.focus)) / 20.0f;
                of[6] = static_cast<float>(orb.evokeAmount(p.focus)) / 20.0f;
            }
        }
    }
    // 220..227: combat damage latches, per-type Orange Pellets bits, public incoming totals (0 under Runic Dome), hasDome
    pf[220] = p.damagedThisTurn ? 1.0f : 0.0f;
    pf[221] = p.damagedLastTurn ? 1.0f : 0.0f;
    pf[222] = p.orangePelletsCardTypesPlayed.test(0) ? 1.0f : 0.0f;
    pf[223] = p.orangePelletsCardTypesPlayed.test(1) ? 1.0f : 0.0f;
    pf[224] = p.orangePelletsCardTypesPlayed.test(2) ? 1.0f : 0.0f;
    pf[227] = hasDome ? 1.0f : 0.0f;

    // Hand cards (base + engine-computed player-side effective damage/block/hits/AOE/type)
    const int hsz = std::min(bc.cards.cardsInHand, kMaxHand);
    out.n_hand = hsz;
    const bool playAllowed = (!inSelect && bc.isCardPlayAllowed());
    for (int i = 0; i < hsz; ++i) {
        const auto &c = bc.cards.hand[i];
        out.hand_id[i] = static_cast<std::int16_t>(std::clamp(static_cast<int>(c.getId()), 0, kCardVocab - 1));
        auto &hf = out.hand_flt[i];
        const int effCost = c.isFreeToPlay(bc) ? 0 : static_cast<int>(c.costForTurn);
        const int effBaseDmg = cardEffectiveBaseDamage(c, bc);
        const int effDmg = playerSideCardDamage(c, bc, effBaseDmg);
        const int effBlk = cardEffectiveBlockGain(c, bc);
        const int hits = cardHitCount(c, bc);
        const CardType ctype = c.getType();
        const bool cardExhausts = c.doesExhaust() ||
            (ctype == CardType::SKILL && p.hasStatus<PlayerStatus::CORRUPTION>());
        hf[0] = static_cast<float>(c.getUpgradeCount()) / 5.0f;
        hf[1] = static_cast<float>(effCost) / 5.0f;
        hf[2] = static_cast<float>(c.cost) / 5.0f;
        hf[3] = c.isXCost() ? 1.0f : 0.0f;
        hf[4] = c.isFreeToPlay(bc) ? 1.0f : 0.0f;
        hf[5] = (playAllowed && c.canUseOnAnyTarget(bc)) ? 1.0f : 0.0f;
        hf[6] = static_cast<float>(cardInstanceBaseDamage(c)) / 50.0f;
        hf[7] = static_cast<float>(cardInstanceBaseBlock(c)) / 50.0f;
        hf[8] = static_cast<float>(c.specialData) / 50.0f;
        hf[9] = static_cast<float>(c.cachedBaseDamage) / 50.0f;
        hf[10] = c.retain ? 1.0f : 0.0f;
        hf[11] = cardExhausts ? 1.0f : 0.0f;
        hf[12] = c.isEthereal() ? 1.0f : 0.0f;
        hf[13] = (isMulti && (pendingMultiMask & (1u << i))) ? 1.0f : 0.0f;
        hf[14] = static_cast<float>(effDmg) / 50.0f;
        hf[15] = static_cast<float>(effBlk) / 50.0f;
        hf[16] = static_cast<float>(hits) / 10.0f;
        hf[17] = (ctype == CardType::ATTACK && cardIsAoeAttack(c.getId())) ? 1.0f : 0.0f;
        hf[18] = (ctype == CardType::ATTACK) ? 1.0f : 0.0f;
        hf[19] = (ctype == CardType::SKILL) ? 1.0f : 0.0f;
        hf[20] = (ctype == CardType::POWER) ? 1.0f : 0.0f;
        hf[21] = (ctype == CardType::STATUS || ctype == CardType::CURSE) ? 1.0f : 0.0f;
    }

    // Enemies (unclamped HP + maxHP + moveHistory[0..2] + miscInfo + Runic Dome mask!)
    const int msz = std::min(bc.monsters.monsterCount, kMaxEnemies);
    out.n_enemies = msz;
    int totalIncomingDmg = 0;
    for (int i = 0; i < msz; ++i) {
        const auto &m = bc.monsters.arr[i];
        if (m.id == MonsterId::INVALID) continue;
        const bool alive = !m.isDeadOrEscaped();
        const auto dmgInfo = m.getMoveBaseDamage(bc);
        const int baseDmg = (alive && dmgInfo.damage > 0) ? dmgInfo.damage : 0;
        const int adjDmg = baseDmg > 0 ? m.getIntentDamage(bc, baseDmg) : 0;
        const int enemyTotalDmg = (alive && adjDmg > 0)
            ? (adjDmg * std::max(1, dmgInfo.attackCount)) : 0;
        if (!hasDome) {
            totalIncomingDmg += enemyTotalDmg;
        }

        out.enemy_int[i][0] = static_cast<std::int16_t>(std::clamp(static_cast<int>(m.id), 0, kMonsterVocab - 1));
        out.enemy_int[i][1] = (hasDome || !alive) ? 0
            : static_cast<std::int16_t>(std::clamp(static_cast<int>(m.moveHistory[0]), 0, kMoveVocab - 1));
        out.enemy_int[i][2] = static_cast<std::int16_t>(std::clamp(static_cast<int>(m.moveHistory[1]), 0, kMoveVocab - 1));
        out.enemy_int[i][3] = static_cast<std::int16_t>(std::clamp(static_cast<int>(m.moveHistory[2]), 0, kMoveVocab - 1));
        out.enemy_int[i][4] = (hasDome || !alive) ? 0 : static_cast<std::int16_t>(getIntentCategory(m, baseDmg));

        auto &ef = out.enemy_flt[i];
        const float mhp = static_cast<float>(std::max(1, m.maxHp));
        const float chp = static_cast<float>(std::max(0, m.curHp));
        ef[0] = alive ? 1.0f : 0.0f;
        ef[1] = m.isTargetable() ? 1.0f : 0.0f;
        ef[2] = chp / 200.0f;                 // Unclamped!
        ef[3] = std::log1p(chp) / 7.0f;
        ef[4] = mhp / 200.0f;                 // Unclamped max_hp!
        ef[5] = std::log1p(mhp) / 7.0f;
        ef[6] = chp / mhp;
        ef[7] = static_cast<float>(m.block) / 50.0f;
        ef[8] = (hasDome || !alive) ? 0.0f : static_cast<float>(adjDmg) / 50.0f;
        ef[9] = (hasDome || !alive) ? 0.0f : static_cast<float>(dmgInfo.attackCount) / 10.0f;
        ef[10] = m.isHalfDead() ? 1.0f : 0.0f;
        ef[11] = (m.statusBits & (1ULL << static_cast<int>(MonsterStatus::ASLEEP))) ? 1.0f : 0.0f;
        ef[12] = (p.hasStatus<PlayerStatus::SURROUNDED>() &&
                  p.lastTargetedMonster != i &&
                  !bc.monsters.arr[std::clamp<int>(p.lastTargetedMonster, 0, kMaxEnemies - 1)].isDeadOrEscaped())
            ? 1.0f : 0.0f;
        ef[13] = hasDome ? 0.0f : static_cast<float>(m.miscInfo) / 20.0f;
        ef[14] = static_cast<float>(m.thiefGoldAmount) / 50.0f;
        ef[15] = static_cast<float>(std::max(0, m.hexaghostDividerDamage)) / 20.0f;
        ef[16] = static_cast<float>(m.moveHistory[1] != MonsterMoveId::INVALID) +
                 static_cast<float>(m.moveHistory[2] != MonsterMoveId::INVALID);

        for (int s = 0; s < 43; ++s) {
            ef[17 + s] = static_cast<float>(monsterStatusVal(m, s)) / 10.0f;
        }
        ef[60] = (!hasDome && m.escapeNext) ? 1.0f : 0.0f;
        ef[61] = static_cast<float>(m.thiefSlashCount) / 5.0f;
        ef[62] = hasDome ? 0.0f : static_cast<float>(enemyTotalDmg) / 100.0f;
    }
    pf[225] = hasDome ? 0.0f : static_cast<float>(totalIncomingDmg) / 100.0f;
    pf[226] = hasDome ? 0.0f : static_cast<float>(std::max(0, totalIncomingDmg - p.block)) / 100.0f;

    // OBS-1015.3: Known draw pile top (drawPile.back() is next card drawn!)
    const int drawSize = static_cast<int>(bc.cards.drawPile.size());
    const int known = p.hasRelic<RelicId::FROZEN_EYE>()
        ? drawSize
        : std::clamp(bc.cards.knownDrawTop, 0, drawSize);
    const int nTop = std::min(known, kMaxKnownTop);
    out.n_known_top = nTop;
    for (int k = 0; k < nTop; ++k) {
        const auto &c = bc.cards.drawPile[drawSize - 1 - k];
        out.known_top_id[k] = static_cast<std::int16_t>(std::clamp(static_cast<int>(c.getId()), 0, kCardVocab - 1));
        out.known_top_flt[k][0] = static_cast<float>(c.getUpgradeCount()) / 5.0f;
        out.known_top_flt[k][1] = static_cast<float>(c.cost) / 5.0f;
        out.known_top_flt[k][2] = static_cast<float>(cardInstanceBaseDamage(c)) / 50.0f;
        out.known_top_flt[k][3] = static_cast<float>(cardInstanceBaseBlock(c)) / 50.0f;
        out.known_top_flt[k][4] = static_cast<float>(c.specialData) / 50.0f;
    }

    // Bronze Automaton stasis cards
    int nStasis = 0;
    for (int i = 0; i < 2; ++i) {
        const auto &c = bc.cards.stasisCards[i];
        if (c.id == CardId::INVALID) continue;
        out.stasis_id[nStasis] = static_cast<std::int16_t>(std::clamp(static_cast<int>(c.id), 0, kCardVocab - 1));
        out.stasis_flt[nStasis][0] = static_cast<float>(c.getUpgradeCount()) / 5.0f;
        out.stasis_flt[nStasis][1] = static_cast<float>(c.cost) / 5.0f;
        out.stasis_flt[nStasis][2] = static_cast<float>(c.specialData) / 50.0f;
        ++nStasis;
    }
    out.n_stasis = nStasis;

    // Compact pile bags: zone 0 = hidden draw (excluding emitted known_top!), 1 = discard, 2 = exhaust
    const int hiddenDrawCount = std::max(0, drawSize - nTop);
    out.pile_totals[0] = static_cast<float>(hiddenDrawCount) / 30.0f;
    out.pile_totals[1] = static_cast<float>(bc.cards.discardPile.size()) / 30.0f;
    out.pile_totals[2] = static_cast<float>(bc.cards.exhaustPile.size()) / 30.0f;

    int pe = 0;
    auto packPile = [&](int zone, const auto &pile, int count) {
        // Small stack-allocated aggregation (max unique card IDs in a pile is typically 5..25)
        std::array<std::int16_t, 64> ids{};
        std::array<int, 64> cnts{};
        std::array<int, 64> upCnts{};
        std::array<int, 64> upSums{};
        int uniq = 0;
        for (int i = 0; i < count; ++i) {
            const std::int16_t cid = static_cast<std::int16_t>(
                std::clamp(static_cast<int>(pile[i].getId()), 0, kCardVocab - 1));
            const int u = pile[i].getUpgradeCount();
            int pos = -1;
            for (int j = 0; j < uniq; ++j) {
                if (ids[j] == cid) { pos = j; break; }
            }
            if (pos < 0) {
                if (uniq >= 64) continue;
                pos = uniq++;
                ids[pos] = cid;
            }
            ++cnts[pos];
            if (u > 0) {
                ++upCnts[pos];
                upSums[pos] += u;
            }
        }
        // Sort by card id so pile bag order is 100% invariant to hidden shuffle order!
        std::array<int, 64> ord{};
        for (int j = 0; j < uniq; ++j) ord[j] = j;
        std::sort(ord.begin(), ord.begin() + uniq, [&](int a, int b) { return ids[a] < ids[b]; });
        for (int k = 0; k < uniq && pe < kMaxPileEntries; ++k) {
            const int j = ord[k];
            out.pile_zone[pe] = static_cast<std::int8_t>(zone);
            out.pile_card_id[pe] = ids[j];
            out.pile_flt[pe][0] = static_cast<float>(cnts[j]) / 10.0f;
            out.pile_flt[pe][1] = static_cast<float>(upCnts[j]) / 10.0f;
            out.pile_flt[pe][2] = static_cast<float>(upSums[j]) / 10.0f;
            ++pe;
        }
    };
    packPile(0, bc.cards.drawPile, hiddenDrawCount);
    packPile(1, bc.cards.discardPile, static_cast<int>(bc.cards.discardPile.size()));
    packPile(2, bc.cards.exhaustPile, static_cast<int>(bc.cards.exhaustPile.size()));
    out.n_pile_entries = pe;

    // Physical potion IDs (used ONLY by potion action tokens in A)
    for (int i = 0; i < std::min(bc.potionCapacity, kMaxPotions); ++i) {
        out.pot_phys_id[i] = isOccupiedPotion(bc.potions[i])
            ? static_cast<std::int16_t>(std::clamp(static_cast<int>(bc.potions[i]), 0, kPotionVocab - 1))
            : 0;
    }

    // Legal atomic combat actions + engine-computed deterministic consequences
    int nl = 0;
    auto pushAction = [&](int aid, int verb, int src, int tgt) {
        if (nl >= kMaxCombatLegal) return;
        out.legal_action_id[nl] = static_cast<std::int16_t>(aid);
        out.legal_verb[nl] = static_cast<std::int8_t>(verb);
        out.legal_src[nl] = static_cast<std::int16_t>(src);
        out.legal_tgt[nl] = static_cast<std::int8_t>(tgt);
        if ((verb == 1 || verb == 2) && src >= 0 && src < hsz) {
            fillPlayCardActionFeatures(bc.cards.hand[src], bc, (verb == 2) ? tgt : -1, out.legal_act_flt[nl]);
        }
        ++nl;
    };

    if (bc.outcome == Outcome::UNDECIDED) {
        if (bc.inputState == InputState::PLAYER_NORMAL) {
            pushAction(kCombatEndTurn, 0, -1, -1);
            if (bc.isCardPlayAllowed()) {
                for (int h = 0; h < hsz; ++h) {
                    const auto &c = bc.cards.hand[h];
                    if (!c.canUseOnAnyTarget(bc)) continue;
                    if (c.requiresTarget()) {
                        for (int t = 0; t < msz; ++t) {
                            if (bc.monsters.arr[t].isTargetable() && c.canUse(bc, t, false)) {
                                pushAction(kCombatPlayTargeted + h * 5 + t, 2, h, t);
                            }
                        }
                    } else if (c.canUse(bc, 0, false)) {
                        pushAction(kCombatPlayUntargeted + h, 1, h, -1);
                    }
                }
            }
            for (int pi = 0; pi < std::min(bc.potionCapacity, kMaxPotions); ++pi) {
                const Potion pot = bc.potions[pi];
                if (!isOccupiedPotion(pot) || !bc.canDrinkPotion(pi)) continue;
                if (potionRequiresTarget(pot)) {
                    for (int t = 0; t < msz; ++t) {
                        if (bc.monsters.arr[t].isTargetable()) {
                            pushAction(kCombatPotTargeted + pi * 5 + t, 4, pi, t);
                        }
                    }
                } else {
                    pushAction(kCombatPotUntargeted + pi, 3, pi, -1);
                }
            }
        } else if (bc.inputState == InputState::CARD_SELECT) {
            out.select_task = static_cast<std::int16_t>(
                std::clamp(static_cast<int>(bc.cardSelectInfo.cardSelectTask), 0, kSelectTaskVocab - 1));
            const auto choices = sts::search::combatChoices(bc, sts::search::CombatChoiceContract::NativeHandles);
            if (static_cast<int>(choices.cards.size()) > kMaxSelect) {
                throw std::runtime_error(
                    "v2 combat select capacity " + std::to_string(kMaxSelect) +
                    " exceeded after equivalence: " + std::to_string(choices.cards.size()) + " distinct");
            }
            out.select_zone = static_cast<std::int16_t>(choices.zone);
            const int nch = static_cast<int>(choices.cards.size());
            out.n_select = nch;

            auto fillSelectCardStats = [&](int i, const sts::search::CombatChoice &ch) {
                if (ch.skip || choices.zone <= 0) return;
                const CardInstance inst = sts::search::combatChoiceCard(bc, choices.zone, ch.nativeIndex);
                const int effDmg = playerSideCardDamage(inst, bc, cardEffectiveBaseDamage(inst, bc));
                const int effBlk = cardEffectiveBlockGain(inst, bc);
                out.select_flt[i][5] = static_cast<float>(effDmg) / 50.0f;
                out.select_flt[i][6] = static_cast<float>(effBlk) / 50.0f;
                out.select_flt[i][7] = static_cast<float>(inst.specialData) / 50.0f;
            };

            if (isMulti) {
                const int maxPick = std::max(0, std::min(nch, bc.cardSelectInfo.pickCount));
                const bool canConfirm = bc.cardSelectInfo.canPickZero
                    || bc.cardSelectInfo.canPickAnyNumber
                    || selectedCount >= maxPick;
                for (int i = 0; i < nch; ++i) {
                    const auto &ch = choices.cards[i];
                    const bool picked = (pendingMultiMask & (1u << i)) != 0;
                    out.select_id[i] = static_cast<std::int16_t>(std::clamp(static_cast<int>(ch.id), 0, kCardVocab - 1));
                    out.select_flt[i][0] = static_cast<float>(ch.upgrades) / 5.0f;
                    out.select_flt[i][1] = static_cast<float>(ch.cost) / 5.0f;
                    out.select_flt[i][2] = 0.0f;
                    out.select_flt[i][3] = 0.0f;
                    out.select_flt[i][4] = picked ? 1.0f : 0.0f;
                    fillSelectCardStats(i, ch);
                    if (!picked && selectedCount < maxPick) {
                        pushAction(combatPickCardActionId(i), 5, i, -1);
                    }
                }
                if (canConfirm || nl == 0) {
                    pushAction(kCombatConfirmSelect, 6, -1, -1);
                }
            } else {
                for (int i = 0; i < nch; ++i) {
                    const auto &ch = choices.cards[i];
                    out.select_id[i] = static_cast<std::int16_t>(std::clamp(static_cast<int>(ch.id), 0, kCardVocab - 1));
                    out.select_flt[i][0] = static_cast<float>(ch.upgrades) / 5.0f;
                    out.select_flt[i][1] = static_cast<float>(ch.cost) / 5.0f;
                    out.select_flt[i][2] = 0.0f;
                    out.select_flt[i][3] = ch.skip ? 1.0f : 0.0f;
                    out.select_flt[i][4] = 0.0f;
                    fillSelectCardStats(i, ch);
                    pushAction(combatPickCardActionId(i), 5, i, -1);
                }
            }
        }
    }
    out.n_legal = nl;
}

}  // namespace sts::v2
