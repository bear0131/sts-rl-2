#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "combat/BattleContext.h"
#include "combat/CardInstance.h"
#include "constants/Cards.h"
#include "constants/Relics.h"
#include "game/CombatExitRelics.h"
#include "game/GameContext.h"

namespace sts::v2 {

// Per-instance printed/grown base damage (no strength/vulnerable/weak/lethal
// computation — strictly card-text base value plus permanent/combat card growth).
inline int cardInstanceBaseDamage(const CardInstance &c) {
    const CardId id = c.getId();
    const int up = c.isUpgraded() ? 1 : 0;
    switch (id) {
        case CardId::RAMPAGE:
            return 8 + static_cast<int>(c.specialData);
        case CardId::RITUAL_DAGGER:
            return static_cast<int>(c.specialData);
        case CardId::GLASS_KNIFE:
            return std::max(0, (up ? 12 : 8) - static_cast<int>(c.specialData));
        case CardId::WINDMILL_STRIKE:
            return (up ? 10 : 7) + static_cast<int>(c.specialData);
        case CardId::SEARING_BLOW: {
            const int n = std::max(0, c.getUpgradeCount());
            return 12 + (n * (n + 7)) / 2;
        }
        case CardId::MIND_BLAST:
            return std::max(0, static_cast<int>(c.cachedBaseDamage));
        default: {
            const int raw = static_cast<int>(sts::cardBaseDamage[up][static_cast<int>(id)]);
            return raw > 0 ? raw : 0;
        }
    }
}

// Per-instance printed/grown base block (Ironclad + Colorless/Event/Other).
inline int cardInstanceBaseBlock(const CardInstance &c) {
    const CardId id = c.getId();
    const int up = c.isUpgraded() ? 1 : 0;
    switch (id) {
        case CardId::GENETIC_ALGORITHM:
            return std::max(0, static_cast<int>(c.specialData));
        case CardId::DEFEND_RED:
        case CardId::DEFEND_GREEN:
        case CardId::DEFEND_BLUE:
        case CardId::DEFEND_PURPLE:
            return up ? 8 : 5;
        case CardId::ARMAMENTS:
            return 5;
        case CardId::IRON_WAVE:
            return up ? 7 : 5;
        case CardId::SHRUG_IT_OFF:
            return up ? 11 : 8;
        case CardId::TRUE_GRIT:
            return up ? 9 : 7;
        case CardId::FLAME_BARRIER:
            return up ? 16 : 12;
        case CardId::GHOSTLY_ARMOR:
            return up ? 13 : 10;
        case CardId::POWER_THROUGH:
            return up ? 20 : 15;
        case CardId::SECOND_WIND:
            return up ? 7 : 5;
        case CardId::SENTINEL:
            return up ? 8 : 5;
        case CardId::IMPERVIOUS:
            return up ? 40 : 30;
        case CardId::GOOD_INSTINCTS:
            return up ? 9 : 6;
        case CardId::FINESSE:
            return up ? 4 : 2;
        case CardId::PANIC_BUTTON:
            return up ? 40 : 30;
        case CardId::SAFETY:
            return up ? 16 : 12;
        case CardId::BACKFLIP:
            return up ? 8 : 5;
        case CardId::BLUR:
            return up ? 8 : 5;
        case CardId::CLOAK_AND_DAGGER:
            return 6;
        case CardId::DASH:
            return up ? 13 : 10;
        case CardId::DEFLECT:
            return up ? 7 : 4;
        case CardId::DODGE_AND_ROLL:
            return up ? 6 : 4;
        case CardId::ESCAPE_PLAN:
            return up ? 5 : 3;
        case CardId::LEG_SWEEP:
            return up ? 14 : 11;
        case CardId::SURVIVOR:
            return up ? 11 : 8;
        case CardId::AUTO_SHIELDS:
            return up ? 15 : 11;
        case CardId::BOOT_SEQUENCE:
            return up ? 13 : 10;
        case CardId::CHARGE_BATTERY:
            return up ? 10 : 7;
        case CardId::LEAP:
            return up ? 12 : 9;
        case CardId::REINFORCED_BODY:
            return up ? 9 : 7;
        case CardId::STACK:
            return up ? 3 : 0;
        case CardId::STEAM_BARRIER:
            return std::max(0, (up ? 8 : 6) - static_cast<int>(c.specialData));
        case CardId::EVALUATE:
            return up ? 10 : 6;
        case CardId::HALT:
            return up ? 4 : 3;
        case CardId::PROTECT:
            return up ? 16 : 12;
        case CardId::SANCTITY:
            return up ? 9 : 6;
        case CardId::SPIRIT_SHIELD:
            return up ? 4 : 3;
        case CardId::THIRD_EYE:
            return up ? 9 : 7;
        case CardId::WALLOP:
            return 0;
        default:
            return 0;
    }
}

// Persistent cross-combat counter relics whose counter token MUST always be
// emitted when held — even when the counter is 0 — to distinguish unheld vs 0.
inline bool isPersistentCounterRelic(RelicId id) {
    switch (id) {
        case RelicId::PEN_NIB:
        case RelicId::LIZARD_TAIL:
        case RelicId::HAPPY_FLOWER:
        case RelicId::INCENSE_BURNER:
        case RelicId::INK_BOTTLE:
        case RelicId::INSERTER:
        case RelicId::NUNCHAKU:
        case RelicId::SUNDIAL:
        case RelicId::NEOWS_LAMENT:
        case RelicId::MATRYOSHKA:
        case RelicId::MAW_BANK:
        case RelicId::OMAMORI:
        case RelicId::WING_BOOTS:
        case RelicId::TINY_CHEST:
        case RelicId::GIRYA:
        case RelicId::ANCIENT_TEA_SET:
        case RelicId::NLOTHS_HUNGRY_FACE:
        case RelicId::CENTENNIAL_PUZZLE:
            return true;
        default:
            return false;
    }
}

struct CanonicalRelicCounter {
    float value = 0.0f;    // Raw numeric progress (Pen Nib: 0..9; Lizard Tail: 0 or 1)
    float ready = 0.0f;    // Binary "ready/armed" flag (Pen Nib == 9; Lizard Tail == 1; Tea Set > 0; Centennial == 1)
    bool emit = false;
};

// Unified relic counter readout on overworld screens (map/reward/shop/rest/event).
inline CanonicalRelicCounter overworldRelicCounter(const RelicInstance &r) {
    CanonicalRelicCounter out;
    if (!isPersistentCounterRelic(r.id) && r.data == 0) {
        return out;
    }
    out.emit = true;
    switch (r.id) {
        case RelicId::PEN_NIB: {
            const int c = (r.data == -1 || r.data >= 9) ? 9 : std::max(0, r.data);
            out.value = static_cast<float>(c);
            out.ready = (c == 9) ? 1.0f : 0.0f;
            break;
        }
        case RelicId::LIZARD_TAIL: {
            const bool avail = (r.data != 0);
            out.value = avail ? 1.0f : 0.0f;
            out.ready = avail ? 1.0f : 0.0f;
            break;
        }
        case RelicId::CENTENNIAL_PUZZLE:
            out.value = 1.0f;
            out.ready = 1.0f;
            break;
        case RelicId::ANCIENT_TEA_SET:
            out.value = (r.data > 0) ? 1.0f : 0.0f;
            out.ready = (r.data > 0) ? 1.0f : 0.0f;
            break;
        case RelicId::MAW_BANK:
            out.value = (r.data != 0) ? 1.0f : 0.0f;
            out.ready = (r.data != 0) ? 1.0f : 0.0f;
            break;
        default:
            out.value = static_cast<float>(std::max(0, r.data));
            out.ready = (r.data > 0) ? 1.0f : 0.0f;
            break;
    }
    return out;
}

// Unified relic counter readout during live combat OR at combat exit anchor.
// At combat exit (`isExit == true`), combat-only counters are cleared and
// cross-combat counters match what applyCombatExitRelics writes to GameContext!
inline CanonicalRelicCounter combatRelicCounter(
    const RelicInstance &r,
    const BattleContext &bc,
    bool isExit
) {
    CanonicalRelicCounter out;
    const auto &p = bc.player;
    const bool persistent = isPersistentCounterRelic(r.id);

    switch (r.id) {
        case RelicId::PEN_NIB: {
            const int raw = p.penNibCounter;
            const int c = (raw == -1 || raw >= 9) ? 9 : std::max(0, raw);
            out.emit = true;
            out.value = static_cast<float>(c);
            out.ready = (c == 9) ? 1.0f : 0.0f;
            return out;
        }
        case RelicId::LIZARD_TAIL: {
            const bool avail = p.hasRelic<RelicId::LIZARD_TAIL>();
            out.emit = true;
            out.value = avail ? 1.0f : 0.0f;
            out.ready = avail ? 1.0f : 0.0f;
            return out;
        }
        case RelicId::HAPPY_FLOWER:
            out.emit = true;
            out.value = static_cast<float>(std::max(0, static_cast<int>(p.happyFlowerCounter)));
            out.ready = (p.happyFlowerCounter >= 2) ? 1.0f : 0.0f;
            return out;
        case RelicId::INCENSE_BURNER:
            out.emit = true;
            out.value = static_cast<float>(std::max(0, static_cast<int>(p.incenseBurnerCounter)));
            out.ready = (p.incenseBurnerCounter >= 5) ? 1.0f : 0.0f;
            return out;
        case RelicId::INK_BOTTLE:
            out.emit = true;
            out.value = static_cast<float>(std::max(0, static_cast<int>(p.inkBottleCounter)));
            out.ready = (p.inkBottleCounter >= 9) ? 1.0f : 0.0f;
            return out;
        case RelicId::INSERTER:
            out.emit = true;
            out.value = static_cast<float>(std::max(0, static_cast<int>(p.inserterCounter)));
            out.ready = (p.inserterCounter >= 1) ? 1.0f : 0.0f;
            return out;
        case RelicId::NUNCHAKU:
            out.emit = true;
            out.value = static_cast<float>(std::max(0, static_cast<int>(p.nunchakuCounter)));
            out.ready = (p.nunchakuCounter >= 9) ? 1.0f : 0.0f;
            return out;
        case RelicId::SUNDIAL:
            out.emit = true;
            out.value = static_cast<float>(std::max(0, static_cast<int>(p.sundialCounter)));
            out.ready = (p.sundialCounter >= 2) ? 1.0f : 0.0f;
            return out;
        case RelicId::NEOWS_LAMENT:
            out.emit = true;
            out.value = static_cast<float>(std::max(0, static_cast<int>(p.neowLamentRemaining)));
            out.ready = (p.neowLamentRemaining > 0) ? 1.0f : 0.0f;
            return out;
        case RelicId::ANCIENT_TEA_SET:
            // Consumed at start of combat; 0 in combat and at exit.
            out.emit = true;
            out.value = 0.0f;
            out.ready = 0.0f;
            return out;
        case RelicId::CENTENNIAL_PUZZLE: {
            out.emit = true;
            const bool ready = isExit ? true : p.hasRelic<RelicId::CENTENNIAL_PUZZLE>();
            out.value = ready ? 1.0f : 0.0f;
            out.ready = ready ? 1.0f : 0.0f;
            return out;
        }
        case RelicId::MATRYOSHKA:
        case RelicId::MAW_BANK:
        case RelicId::OMAMORI:
        case RelicId::WING_BOOTS:
        case RelicId::TINY_CHEST:
        case RelicId::GIRYA:
        case RelicId::NLOTHS_HUNGRY_FACE:
            return overworldRelicCounter(r);
        default:
            break;
    }

    if (isExit) {
        // Combat-only counter relics reset after combat.
        return out;
    }

    // Combat-only counter relics during live combat.
    switch (r.id) {
        case RelicId::KUNAI:
        case RelicId::SHURIKEN:
        case RelicId::ORNAMENTAL_FAN:
            out.emit = true;
            out.value = static_cast<float>(p.attacksPlayedThisTurn % 3);
            out.ready = (p.attacksPlayedThisTurn % 3 == 2) ? 1.0f : 0.0f;
            return out;
        case RelicId::LETTER_OPENER:
            out.emit = true;
            out.value = static_cast<float>(p.skillsPlayedThisTurn % 3);
            out.ready = (p.skillsPlayedThisTurn % 3 == 2) ? 1.0f : 0.0f;
            return out;
        case RelicId::VELVET_CHOKER:
            out.emit = true;
            out.value = static_cast<float>(p.cardsPlayedThisTurn);
            out.ready = (p.cardsPlayedThisTurn >= 6) ? 1.0f : 0.0f;
            return out;
        case RelicId::POCKETWATCH:
            out.emit = true;
            out.value = static_cast<float>(p.cardsPlayedThisTurn);
            out.ready = (p.cardsPlayedThisTurn <= 3) ? 1.0f : 0.0f;
            return out;
        case RelicId::STONE_CALENDAR:
            out.emit = true;
            out.value = static_cast<float>(bc.turn);
            out.ready = (bc.turn == 7) ? 1.0f : 0.0f;
            return out;
        case RelicId::ORANGE_PELLETS:
            out.emit = true;
            out.value = static_cast<float>(p.orangePelletsCardTypesPlayed.count());
            out.ready = (p.orangePelletsCardTypesPlayed.count() == 2) ? 1.0f : 0.0f;
            return out;
        case RelicId::NECRONOMICON:
            out.emit = true;
            out.value = p.haveUsedNecronomiconThisTurn ? 0.0f : 1.0f;
            out.ready = p.haveUsedNecronomiconThisTurn ? 0.0f : 1.0f;
            return out;
        case RelicId::HORN_CLEAT:
            out.emit = true;
            out.value = (bc.turn < 2) ? 1.0f : 0.0f;
            out.ready = (bc.turn == 2) ? 1.0f : 0.0f;
            return out;
        case RelicId::CAPTAINS_WHEEL:
            out.emit = true;
            out.value = (bc.turn < 3) ? static_cast<float>(3 - bc.turn) : 0.0f;
            out.ready = (bc.turn == 3) ? 1.0f : 0.0f;
            return out;
        case RelicId::ORICHALCUM:
            out.emit = true;
            out.value = (p.block == 0) ? 1.0f : 0.0f;
            out.ready = (p.block == 0) ? 1.0f : 0.0f;
            return out;
        default:
            if (persistent || r.data != 0) {
                return overworldRelicCounter(r);
            }
            return out;
    }
}

struct PostCombatPreview {
    int hp = 0;
    int maxHp = 0;
    int gold = 0;
};

// Predict exact post-applyCombatExitRelics HP/MaxHP/Gold for combat exit anchors
// and MCTS victory leaves WITHOUT mutating GameContext.
inline PostCombatPreview previewPostCombatResources(const GameContext &gc, const BattleContext &bc) {
    PostCombatPreview out;
    const bool survived = bc.player.curHp > 0 &&
        (bc.outcome == Outcome::PLAYER_VICTORY || bc.outcome == Outcome::PLAYER_ESCAPE);
    int hp = std::max(0, bc.player.curHp);
    int maxHp = std::max(1, bc.player.maxHp);
    int gold = std::max(0, static_cast<int>(bc.player.gold));

    const bool hasMarkOfBloom = gc.hasRelic(RelicId::MARK_OF_THE_BLOOM);
    const bool hasMagicFlower = gc.hasRelic(RelicId::MAGIC_FLOWER);
    auto heal = [&](int amount) {
        if (hasMarkOfBloom) return;
        if (hasMagicFlower) {
            amount = static_cast<int>(std::round(static_cast<float>(amount) * 1.5f));
        }
        hp = std::min(maxHp, hp + amount);
    };

    if (survived) {
        if (bc.player.hasStatus<PlayerStatus::SELF_REPAIR>()) {
            heal(bc.player.getStatus<PlayerStatus::SELF_REPAIR>());
        }
        if (gc.hasRelic(RelicId::MEAT_ON_THE_BONE) && hp <= maxHp / 2) {
            heal(12);
        }
        if (gc.hasRelic(RelicId::BURNING_BLOOD)) {
            heal(6);
        }
        if (gc.hasRelic(RelicId::BLACK_BLOOD)) {
            heal(12);
        }
        if (gc.hasRelic(RelicId::FACE_OF_CLERIC)) {
            ++maxHp;
            heal(1);
        }
    }
    out.hp = hp;
    out.maxHp = maxHp;
    out.gold = gold;
    return out;
}

}  // namespace sts::v2
