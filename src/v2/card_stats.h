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
            // Draw-dependent conditional block: do not leak or claim guaranteed block.
            return 0;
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
        case CardId::EQUILIBRIUM:
            return up ? 16 : 13;
        case CardId::FORCE_FIELD:
            return up ? 16 : 12;
        case CardId::GLACIER:
            return up ? 10 : 7;
        case CardId::HOLOGRAM:
            return up ? 5 : 3;
        case CardId::LEAP:
            return up ? 12 : 9;
        case CardId::REINFORCED_BODY:
            return up ? 9 : 7;
        case CardId::STACK:
            return up ? 3 : 0;
        case CardId::STEAM_BARRIER:
            return std::max(0, (up ? 8 : 6) - static_cast<int>(c.specialData));
        case CardId::DECEIVE_REALITY:
            return up ? 7 : 4;
        case CardId::EMPTY_BODY:
            return up ? 10 : 7;
        case CardId::EVALUATE:
            return up ? 10 : 6;
        case CardId::HALT:
            return up ? 4 : 3;
        case CardId::JUST_LUCKY:
            return up ? 3 : 2;
        case CardId::PROSTRATE:
            return 4;
        case CardId::PROTECT:
            return up ? 16 : 12;
        case CardId::SANCTITY:
            return up ? 9 : 6;
        case CardId::SPIRIT_SHIELD:
            return up ? 4 : 3;
        case CardId::SWIVEL:
            return up ? 11 : 8;
        case CardId::THIRD_EYE:
            return up ? 9 : 7;
        case CardId::VIGILANCE:
            return up ? 12 : 8;
        case CardId::WALLOP:
            return 0;
        default:
            return 0;
    }
}

// Whether a card is an AOE attack hitting all living enemies.
inline bool cardIsAoeAttack(CardId id) {
    switch (id) {
        case CardId::CLEAVE:
        case CardId::IMMOLATE:
        case CardId::THUNDERCLAP:
        case CardId::REAPER:
        case CardId::WHIRLWIND:
        case CardId::DRAMATIC_ENTRANCE:
        case CardId::ALL_OUT_ATTACK:
        case CardId::DAGGER_SPRAY:
        case CardId::DIE_DIE_DIE:
        case CardId::GRAND_FINALE:
        case CardId::DOOM_AND_GLOOM:
        case CardId::HYPERBEAM:
        case CardId::SWEEPING_BEAM:
        case CardId::BLIZZARD:
        case CardId::CONSECRATE:
        case CardId::CONCLUDE:
            return true;
        default:
            return false;
    }
}

// Dynamic pre-modifier base damage matching BattleContext::useAttackCard (100% public state).
inline int cardEffectiveBaseDamage(const CardInstance &c, const BattleContext &bc) {
    const CardId id = c.getId();
    const int up = c.isUpgraded() ? 1 : 0;
    const auto &p = bc.player;
    switch (id) {
        case CardId::BODY_SLAM:
            return std::max(0, p.block);
        case CardId::HEAVY_BLADE:
            // BattleContext::calculateCardDamage adds the remaining +1*strength, yielding 3x / 5x total.
            return 14 + (up ? 4 : 2) * p.strength;
        case CardId::PERFECTED_STRIKE: {
            int strikes = 0;
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                if (bc.cards.hand[i].isStrikeCard()) ++strikes;
            }
            for (const auto &dc : bc.cards.drawPile) {
                if (dc.isStrikeCard()) ++strikes;
            }
            for (const auto &dc : bc.cards.discardPile) {
                if (dc.isStrikeCard()) ++strikes;
            }
            return 6 + (up ? 3 : 2) * strikes;
        }
        case CardId::CLAW:
            return (up ? 5 : 3) + static_cast<int>(p.clawBonus);
        case CardId::BLIZZARD:
            return (up ? 3 : 2) * static_cast<int>(p.frostChanneledThisCombat);
        case CardId::BRILLIANCE:
            return (up ? 16 : 12) + static_cast<int>(p.totalMantraGained);
        default:
            return cardInstanceBaseDamage(c);
    }
}

// Public hit count of an attack card given current board state (energy, hand size, orbs, etc.).
inline int cardHitCount(const CardInstance &c, const BattleContext &bc) {
    if (c.getType() != CardType::ATTACK) return 0;
    const CardId id = c.getId();
    const int up = c.isUpgraded() ? 1 : 0;
    const auto &p = bc.player;
    const int xHits = std::max(0, p.energy) + (p.hasRelic<RelicId::CHEMICAL_X>() ? 2 : 0);
    switch (id) {
        case CardId::TWIN_STRIKE:
        case CardId::GLASS_KNIFE:
        case CardId::DAGGER_SPRAY:
        case CardId::RIP_AND_TEAR:
        case CardId::FLYING_SLEEVES:
            return 2;
        case CardId::EVISCERATE:
            return 3;
        case CardId::SWORD_BOOMERANG:
        case CardId::TANTRUM:
            return up ? 4 : 3;
        case CardId::PUMMEL:
            return up ? 5 : 4;
        case CardId::RIDDLE_WITH_HOLES:
            return 5;
        case CardId::RAGNAROK:
            return up ? 6 : 5;
        case CardId::WHIRLWIND:
        case CardId::SKEWER:
            return xHits;
        case CardId::FIEND_FIRE:
            return std::max(0, bc.cards.cardsInHand - 1);
        case CardId::FINISHER:
            return std::max(0, static_cast<int>(p.attacksPlayedThisTurn));
        case CardId::FLECHETTES: {
            int skills = 0;
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                if (bc.cards.hand[i].getType() == CardType::SKILL) ++skills;
            }
            return skills;
        }
        case CardId::BARRAGE:
            return std::max(0, p.filledOrbCount());
        case CardId::THUNDER_STRIKE:
            return std::max(0, static_cast<int>(p.lightningChanneledThisCombat));
        case CardId::EXPUNGER:
            return std::max(1, static_cast<int>(c.specialData));
        case CardId::BOWLING_BASH: {
            int alive = 0;
            for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                if (!bc.monsters.arr[i].isDeadOrEscaped()) ++alive;
            }
            return alive;
        }
        default:
            return 1;
    }
}

// Mirror BattleContext::useCard free-play state (e.g. Swivel / FREE_ATTACK_POWER)
// so Wrist Blade and cost calculations match execution identically.
inline CardInstance effectiveCardForPlay(const CardInstance &c, const BattleContext &bc) {
    CardInstance eff = c;
    if (eff.getType() == CardType::ATTACK && bc.player.hasStatus<PlayerStatus::FREE_ATTACK_POWER>()) {
        eff.freeToPlayOnce = true;
    }
    return eff;
}

// Player-side effective card damage (matches game UI card text before hovering a target).
inline int playerSideCardDamage(const CardInstance &rawCard, const BattleContext &bc, int baseDamage) {
    if (rawCard.getType() != CardType::ATTACK) return 0;
    const CardInstance c = effectiveCardForPlay(rawCard, bc);
    const auto &p = bc.player;
    float damage = static_cast<float>(baseDamage);
    if (p.hasRelic<RelicId::STRIKE_DUMMY>() && c.isStrikeCard()) {
        damage += 3.0f;
    }
    if (p.hasRelic<RelicId::WRIST_BLADE>() &&
        (c.costForTurn == 0 || (c.freeToPlayOnce && c.cost != -1))) {
        damage += 4.0f;
    }
    if (c.getId() == CardId::SHIV && p.hasStatus<PlayerStatus::ACCURACY>()) {
        damage += static_cast<float>(p.getStatus<PlayerStatus::ACCURACY>());
    }
    damage += static_cast<float>(p.getStatus<PlayerStatus::STRENGTH>());
    if (p.hasStatus<PlayerStatus::VIGOR>()) {
        damage += static_cast<float>(p.getStatus<PlayerStatus::VIGOR>());
    }
    if (p.hasStatus<PlayerStatus::DOUBLE_DAMAGE>()) {
        damage *= 2.0f;
    }
    if (p.hasStatus<PlayerStatus::PEN_NIB>()) {
        damage *= 2.0f;
    }
    if (p.hasStatus<PlayerStatus::WEAK>()) {
        damage *= 0.75f;
    }
    if (p.stance == Stance::WRATH) {
        damage *= 2.0f;
    } else if (p.stance == Stance::DIVINITY) {
        damage *= 3.0f;
    }
    return std::max(0, static_cast<int>(damage));
}

// Effective block gained from playing a card (respects engine NO_BLOCK rules & 999 block cap).
// Note: bc.calculateCardBlock(...) natively enforces NO_BLOCK; direct gainBlock paths (Entrench)
// bypass calculateCardBlock in this engine (see Actions::EntrenchAction / Player::gainBlock).
inline int cardEffectiveBlockGain(const CardInstance &c, const BattleContext &bc) {
    const CardId id = c.getId();
    const int up = c.isUpgraded() ? 1 : 0;
    const auto &p = bc.player;
    const int capRem = std::max(0, 999 - std::clamp(p.block, 0, 999));
    int raw = 0;
    switch (id) {
        case CardId::ENTRENCH:
            // Direct Player::gainBlock(bc, p.block): bypasses calculateCardBlock / NO_BLOCK.
            raw = std::max(0, p.block);
            break;
        case CardId::AUTO_SHIELDS:
            raw = (p.block == 0) ? bc.calculateCardBlock(up ? 15 : 11) : 0;
            break;
        case CardId::SECOND_WIND: {
            int nonAtk = 0;
            for (int i = 0; i < bc.cards.cardsInHand; ++i) {
                if (bc.cards.hand[i].uniqueId != c.uniqueId &&
                    bc.cards.hand[i].getType() != CardType::ATTACK) {
                    ++nonAtk;
                }
            }
            raw = bc.calculateCardBlock(up ? 7 : 5) * nonAtk;
            break;
        }
        case CardId::STACK:
            raw = bc.calculateCardBlock(static_cast<int>(bc.cards.discardPile.size()) + (up ? 3 : 0));
            break;
        case CardId::HALT: {
            raw = bc.calculateCardBlock(up ? 4 : 3);
            if (p.stance == Stance::WRATH) {
                raw += bc.calculateCardBlock(up ? 14 : 9);
            }
            break;
        }
        case CardId::PERSEVERANCE:
            raw = bc.calculateCardBlock((up ? 7 : 5) + std::max(0, static_cast<int>(c.specialData)));
            break;
        case CardId::SPIRIT_SHIELD: {
            const int other = std::max(0, bc.cards.cardsInHand - 1);
            raw = bc.calculateCardBlock((up ? 4 : 3) * other);
            break;
        }
        case CardId::REINFORCED_BODY: {
            const int xHits = std::max(0, p.energy) + (p.hasRelic<RelicId::CHEMICAL_X>() ? 2 : 0);
            raw = bc.calculateCardBlock(up ? 9 : 7) * xHits;
            break;
        }
        default: {
            const int baseBlk = cardInstanceBaseBlock(c);
            raw = baseBlk > 0 ? bc.calculateCardBlock(baseBlk) : 0;
            break;
        }
    }
    return std::min(std::max(0, raw), capRem);
}

// Compute net HP loss inflicted on a single monster by `hits` attacks of `perHit` damage,
// matching Monster::attacked / Monster::attackedUnblockedHelper (block, The Boot, Invincible,
// Curl Up, Malleable — strictly public deterministic state, no hit cap).
inline int publicNetHpDamageToMonster(
    const BattleContext &bc,
    const Monster &m,
    int perHit,
    int hits,
    bool bypassBlock = false
) {
    if (perHit <= 0 || hits <= 0 || m.isDeadOrEscaped()) return 0;
    const bool hasBoot = bc.player.hasRelic<RelicId::THE_BOOT>();
    int remBlock = bypassBlock ? 0 : std::max(0, m.block);
    int remInv = m.hasStatus<MonsterStatus::INVINCIBLE>() ? std::max(0, m.getStatus<MonsterStatus::INVINCIBLE>()) : 999999;
    int curlUp = m.hasStatus<MonsterStatus::CURL_UP>() ? std::max(0, m.getStatus<MonsterStatus::CURL_UP>()) : 0;
    int malleable = m.hasStatus<MonsterStatus::MALLEABLE>() ? std::max(0, m.getStatus<MonsterStatus::MALLEABLE>()) : 0;
    int remHp = std::max(0, m.curHp);
    int totalHpLoss = 0;
    for (int k = 0; k < hits && remHp > 0 && remInv > 0; ++k) {
        int dmg = perHit;
        if (!bypassBlock && remBlock > 0) {
            const int absorbed = std::min(remBlock, dmg);
            remBlock -= absorbed;
            dmg -= absorbed;
        }
        if (hasBoot && dmg > 0 && dmg < 5) {
            dmg = 5;
        }
        if (dmg > 0) {
            const int capped = std::min(dmg, remInv);
            remInv -= capped;
            const int actual = std::min(capped, remHp);
            totalHpLoss += actual;
            const bool survived = (capped < remHp);
            remHp -= actual;
            if (survived && capped > 0) {
                if (curlUp > 0) {
                    remBlock += curlUp;
                    curlUp = 0;
                } else if (malleable > 0) {
                    remBlock += malleable;
                    ++malleable;
                }
            }
        }
    }
    return totalHpLoss;
}

// Engine-computed deterministic public consequences for playing hand card `c` (on `targetIdx`, or -1 if untargeted).
// Layout: [eff_dmg_per_hit/50, eff_total_dmg/100, eff_hp_dmg/100, eff_block_gain/50, eff_energy_cost/5, is_aoe]
inline void fillPlayCardActionFeatures(
    const CardInstance &rawCard,
    const BattleContext &bc,
    int targetIdx,
    float out[6]
) {
    const auto &p = bc.player;
    const CardInstance c = effectiveCardForPlay(rawCard, bc);
    const bool isAtk = (c.getType() == CardType::ATTACK);
    const bool isAoe = isAtk && cardIsAoeAttack(c.getId());
    float perHitSum = 0.0f;
    float totalDmg = 0.0f;
    float hpDmg = 0.0f;

    if (isAtk) {
        const int baseDmg = cardEffectiveBaseDamage(c, bc);
        const int hits = cardHitCount(c, bc);
        if (targetIdx >= 0 && targetIdx < bc.monsters.monsterCount) {
            const int perHit = bc.calculateCardDamage(c, targetIdx, baseDmg);
            const bool wallopDirect = (c.getId() == CardId::WALLOP);
            perHitSum = static_cast<float>(perHit);
            totalDmg = static_cast<float>(perHit * hits);
            hpDmg = static_cast<float>(
                publicNetHpDamageToMonster(bc, bc.monsters.arr[targetIdx], perHit, hits, wallopDirect));
        } else if (isAoe) {
            const auto dm = bc.calculateCardDamageMatrix(c, baseDmg);
            for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                const auto &m = bc.monsters.arr[i];
                if (!m.isTargetable()) continue;
                const int perHit = std::max(0, dm[i]);
                perHitSum += static_cast<float>(perHit);
                totalDmg += static_cast<float>(perHit * hits);
                hpDmg += static_cast<float>(publicNetHpDamageToMonster(bc, m, perHit, hits, false));
            }
        } else {
            // Random-target attack (e.g. Sword Boomerang, Rip and Tear, Ragnarok, Thunder Strike):
            // compute exact public expectation via linearity of expectation over Binomial(hits, 1/nAlive)
            // without touching any RNG. Reduces to exact deterministic single-target when nAlive == 1.
            const auto dm = bc.calculateCardDamageMatrix(c, baseDmg);
            int aliveIdx[5];
            int nAlive = 0;
            for (int i = 0; i < bc.monsters.monsterCount && nAlive < 5; ++i) {
                if (bc.monsters.arr[i].isTargetable()) {
                    aliveIdx[nAlive++] = i;
                }
            }
            if (nAlive > 0 && hits > 0) {
                double meanPerHit = 0.0;
                for (int a = 0; a < nAlive; ++a) {
                    meanPerHit += static_cast<double>(std::max(0, dm[aliveIdx[a]]));
                }
                meanPerHit /= static_cast<double>(nAlive);
                perHitSum = static_cast<float>(meanPerHit);
                totalDmg = static_cast<float>(meanPerHit * static_cast<double>(hits));
                if (nAlive == 1) {
                    const int i0 = aliveIdx[0];
                    hpDmg = static_cast<float>(publicNetHpDamageToMonster(
                        bc, bc.monsters.arr[i0], std::max(0, dm[i0]), hits, false));
                } else {
                    const double q = 1.0 / static_cast<double>(nAlive);
                    const double oneMinusQ = 1.0 - q;
                    // Cap binomial exact loop at 64 hits to guarantee bounded compute
                    const int effHits = std::min(hits, 64);
                    double expHp = 0.0;
                    for (int a = 0; a < nAlive; ++a) {
                        const int mi = aliveIdx[a];
                        const int ph = std::max(0, dm[mi]);
                        if (ph <= 0) continue;
                        double prob = std::pow(oneMinusQ, effHits);
                        for (int k = 1; k <= effHits; ++k) {
                            prob *= static_cast<double>(effHits - k + 1) / static_cast<double>(k) * (q / oneMinusQ);
                            expHp += prob * static_cast<double>(
                                publicNetHpDamageToMonster(bc, bc.monsters.arr[mi], ph, k, false));
                        }
                    }
                    hpDmg = static_cast<float>(expHp);
                }
            }
        }
    }

    int effBlk = cardEffectiveBlockGain(c, bc);
    // Wallop, Rage, and After Image call direct Actions::GainBlock / Player::gainBlock,
    // which bypass calculateCardBlock / NO_BLOCK in this engine and obey the 999 block cap.
    if (c.getId() == CardId::WALLOP && hpDmg > 0.0f) {
        effBlk += static_cast<int>(hpDmg);
    }
    if (isAtk && p.hasStatus<PlayerStatus::RAGE>()) {
        effBlk += std::max(0, p.getStatus<PlayerStatus::RAGE>());
    }
    if (p.hasStatus<PlayerStatus::AFTER_IMAGE>()) {
        effBlk += std::max(0, p.getStatus<PlayerStatus::AFTER_IMAGE>());
    }
    const bool cardExhausts = c.doesExhaust() ||
        (c.getType() == CardType::SKILL && p.hasStatus<PlayerStatus::CORRUPTION>());
    if (cardExhausts && p.hasStatus<PlayerStatus::FEEL_NO_PAIN>() &&
        !p.hasRelic<RelicId::STRANGE_SPOON>()) {
        effBlk += std::max(0, p.getStatus<PlayerStatus::FEEL_NO_PAIN>());
    }
    const int capRem = std::max(0, 999 - std::clamp(p.block, 0, 999));
    effBlk = std::min(std::max(0, effBlk), capRem);

    int effEnergy = 0;
    if (!c.isFreeToPlay(bc)) {
        effEnergy = c.isXCost() ? std::max(0, p.energy) : std::max(0, static_cast<int>(c.costForTurn));
    }

    out[0] = perHitSum / 50.0f;
    out[1] = totalDmg / 100.0f;
    out[2] = hpDmg / 100.0f;
    out[3] = static_cast<float>(effBlk) / 50.0f;
    out[4] = static_cast<float>(effEnergy) / 5.0f;
    out[5] = isAoe ? 1.0f : 0.0f;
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
        case RelicId::HAPPY_FLOWER: {
            const int c = std::max(0, r.data);
            out.value = static_cast<float>(c);
            out.ready = (c >= 2) ? 1.0f : 0.0f;
            break;
        }
        case RelicId::INCENSE_BURNER: {
            const int c = std::max(0, r.data);
            out.value = static_cast<float>(c);
            out.ready = (c >= 5) ? 1.0f : 0.0f;
            break;
        }
        case RelicId::INK_BOTTLE: {
            const int c = std::max(0, r.data);
            out.value = static_cast<float>(c);
            out.ready = (c >= 9) ? 1.0f : 0.0f;
            break;
        }
        case RelicId::NUNCHAKU: {
            const int c = std::max(0, r.data);
            out.value = static_cast<float>(c);
            out.ready = (c >= 9) ? 1.0f : 0.0f;
            break;
        }
        case RelicId::SUNDIAL: {
            const int c = std::max(0, r.data);
            out.value = static_cast<float>(c);
            out.ready = (c >= 2) ? 1.0f : 0.0f;
            break;
        }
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
