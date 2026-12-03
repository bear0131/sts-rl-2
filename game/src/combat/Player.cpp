//
// Created by gamerpuppy on 7/4/2021.
//

#include <cassert>
#include <algorithm>
#include <cmath>

#include <constants/PlayerStatusEffects.h>
#include <combat/BattleContext.h>
#include <combat/Actions.h>
#include "combat/Player.h"
#include "game/Game.h"

using namespace sts;


bool Player::hasRelicRuntime(RelicId r) const {
    const int idx = static_cast<int>(r);
    if (idx < 64) {
        return relicBits0 & (1ULL << idx);
    } else if (idx < 128) {
        return relicBits1 & (1ULL << (idx - 64));
    } else {
        return relicBits2 & (1ULL << (idx - 128));
    }
}

bool Player::hasStatusRuntime(PlayerStatus s) const {
    switch (s) {
        case PS::ARTIFACT:
            return artifact;

        case PS::DEXTERITY:
            return dexterity;

        case PS::FOCUS:
            return focus;

        case PS::STRENGTH:
            return strength;

        default:
            break;
    }

    int idx = static_cast<int>(s);
    if (idx < 64) {
        return statusBits0 & (1ULL << idx);
    } else {
        return statusBits1 & (1ULL << (idx-64));
    }
}

int Player::getStatusRuntime(PlayerStatus s) const {
    switch (s) {
        case PS::ARTIFACT:
            return artifact;
        case PS::DEXTERITY:
            return dexterity;
        case PS::FOCUS:
            return focus;
        case PS::STRENGTH:
            return strength;
        default:
            if (hasStatusRuntime(s)) {
                // Boolean powers (for example Barricade/Corruption/Pen Nib)
                // are represented by the status bitset and intentionally do
                // not have an entry in statusMap.  Search-state hashing asks
                // for every active status, so an unchecked .at() here can
                // abort an otherwise valid NOSL branch with map::at.
                const auto it = statusMap.find(s);
                return it == statusMap.end() ? 0 : it->second;
            } else {
                return 0;
            }
    }
}

void Player::gainBlock(BattleContext &bc, int amount) {
    if (amount <= 0) {
        return;
    }

    // Slay the Spire caps combat block at 999. Clamp imported/search states
    // first so legacy oversized values cannot overflow during Entrench.
    block = std::clamp(block, 0, MAX_BLOCK);
    block += std::min(amount, MAX_BLOCK - block);

    if (hasStatus<PS::JUGGERNAUT>()) {
        bc.addToBot(OpeningAction::create(OpeningAction::RandomDamage, getStatus<PS::JUGGERNAUT>()));
    }

    if (hasStatus<PS::WAVE_OF_THE_HAND>()) {
        bc.addToBot(Actions::DebuffAllEnemy<MS::WEAK>(getStatus<PS::WAVE_OF_THE_HAND>(), false));
    }
}

void Player::gainGold(BattleContext &bc, int amount) {
#ifdef sts_asserts
    assert(amount > 0);
#endif

    if (hasRelic<R::ECTOPLASM>()) {
        return;
    }

    gold += amount;
    if (hasRelic<R::BLOODY_IDOL>()) {
        heal(5);
    }
}

void Player::useEnergy(int amount) {
#ifdef sts_asserts
    assert(energy >= amount);
#endif

    energy -= amount;
}

void Player::gainEnergy(int amount) {
    energy += amount;
}

void Player::increaseOrbSlots(int amount) {
    if (amount <= 0) return;
    orbSlots = static_cast<int8_t>(std::min(MAX_ORB_SLOTS, static_cast<int>(orbSlots) + amount));
}

void Player::decreaseOrbSlots(int amount) {
    if (amount <= 0) return;
    orbSlots = static_cast<int8_t>(std::max(0, static_cast<int>(orbSlots) - amount));
    while (orbCount > orbSlots) {
        orbs[--orbCount] = OrbSlot{};
    }
}

void Player::channelOrb(Orb orb) {
    if (orbSlots <= 0 || orb == Orb::EMPTY) return;
    ++orbsChanneledThisCombat;
    if (orb == Orb::LIGHTNING) ++lightningChanneledThisCombat;
    else if (orb == Orb::FROST) ++frostChanneledThisCombat;
    OrbSlot slot{};
    slot.type = orb;
    slot.baseEvoke = (orb == Orb::DARK) ? 6 : 0;
    if (orbCount < orbSlots) {
        orbs[orbCount++] = slot;
    } else {
        // Without BattleContext (pre-combat opening relics), shift without evoke.
        for (int i = 0; i + 1 < orbCount; ++i) orbs[i] = orbs[i + 1];
        orbs[orbCount - 1] = slot;
    }
}

void Player::channelOrbSlot(BattleContext &bc, OrbSlot slot) {
    if (orbSlots <= 0 || slot.type == Orb::EMPTY) return;
    ++orbsChanneledThisCombat;
    if (slot.type == Orb::LIGHTNING) ++lightningChanneledThisCombat;
    else if (slot.type == Orb::FROST) ++frostChanneledThisCombat;
    if (orbCount >= orbSlots) {
        evokeOrb(bc);
    }
    if (orbCount < orbSlots) {
        orbs[orbCount++] = slot;
    }
}

void Player::channelOrb(BattleContext &bc, Orb orb) {
    if (orbSlots <= 0 || orb == Orb::EMPTY) return;
    OrbSlot slot{};
    slot.type = orb;
    slot.baseEvoke = (orb == Orb::DARK) ? 6 : 0;
    channelOrbSlot(bc, slot);
}

void Player::triggerOrbEvoke(BattleContext &bc, const OrbSlot &slot) {
    const int foc = getStatus<PS::FOCUS>();
    const int amt = slot.evokeAmount(foc);
    switch (slot.type) {
        case Orb::LIGHTNING: {
            if (hasStatus<PS::ELECTRO>()) {
                bc.addToTop({[amt](BattleContext &ctx) {
                    for (int i = 0; i < ctx.monsters.monsterCount; ++i) {
                        auto &m = ctx.monsters.arr[i];
                        if (!m.isDeadOrEscaped()) {
                            int dmg = m.hasStatus<MS::LOCK_ON>() ? (amt * 3) / 2 : amt;
                            m.damage(ctx, dmg);
                        }
                    }
                }});
            } else {
                bc.addToTop({[amt](BattleContext &ctx) {
                    const int target = ctx.monsters.getRandomMonsterIdx(ctx.cardRandomRng, true);
                    if (target >= 0) {
                        auto &m = ctx.monsters.arr[target];
                        int dmg = m.hasStatus<MS::LOCK_ON>() ? (amt * 3) / 2 : amt;
                        m.damage(ctx, dmg);
                    }
                }});
            }
            break;
        }
        case Orb::FROST:
            bc.addToTop(Actions::GainBlock(amt));
            break;
        case Orb::DARK:
            bc.addToTop({[amt](BattleContext &ctx) {
                int best = -1;
                int bestHp = std::numeric_limits<int>::max();
                for (int i = 0; i < ctx.monsters.monsterCount; ++i) {
                    const auto &m = ctx.monsters.arr[i];
                    if (!m.isDeadOrEscaped() && m.curHp < bestHp) {
                        bestHp = m.curHp;
                        best = i;
                    }
                }
                if (best >= 0) {
                    auto &m = ctx.monsters.arr[best];
                    int dmg = m.hasStatus<MS::LOCK_ON>() ? (amt * 3) / 2 : amt;
                    m.damage(ctx, dmg);
                }
            }});
            break;
        case Orb::FUSION:
            bc.addToTop(Actions::GainEnergy(amt));
            break;
        default:
            break;
    }
}

void Player::evokeOrb(BattleContext &bc) {
    if (orbCount <= 0) return;
    OrbSlot front = orbs[0];
    for (int i = 0; i + 1 < orbCount; ++i) {
        orbs[i] = orbs[i + 1];
    }
    orbs[--orbCount] = OrbSlot{};
    triggerOrbEvoke(bc, front);
}

void Player::evokeWithoutRemovingOrb(BattleContext &bc) {
    if (orbCount <= 0) return;
    triggerOrbEvoke(bc, orbs[0]);
}

void Player::removeNextOrb() {
    if (orbCount <= 0) return;
    for (int i = 0; i + 1 < orbCount; ++i) {
        orbs[i] = orbs[i + 1];
    }
    orbs[--orbCount] = OrbSlot{};
}

void Player::triggerOrbStartOfTurn(BattleContext &bc, OrbSlot &slot) {
    if (slot.type == Orb::FUSION) {
        bc.addToBot(Actions::GainEnergy(1));
    }
}

void Player::triggerOrbEndOfTurn(BattleContext &bc, OrbSlot &slot) {
    const int foc = getStatus<PS::FOCUS>();
    const int amt = slot.passiveAmount(foc);
    switch (slot.type) {
        case Orb::LIGHTNING: {
            if (hasStatus<PS::ELECTRO>()) {
                bc.addToBot({[amt](BattleContext &ctx) {
                    for (int i = 0; i < ctx.monsters.monsterCount; ++i) {
                        auto &m = ctx.monsters.arr[i];
                        if (!m.isDeadOrEscaped()) {
                            int dmg = m.hasStatus<MS::LOCK_ON>() ? (amt * 3) / 2 : amt;
                            m.damage(ctx, dmg);
                        }
                    }
                }});
            } else {
                bc.addToBot({[amt](BattleContext &ctx) {
                    const int target = ctx.monsters.getRandomMonsterIdx(ctx.cardRandomRng, true);
                    if (target >= 0) {
                        auto &m = ctx.monsters.arr[target];
                        int dmg = m.hasStatus<MS::LOCK_ON>() ? (amt * 3) / 2 : amt;
                        m.damage(ctx, dmg);
                    }
                }});
            }
            break;
        }
        case Orb::FROST:
            bc.addToBot(Actions::GainBlock(amt));
            break;
        case Orb::DARK:
            slot.baseEvoke = static_cast<std::int16_t>(std::min(30000, static_cast<int>(slot.baseEvoke) + amt));
            break;
        case Orb::FUSION:
        default:
            break;
    }
}

void Player::triggerAllOrbsStartOfTurn(BattleContext &bc) {
    if (orbCount <= 0) return;
    for (int i = 0; i < orbCount; ++i) {
        triggerOrbStartOfTurn(bc, orbs[i]);
    }
    if (hasRelic<R::GOLD_PLATED_CABLES>()) {
        triggerOrbStartOfTurn(bc, orbs[0]);
    }
}

void Player::triggerAllOrbsEndOfTurn(BattleContext &bc) {
    if (orbCount <= 0) return;
    for (int i = 0; i < orbCount; ++i) {
        triggerOrbEndOfTurn(bc, orbs[i]);
    }
    if (hasRelic<R::GOLD_PLATED_CABLES>()) {
        triggerOrbEndOfTurn(bc, orbs[0]);
    }
}

void Player::triggerImpulse(BattleContext &bc, bool darkOnly) {
    if (orbCount <= 0) return;
    for (int i = 0; i < orbCount; ++i) {
        if (darkOnly && orbs[i].type != Orb::DARK) continue;
        triggerOrbStartOfTurn(bc, orbs[i]);
        triggerOrbEndOfTurn(bc, orbs[i]);
    }
    if (hasRelic<R::GOLD_PLATED_CABLES>() && (!darkOnly || orbs[0].type == Orb::DARK)) {
        triggerOrbStartOfTurn(bc, orbs[0]);
        triggerOrbEndOfTurn(bc, orbs[0]);
    }
}

bool Player::hasEmptyOrb() const {
    return orbCount < orbSlots;
}

void Player::removeDebuffs() {
    if (getStatus<PS::STRENGTH>() < 0) {
        setStatusValueNoChecks<PS::STRENGTH>(0);
    }
    if (getStatus<PS::DEXTERITY>() < 0) {
        setStatusValueNoChecks<PS::DEXTERITY>(0);
    }
    if (getStatus<PS::FOCUS>() < 0) {
        setStatusValueNoChecks<PS::FOCUS>(0);
    }

    removeStatus<PS::BIAS>();
    removeStatus<PS::CONFUSED>();
    removeStatus<PS::CONSTRICTED>();

    if (hasStatus<PS::DRAW_REDUCTION>()) {
        ++cardDrawPerTurn;
        removeStatus<PS::DRAW_REDUCTION>();
    }

    removeStatus<PS::ENTANGLED>();
    removeStatus<PS::FASTING>();
    removeStatus<PS::FRAIL>();
    removeStatus<PS::HEX>();
    removeStatus<PS::LOSE_DEXTERITY>();
    removeStatus<PS::LOSE_STRENGTH>();
    removeStatus<PS::NO_BLOCK>();
    removeStatus<PS::NO_DRAW>();
    removeStatus<PS::VULNERABLE>();
    removeStatus<PS::WEAK>();
    removeStatus<PS::WRAITH_FORM>();
}

void Player::increaseMaxHp(int amount) {
    maxHp += amount;
    heal(amount);
}

void Player::heal(int amount) {
    if (hasRelic<RelicId::MARK_OF_THE_BLOOM>()) {
        amount = 0;
    }

    if (hasRelic<RelicId::MAGIC_FLOWER>()) {
        // MagicFlower.onPlayerHeal rounds the positive float product, not floor.
        amount = static_cast<int>(std::round(static_cast<float>(amount) * 1.5f));
    }

    curHp = std::min(static_cast<int>(maxHp), curHp + amount);

    if (bloodied && curHp > maxHp/2) {
        bloodied = false;
        if (redSkullActive && hasRelic<RelicId::RED_SKULL>())
            debuff<PS::STRENGTH>(-3);
        redSkullActive = false;
    }
}

void Player::damage(BattleContext &bc, const int calculatedDamage, const bool selfDamage) {
#ifdef sts_asserts
    assert(calculatedDamage >= 0);
#endif

    int damage = calculatedDamage;

    if (damage > 0 && hasStatus<PS::INTANGIBLE>()) {
        damage = 1;
    }

    const auto savedBlock = block;
    block = std::max(0, block-damage);
    damage -= savedBlock;



    damage -= block;
    if (damage > 0) {
        block = 0;
    }

    if (damage > 0 && hasStatus<PS::BUFFER>()) {
        decrementStatus<PS::BUFFER>();
        damage = 0;
    }

    if (damage > 0 && hasRelic<RelicId::TUNGSTEN_ROD>()) {
        damage -= 1;
    }

    if (damage > 0) {
        hpWasLost(bc, damage, selfDamage);
    }
}

void Player::attacked(BattleContext &bc, int enemyIdx, int calculatedDamage) {
    assert(calculatedDamage >= 0);

    // assume intangible is already handled

    int damage = calculatedDamage;
    const auto savedBlock = block;
    block = std::max(0, block-damage);
    damage -= savedBlock;

    // buffer triggers before tungsten rod in the game's implementation
    // cases where tungsten rod would prevent damage // todo check if this is true
    if (damage > 0 && hasStatus<PS::BUFFER>()) {
        decrementStatus<PS::BUFFER>();
        damage = 0;
    }

    if (hasStatus<PS::THORNS>()) {
        bc.addToTop( Actions::DamageEnemy(enemyIdx, getStatus<PS::THORNS>()) );
    }

    if (hasStatus<PS::FLAME_BARRIER>()) {
        bc.addToTop( Actions::DamageEnemy(enemyIdx, getStatus<PS::FLAME_BARRIER>()) );
    }

    if (damage > 0 && damage <=5 && hasRelic<RelicId::TORII>()) {
        damage = 1;
    }

    if (damage > 0 && hasRelic<RelicId::TUNGSTEN_ROD>()) {
        damage -= 1;
    }

    if (damage > 0) {
        // Java records lastDamageTaken before revival, capped at remaining HP.
        // VampireDamageAction must not heal its owner for overkill damage.
        lastAttackUnblockedDamage = std::min(damage, static_cast<int>(curHp));

        if (hasStatus<PS::PLATED_ARMOR>()) {
            decrementStatus<PS::PLATED_ARMOR>();
        }

        if (bc.monsters.arr[enemyIdx].hasStatus<MS::PAINFUL_STABS>()) {
            bc.addToBot( Actions::MakeTempCardInDiscard({CardId::WOUND}) );
        }

        if (hasStatus<PS::STATIC_DISCHARGE>()) {
            const int cnt = getStatus<PS::STATIC_DISCHARGE>();
            bc.addToTop({[cnt](BattleContext &ctx) {
                for (int i = 0; i < cnt; ++i) {
                    ctx.player.channelOrb(ctx, Orb::LIGHTNING);
                }
            }});
        }

        hpWasLost(bc, damage, false);

    } else {
        lastAttackUnblockedDamage = 0;
    }
}

void Player::loseHp(BattleContext &bc, int amount, bool selfDamage) {
    // LoseHPAction still enters AbstractPlayer.damage: it bypasses block,
    // not Intangible/Buffer/Tungsten. Zero damage has no wasHPLost callbacks.
    if (amount <= 0) return;
    if (amount > 1 && hasStatus<PS::INTANGIBLE>()) {
        amount = 1;
    }

    if (hasStatus<PS::BUFFER>()) {
        decrementStatus<PS::BUFFER>();
        return;
    }

    if (hasRelic<RelicId::TUNGSTEN_ROD>()) {
        amount -= 1;
        if (amount == 0) {
            return;
        }
    }

    hpWasLost(bc, amount, selfDamage);
}

void Player::hpWasLost(BattleContext &bc, int amount, bool selfDamage) {
    assert(amount > 0);

    curHp = std::max(0, curHp-amount);

    if (selfDamage && hasStatus<PS::RUPTURE>()) {
        buff<PS::STRENGTH>(getStatus<PS::RUPTURE>());
    }

    // todo - does order acquired matter with centennial/runic?
    // relics wasHpLost
    // -centennial-puzzle
    // -emotion chip
    // -runic cube
    // -self forming clay

    if (hasRelic<RelicId::CENTENNIAL_PUZZLE>()) {
        setHasRelic<RelicId::CENTENNIAL_PUZZLE>(false);
        bc.addToTop( OpeningAction::create(OpeningAction::Draw, 3) );
    }

    if (hasRelic<RelicId::EMOTION_CHIP>()) {
        damagedThisTurn = true;
    }

    if (hasRelic<RelicId::SELF_FORMING_CLAY>()) {
        buff<PS::NEXT_TURN_BLOCK>(3);
    }

    if (hasRelic<RelicId::RUNIC_CUBE>()) {
        bc.addToTop( OpeningAction::create(OpeningAction::Draw, 1) );
    }

    if (!bloodied && curHp <= maxHp/2) {
        bloodied = true;
        if (hasRelic<RelicId::RED_SKULL>() && !redSkullActive) {
            buff<PS::STRENGTH>(3);
            redSkullActive = true;
        }
    }

    bc.cards.onTookDamage();
    ++timesDamagedThisCombat;

    if (curHp <= 0) {
        wouldDie(bc);
    }
}

void Player::wouldDie(BattleContext &bc) {
    curHp = 0;
    if  (!hasRelic<RelicId::MARK_OF_THE_BLOOM>()) {
        for (int i = 0; i < bc.potionCapacity; i++) {
            if (bc.potions[i] == Potion::FAIRY_POTION) {
                bc.discardPotion(i);
                const int healAmount = std::max(
                        1,
                        static_cast<int>(static_cast<float>(maxHp) * (hasRelic<R::SACRED_BARK>() ? 0.6f : 0.3f))
                );
                heal(healAmount);
                return;
            }
        }

        if (hasRelic<RelicId::LIZARD_TAIL>()) {
            setHasRelic<RelicId::LIZARD_TAIL>(false);
            heal(std::max(1, maxHp/2));
            return;
        }
    }

    bc.outcome = Outcome::PLAYER_LOSS;
}

void Player::applyEndOfTurnPowers(BattleContext &bc) {
    // Some hooks remove their own power immediately. Iterate a snapshot so
    // their removal cannot invalidate the remaining real callback order.
    const auto order = endTurnPowerOrder;
    size_t bombIndex = 0;
    for (const auto status : order) {
        if (status == PS::THE_BOMB) {
            auto &bomb = bombs.at(bombIndex++);
            if (!bc.monsters.areMonstersBasicallyDead()) {
                if (bomb.turns == 1) bc.addToBot(Actions::DamageAllEnemy(bomb.damage));
                --bomb.turns;
            }
            continue;
        }
        if (!hasStatusRuntime(status)) {
            continue;
        }
        const int amount = getStatusRuntime(status);
        switch (status) {
            case PS::AMPLIFY:
                bc.addToBot(Actions::RemoveStatus<PS::AMPLIFY>());
                break;

            case PS::BURST:
                bc.addToBot(Actions::RemoveStatus<PS::BURST>());
                break;

            case PS::COMBUST:
                if (!bc.monsters.areMonstersBasicallyDead()) {
                    bc.addToBot(Actions::PlayerLoseHp(combustHpLoss, true)); // todo combust doesnt stack hp loss correctly
                    bc.addToBot(Actions::DamageAllEnemy(amount));
                }
                break;

            case PS::CONSTRICTED:
                bc.addToBot(Actions::DamagePlayer(amount));
                break;

            case PS::DOUBLE_TAP:
                bc.addToBot(Actions::RemoveStatus<PS::DOUBLE_TAP>());
                break;

            case PS::ENTANGLED:
                bc.addToBot(Actions::RemoveStatus<PS::ENTANGLED>());
                break;

            case PS::EQUILIBRIUM:
                // todo if card is ethereal set to retain
                break;

            case PS::ESTABLISHMENT:
                // todo addToBot establishmentPowerAction
                break;

            case PS::LOSE_DEXTERITY:
                bc.addToBot(Actions::DebuffPlayer<PS::DEXTERITY>(-amount));
                bc.addToBot(Actions::RemoveStatus<PS::LOSE_DEXTERITY>());
                break;

            case PS::LOSE_STRENGTH:
                bc.addToBot(Actions::DebuffPlayer<PS::STRENGTH>(-amount));
                bc.addToBot(Actions::RemoveStatus<PS::LOSE_STRENGTH>());
                break;

            case PS::NO_DRAW:
                bc.addToBot(Actions::RemoveStatus<PS::NO_DRAW>());
                break;

            case PS::OMEGA:
                bc.addToBot(Actions::DamageAllEnemy(amount));
                break;

            case PS::RAGE:
                removeStatus<PS::RAGE>();
                break;

            case PS::REBOUND:
                bc.addToBot(Actions::RemoveStatus<PS::REBOUND>());
                break;

            case PS::REGEN:
                bc.addToTop(Actions::HealPlayer(amount));
                bc.addToTop(Actions::DecrementStatus<PS::REGEN>());
                break;

            case PS::WELL_LAID_PLANS:
                if (!hasRelic<R::RUNIC_PYRAMID>() && !hasStatus<PS::EQUILIBRIUM>()) {
                    bc.addToBot({[amount](BattleContext &ctx) {
                        if (ctx.cards.cardsInHand <= 0) return;
                        ctx.openSimpleCardSelectScreen(CardSelectTask::RETAIN, std::min(amount, ctx.cards.cardsInHand));
                        ctx.cardSelectInfo.canPickZero = true;
                        ctx.cardSelectInfo.canPickAnyNumber = false;
                    }});
                }
                break;

            case PS::RITUAL:
                bc.addToBot(Actions::BuffPlayer<PS::STRENGTH>(amount));
                break;

            case PS::STUDY:
                bc.addToBot(Actions::MakeTempCardInDrawPile(CardInstance(CardId::INSIGHT), amount, true));
                break;
                // case TheBomb

            case PS::WRAITH_FORM:
                bc.addToBot(Actions::DebuffPlayer<PS::DEXTERITY>(-amount, false));
                break;

            default:
                break;
        }
    }
    if (bombIndex != bombs.size()) throw std::logic_error("end-turn order omits a bomb instance");
    bombIndex = 0;
    endTurnPowerOrder.erase(std::remove_if(endTurnPowerOrder.begin(), endTurnPowerOrder.end(),
        [&](PlayerStatus status) { return status == PS::THE_BOMB && bombs.at(bombIndex++).turns == 0; }),
        endTurnPowerOrder.end());
    bombs.erase(std::remove_if(bombs.begin(), bombs.end(),
        [](const Bomb &bomb) { return bomb.turns == 0; }), bombs.end());
}

void Player::applyAtEndOfRoundPowers() {
    if (hasStatus<PS::FRAIL>()) {
        decrementIfNotJustApplied<PS::FRAIL>();
    }

    if (hasStatus<PS::VULNERABLE>()) {
        decrementIfNotJustApplied<PS::VULNERABLE>();
    }

    if (hasStatus<PS::WEAK>()) {
        decrementIfNotJustApplied<PS::WEAK>();
    }

    // handling this later so it is not removed before block check
//    if (hasStatusInternal<PS::BLUR>()) {
//        decrementStatus<PS::BLUR>();
//    }

    if (hasStatus<PS::DOUBLE_DAMAGE>()) {
        decrementIfNotJustApplied<PS::DOUBLE_DAMAGE>();
    }

    // handle elsewhere
//    if (hasStatusInternal<PS::DRAW_REDUCTION>()) {
//        decrementStatus<PS::DRAW_REDUCTION>();
//    }

    if (hasStatus<PS::DUPLICATION>()) {
        decrementStatus<PS::DUPLICATION>();
    }

    if (hasStatus<PS::EQUILIBRIUM>()) {
        decrementStatus<PS::EQUILIBRIUM>();
    }

    if (hasStatus<PS::INTANGIBLE>()) {
        decrementStatus<PS::INTANGIBLE>();
    }

    if (hasStatus<PS::NO_BLOCK>()) {
        decrementStatus<PS::NO_BLOCK>();
    }

    if (hasStatus<PS::WAVE_OF_THE_HAND>()) {
        decrementStatus<PS::WAVE_OF_THE_HAND>();
    }
}

void Player::applyStartOfTurnRelics(BattleContext &bc) {
    //****** Player relics atTurnStart ******
    if (hasRelic<R::ART_OF_WAR>()) {
        if (attacksPlayedThisTurn == 0) {
            bc.addToBot(Actions::GainEnergy(1));
        }
    }

    if (hasRelic<R::BRIMSTONE>()) {
        buff<PS::STRENGTH>(2);
        for (int i = 0; i < bc.monsters.monsterCount; i++) {
            if (bc.monsters.arr[i].isTargetable()) {
                bc.monsters.arr[i].buff<MS::STRENGTH>(1);
            }
        }
    }

    if (hasRelic<R::CAPTAINS_WHEEL>()) {
        if (bc.turn == 2) {
            bc.addToBot( Actions::GainBlock(18) );
        }
    }

    if (hasRelic<R::DAMARU>()) {
        bc.addToBot({[](BattleContext &ctx) { ctx.gainMantra(1); }});
    }

    if (hasRelic<R::EMOTION_CHIP>()) {
        if (damagedLastTurn && orbCount > 0) {
            bc.addToBot({[](BattleContext &ctx) {
                ctx.player.triggerImpulse(ctx, false);
            }});
        }
    }

    if (hasRelic<R::HAPPY_FLOWER>()) {
        if (++happyFlowerCounter == 3) {
            happyFlowerCounter = 0;
            bc.addToBot( Actions::GainEnergy(1) );
        }
    }

    if (hasRelic<R::HORN_CLEAT>()) {
        if (bc.turn == 1) {
            bc.addToBot( Actions::GainBlock(14) );
        }
    }

    if (hasRelic<R::INCENSE_BURNER>()) {
        if (++incenseBurnerCounter == 6) {
            incenseBurnerCounter = 0;
            bc.addToBot( Actions::BuffPlayer<PS::INTANGIBLE>(1) );
        }
    }

    if (hasRelic<R::INSERTER>()) {
        if (++inserterCounter == 2) {
            inserterCounter = 0; // todo
            bc.addToBot( {[=](BattleContext &bc) {
                bc.player.increaseOrbSlots(1);
            }});
        }
    }

    if (hasRelic<R::MERCURY_HOURGLASS>()) {
        bc.addToBot( Actions::DamageAllEnemy(3) );
    }

    if (hasRelic<R::NECRONOMICON>()) {
        haveUsedNecronomiconThisTurn = false;
    }

    if (hasRelic<R::ORANGE_PELLETS>()) {
        orangePelletsCardTypesPlayed.reset();
    }

}

void Player::applyStartOfTurnPowers(BattleContext &bc) {
    // ****** Player powers atStartOfTurn ******
    for (auto pair : statusMap) {
        if (!hasStatusRuntime(pair.first)) {
            continue;
        }

        switch (pair.first) {
            case PS::BATTLE_HYMN:
                bc.addToBot(Actions::MakeTempCardInHand(CardId::SMITE, hasStatus<PS::MASTER_REALITY>(), pair.second) );
                break;

            case PS::BIAS:
                bc.addToBot( Actions::DecrementStatus<PS::FOCUS>(pair.second) );
                break;

            case PS::CREATIVE_AI:
                if (!bc.monsters.areMonstersBasicallyDead()) {
                    for (int i = 0; i < pair.second; ++i) {
                        const auto card = getTrulyRandomCardInCombat(bc.cardRandomRng, bc.player.cc, CardType::POWER);
                        bc.addToBot(Actions::MakeTempCardInHand(card, hasStatus<PS::MASTER_REALITY>(), 1));
                    }
                }
                break;

            case PS::ECHO_FORM:
                echoFormCardsDoubled = 0;
                break;

            case PS::BLASPHEMER:
                removeStatus<PS::BLASPHEMER>();
                bc.addToBot( Actions::PlayerLoseHp(9999) );
                break;

            case PS::FASTING:
                //  add energy dont need? just change energy per turn instead
                break;

            case PS::FORESIGHT: {
                const int scryAmt = pair.second;
                bc.addToBot({[scryAmt](BattleContext &ctx) {
                    if (ctx.cards.drawPile.empty() && !ctx.cards.discardPile.empty()) {
                        ctx.onShuffle();
                        ctx.cards.moveDiscardPileIntoToDrawPile();
                        java::Collections::shuffle(
                            ctx.cards.drawPile.begin(),
                            ctx.cards.drawPile.end(),
                            java::Random(ctx.shuffleRng.randomLong()));
                        ctx.cards.knownDrawTop = 0;
                    }
                    ctx.triggerScry(scryAmt);
                }});
                break;
            }

            case PS::FLAME_BARRIER:
                removeStatus<PS::FLAME_BARRIER>();
                break;

            case PS::HELLO_WORLD:
                if (!bc.monsters.areMonstersBasicallyDead()) {
                    for (int i = 0; i < pair.second; ++i) {
                        const auto card = getRandomClassCardOfRarity(bc.cardRandomRng, bc.player.cc, CardRarity::COMMON);
                        bc.addToBot(Actions::MakeTempCardInHand(card, hasStatus<PS::MASTER_REALITY>(), 1));
                    }
                }
                break;

            case PS::INFINITE_BLADES:
                bc.addToBot(Actions::MakeTempCardInHand(CardId::SHIV, hasStatus<PS::MASTER_REALITY>(), pair.second) );
                break;

            case PS::LOOP:
                if (orbCount > 0) {
                    const int times = pair.second;
                    bc.addToBot({[times](BattleContext &ctx) {
                        if (ctx.player.orbCount <= 0) return;
                        for (int i = 0; i < times; ++i) {
                            ctx.player.triggerOrbStartOfTurn(ctx, ctx.player.orbs[0]);
                            ctx.player.triggerOrbEndOfTurn(ctx, ctx.player.orbs[0]);
                        }
                    }});
                }
                break;

            case PS::MAGNETISM:
                if (!bc.monsters.areMonstersBasicallyDead()) {
                    // Magnetism samples in atStartOfTurn, unlike Mayhem's
                    // deferred anonymous wrapper. Capture one distinct card
                    // per stack, then let each queued creation handle full hand.
                    for (int i = 0; i < pair.second; ++i) {
                        const auto card = getTrulyRandomColorlessCardInCombat(bc.cardRandomRng);
                        bc.addToBot(Actions::MakeTempCardInHand(
                            card, hasStatus<PS::MASTER_REALITY>(), 1));
                    }
                }
                break;

            case PS::MAYHEM:
                for (int i = 0; i < pair.second; i++) {
                    bc.addToBot(Actions::MayhemPlayTopCard());
                }
                break;

            case PS::NEXT_TURN_BLOCK:
                bc.addToBot( Actions::GainBlock(pair.second) );
                removeStatus<PS::NEXT_TURN_BLOCK>();
                break;

            case PS::NIGHTMARE:
                if (!nightmareCards.empty()) {
                    const auto copies = nightmareCards;
                    nightmareCards.clear();
                    for (const auto &nc : copies) {
                        bc.addToBot(Actions::MakeTempCardInHand(nc, 3));
                    }
                }
                removeStatus<PS::NIGHTMARE>();
                break;

            case PS::PANACHE:
                panacheCounter = 5;
                break;

            case PS::PHANTASMAL:
                decrementStatus<PS::PHANTASMAL>();
                bc.addToBot( Actions::BuffPlayer<PS::DOUBLE_DAMAGE>() );
                break;

                // time maze not used in standard modes

            case PS::WRATH_NEXT_TURN:
                removeStatus<PS::WRATH_NEXT_TURN>();
                bc.addToBot( Actions::ChangeStance(Stance::WRATH) );
                break;

            default:
                break;
        }

    }
}

void Player::applyStartOfTurnPostDrawRelics(BattleContext &bc) {
    // Actual acquisition order determines which hand Warped Tongs upgrades.
    for (const auto relic : bc.onPostDrawRelicOrder) {
        switch (relic) {
            case R::POCKETWATCH:
                if (cardsPlayedThisTurn <= 3) bc.addToBot(Actions::DrawCards(3));
                break;
            case R::WARPED_TONGS:
                bc.addToBot(Actions::UpgradeRandomCardAction());
                break;
            default:
                throw std::logic_error("unsupported post-draw relic callback");
        }
    }
}

void Player::applyStartOfTurnPostDrawPowers(BattleContext &bc) {
    // ****** Player Powers AtStartOfTurnPostDraw ******
    for (auto pair :statusMap) {
        if (!hasStatusRuntime(pair.first)) {
            continue;
        }

        switch (pair.first) {
            case PS::BRUTALITY:
                bc.addToBot( Actions::DrawCards(pair.second) );
                bc.addToBot( Actions::PlayerLoseHp(pair.second, true) );
                break;

            case PS::DEMON_FORM:
                bc.addToBot( Actions::BuffPlayer<PS::STRENGTH>(pair.second) );
                break;

            case PS::DEVOTION:
                bc.addToBot({[amt = pair.second](BattleContext &ctx) { ctx.gainMantra(amt); }});
                break;

            case PS::DRAW_CARD_NEXT_TURN:
                bc.addToBot( Actions::DrawCards(pair.second) );
                removeStatus<PS::DRAW_CARD_NEXT_TURN>();
                break;

            case PS::NOXIOUS_FUMES:
                bc.addToBot( Actions::DebuffAllEnemy<MS::POISON>(pair.second) );
                break;

            case PS::TOOLS_OF_THE_TRADE:
                bc.addToBot( Actions::DrawCards(pair.second) );
                bc.addToBot({[n = pair.second](BattleContext &ctx) {
                    ctx.triggerDiscardChoice(n, false);
                }});
                break;

            default:
                break;
        }
    }
}

void Player::rechargeEnergy(BattleContext &bc) {
    if (hasRelic<R::ICE_CREAM>()) {
        gainEnergy(energyPerTurn);
    } else {
        energy = energyPerTurn;
    }

    // ****** Player powers onEnergyRecharge ******
    if (hasStatus<PS::COLLECT>()) {
        decrementStatus<PS::COLLECT>();
        bc.addToBot(Actions::MakeTempCardInHand(CardId::MIRACLE, true, 1));
    }

    if (hasStatus<PS::DEVA>()) {
        gainEnergy(devaFormEnergyPerTurn);
        devaFormEnergyPerTurn += getStatus<PS::DEVA>();
    }

    if (hasStatus<PS::ENERGIZED>()) {
        gainEnergy(getStatus<PS::ENERGIZED>());
        removeStatus<PS::ENERGIZED>();
    }
}

std::ostream& printIfHaveStatus(const Player &p, std::ostream &os, PlayerStatus s) {
    if (!p.hasStatusRuntime(s)){
        return os;
    }

    std::string desc = playerStatusStrings[(int)s];
    return os << "(" << desc << "," << p.getStatusRuntime(s) << ")" << ", ";
}

namespace sts {

//    void printRelicCounters(std::ostream &os, const Player &p) {
//        const std::string s = " ";
//
//        if (p.hasRelic<R::INK_BOTTLE>()) {
//            os << s << "inkBottleCounter: " << p.inkBottleCounter;
//        }
//
//        if (p.hasRelic<R::INSERTER>()) {
//            os << "inserterCounter: " << p.inserterCounter << " ";
//        }
//
//        if (p.hasRelic<R::NUNCHAKU>()) {
//            os << "nunchakuCounter: " << p.nunchakuCounter << " ";
//        }
//
//        if (p.hasRelic<R::LETTER_OPENER>()) {
//            os << "skillsPlayedThisTurn: " << p.skillsPlayedThisTurn << " ";
//        }
//
//    }
//
//    void printStatusCounters(std::ostream &os, const Player &p) {
//
//        if (p.hasStatusInternal<PS::COMBUST>()) {
//            os << "combustHpLoss: " << p.combustHpLoss << " ";
//        }
//
//        if (p.hasStatusInternal<PS::DEVA>()) {
//            os << "devaFormEnergyPerTurn: " << p.devaFormEnergyPerTurn << " ";
//        }
//
//        if (p.hasStatusInternal<PS::ECHO_FORM>()) {
//            os << "panacheCounter: " << p.panacheCounter << " ";
//        }
//
//
//        if (p.hasStatusInternal<PS::PANACHE>()) {
//            os << "panacheCounter: " << p.panacheCounter << " ";
//        }
//    }

    void printRelics(std::ostream &os, const Player &p) {
        os << "\t" << "Relics: ";

        // this is slow and stupid
        int i = static_cast<int>(R::AKABEKO);
        while (i <= static_cast<int>(R::WRIST_BLADE)) {
            auto r = static_cast<RelicId>(i);

            if (p.hasRelicRuntime(r)) {
                os << getRelicName(r) << ", ";
            }

            ++i;
        }
        os << "\n";
    }

    void printAllInfos(std::ostream &os, const Player &p) {
        const std::string s = ", ";

        os << "\t" << "Relic Counters: "
            << "" << "happyFlowerCounter: " << static_cast<int>(p.happyFlowerCounter)
            << s << "incenseBurnerCounter: " << static_cast<int>(p.incenseBurnerCounter)
            << s << "inkBottleCounter: " << static_cast<int>(p.inkBottleCounter)
            << s << "inserterCounter: " << static_cast<int>(p.inserterCounter)
            << s << "nunchakuCounter: " << static_cast<int>(p.nunchakuCounter)
            << s << "penNibCounter: " << static_cast<int>(p.penNibCounter)
            << s << "sundialCounter: " << static_cast<int>(p.sundialCounter)

            << "\n\t" << "Status Counters: "
            << "" << "combustHpLoss: " << static_cast<int>(p.combustHpLoss)
            << s << "devaFormEnergyPerTurn: " << static_cast<int>(p.devaFormEnergyPerTurn)
            << s << "echoFormCardsDoubled: " << static_cast<int>(p.echoFormCardsDoubled)
            << s << "panacheCounter: " << static_cast<int>(p.panacheCounter)
            << s << "TheBomb: { 1=" << p.bombDamage(1)
                << ", 2=" << p.bombDamage(2)
                << ", 3=" << p.bombDamage(3)
                << " }"

            << "\n\t" << "Misc: "
            << "" << "cardsPlayedThisTurn: " << static_cast<int>(p.cardsPlayedThisTurn)
            << s << "attacksPlayedThisTurn: " << static_cast<int>(p.attacksPlayedThisTurn)
            << s << "skillsPlayedThisTurn: " << static_cast<int>(p.skillsPlayedThisTurn);


            os << s << "orangePelletsCardTypesPlayed: {"
                << (p.orangePelletsCardTypesPlayed.test(0) ? "Attack," : "")
                << (p.orangePelletsCardTypesPlayed.test(1) ? "Skill," : "")
                << (p.orangePelletsCardTypesPlayed.test(2) ? "Power," : "")
                << "}";

            os << s << "cardsDiscardedThisTurn: " << static_cast<int>(p.cardsDiscardedThisTurn);
            os << s << "gold: " << static_cast<int>(p.gold) << '\n';
    }


    void printStatusEffects(std::ostream &os, const Player &p) {
        os << "\tStatusEffects: {";
        if (p.hasStatus<PS::CONFUSED>()) {
            os << "(Confused), ";
        }
        if (p.hasStatus<PS::CORRUPTION>()) {
            os << "(Corruption), ";
        }
        if (p.hasStatus<PS::BARRICADE>()) {
            os << "(Barricade), ";
        }

        printIfHaveStatus(p, os, PS::ARTIFACT);
        printIfHaveStatus(p, os, PS::DEXTERITY);
        printIfHaveStatus(p, os, PS::FOCUS);
        printIfHaveStatus(p, os, PS::STRENGTH);
        for (auto pair : p.statusMap) {
            printIfHaveStatus(p, os, pair.first);
        }
        os << "}\n";
    }

    std::ostream& operator<<(std::ostream &os, const Player &p) {
        os << "Player: {\n";

        os << "\t" << "hp:(" << p.curHp << "/" << p.maxHp << ")"
            << " energy:(" << p.energy << "/" << static_cast<int>(p.energyPerTurn)
        << ") block:(" << p.block << ")\n";

        printStatusEffects(os, p);
        printRelics(os, p);
        printAllInfos(os, p);

        os << "}\n";
        return os;
    }



}












