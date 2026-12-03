//
// Created by gamerpuppy on 7/4/2021.
//

#ifndef STS_LIGHTSPEED_PLAYER_H
#define STS_LIGHTSPEED_PLAYER_H

//
// Created by gamerpuppy on 4/21/2021.
//

#ifndef STS_AI_PLAYER_H
#define STS_AI_PLAYER_H

#include <iostream>
#include <vector>
#include <cstdint>
#include <bitset>
#include <map>
#include <algorithm>
#include <limits>
#include <stdexcept>

#include <array>
#include <constants/CharacterClasses.h>
#include <constants/Cards.h>
#include <constants/Relics.h>
#include <constants/PlayerStatusEffects.h>
#include <combat/CardInstance.h>

// powers that use justApplied:
// Vulnerable, requires isSourceMonster and actionManager turn has ended
// Frail, requires isSourceMonster

namespace sts {

    class BattleContext;

struct Player {
    static constexpr int MAX_BLOCK = 999;
    static constexpr int MAX_STRENGTH_DEXTERITY = 999;
    static int cappedStat(int value) {
        return std::clamp(value, -MAX_STRENGTH_DEXTERITY, MAX_STRENGTH_DEXTERITY);
    }
    static int cappedStatSum(int value, std::int64_t amount) {
        return static_cast<int>(std::clamp(
            static_cast<std::int64_t>(value) + amount,
            static_cast<std::int64_t>(-MAX_STRENGTH_DEXTERITY),
            static_cast<std::int64_t>(MAX_STRENGTH_DEXTERITY)));
    }
        CharacterClass cc = CharacterClass::IRONCLAD;

        int16_t gold = 0;
        int curHp = 80;
        int maxHp = 80;
        // Actual latches, not recomputed from a possibly changed max-HP ratio.
        bool bloodied = false;
        bool redSkullActive = false;
        int energy = 0;
        int8_t energyPerTurn = 3;
        int8_t cardDrawPerTurn = 5; // AbstractPlayer gameHandSize

        Stance stance = Stance::NEUTRAL;
        static constexpr int MAX_ORB_SLOTS = 10;
        struct OrbSlot {
            Orb type = Orb::EMPTY;
            std::int16_t baseEvoke = 0;   // Dark accumulated evoke (or base evoke)
            std::int16_t basePassive = 0; // Base passive
            [[nodiscard]] int passiveAmount(int focus) const {
                switch (type) {
                    case Orb::LIGHTNING: return std::max(0, 3 + focus);
                    case Orb::FROST:     return std::max(0, 2 + focus);
                    case Orb::DARK:      return std::max(0, 6 + focus);
                    case Orb::FUSION:    return 1;
                    default:             return 0;
                }
            }
            [[nodiscard]] int evokeAmount(int focus) const {
                switch (type) {
                    case Orb::LIGHTNING: return std::max(0, 8 + focus);
                    case Orb::FROST:     return std::max(0, 5 + focus);
                    case Orb::DARK:      return std::max(0, static_cast<int>(baseEvoke));
                    case Orb::FUSION:    return 2;
                    default:             return 0;
                }
            }
        };
        int8_t orbSlots = 0;
        int8_t orbCount = 0;
        std::array<OrbSlot, MAX_ORB_SLOTS> orbs{};

        // for spire spear/shield
        std::int8_t lastTargetedMonster = 1;

        // todo rework all of the power data structures...
        int block = 0;
        int artifact = 0;
        int dexterity = 0;
        int focus = 0;
        int strength = 0;

        std::uint32_t justAppliedBits = 0;
        std::uint64_t statusBits0 = 0;
        std::uint64_t statusBits1 = 0;
        std::map<PlayerStatus, std::int16_t> statusMap;
        // Equal-priority Java powers retain their first-application order.
        // Only these two player onExhaust hooks enqueue ordered effects.
        bool feelNoPainBeforeDarkEmbrace = false;
        // One entry per active end-turn power; The Bomb entries correspond,
        // in order, to the independent instances in bombs.
        std::vector<PlayerStatus> endTurnPowerOrder;
        static constexpr int endTurnPowerPriority(PlayerStatus status) {
            switch (status) {
                case PS::AMPLIFY: case PS::BURST: case PS::COMBUST: case PS::DOUBLE_TAP:
                case PS::ENTANGLED: case PS::EQUILIBRIUM:
                case PS::LIKE_WATER: case PS::LOSE_DEXTERITY: case PS::LOSE_STRENGTH:
                case PS::NO_DRAW: case PS::OMEGA: case PS::RAGE:
                case PS::REBOUND: case PS::REGEN: case PS::RITUAL:
                case PS::STUDY: case PS::WELL_LAID_PLANS:
                case PS::WRAITH_FORM: case PS::THE_BOMB:
                    return 5;
                case PS::ESTABLISHMENT: return 25;
                case PS::CONSTRICTED: return 105;
                default: return -1;
            }
        }
        void addEndTurnPower(PlayerStatus status) {
            const int priority = endTurnPowerPriority(status);
            if (priority < 0) throw std::invalid_argument("power has no supported end-turn hook");
            const auto position = std::find_if(endTurnPowerOrder.begin(), endTurnPowerOrder.end(),
                [priority](PlayerStatus existing) { return endTurnPowerPriority(existing) > priority; });
            endTurnPowerOrder.insert(position, status); // Stable among equal priorities.
        }

        std::uint64_t relicBits0 = 0;
        std::uint64_t relicBits1 = 0;
        std::uint64_t relicBits2 = 0;

        // special info
        int8_t  happyFlowerCounter = 0;
        int8_t  incenseBurnerCounter = 0;
        int8_t  inkBottleCounter = 0;
        int8_t  inserterCounter = 0;
        int8_t  nunchakuCounter = 0;
        int8_t  penNibCounter = 0;
        int8_t  sundialCounter = 0;
        int8_t  neowLamentRemaining = 0;
        bool haveUsedNecronomiconThisTurn = false;

        int8_t  combustHpLoss = 0;
        int16_t  devaFormEnergyPerTurn = 0;
        int8_t  echoFormCardsDoubled = 0;
        int8_t  panacheCounter = 0;

        int16_t  cardsPlayedThisTurn = 0;
        int16_t attacksPlayedThisTurn = 0;
        int16_t skillsPlayedThisTurn = 0;
        std::bitset<3> orangePelletsCardTypesPlayed;
        int16_t cardsDiscardedThisTurn = 0;

        // Multi-character combat tracking
        int16_t totalMantraGained = 0;
        CardType lastCardTypePlayed = CardType::INVALID;
        int16_t orbsChanneledThisCombat = 0;
        int16_t frostChanneledThisCombat = 0;
        int16_t lightningChanneledThisCombat = 0;
        int16_t clawBonus = 0;
        int16_t powersPlayedThisCombat = 0;
        int8_t lessonLearnedUpgrades = 0;
        bool hoveringKiteTriggeredThisTurn = false;
        bool emotionChipTriggered = false;
        bool damagedLastTurn = false;
        bool damagedThisTurn = false;
        std::vector<CardInstance> nightmareCards;

        // currently unused
        int16_t lastAttackUnblockedDamage = 0;
        int16_t timesDamagedThisCombat = 0;

        struct Bomb {
            int turns;
            int damage;
        };
        // Each TheBombPower explodes separately, including against Intangible.
        // The frozen observation still exposes only the three derived totals.
        std::vector<Bomb> bombs;
        [[nodiscard]] int bombDamage(int turns) const {
            std::int64_t total = 0;
            for (const auto &bomb : bombs) {
                if (bomb.turns == turns) total += bomb.damage;
            }
            if (total > std::numeric_limits<int>::max()) {
                throw std::overflow_error("bomb damage total exceeds native integer range");
            }
            return static_cast<int>(total);
        }

        template <RelicId r> void setHasRelic(bool value);
        template <PlayerStatus> void setHasStatus(bool value);
        template <PlayerStatus> void setStatusValueNoChecks(int value);

        template <PlayerStatus> void removeStatus();
        template <PlayerStatus> void decrementStatus(int amount=1);
        template <PlayerStatus> void decrementIfNotJustApplied();


        [[nodiscard]] bool hasStatusRuntime(PlayerStatus s) const;
        [[nodiscard]] int getStatusRuntime(PlayerStatus s) const; // for values that are stored in the map only

        // for statuses classified as debuff only
        template <PlayerStatus> [[nodiscard]] bool wasJustApplied() const;
        template<PlayerStatus> void setJustApplied(bool value);


        [[nodiscard]] bool hasRelicRuntime(RelicId r) const;
        template <RelicId> [[nodiscard]] bool hasRelic() const;
        template <PlayerStatus> [[nodiscard]] bool hasStatus() const;
        template <PlayerStatus> [[nodiscard]] int getStatus() const;

        template <PlayerStatus> void buff(int amount=1);
        template <PlayerStatus> void debuff(int amount, bool isSourceMonster=true);

        template <Stance> void changeStance();

        void removeDebuffs();
        void increaseMaxHp(int amount);
        void heal(int amount);
        void damage(BattleContext &bc, int damage, bool selfDamage=false);
        void attacked(BattleContext &bc, int enemyIdx, int calculatedDamage);
        void loseHp(BattleContext &bc, int amount, bool selfDamage); // called by cards like offering, bloodletting
        void hpWasLost(BattleContext &bc, int amount, bool selfDamage=false); // called when
        void wouldDie(BattleContext &bc);

        void gainBlock(BattleContext &bc, int amount);
        void gainGold(BattleContext &bc, int amount);
        void useEnergy(int amount);
        void gainEnergy(int amount);
        void increaseOrbSlots(int amount);
        void decreaseOrbSlots(int amount);
        void channelOrb(Orb orb);
        void channelOrb(BattleContext &bc, Orb orb);
        void channelOrbSlot(BattleContext &bc, OrbSlot slot);
        void evokeOrb(BattleContext &bc);
        void evokeWithoutRemovingOrb(BattleContext &bc);
        void removeNextOrb();
        void triggerOrbEvoke(BattleContext &bc, const OrbSlot &slot);
        void triggerOrbStartOfTurn(BattleContext &bc, OrbSlot &slot);
        void triggerOrbEndOfTurn(BattleContext &bc, OrbSlot &slot);
        void triggerAllOrbsStartOfTurn(BattleContext &bc);
        void triggerAllOrbsEndOfTurn(BattleContext &bc);
        void triggerImpulse(BattleContext &bc, bool darkOnly = false);
        [[nodiscard]] bool hasEmptyOrb() const;
        [[nodiscard]] int filledOrbCount() const { return orbCount; }

        void applyEndOfTurnPowers(BattleContext &bc);
        void applyAtEndOfRoundPowers();
        void applyStartOfTurnRelics(BattleContext &bc);
        void applyStartOfTurnPowers(BattleContext &bc);
        void applyStartOfTurnPostDrawRelics(BattleContext &bc);
        void applyStartOfTurnPostDrawPowers(BattleContext &bc);

        void rechargeEnergy(BattleContext &bc); // EnergyManager recharge - this is called by an effect in game...

        friend std::ostream& operator<<(std::ostream &os, const Player &p);
    };

    std::ostream& operator<<(std::ostream &os, const Player &p);

// to be used by:
// frail
// vulnerable
// weak
// double damage
// draw reduction
// intangible
    template <PlayerStatus s>
    void Player::setJustApplied(bool value) {
        if constexpr (static_cast<int>(s) < 64) {
            if (value) {
                justAppliedBits |= (1ULL << static_cast<int>(s));
            } else {
                justAppliedBits &= ~(1ULL << static_cast<int>(s));
            }
        }
    }

    template <PlayerStatus s>
    bool Player::wasJustApplied() const {
        if constexpr (static_cast<int>(s) < 64) {
            return justAppliedBits & (1ULL << static_cast<int>(s));
        } else {
            return false;
        }
    }

    template<PlayerStatus s>
    void Player::removeStatus() {
        setHasStatus<s>(false);
    }

    template <PlayerStatus s>
    void Player::decrementStatus(int amount) {
        switch (s) {
            case PS::ARTIFACT:
                artifact -= amount;
                break;

            case PS::DEXTERITY:
                dexterity = cappedStatSum(dexterity, -static_cast<std::int64_t>(amount));
                break;

            case PS::FOCUS:
                focus -= amount;
                break;

            case PS::STRENGTH:
                strength = cappedStatSum(strength, -static_cast<std::int64_t>(amount));
                break;

            default:
                statusMap.at(s) -= amount;
                if (!statusMap.at(s)) {
                    setHasStatus<s>(false);
                }
        }
    }

    template <PlayerStatus s>
    void Player::decrementIfNotJustApplied() {
        if (wasJustApplied<s>()) {
            setJustApplied<s>(false);
        } else {
            decrementStatus<s>(1);
        }
    }


    template <PlayerStatus s>
    int Player::getStatus() const {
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
                if (hasStatus<s>()) {
                    return statusMap.at(s);
                } else {
                    return 0;
                }
        }
    }

    template <PlayerStatus s>
    void Player::setHasStatus(bool value) {
//        static_assert(s != PlayerStatus::THE_BOMB);

        if constexpr (endTurnPowerPriority(s) >= 0 && s != PS::THE_BOMB) {
            if (value && !hasStatus<s>()) addEndTurnPower(s);
            else if (!value) endTurnPowerOrder.erase(
                std::remove(endTurnPowerOrder.begin(), endTurnPowerOrder.end(), s), endTurnPowerOrder.end());
        }

        if (value && !hasStatus<s>()) {
            if constexpr (s == PS::DARK_EMBRACE) {
                feelNoPainBeforeDarkEmbrace = hasStatus<PS::FEEL_NO_PAIN>();
            } else if constexpr (s == PS::FEEL_NO_PAIN) {
                feelNoPainBeforeDarkEmbrace = false;
            }
        }

        switch (s) {
            case PS::ARTIFACT:
            case PS::DEXTERITY:
            case PS::STRENGTH:
            case PS::FOCUS:
                return;
            default:
                break;
        }

        //static_assert(((int)s) < 64); // did we add too many status effects
        int idx = static_cast<int>(s);
        if (value) {
            if (idx < 64) {
                statusBits0 |= 1ULL << idx;
            } else {
                statusBits1 |= 1ULL << (idx-64);
            }
        } else {
            if (idx < 64) {
                statusBits0 &= ~(1ULL << idx);
            } else {
                statusBits1 &= ~(1ULL << (idx-64));
            }
        }
    }

    template <PlayerStatus s>
    bool Player::hasStatus() const {
//        static_assert(s != PlayerStatus::THE_BOMB);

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


// to be used by:
// frail
// vulnerable
// weak
// double damage
// draw reduction
// intangible

    template <PlayerStatus s>
    void Player::buff(int amount) {
        // corruption effects handled elsewhere

        if (amount == 0) {
            return;
        }

        switch (s) {
            case PS::ARTIFACT:
                artifact += amount;
                return;

            case PS::DEXTERITY:
                dexterity = cappedStatSum(dexterity, amount);
                return;

            case PS::FOCUS:
                focus += amount;
                return;

            case PS::STRENGTH:
                strength = cappedStatSum(strength, amount);
                return;

            default:
                break;
        }

        if (s == PS::THE_BOMB) {
            if (amount < 0) throw std::invalid_argument("negative bomb damage");
            addEndTurnPower(PS::THE_BOMB);
            bombs.push_back({3, amount});
            return;
        }

        if (s == PS::BARRICADE ||
            s == PS::CORRUPTION ||
            s == PS::CONFUSED ||
            s == PS::PEN_NIB ||
            s == PS::SURROUNDED
            ) {
            setHasStatus<s>(true);
            return;
        }

        if (s == PS::DOUBLE_DAMAGE || s == PS::INTANGIBLE) { // todo this is definitely wrong
            setJustApplied<s>(true);
        }

        if (s == PS::COMBUST) {
            ++combustHpLoss;
        }

        // Stacking Panache increases damage without restarting its countdown.
        if (s == PS::PANACHE && !hasStatus<s>()) {
            panacheCounter = 5;
        }

        if (hasStatus<s>()) {
            statusMap[s] += amount;
        } else {
            setHasStatus<s>(true);
            statusMap[s] = amount;
        }
    }

    template <const PlayerStatus s>
    void Player::debuff(int amount, bool isSourceMonster) {
        if (amount == 0) {
            return;
        }

        if (s == PS::WEAK && hasRelic<RelicId::GINGER>()) {
            return;
        }

        if (s == PS::FRAIL && hasRelic<RelicId::TURNIP>()) {
            return;
        }

        if (hasStatus<PS::ARTIFACT>()) {
            decrementStatus<PS::ARTIFACT>(1);
            return;
        }

        if (s == PS::WEAK || s == PS::FRAIL || s == PS::VULNERABLE || s == PS::DRAW_REDUCTION) {
            if (isSourceMonster && !hasStatus<s>()) {
                setJustApplied<s>(true);
            }
        }

        if (s == PlayerStatus::DRAW_REDUCTION) {
            // Java reduces hand size only on the first application. Stacking
            // extends duration without resetting the existing justApplied flag.
            const int previous = hasStatus<PS::DRAW_REDUCTION>()
                ? getStatus<PS::DRAW_REDUCTION>() : 0;
            if (amount > std::numeric_limits<std::int16_t>::max() - previous)
                throw std::overflow_error("Draw Reduction duration exceeds native storage");
            if (!hasStatus<PS::DRAW_REDUCTION>()) {
                --cardDrawPerTurn;
                setJustApplied<PS::DRAW_REDUCTION>(true);
            }
            statusMap[s] = static_cast<std::int16_t>(previous + amount);
            setHasStatus<PS::DRAW_REDUCTION>(true);
            return;
        }

        if (s == PlayerStatus::STRENGTH) {
            strength = cappedStatSum(strength, amount);
            return;
        }
        if (s == PlayerStatus::DEXTERITY) {
            dexterity = cappedStatSum(dexterity, amount);
            return;
        }
        if (s == PlayerStatus::FOCUS) {
            focus += amount;
            return;
        }

        if (s == PS::CONFUSED || s == PS::HEX) {
            setHasStatus<s>(true);
            return;
        }

        if (hasStatus<s>()) {
            statusMap[s] += amount;
        } else {
            statusMap[s] = amount;
        }

        setHasStatus<s>(true);
    }

    template <PlayerStatus s>
    void Player::setStatusValueNoChecks(int value) {
        switch (s) {
            case PS::ARTIFACT:
                artifact = value;
                break;

            case PS::DEXTERITY:
                dexterity = cappedStat(value);
                break;

            case PS::FOCUS:
                focus = value;
                break;

            case PS::STRENGTH:
                strength = cappedStat(value);
                break;

            default:
                statusMap[s] = value;
        }
    }

    template <RelicId r>
    void Player::setHasRelic(bool value) {
        const int idx = static_cast<int>(r);
        if (value) {
            if (idx < 64) {
                relicBits0 |= 1ULL << idx;
            } else if (idx < 128) {
                relicBits1 |= 1ULL << (idx - 64);
            } else {
                relicBits2 |= 1ULL << (idx - 128);
            }
        } else {
            if (idx < 64) {
                relicBits0 &= ~(1ULL << idx);
            } else if (idx < 128) {
                relicBits1 &= ~(1ULL << (idx - 64));
            } else {
                relicBits2 &= ~(1ULL << (idx - 128));
            }
        }
    }

    template <RelicId r>
    bool Player::hasRelic() const {
        const int idx = static_cast<int>(r);
        if (idx < 64) {
            return relicBits0 & (1ULL << idx);
        } else if (idx < 128) {
            return relicBits1 & (1ULL << (idx - 64));
        } else {
            return relicBits2 & (1ULL << (idx - 128));
        }
    }

    template<Stance s>
    void Player::changeStance() {
        stance = s;
    }


}


#endif //STS_AI_PLAYER_H



#endif //STS_LIGHTSPEED_PLAYER_H
