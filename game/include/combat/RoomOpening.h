#pragma once
#include "combat/BattleContext.h"
#include "game/Game.h"
#include "constants/Events.h"
#include "constants/Rooms.h"

namespace sts {
// Both resident rooms and ordinary game contexts expose the same opening inputs.
template <class RoomView>
inline void prepareOpeningDeck(CardManager &cards, const RoomView &gc, BattleContext &bc) {
    cards.knownDrawTop = 0;
    cards.drawEvents = 0;

    cards.nextUniqueCardId = gc.deck.size();
    cards.handPainCount = false;
    cards.handNormalityCount = false;
    cards.strikeCount = 0;

    fixed_list<int, Deck::MAX_SIZE> idxs(gc.deck.size());
    for (int i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }
    java::Collections::shuffle(idxs.begin(), idxs.end(), java::Random(bc.shuffleRng.randomLong()));

    cards.drawPile.resize(gc.deck.size());
    cards.discardPile.clear();
    cards.exhaustPile.clear();

    int normalCount = 0;
    bool isInnateMemo[Deck::MAX_SIZE];

    for (int i = 0; i < gc.deck.size(); ++i) {
        const int deckIdx = idxs[i];
        const auto &deckCard = gc.deck.cards[deckIdx];

        bool isBottled = std::find(gc.deck.bottleIdxs.begin(), gc.deck.bottleIdxs.end(), deckIdx) !=
                         gc.deck.bottleIdxs.end();
        isInnateMemo[i] = deckCard.isInnate() || isBottled;

        if (!isInnateMemo[i]) {
            ++normalCount;
        }
    }

    int normalIdx = 0;
    int innateIdx = normalCount;

    for (int i = 0; i < gc.deck.size(); ++i) {
        const int deckIdx = idxs[i];
        const auto &deckCard = gc.deck.cards[deckIdx];

        if (isInnateMemo[i]) {
            cards.createDeckCardInstanceInDrawPile(deckCard, deckIdx, innateIdx);
            ++innateIdx;
        } else {
            cards.createDeckCardInstanceInDrawPile(deckCard, deckIdx, normalIdx);
            ++normalIdx;
        }
    }

    int innateCount = innateIdx - normalCount;
    if (innateCount > bc.player.cardDrawPerTurn) {
        bc.addToBot(Actions::DrawCards(innateCount - bc.player.cardDrawPerTurn));
    }
}

template <class RoomView, class BossPredicate>
inline void prepareOpeningRelics(BattleContext &bc, const RoomView &gc, BossPredicate isBoss) {
    bc.onUseRelicOrder.clear();
    bc.onEndTurnRelicOrder.clear();
    bc.onPostDrawRelicOrder.clear();
    for (const auto &relic : gc.relics.relics) {
        if (bc.hasOnUseCardHook(relic.id))
            bc.onUseRelicOrder.push_back(relic.id);
        if (bc.hasOnPlayerEndTurnHook(relic.id))
            bc.onEndTurnRelicOrder.push_back(relic.id);
        if (bc.hasOnPostDrawHook(relic.id))
            bc.onPostDrawRelicOrder.push_back(relic.id);
    }
    bc.player.relicBits0 = gc.relics.relicBits0;
    bc.player.relicBits1 = gc.relics.relicBits1;
    bc.player.relicBits2 = gc.relics.relicBits2;

    fixed_list<RelicId, 4> atBattleStartPreDraw;
    fixed_list<RelicId, 12> atBattleStart;
    fixed_list<RelicId, 3> atTurnStart;
    fixed_list<RelicId, 2> atTurnStartPostDraw;

    auto room = gc.curRoom;
    const bool eliteTrigger =
        room == Room::ELITE ||
        (room == Room::EVENT &&
         (gc.curEvent == Event::DEAD_ADVENTURER ||
          (gc.curEvent == Event::COLOSSEUM && bc.encounter == MonsterEncounter::COLOSSEUM_EVENT_NOBS)));

    auto &p = bc.player;
    p.neowLamentRemaining = 0;

    for (const auto &r : gc.relics.relics) {
        switch (r.id) {

        case R::HOLY_WATER:
        case R::NINJA_SCROLL:
        case R::PURE_WATER:
        case R::TOOLBOX:
            atBattleStartPreDraw.push_back(r.id);
            break;

        case R::ANCHOR:
        case R::BAG_OF_MARBLES:
        case R::BAG_OF_PREPARATION:
        case R::CLOCKWORK_SOUVENIR:
        case R::FOSSILIZED_HELIX:
        case R::GREMLIN_VISAGE:
        case R::MUTAGENIC_STRENGTH:
        case R::RED_MASK:
        case R::RED_SKULL:
        case R::RING_OF_THE_SNAKE:
        case R::TWISTED_FUNNEL:
            atBattleStart.push_back(r.id);
            break;

        case R::MARK_OF_PAIN:
            ++p.energyPerTurn;
            atBattleStart.push_back(r.id);
            break;

        case R::GAMBLING_CHIP:
        case R::WARPED_TONGS:
            atTurnStartPostDraw.push_back(r.id);
            break;

        case R::AKABEKO:
            p.buff<PS::VIGOR>(8);
            break;

        case R::BRIMSTONE:
            p.buff<PS::STRENGTH>(2);
            for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                Monster &m = bc.monsters.arr[i];
                if (m.isTargetable()) {
                    m.buff<MS::STRENGTH>(1);
                }
            }
            break;

        case R::ECTOPLASM:
            p.energyPerTurn++;
            break;

        case R::ENCHIRIDION: {
            const auto cardId = getTrulyRandomCardInCombat(bc.cardRandomRng, p.cc, CardType::POWER);
            auto c = bc.makeCardCopy(cardId);
            c.setCostForTurn(0);
            bc.addToBot(Actions::MakeTempCardInHand(c));
            break;
        }

        case R::HAPPY_FLOWER:
            bc.player.happyFlowerCounter = r.data + 1;
            if (bc.player.happyFlowerCounter == 3) {
                bc.player.happyFlowerCounter = 0;
                atTurnStart.push_back(r.id);
            }
            break;

        case R::INCENSE_BURNER:
            p.incenseBurnerCounter = r.data;
            if (++p.incenseBurnerCounter == 6) {
                p.incenseBurnerCounter = 0;
                atTurnStart.push_back(r.id);
            }
            break;

        case R::MERCURY_HOURGLASS:
            atTurnStart.push_back(r.id);
            break;

        case R::INK_BOTTLE:
            p.inkBottleCounter = r.data;
            break;

        case R::INSERTER:
            if (r.data) {
                p.inserterCounter = 0;
                p.increaseOrbSlots(1);
            } else {
                p.inserterCounter = 1;
            }
            break;

        case R::LIZARD_TAIL:
            p.setHasRelic<R::LIZARD_TAIL>(r.data);
            break;

        case R::NUNCHAKU:
            p.nunchakuCounter = r.data;
            break;

        case R::OMAMORI:
            p.setHasRelic<R::OMAMORI>(r.data);
            break;

        case R::PEN_NIB:
            if (r.data == 9) {
                p.buff<PS::PEN_NIB>(1);
                p.penNibCounter = -1;
            } else {
                p.penNibCounter = r.data;
            }
            break;

        case R::PHILOSOPHERS_STONE:
            for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                auto &m = bc.monsters.arr[i];
                // Native summon reserves are not Java monster objects.
                if (m.id == MonsterId::INVALID)
                    continue;
                m.buff<MS::STRENGTH>(1);
            }
            p.energyPerTurn++;
            break;

        case R::RUNIC_DOME:
            p.energyPerTurn++;
            break;

        case R::SNECKO_EYE:
            p.debuff<PS::CONFUSED>(1);
            break;

        case R::SOZU:
            p.energyPerTurn++;
            break;

        case R::SUNDIAL:
            p.sundialCounter = r.data;
            break;

        case R::VELVET_CHOKER:
            p.energyPerTurn++;
            break;

        case R::ANCIENT_TEA_SET:
            if (r.data != 0) {
                p.gainEnergy(2);
            }
            break;

        case R::BLOOD_VIAL:
            p.heal(2); // todo not correct
            break;

        case R::BRONZE_SCALES:
            p.buff<PS::THORNS>(3);
            break;

        case R::BUSTED_CROWN:
            p.energyPerTurn++;
            break;

        case R::COFFEE_DRIPPER:
            p.energyPerTurn++;
            break;

        case R::CRACKED_CORE:
            p.channelOrb(Orb::LIGHTNING);
            break;

        case R::CURSED_KEY:
            p.energyPerTurn++;
            break;

        case R::DAMARU:
            p.buff<PS::MANTRA>(1);
            p.totalMantraGained += 1;
            break;

        case R::DATA_DISK:
            p.buff<PS::FOCUS>(1);
            break;

        case R::DU_VU_DOLL:
            p.buff<PS::STRENGTH>(r.data);
            break;

        case R::FUSION_HAMMER:
            p.energyPerTurn++;
            break;

        case R::GIRYA:
            p.buff<PS::STRENGTH>(r.data);
            break;

        case R::LANTERN:
            p.gainEnergy(1);
            break;

        case R::NEOWS_LAMENT:
            p.neowLamentRemaining = std::max(0, r.data - 1);
            if (r.data > 0) {
                for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                    Monster &m = bc.monsters.arr[i];
                    if (m.id == MonsterId::INVALID)
                        continue;
                    m.curHp = 1;
                }
            }
            break;

        case R::NUCLEAR_BATTERY:
            p.channelOrb(Orb::FUSION);
            break;

        case R::ODDLY_SMOOTH_STONE:
            p.buff<PS::DEXTERITY>(1);
            break;

        case R::PANTOGRAPH:
            if (isBoss(bc.monsters)) {
                p.heal(25);
            }
            break;

        case R::PRESERVED_INSECT:
            if (eliteTrigger) {
                for (int i = 0; i < bc.monsters.monsterCount; ++i) {
                    Monster &m = bc.monsters.arr[i];
                    if (m.id == MonsterId::INVALID)
                        continue;
                    m.curHp = std::min(m.curHp, static_cast<int>(m.maxHp * .75f));
                }
            }
            break;

        case R::RING_OF_THE_SERPENT:
            // now handled in battlecontext init
            //                p.cardDrawPerTurn++;
            break;

        case R::RUNIC_CAPACITOR:
            p.increaseOrbSlots(3);
            break;

        case R::SLAVERS_COLLAR:
            if (eliteTrigger || isBoss(bc.monsters)) {
                p.energyPerTurn++;
            }
            break;

        case R::SLING_OF_COURAGE:
            if (eliteTrigger) {
                p.buff<PS::STRENGTH>(2);
            }
            break;

        case R::SYMBIOTIC_VIRUS:
            p.channelOrb(Orb::DARK);
            break;

        case R::TEARDROP_LOCKET:
            p.changeStance<Stance::CALM>();
            break;

        case R::THREAD_AND_NEEDLE:
            p.buff<PS::PLATED_ARMOR>(4);
            break;

        case R::VAJRA:
            p.buff<PS::STRENGTH>(1);
            break;

        default:
            break;
        }
    }

    // todo maybe move this to proper place -nvm drawCards is added below this
    for (auto r : atBattleStartPreDraw) {
        switch (r) {
        case R::HOLY_WATER:
            bc.addToBot(OpeningAction::create(OpeningAction::TempHand, int(CardId::MIRACLE), false, 3));
            break;

        case R::NINJA_SCROLL:
            bc.addToBot(OpeningAction::create(OpeningAction::TempHand, int(CardId::SHIV), false, 3));
            break;

        case R::PURE_WATER:
            bc.addToBot(OpeningAction::create(OpeningAction::TempHand, int(CardId::MIRACLE), false, 1));
            break;

        case R::TOOLBOX:
            bc.addToBot(OpeningAction::create(OpeningAction::Toolbox));
            break;

        default:
            break;
        }
    }

    bc.addToBot(OpeningAction::create(OpeningAction::Draw, p.cardDrawPerTurn));

    for (auto r : atBattleStart) {
        switch (r) {
        case R::ANCHOR:
            bc.addToBot(OpeningAction::create(OpeningAction::Block, 10));
            break;

        case R::BAG_OF_MARBLES:
            bc.addToBot(OpeningAction::create(OpeningAction::EnemyDebuff, int(MS::VULNERABLE), 1, false));
            break;

        case R::BAG_OF_PREPARATION:
            bc.addToBot(OpeningAction::create(OpeningAction::Draw, 2));
            break;

        case R::CLOCKWORK_SOUVENIR:
            // Both this and Mutagenic Strength prepend their actions.
            // The later relic's TOP actions therefore resolve first.
            bc.addToTop(OpeningAction::create(OpeningAction::PlayerBuff, int(PS::ARTIFACT), 1));
            break;

        case R::FOSSILIZED_HELIX:
            bc.addToBot(OpeningAction::create(OpeningAction::PlayerBuff, int(PS::BUFFER), 1));
            break;

        case R::GREMLIN_VISAGE:
            bc.addToBot(OpeningAction::create(OpeningAction::PlayerDebuff, int(PS::WEAK), 1, false));
            break;

        case R::MARK_OF_PAIN:
            bc.addToBot(OpeningAction::create(OpeningAction::TempDraw, int(CardId::WOUND), 2, true));
            break;

        case R::MUTAGENIC_STRENGTH:
            bc.addToTop(OpeningAction::create(OpeningAction::PlayerBuff, int(PS::STRENGTH), 3));
            bc.addToTop(OpeningAction::create(OpeningAction::PlayerDebuff, int(PS::LOSE_STRENGTH), 3, false));
            break;

        case R::RED_MASK:
            bc.addToBot(OpeningAction::create(OpeningAction::EnemyDebuff, int(MS::WEAK), 1, false));
            break;

        case R::RED_SKULL:
            // The real start action runs after a possible Toolbox choice.
            // Keep it pending when that actual root replaces public state;
            // an eager grant would be overwritten and never applied again.
            bc.addToBot(OpeningAction::create(OpeningAction::RedSkull));
            break;

        case R::RING_OF_THE_SNAKE:
            bc.addToBot(OpeningAction::create(OpeningAction::Draw, 2));
            break;

        case R::TWISTED_FUNNEL:
            bc.addToBot(OpeningAction::create(OpeningAction::EnemyDebuff, int(MS::POISON), 4, false));
            break;

        default:
            break;
        }
    }

    // Their counters advance synchronously, but their effects are BOTTOM
    // actions after atBattleStart, and remain pending at an opening Toolbox.
    for (auto r : atTurnStart) {
        switch (r) {
        case R::HAPPY_FLOWER:
            bc.addToBot(OpeningAction::create(OpeningAction::Energy, 1));
            break;
        case R::INCENSE_BURNER:
            bc.addToBot(OpeningAction::create(OpeningAction::PlayerBuff, int(PS::INTANGIBLE), 1));
            break;
        case R::MERCURY_HOURGLASS:
            bc.addToBot(OpeningAction::create(OpeningAction::DamageAll, 3));
            break;
        default:
            break;
        }
    }

    for (auto r : atTurnStartPostDraw) {
        switch (r) {
        case R::GAMBLING_CHIP:
            bc.addToBot(
                OpeningAction::create(OpeningAction::Gamble, int(SelectOrigin::Relic), int(R::GAMBLING_CHIP)));
            break;

        case R::WARPED_TONGS:
            bc.addToBot(OpeningAction::create(OpeningAction::Upgrade));
            break;

        default:
            break;
        }
    }

    // ** OnStartOfTurn ** ORBS todo
    // RelicCables -> OnStartOfTurn again for orb 0
}

template <class RoomView, class BossPredicate>
inline void startRoomBattle(BattleContext &bc, const RoomView &gc, MonsterEncounter encounterToInit,
                            int burningBuff, BossPredicate isBoss) {
    bc.pocketwatchCardsAtBoundary = 0;
    bc.undefinedBehaviorEvoked = false;
    bc.haveUsedDiscoveryAction = false;
    bc.seed = gc.seed;
    bc.floorNum = gc.floorNum;
    bc.encounter = encounterToInit;

    auto startRandom = Random(gc.seed + gc.floorNum);
    bc.aiRng = startRandom;
    bc.monsterHpRng = startRandom;
    bc.shuffleRng = startRandom;
    bc.cardRandomRng = startRandom;
    bc.miscRng = gc.miscRng;
    bc.potionRng = gc.potionRng;

    bc.ascension = gc.ascension;
    bc.outcome = Outcome::UNDECIDED;
    bc.inputState = InputState::EXECUTING_ACTIONS;
    bc.miscBits.reset();

    bc.monsterTurnIdx = 6;
    bc.skipMonsterTurn = false;
    bc.turnHasEnded = false;
    bc.isBattleOver = false;
    bc.stopAfterEnemyTurn = false;
    bc.postEnemyTurnBoundary = false;

    bc.actionQueue.clear();
    bc.cardQueue.clear();

    bc.potionCount = gc.potionCount;
    bc.potionCapacity = gc.potionCapacity;
    bc.potions = gc.potions;

    bc.player.cc = gc.cc;
    bc.player.curHp = gc.curHp;
    bc.player.maxHp = gc.maxHp;
    bc.player.gold = gc.gold;
    bc.player.stance = Stance::NEUTRAL;
    bc.player.orbSlots = (gc.cc == CharacterClass::DEFECT)
        ? 3 : (gc.hasRelic(R::PRISMATIC_SHARD) ? 1 : 0);
    bc.player.orbCount = 0;
    bc.player.orbs = {};
    bc.player.totalMantraGained = 0;
    bc.player.lastCardTypePlayed = CardType::INVALID;
    bc.player.orbsChanneledThisCombat = 0;
    bc.player.frostChanneledThisCombat = 0;
    bc.player.lightningChanneledThisCombat = 0;
    bc.player.clawBonus = 0;
    bc.player.powersPlayedThisCombat = 0;
    bc.player.lessonLearnedUpgrades = 0;
    bc.player.devaFormEnergyPerTurn = 1;
    bc.player.hoveringKiteTriggeredThisTurn = false;
    bc.player.emotionChipTriggered = false;
    bc.player.damagedLastTurn = false;
    bc.player.damagedThisTurn = false;
    bc.player.nightmareCards.clear();
    // AbstractPlayer.preBattlePrep initializes the bloodied latch for a fresh
    // battle; strict real roots subsequently restore both actual latch values.
    bc.player.bloodied = gc.curHp <= gc.maxHp / 2;
    bc.player.redSkullActive = false;

    bc.monsters.init(bc, encounterToInit);
    if (gc.curRoom == Room::ELITE && burningBuff >= 0) {
        bc.monsters.applyEmeraldEliteBuff(bc, burningBuff, gc.act);
    }

    bc.player.cardDrawPerTurn = 5;
    if (gc.hasRelic(R::SNECKO_EYE)) {
        bc.player.cardDrawPerTurn += 2;
    }
    if (gc.hasRelic(R::RING_OF_THE_SERPENT)) {
        bc.player.cardDrawPerTurn += 1;
    }

    prepareOpeningDeck(bc.cards, gc, bc);

    prepareOpeningRelics(bc, gc, isBoss);
    bc.player.energy += bc.player.energyPerTurn;

    bc.executeActions();
}
} // namespace sts
