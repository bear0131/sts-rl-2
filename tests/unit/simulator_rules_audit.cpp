#include "combat/BattleContext.h"
#include "game/GameContext.h"
#include "sim/search/GameAction.h"

#include <iostream>
#include <stdexcept>
#include <string>

using namespace sts;

namespace {

void require(bool cond, const std::string &msg) {
    if (!cond) {
        throw std::runtime_error("FAILED: " + msg);
    }
}

int countCurses(const Deck &deck) {
    int n = 0;
    for (int i = 0; i < deck.size(); ++i) {
        if (deck.cards[i].getRarity() == CardRarity::CURSE) ++n;
    }
    return n;
}

BattleContext makeBattle(int asc, MonsterEncounter enc, std::uint64_t seed = 42, int act = 1) {
    GameContext gc(CharacterClass::IRONCLAD, seed, asc);
    gc.act = act;
    BattleContext bc;
    bc.init(gc, enc);
    return bc;
}

void drainQueue(BattleContext &bc) {
    bc.inputState = InputState::EXECUTING_ACTIONS;
    bc.executeActions();
}

void drainActionQueueOnly(BattleContext &bc) {
    while (!bc.actionQueue.isEmpty()) {
        auto act = std::move(bc.actionQueue.popFront());
        act(bc);
    }
}

void testShieldAndSpearFacing() {
    // 1a. Targeted potion turns facing: facing Spear(1), Fire Potion on Shield(0) -> Spear skewer hits 15x4.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::SHIELD_AND_SPEAR, 100, 4);
        require(bc.player.hasStatus<PlayerStatus::SURROUNDED>(), "expected SURROUNDED in Act 4 elite");
        bc.player.lastTargetedMonster = 1; // facing Spear
        bc.monsters.arr[1].setMove(MonsterMoveId::SPIRE_SPEAR_SKEWER);
        require(bc.monsters.arr[1].calculateDamageToPlayer(bc, 10) == 10, "facing spear should take 10 base");

        bc.potions[0] = Potion::FIRE_POTION;
        bc.potionCount = 1;
        bc.drinkPotion(0, 0); // target Shield(0)
        drainQueue(bc);

        require(bc.player.lastTargetedMonster == 0, "targeted potion on Shield should turn facing to 0");
        require(bc.monsters.arr[1].calculateDamageToPlayer(bc, 10) == 15,
                "after Fire Potion on Shield, Spear Skewer should hit 15x4 from behind");
    }

    // 1b. Autoplayed targeted card must NOT turn facing, while manual targeted card DOES.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::SHIELD_AND_SPEAR, 101, 4);
        bc.player.lastTargetedMonster = 0; // facing Shield
        bc.monsters.arr[1].setMove(MonsterMoveId::SPIRE_SPEAR_SKEWER);
        const int spearHpBefore = bc.monsters.arr[1].curHp;

        CardQueueItem autoItem(CardInstance(CardId::STRIKE_RED), 1, bc.player.energy);
        autoItem.autoplay = true;
        autoItem.freeToPlay = true;
        bc.addToTopCard(autoItem);
        drainQueue(bc);

        require(bc.monsters.arr[1].curHp < spearHpBefore, "autoplayed Strike must actually execute");
        require(bc.player.lastTargetedMonster == 0, "autoplayed Strike on Spear must not turn facing");
        require(bc.monsters.arr[1].calculateDamageToPlayer(bc, 10) == 15,
                "after autoplayed Strike on Spear, Spear Skewer should remain 15x4");

        const int spearHpBeforeManual = bc.monsters.arr[1].curHp;
        CardQueueItem manualItem(CardInstance(CardId::STRIKE_RED), 1, bc.player.energy);
        manualItem.autoplay = false;
        manualItem.freeToPlay = true;
        bc.addToBotCard(manualItem);
        drainQueue(bc);

        require(bc.monsters.arr[1].curHp < spearHpBeforeManual, "manual Strike must actually execute");
        require(bc.player.lastTargetedMonster == 1, "manual Strike on Spear must turn facing to 1");
        require(bc.monsters.arr[1].calculateDamageToPlayer(bc, 10) == 10,
                "after manual Strike on Spear, Spear Skewer should drop to 10x4");
    }

    // 1c. When Shield or Spear dies, remove SURROUNDED and face the survivor.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::SHIELD_AND_SPEAR, 102, 4);
        bc.player.lastTargetedMonster = 0; // facing Shield(0)
        bc.monsters.arr[0].curHp = 0;
        bc.monsters.arr[0].die(bc);

        require(!bc.player.hasStatus<PlayerStatus::SURROUNDED>(),
                "killing Shield should remove SURROUNDED");
        require(bc.player.lastTargetedMonster == 1,
                "killing Shield should turn facing to surviving Spear(1)");
        require(bc.monsters.arr[1].calculateDamageToPlayer(bc, 10) == 10,
                "surviving Spear should not get back-attack bonus");
    }
}

void testGremlinNobA18Cycle() {
    BattleContext bc = makeBattle(18, MonsterEncounter::GREMLIN_NOB, 200, 1);
    auto &nob = bc.monsters.arr[0];
    // After init(), turn 1 move is already rolled as BELLOW.
    require(nob.moveHistory[0] == MonsterMoveId::GREMLIN_NOB_BELLOW, "Nob T1 must be BELLOW");

    const MonsterMoveId expected[] = {
        MonsterMoveId::GREMLIN_NOB_SKULL_BASH,
        MonsterMoveId::GREMLIN_NOB_RUSH,
        MonsterMoveId::GREMLIN_NOB_RUSH,
        MonsterMoveId::GREMLIN_NOB_SKULL_BASH,
        MonsterMoveId::GREMLIN_NOB_RUSH,
        MonsterMoveId::GREMLIN_NOB_RUSH,
    };
    for (int i = 0; i < 6; ++i) {
        nob.rollMove(bc);
        require(nob.moveHistory[0] == expected[i],
                "Nob A18+ cycle mismatch at step " + std::to_string(i));
    }
}

void testFungiBeastSporeCloud() {
    // 3a. Killed on player turn (turnHasEnded=false): vulnerable decays at end of round (2 -> 1).
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::TWO_FUNGI_BEASTS, 300, 1);
        bc.turnHasEnded = false;
        bc.monsters.arr[0].curHp = 0;
        bc.monsters.arr[0].die(bc);
        drainActionQueueOnly(bc);
        require(bc.player.getStatus<PlayerStatus::VULNERABLE>() == 2, "Spore Cloud grants 2 Vulnerable");
        require(!bc.player.wasJustApplied<PlayerStatus::VULNERABLE>(),
                "player-turn Spore Cloud kill must not set justApplied");
        bc.player.applyAtEndOfRoundPowers();
        require(bc.player.getStatus<PlayerStatus::VULNERABLE>() == 1,
                "player-turn Spore Cloud Vulnerable should decay to 1 at end of round");
    }

    // 3b. Killed on enemy turn (turnHasEnded=true): vulnerable skips first decay (remains 2).
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::TWO_FUNGI_BEASTS, 301, 1);
        bc.turnHasEnded = true;
        bc.monsters.arr[0].curHp = 0;
        bc.monsters.arr[0].die(bc);
        drainActionQueueOnly(bc);
        require(bc.player.getStatus<PlayerStatus::VULNERABLE>() == 2, "Spore Cloud grants 2 Vulnerable");
        require(bc.player.wasJustApplied<PlayerStatus::VULNERABLE>(),
                "enemy-turn Spore Cloud kill must set justApplied");
        bc.player.applyAtEndOfRoundPowers();
        require(bc.player.getStatus<PlayerStatus::VULNERABLE>() == 2,
                "enemy-turn Spore Cloud Vulnerable should stay 2 after end of round");
    }
}

void testRomeoA17Cycle() {
    auto runRomeo = [](int asc) {
        BattleContext bc = makeBattle(asc, MonsterEncounter::MASKED_BANDITS_EVENT, 400, 2);
        // Find Romeo
        int rIdx = -1;
        for (int i = 0; i < bc.monsters.monsterCount; ++i) {
            if (bc.monsters.arr[i].id == MonsterId::ROMEO) rIdx = i;
        }
        require(rIdx >= 0, "Romeo not found in MASKED_BANDITS");
        auto &romeo = bc.monsters.arr[rIdx];
        require(romeo.moveHistory[0] == MonsterMoveId::ROMEO_MOCK, "Romeo T1 must be MOCK");

        std::vector<MonsterMoveId> seq;
        seq.push_back(romeo.moveHistory[0]);
        for (int t = 0; t < 5; ++t) {
            romeo.takeTurn(bc);
            drainActionQueueOnly(bc);
            seq.push_back(romeo.moveHistory[0]);
        }
        return seq;
    };

    auto seq16 = runRomeo(16);
    require(seq16[1] == MonsterMoveId::ROMEO_AGONIZING_SLASH, "A16 T2 AGONIZING");
    require(seq16[2] == MonsterMoveId::ROMEO_CROSS_SLASH, "A16 T3 CROSS");
    require(seq16[3] == MonsterMoveId::ROMEO_AGONIZING_SLASH, "A16 T4 must return to AGONIZING");

    for (int asc : {17, 20}) {
        auto seq = runRomeo(asc);
        require(seq[1] == MonsterMoveId::ROMEO_AGONIZING_SLASH, "A17+ T2 AGONIZING");
        require(seq[2] == MonsterMoveId::ROMEO_CROSS_SLASH, "A17+ T3 CROSS");
        require(seq[3] == MonsterMoveId::ROMEO_CROSS_SLASH, "A17+ T4 must repeat CROSS_SLASH");
        require(seq[4] == MonsterMoveId::ROMEO_AGONIZING_SLASH, "A17+ T5 must return to AGONIZING");
        require(seq[5] == MonsterMoveId::ROMEO_CROSS_SLASH, "A17+ T6 CROSS");
    }
}

void testDebuffOrderGuardianAndSnecko() {
    // 5a. Guardian Vent Steam: Weak first, then Vulnerable -> 1 Artifact blocks Weak, leaves Vulnerable.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::THE_GUARDIAN, 500, 1);
        bc.player.buff<PlayerStatus::ARTIFACT>(1);
        auto &g = bc.monsters.arr[0];
        g.setMove(MonsterMoveId::THE_GUARDIAN_VENT_STEAM);
        g.takeTurn(bc);
        drainActionQueueOnly(bc);

        require(bc.player.getStatus<PlayerStatus::ARTIFACT>() == 0, "Artifact consumed by Weak");
        require(!bc.player.hasStatus<PlayerStatus::WEAK>(), "Weak must be blocked by Artifact");
        require(bc.player.getStatus<PlayerStatus::VULNERABLE>() == 2,
                "Vulnerable must remain after 1 Artifact");
        require(g.moveHistory[0] == MonsterMoveId::THE_GUARDIAN_WHIRLWIND, "next move WHIRLWIND");
        require(g.calculateDamageToPlayer(bc, 5) == 7,
                "Guardian Whirlwind with Vulnerable should be 7x4");
    }

    // 5b. Snecko A17+ Tail Whip: Weak first, then Vulnerable -> 1 Artifact leaves Vulnerable.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::SNECKO, 501, 2);
        bc.player.buff<PlayerStatus::ARTIFACT>(1);
        auto &s = bc.monsters.arr[0];
        s.setMove(MonsterMoveId::SNECKO_TAIL_WHIP);
        s.takeTurn(bc);
        drainActionQueueOnly(bc);

        require(bc.player.getStatus<PlayerStatus::ARTIFACT>() == 0, "Artifact consumed by Snecko Weak");
        require(!bc.player.hasStatus<PlayerStatus::WEAK>(), "Snecko Weak must be blocked by Artifact");
        require(bc.player.getStatus<PlayerStatus::VULNERABLE>() == 2,
                "Snecko Vulnerable must remain after 1 Artifact");
    }
}

void testWrithingMassAndExploder() {
    // 6a. Writhing Mass: lastMove=FLAIL + roll>=70 rerolls 0..69 (AI seeds 54->IMPLANT, 3->MULTI_STRIKE, 27->STRONG_STRIKE)
    auto checkWrithingSeed = [](std::uint64_t aiSeed, MonsterMoveId expected) {
        BattleContext bc = makeBattle(20, MonsterEncounter::WRITHING_MASS, 600, 3);
        auto &wm = bc.monsters.arr[0];
        wm.moveHistory[0] = MonsterMoveId::WRITHING_MASS_FLAIL;
        wm.miscInfo = 0; // IMPLANT_NOT_USED
        bc.aiRng = Random(aiSeed);
        wm.rollMove(bc);
        require(wm.moveHistory[0] == expected,
                "Writhing Mass FLAIL reroll mismatch for aiSeed=" + std::to_string(aiSeed) +
                " got=" + std::to_string(static_cast<int>(wm.moveHistory[0])));
    };
    checkWrithingSeed(54, MonsterMoveId::WRITHING_MASS_IMPLANT);
    checkWrithingSeed(3, MonsterMoveId::WRITHING_MASS_MULTI_STRIKE);
    checkWrithingSeed(27, MonsterMoveId::WRITHING_MASS_STRONG_STRIKE);

    // 6a2. Writhing Mass: lastMove=WITHER + roll in [20,39] rerolling high [40,99] re-enters full dispatch.
    {
        std::uint64_t seedMid = 0, seedHigh = 0;
        for (std::uint64_t s = 1; s < 10000 && (!seedMid || !seedHigh); ++s) {
            Random r(s);
            if (!r.randomBoolean(0.4f)) {
                int r2 = r.random(40, 99);
                if (!seedMid && r2 < 70) seedMid = s;
                if (!seedHigh && r2 >= 70) seedHigh = s;
            }
        }
        require(seedMid != 0 && seedHigh != 0, "failed to find WITHER high-reroll seeds");

        auto checkWitherHigh = [](std::uint64_t aiSeed, MonsterMoveId expected) {
            BattleContext bc = makeBattle(20, MonsterEncounter::WRITHING_MASS, 600, 3);
            auto &wm = bc.monsters.arr[0];
            wm.moveHistory[0] = MonsterMoveId::WRITHING_MASS_WITHER;
            wm.miscInfo = 0;
            bc.aiRng = Random(aiSeed);
            const int c0 = bc.aiRng.counter;
            int miscCopy = wm.miscInfo;
            auto m = wm.getMoveForRoll(bc, miscCopy, 25);
            require(m == expected, "Writhing Mass WITHER high-reroll mismatch");
            require(bc.aiRng.counter == c0 + 2, "WITHER high-reroll should advance aiRng by 2");
        };
        checkWitherHigh(seedMid, MonsterMoveId::WRITHING_MASS_MULTI_STRIKE);
        checkWitherHigh(seedHigh, MonsterMoveId::WRITHING_MASS_FLAIL);
    }

    // 6b. Writhing Mass WITHER is classified as an attack so Spot Weakness works.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::WRITHING_MASS, 601, 3);
        auto &wm = bc.monsters.arr[0];
        wm.setMove(MonsterMoveId::WRITHING_MASS_WITHER);
        require(wm.isAttacking(), "WRITHING_MASS_WITHER must be marked as attacking");

        CardQueueItem sw(CardInstance(CardId::SPOT_WEAKNESS), 0, bc.player.energy);
        sw.freeToPlay = true;
        bc.addToBotCard(sw);
        drainQueue(bc);
        require(bc.player.getStatus<PlayerStatus::STRENGTH>() == 3,
                "Spot Weakness must grant +3 Strength vs WRITHING_MASS_WITHER");
    }

    // 6c. Exploder: EXPLODER_EXPLODE has 0 base attack damage (not an attack),
    // and executes SuicideAction BEFORE 30 THORNS damage; 26 HP + 4 Block still dies.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::THREE_SHAPES, 602, 3);
        // Set slot 0 as sole alive Exploder
        bc.monsters.arr[0] = Monster();
        bc.monsters.arr[0].construct(bc, MonsterId::EXPLODER, 0);
        bc.monsters.monsterCount = 1;
        bc.monsters.monstersAlive = 1;
        auto &ex = bc.monsters.arr[0];
        ex.setMove(MonsterMoveId::EXPLODER_EXPLODE);

        require(!ex.isAttacking(), "EXPLODER_EXPLODE must not be classified as attack");
        require(ex.getMoveBaseDamage(bc).damage == 0,
                "EXPLODER_EXPLODE base move damage must be 0 (UNKNOWN intent)");

        bc.player.curHp = 26;
        bc.player.block = 4;
        ex.takeTurn(bc);
        drainQueue(bc);

        require(ex.isDying(), "Exploder must have suicided");
        require(bc.player.curHp == 0 && bc.outcome == Outcome::PLAYER_LOSS,
                "Sole Exploder vs 26 HP + 4 Block must still kill player");
    }

    // 6d. Exploder survives check: 35 HP + 4 Block takes 26 unblocked damage after Exploder suicides and wins.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::THREE_SHAPES, 603, 3);
        bc.monsters.arr[0] = Monster();
        bc.monsters.arr[0].construct(bc, MonsterId::EXPLODER, 0);
        bc.monsters.monsterCount = 1;
        bc.monsters.monstersAlive = 1;
        auto &ex = bc.monsters.arr[0];
        ex.setMove(MonsterMoveId::EXPLODER_EXPLODE);

        bc.player.curHp = 35;
        bc.player.block = 4;
        ex.takeTurn(bc);
        drainQueue(bc);

        require(ex.isDying(), "Exploder must suicide");
        require(bc.player.curHp == 9 && bc.outcome == Outcome::PLAYER_VICTORY,
                "35 HP + 4 Block should take 26 damage and win");
    }
}

void testGremlinLeaderCenturionShieldGremlin() {
    // 7a. SummonGremlins grants Mad Gremlin its ANGRY power (2 at A17+).
    {
        bool testedMad = false;
        for (std::uint64_t seed = 1; seed <= 50 && !testedMad; ++seed) {
            BattleContext bc = makeBattle(20, MonsterEncounter::GREMLIN_LEADER, seed, 2);
            // Kill initial minions in slots 0..2
            for (int i = 0; i < 3; ++i) {
                if (bc.monsters.arr[i].id != MonsterId::GREMLIN_LEADER && !bc.monsters.arr[i].isDying()) {
                    bc.monsters.arr[i].curHp = 0;
                    bc.monsters.arr[i].die(bc);
                }
            }
            drainActionQueueOnly(bc);
            bc.addToBot(Actions::SummonGremlins());
            drainActionQueueOnly(bc);
            for (int i = 0; i < 3; ++i) {
                if (bc.monsters.arr[i].id == MonsterId::MAD_GREMLIN && !bc.monsters.arr[i].isDying()) {
                    require(bc.monsters.arr[i].getStatus<MonsterStatus::ANGRY>() == 2,
                            "Summoned Mad Gremlin at A20 must have ANGRY=2");
                    testedMad = true;
                }
            }
        }
        require(testedMad, "failed to summon a Mad Gremlin within 50 seeds");
    }

    // 7b. Gremlin Leader Encourage block: A3/A17 -> 6, A18/A20 -> 10.
    for (auto [asc, expectedBlock] : std::vector<std::pair<int,int>>{{3, 6}, {17, 6}, {18, 10}, {20, 10}}) {
        BattleContext bc = makeBattle(asc, MonsterEncounter::GREMLIN_LEADER, 700, 2);
        auto &leader = bc.monsters.arr[3];
        require(leader.id == MonsterId::GREMLIN_LEADER, "slot 3 should be Gremlin Leader");
        // Ensure slot 1 has an alive minion with 0 block
        int mIdx = -1;
        for (int i = 0; i < 3; ++i) {
            if (!bc.monsters.arr[i].isDying()) {
                bc.monsters.arr[i].block = 0;
                mIdx = i;
                break;
            }
        }
        require(mIdx >= 0, "expected alive gremlin minion");
        leader.setMove(MonsterMoveId::GREMLIN_LEADER_ENCOURAGE);
        leader.takeTurn(bc);
        drainActionQueueOnly(bc);
        require(bc.monsters.arr[mIdx].block == expectedBlock,
                "Encourage block mismatch at A" + std::to_string(asc) +
                ": got " + std::to_string(bc.monsters.arr[mIdx].block));
    }

    // 7c. Gremlin Leader with 1 alive gremlin, lastMove=STAB, roll>=80 rerolls again if roll2==80.
    {
        std::uint64_t hit80Seed = 0;
        for (std::uint64_t s = 1; s < 50000; ++s) {
            Random r(s);
            if (r.random(0, 80) == 80) {
                hit80Seed = s;
                break;
            }
        }
        require(hit80Seed != 0, "could not find seed hitting 80 in random(0, 80)");

        BattleContext bc = makeBattle(20, MonsterEncounter::GREMLIN_LEADER, 701, 2);
        // Leave exactly 1 alive minion
        int aliveMinions = 0;
        for (int i = 0; i < 3; ++i) {
            if (!bc.monsters.arr[i].isDying()) {
                if (aliveMinions >= 1) {
                    bc.monsters.arr[i].curHp = 0;
                    bc.monsters.arr[i].die(bc);
                } else {
                    ++aliveMinions;
                }
            }
        }
        auto &leader = bc.monsters.arr[3];
        leader.moveHistory[0] = MonsterMoveId::GREMLIN_LEADER_STAB;
        bc.aiRng = Random(hit80Seed);
        const int beforeCounter = bc.aiRng.counter;
        int miscCopy = leader.miscInfo;
        auto nextMove = leader.getMoveForRoll(bc, miscCopy, 85);
        require(bc.aiRng.counter >= beforeCounter + 2,
                "Gremlin Leader STAB reroll hitting 80 must reroll again");
        require(nextMove == MonsterMoveId::GREMLIN_LEADER_RALLY ||
                nextMove == MonsterMoveId::GREMLIN_LEADER_ENCOURAGE,
                "Gremlin Leader STAB reroll must pick RALLY or ENCOURAGE");
    }

    // 7d. Centurion Defend: still consumes 1 aiRng roll with 1 ally; blocks self if ally died.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::CENTURION_AND_HEALER, 702, 2);
        auto &cent = bc.monsters.arr[0];
        auto &mystic = bc.monsters.arr[1];
        cent.block = 0;
        mystic.block = 0;
        cent.setMove(MonsterMoveId::CENTURION_DEFEND);
        const int counterBefore = bc.aiRng.counter;
        cent.takeTurn(bc);
        drainActionQueueOnly(bc);
        require(mystic.block == 20, "Centurion Defend A20 should give 20 block to Mystic");
        // GainBlockRandomEnemy consumes 1 aiRng roll + RollMove consumes at least 1 aiRng roll => >= 2
        require(bc.aiRng.counter >= counterBefore + 2,
                "Centurion Defend must consume aiRng even with 1 ally");

        // Now kill Mystic before Centurion defends -> Centurion blocks self
        mystic.curHp = 0;
        mystic.die(bc);
        drainActionQueueOnly(bc);
        cent.block = 0;
        cent.setMove(MonsterMoveId::CENTURION_DEFEND);
        cent.takeTurn(bc);
        drainActionQueueOnly(bc);
        require(cent.block == 20, "Centurion Defend with dead ally must block self");
    }

    // 7e. Shield Gremlin excludes allies with ESCAPE intent in GainBlockRandomEnemy.
    {
        BattleContext bc = makeBattle(20, MonsterEncounter::GREMLIN_GANG, 703, 1);
        // Set slot 0 as Shield Gremlin, slot 1 as Mad Gremlin with ESCAPE intent, rest dead.
        bc.monsters.arr[0] = Monster();
        bc.monsters.arr[0].construct(bc, MonsterId::SHIELD_GREMLIN, 0);
        bc.monsters.arr[1] = Monster();
        bc.monsters.arr[1].construct(bc, MonsterId::MAD_GREMLIN, 1);
        bc.monsters.arr[1].setMove(MonsterMoveId::GENERIC_ESCAPE_MOVE);
        bc.monsters.monsterCount = 2;
        bc.monsters.monstersAlive = 2;

        bc.monsters.arr[0].block = 0;
        bc.monsters.arr[1].block = 0;
        bc.monsters.arr[0].setMove(MonsterMoveId::SHIELD_GREMLIN_PROTECT);
        bc.monsters.arr[0].takeTurn(bc);
        drainActionQueueOnly(bc);
        require(bc.monsters.arr[1].block == 0, "Escaping ally must not receive Shield Gremlin block");
        require(bc.monsters.arr[0].block == 11, "Shield Gremlin must block itself when only ally is escaping");
    }
}

void testNeowTransformTwo() {
    // 8a. Non-curse drawback: no curse added and cardRng counter unchanged by curse roll.
    {
        GameContext gc(CharacterClass::IRONCLAD, 15, 20);
        const int cursesBefore = countCurses(gc.deck);
        const auto cardRngBefore = gc.cardRng;
        Neow::Option opt{Neow::Bonus::TRANSFORM_TWO_CARDS, Neow::Drawback::TEN_PERCENT_HP_LOSS};
        gc.chooseNeowOption(opt);
        require(gc.screenState == ScreenState::CARD_SELECT, "expected CARD_SELECT for TRANSFORM_TWO_CARDS");
        require(countCurses(gc.deck) == cursesBefore,
                "non-curse TRANSFORM_TWO_CARDS must not add a curse immediately");
        require(gc.cardRng.counter == cardRngBefore.counter,
                "non-curse TRANSFORM_TWO_CARDS must not consume cardRng for a curse");

        // Select 2 cards
        gc.chooseSelectCardScreenOption(0);
        gc.chooseSelectCardScreenOption(1);
        require(countCurses(gc.deck) == cursesBefore,
                "non-curse TRANSFORM_TWO_CARDS must not add a curse after transform");
        require(gc.screenState == ScreenState::MAP_SCREEN, "should return to map after transform");
    }

    // 8b. Drawback::CURSE: adds exactly 1 curse when completing transform.
    {
        GameContext gc(CharacterClass::IRONCLAD, 15, 20);
        const int cursesBefore = countCurses(gc.deck);
        Neow::Option opt{Neow::Bonus::TRANSFORM_TWO_CARDS, Neow::Drawback::CURSE};
        gc.chooseNeowOption(opt);
        gc.chooseSelectCardScreenOption(0);
        gc.chooseSelectCardScreenOption(1);
        require(countCurses(gc.deck) == cursesBefore + 1,
                "curse-drawback TRANSFORM_TWO_CARDS must add exactly 1 curse");
    }
}

void testBonfireSpirits() {
    // 9a. Uncommon card heals to full HP (19/75 -> 75/75), maxHp unchanged.
    {
        GameContext gc(CharacterClass::IRONCLAD, 900, 20);
        gc.maxHp = 75;
        gc.curHp = 19;
        gc.deck.obtain(gc, Card(CardId::COMBUST));
        gc.curEvent = Event::BONFIRE_SPIRITS;
        gc.setupEvent();
        int idx = -1;
        for (int i = 0; i < gc.info.toSelectCards.size(); ++i) {
            if (gc.info.toSelectCards[i].card.id == CardId::COMBUST) idx = i;
        }
        require(idx >= 0, "COMBUST not found in Bonfire selection");
        gc.chooseSelectCardScreenOption(idx);
        require(gc.curHp == 75 && gc.maxHp == 75,
                "Bonfire uncommon sacrifice should heal 19/75 to 75/75");
    }

    // 9b. Rare card grants +10 maxHp and heals to full (19/75 -> 85/85).
    {
        GameContext gc(CharacterClass::IRONCLAD, 901, 20);
        gc.maxHp = 75;
        gc.curHp = 19;
        gc.deck.obtain(gc, Card(CardId::DEMON_FORM));
        gc.curEvent = Event::BONFIRE_SPIRITS;
        gc.setupEvent();
        int idx = -1;
        for (int i = 0; i < gc.info.toSelectCards.size(); ++i) {
            if (gc.info.toSelectCards[i].card.id == CardId::DEMON_FORM) idx = i;
        }
        require(idx >= 0, "DEMON_FORM not found in Bonfire selection");
        gc.chooseSelectCardScreenOption(idx);
        require(gc.curHp == 85 && gc.maxHp == 85,
                "Bonfire rare sacrifice should raise maxHp +10 and heal to full 85/85");
    }
}

void testEventResetAndShopClear() {
    // 10a. Entering a new event clears previous event fields (e.g., World of Goop goldLoss -> Masked Bandits).
    {
        GameContext gc(CharacterClass::IRONCLAD, 1000, 20);
        gc.gold = 200;
        gc.curEvent = Event::WORLD_OF_GOOP;
        gc.setupEvent();
        require(gc.info.goldLoss > 0, "World of Goop should populate goldLoss");
        gc.info.eventData = 3;
        gc.info.phase = 2;
        gc.info.hpAmount0 = 25;

        gc.curEvent = Event::MASKED_BANDITS;
        gc.setupEvent();
        require(gc.info.goldLoss == 0, "new event must clear stale goldLoss");
        require(gc.info.eventData == 0, "new event must clear stale eventData");
        require(gc.info.phase == 0, "new event must clear stale phase");
        require(gc.info.hpAmount0 == 0, "new event must clear stale hpAmount0");
    }

    // 10b. Shop clears bought card/relic/potion without Courier while keeping other slots intact.
    {
        GameContext gc(CharacterClass::IRONCLAD, 1001, 20);
        gc.gold = 9999;
        gc.potionCount = 0;
        gc.potions.fill(Potion::EMPTY_POTION_SLOT);
        gc.screenState = ScreenState::SHOP_ROOM;
        gc.info.shop.setup(gc);

        const Card otherCard = gc.info.shop.cards[2];
        const RelicId otherRelic = gc.info.shop.relics[1];
        const Potion otherPotion = gc.info.shop.potions[2];

        gc.info.shop.buyCard(gc, 1);
        require(gc.info.shop.cardPrice(1) == -1, "bought card price should be -1");
        require(gc.info.shop.cards[1].id == CardId::INVALID, "bought card slot should be cleared to INVALID");
        require(gc.info.shop.cards[2].id == otherCard.id, "other card slot must remain unchanged");

        gc.info.shop.buyRelic(gc, 0);
        require(gc.info.shop.relicPrice(0) == -1, "bought relic price should be -1");
        require(gc.info.shop.relics[0] == RelicId::INVALID, "bought relic slot should be cleared to INVALID");
        require(gc.info.shop.relics[1] == otherRelic, "other relic slot must remain unchanged");

        gc.info.shop.buyPotion(gc, 0);
        require(gc.info.shop.potionPrice(0) == -1, "bought potion price should be -1");
        require(gc.info.shop.potions[0] == Potion::EMPTY_POTION_SLOT,
                "bought potion slot should be cleared to EMPTY_POTION_SLOT");
        require(gc.info.shop.potions[2] == otherPotion, "other potion slot must remain unchanged");

        // Buying an egg relic after a card slot was cleared must not crash or corrupt empty slots.
        gc.info.shop.relics[2] = RelicId::MOLTEN_EGG;
        gc.info.shop.relicPrice(2) = 100;
        gc.info.shop.buyRelic(gc, 2);
        require(gc.info.shop.cards[1].id == CardId::INVALID, "empty card slot must stay INVALID after egg");
    }
}

void testAct3JawWormHorde() {
    // 11a. A0/A1 starting block is 6 (not 5), and moveHistory[1] is INVALID (no DARKLING_REGROW placeholder).
    for (int asc : {0, 1}) {
        BattleContext bc = makeBattle(asc, MonsterEncounter::JAW_WORM_HORDE, 1100, 3);
        for (int i = 0; i < 3; ++i) {
            const auto &m = bc.monsters.arr[i];
            require(m.block == 6, "Act 3 Jaw Worm Horde A0-1 starting block must be 6");
            require(m.moveHistory[1] == MonsterMoveId::INVALID,
                    "Act 3 Jaw Worm Horde must not inject DARKLING_REGROW placeholder into moveHistory");
        }
    }

    // 11b. Act 3 Jaw Worm Horde rolls hard-mode opening moves (not forced CHOMP on all 3).
    bool sawNonChompOpening = false;
    for (std::uint64_t seed = 1; seed <= 20 && !sawNonChompOpening; ++seed) {
        BattleContext bc = makeBattle(20, MonsterEncounter::JAW_WORM_HORDE, seed, 3);
        for (int i = 0; i < 3; ++i) {
            const auto &m = bc.monsters.arr[i];
            require(m.block == 9, "Act 3 Jaw Worm Horde A20 starting block must be 9");
            require(m.moveHistory[1] == MonsterMoveId::INVALID, "no placeholder history");
            if (m.moveHistory[0] != MonsterMoveId::JAW_WORM_CHOMP) {
                sawNonChompOpening = true;
            }
        }
    }
    require(sawNonChompOpening, "Act 3 Jaw Worm Horde must roll non-CHOMP hard opening moves");
}

} // namespace

int main() {
    testShieldAndSpearFacing();
    testGremlinNobA18Cycle();
    testFungiBeastSporeCloud();
    testRomeoA17Cycle();
    testDebuffOrderGuardianAndSnecko();
    testWrithingMassAndExploder();
    testGremlinLeaderCenturionShieldGremlin();
    testNeowTransformTwo();
    testBonfireSpirits();
    testEventResetAndShopClear();
    testAct3JawWormHorde();
    std::cout << "ALL 11 SIMULATOR RULE AUDIT REGRESSION TESTS PASSED\n";
    return 0;
}
