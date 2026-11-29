#include "../src/combat_snapshot.h"
#include "native/include/state_codec.h"
#include "sim/search/Action.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace sts;
namespace {
void require(bool ok, const char *reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
void checkRejected(std::string bytes) {
    std::istringstream in(bytes, std::ios::binary);
    try {
        train::CombatSnapshot::read(in);
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("invalid snapshot accepted");
}
void archivedWords(const char *path) {
    std::ifstream in(path, std::ios::binary);
    auto read = [&](auto *dst, int bytes) {
        require(bool(in.read(reinterpret_cast<char *>(dst), bytes)), "truncated saved battle");
    };
    unsigned count = 0;
    read(&count, 4);
    require(count > 0 && count <= 4096, "invalid battle count");
    std::vector<unsigned long long> input(8192), output(8192);
    std::size_t total = 0;
    for (unsigned j = 0; j < count; ++j) {
        unsigned n;
        read(&n, 4);
        require(n > 0 && n <= 8192, "invalid word count");
        read(input.data(), int(n * 8));
        BattleContext state{};
        device_state::Archive<true> load{input.data(), int(n)};
        load.field(state);
        device_state::Archive<false> save{output.data(), 8192};
        save.field(state);
        require(load.at == int(n) && save.at == int(n) && save.portable &&
                    std::equal(input.begin(), input.begin() + n, output.begin()),
                "saved state changed during import");
        total += n;
    }
    require(in.peek() == std::char_traits<char>::eof(), "trailing data");
    std::cout << "archived_current_battles=" << count << " state_words=" << total
              << " historical_actions_executed=0\n";
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "--ended-rooms") {
            std::ifstream file(argv[2], std::ios::binary);
            const auto input = train::CombatSnapshot::read(file);
            const auto &won = input.rooms.at(0);
            auto battle = won.battle();
            train::CombatSnapshot result;
            result.rank = input.rank; result.round = input.round; result.slots = 8;
            const Room kinds[] = {Room::MONSTER, Room::ELITE, Room::BOSS, Room::EVENT,
                                  Room::MONSTER, Room::MONSTER, Room::BOSS, Room::BOSS};
            for (int i=0; i<8; ++i) {
                auto run = won.room.clone();
                run.curRoom = kinds[i];
                run.curMapNodeX = 0; run.curMapNodeY = 0;
                if (i != 3) run.regainControlAction = GameContextAction::Kind::AfterBattle;
                if (i == 4) run.fixedRewardWorldline = true;
                if (i == 6) {
                    run.act = 3; run.ascension = 20; run.info.encounter = run.boss;
                    run.secondBoss = MonsterEncounter::CULTIST;
                }
                if (i == 7) run.act = 4;
                battle->outcome = i==4 ? Outcome::PLAYER_ESCAPE : (i==5 ? Outcome::PLAYER_LOSS : Outcome::PLAYER_VICTORY);
                battle->player.curHp = i == 5 ? 0 : 3;
                result.capture(i, run, *battle, won.prefix, won.budget, {91u + unsigned(i), 10});
            }
            std::ofstream out(argv[3], std::ios::binary);
            result.write(out);
            return 0;
        }
        if (argc == 4 && std::string(argv[1]) == "--short-combat") {
            std::ifstream source(argv[2], std::ios::binary);
            const auto original = train::CombatSnapshot::read(source);
            train::CombatSnapshot subset;
            subset.rank = original.rank;
            subset.round = original.round;
            subset.slots = original.slots;
            for (int slot : {5, 8}) {
                const auto &row = original.rooms.at(slot);
                subset.captureDevice(slot, row.room, row.prefix, row.budget, row.lane, row.cursor, row.battleWords);
            }
            std::ofstream dest(argv[3], std::ios::binary);
            subset.write(dest);
            return 0;
        }
        if (argc == 3 && std::string(argv[1]) == "--check-combat-end") {
            std::ifstream source(argv[2], std::ios::binary);
            const auto final = train::CombatSnapshot::read(source);
            const auto &dome = final.rooms.at(8);
            require(final.rooms.size() == 2 && final.games.empty() && dome.lane.ordinal > 17 &&
                        final.rooms.at(5).lane.ordinal == 15 &&
                        final.rooms.at(5).room.screenState == ScreenState::REWARDS &&
                        final.rooms.at(5).room.info.rewardsContainer.gold[0] == 37,
                    "regular invocation did not deliver the combat reward");
            std::cout << "default_window_dome_actions=" << dome.lane.ordinal - 16 << " both_rooms_ended=1\n";
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--compare-continuation") {
            auto read = [](const char *path) {
                std::ifstream file(path, std::ios::binary);
                return train::CombatSnapshot::read(file);
            };
            const auto direct = read(argv[2]), first = read(argv[3]), second = read(argv[4]);
            require(first.rank == second.rank && first.round == second.round && first.slots == second.slots &&
                        first.rooms.size() == second.rooms.size() && !first.rooms.empty(),
                    "independent continuation lost a game");
            for (const auto &[slot, original] : first.rooms) {
                const auto &row = second.rooms.at(slot);
                require(row.lane.ordinal == original.lane.ordinal + 1 && row.lane.lane_key == original.lane.lane_key,
                        "wrong per-game continuation cursor");
                require(row.elapsed >= 0 && row.elapsed <= row.episodeLimit &&
                            (row.episodeStart == 0 || row.episodeStart == 1), "invalid saved episode boundary");
            }
            std::ostringstream a(std::ios::binary), b(std::ios::binary);
            direct.write(a);
            second.write(b);
            require(a.str() == b.str(), "two-step session differs from an independent process at the boundary");
            std::cout << "identical_final_boundaries=" << direct.rooms.size()
                      << " independently_resumed_games=" << second.rooms.size() << '\n';
            return 0;
        }
        if (argc == 3 && (std::string(argv[1]) == "--consume-won" ||
                          std::string(argv[1]) == "--consume-forced")) {
            const bool forced = std::string(argv[1]) == "--consume-forced";
            const int slot = forced ? 5 : 2;
            std::ifstream file(argv[2], std::ios::binary);
            auto saved = train::CombatSnapshot::read(file);
            require(saved.slots == 9 && saved.rooms.size() == (forced ? 8u : 1u) &&
                        std::find(saved.anchorGames.begin(),saved.anchorGames.end(),slot)!=saved.anchorGames.end(),
                    "the completed game did not retain its original slot");
            auto &row = saved.rooms.at(slot);
            if (forced)
                require(saved.rooms.at(2).lane.ordinal==9 && saved.rooms.at(6).lane.ordinal==26 &&
                            saved.rooms.at(7).lane.ordinal==41 && saved.rooms.at(8).lane.ordinal==17,
                        "a teacher-selected action did not produce a resumable next decision");
            auto final = row.battle();
            require(final && final->outcome == Outcome::PLAYER_VICTORY && row.lane.ordinal == (forced ? 14 : 10),
                    "wrong boundary outcome or next decision");
            final->exitBattle(row.room);
            require(row.room.screenState == ScreenState::REWARDS &&
                        row.room.info.rewardsContainer.goldRewardCount == 1 &&
                        row.room.info.rewardsContainer.gold[0] == 37 &&
                        row.room.shuffleRng.seed0 == final->shuffleRng.seed0,
                    "saved real exit did not open its pending reward");
            std::cout << "fresh_process=1 historical_buttons=0 next_screen=REWARDS reward_gold=37\n";
            return 0;
        }
        require(argc == 1 || argc == 5,
                "expected optional rank, model round, output fixture and archived battle words");
        train::CombatSnapshot state;
        state.slots = 9;
        state.rank = argc == 5 ? std::stoi(argv[1]) : 0;
        state.round = argc == 5 ? std::stoi(argv[2]) : 0;
        GameContext run(CharacterClass::IRONCLAD, 4209, 0);
        state.captureRoom(1, run, {23, 4}, {1, 2, 0, 0, 1, 0});
        run.curRoom = Room::EVENT;
        run.enterBattle(MonsterEncounter::CULTIST);
        run.regainControlAction = GameContextAction::eventReward(37);
        BattleContext battle{};
        battle.init(run, MonsterEncounter::CULTIST);
        battle.monsters.arr[0].curHp = 1;
        state.capture(2, run, battle, 1 << 15, 256, {19, 8});
        int card = 0;
        while (card < battle.cards.cardsInHand) {
            const search::Action attack(search::ActionType::CARD, card, 0);
            if (battle.cards.hand[card].getType() == CardType::ATTACK && attack.isValidAction(battle))
                break;
            ++card;
        }
        require(card < battle.cards.cardsInHand, "missing playable targeted attack");
        state.capture(5, run, battle, (1 << 15) | ((card + 1) << 10), 256, {61, 13});
        // An independent, smaller search with lethal enemy attacks. Its
        // undiscounted loss value is exactly zero on the formal path.
        const auto hp = battle.player.curHp;
        const auto enemyMaxHp = battle.monsters.arr[0].maxHp;
        battle.player.curHp = 1;
        battle.monsters.arr[0].curHp = 800;
        battle.monsters.arr[0].maxHp = 800;
        state.capture(6, run, battle, 1 << 15, 7, {17, 25});
        const auto maxHp=battle.player.maxHp;
        battle.player.curHp=battle.player.maxHp=10000;
        battle.monsters.arr[0].curHp=battle.monsters.arr[0].maxHp=10000;
        state.capture(7,run,battle,1<<15,2,{91,40});
        battle.player.maxHp=maxHp;
        battle.player.curHp = hp;
        battle.monsters.arr[0].curHp = 1;
        battle.monsters.arr[0].maxHp = enemyMaxHp;
        auto domeRun = run.clone();
        domeRun.obtainRelic(RelicId::RUNIC_DOME);
        BattleContext dome{};
        dome.init(domeRun,MonsterEncounter::CULTIST);
        state.capture(8,domeRun,dome,1<<15,256,{77,16});
        // A deliberately constructed exit exercises the model input independently
        // of any path through the historical training game.
        battle.outcome = Outcome::PLAYER_VICTORY;
        state.capture(0, run, battle, 0, 256, {31, 11});
        battle.outcome = Outcome::PLAYER_ESCAPE;
        state.capture(3, run, battle, 0, 256, {41, 27});
        battle.outcome = Outcome::PLAYER_LOSS;
        battle.player.curHp = 0;
        state.capture(4, run, battle, 0, 256, {43, 29});
        std::ostringstream encoded(std::ios::binary);
        state.write(encoded);
        const auto bytes = encoded.str();
        std::istringstream input(bytes, std::ios::binary);
        auto decoded = train::CombatSnapshot::read(input);
        require(decoded.losses == 1 && decoded.rooms.at(4).battle()->outcome == Outcome::PLAYER_LOSS &&
                    decoded.rooms.at(3).battle()->outcome == Outcome::PLAYER_ESCAPE &&
                    decoded.games == state.games && decoded.anchorGames == state.anchorGames &&
                    decoded.upper() == 1 && decoded.lanes[0].ordinal == 8 && decoded.words == state.words,
                "current slot or RNG cursor changed");
        std::ostringstream second(std::ios::binary);
        decoded.write(second);
        require(second.str() == bytes, "current-state snapshot did not roundtrip");
        checkRejected(bytes.substr(0, bytes.size() - 1));
        checkRejected(bytes + "x");
        checkRejected("journal only");
        auto &edge = decoded.rooms.at(0);
        auto finished = edge.battle();
        require(finished && finished->outcome == Outcome::PLAYER_VICTORY &&
                    edge.room.regainControlAction.frame && edge.lane.ordinal == 11 &&
                    decoded.rooms.at(1).cursor.gold == 1,
                "incomplete exit or upper-room boundary");
        finished->exitBattle(edge.room);
        require(edge.room.screenState == ScreenState::REWARDS &&
                    edge.room.info.rewardsContainer.goldRewardCount == 1 &&
                    edge.room.info.rewardsContainer.gold[0] == 37 &&
                    edge.room.shuffleRng.seed0 == finished->shuffleRng.seed0,
                "direct boundary failed to open the saved rewards");
        bool rejected = false;
        try {
            decoded.captureRoom(1, edge.room, {23, 4});
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "duplicate environment accepted");
        if (argc == 5) {
            archivedWords(argv[4]);
            std::ofstream out(argv[3], std::ios::binary);
            state.write(out);
        }
        std::cout << "snapshot_roundtrip=ok\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
