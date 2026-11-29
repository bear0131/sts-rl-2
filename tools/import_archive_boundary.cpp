#include "../src/journal_restore.h"
#include "../src/episode_seed.h"
#include "../src/checkpoint_digest.h"
#include "../src/combat_snapshot.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

namespace {
void publish(const sts::train::CombatSnapshot &snapshot, const char *name) {
    // Serialize and decode before publishing. An existing boundary is immutable.
    std::ostringstream out(std::ios::binary);
    snapshot.write(out);
    const auto bytes = out.str();
    std::istringstream in(bytes, std::ios::binary);
    const auto decoded = sts::train::CombatSnapshot::read(in);
    std::ostringstream verified(std::ios::binary);
    decoded.write(verified);
    if (verified.str() != bytes)
        throw std::runtime_error("archive boundary did not survive a round trip");
    const auto stage = std::filesystem::path(std::string(name) + ".partial");
    auto *file = std::fopen(stage.string().c_str(), "wbx");
    if (!file)
        throw std::runtime_error("cannot create an exclusive staging file");
    try {
        const bool wrote = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
        const bool closed = std::fclose(file) == 0;
        if (!wrote || !closed)
            throw std::runtime_error("incomplete boundary write");
        std::filesystem::create_hard_link(stage, name);
    } catch (...) {
        std::filesystem::remove(stage);
        throw;
    }
    std::filesystem::remove(stage);
    std::cout << "boundary_bytes=" << bytes.size() << " sha256=" << sha256(bytes) << '\n';
}
}

int main(int argc, char **argv) {
    try {
        if (argc < 2 || argc > 4)
            throw std::runtime_error("expected checkpoint.pt [archived-battles.bin [new-boundary.stsbat]]");
        if (sts::train::journalGameSeed(0) != 5874934615388537134ull ||
            sts::train::journalGameSeed(42) != 7138484576005690179ull)
            throw std::runtime_error("archived backend seed mapping changed");
        const auto cp = sts::train::Checkpoint::read(argv[1]);
        std::ifstream reference;
        auto number = [&]() {
            std::uint32_t n{};
            reference.read(reinterpret_cast<char *>(&n), sizeof(n));
            if (!reference)
                throw std::runtime_error("truncated reference");
            return n;
        };
        unsigned expectedBattles = 0;
        if (argc >= 3) {
            reference.open(argv[2], std::ios::binary);
            expectedBattles = number();
        }
        int combat = 0, upper = 0, anchor = 0;
        std::size_t buttons = 0;
        sts::train::CombatSnapshot snapshot;
        snapshot.rank = cp.rank;
        snapshot.round = cp.round;
        snapshot.slots = int(cp.episodes.size());
        if (argc == 4 && (cp.starts.size() != cp.episodes.size() ||
                          cp.episodeClocks.size() != cp.episodes.size()))
            throw std::runtime_error("missing starting episode clocks or markers");
        for (const auto &ep : cp.episodes) {
            sts::train::RestoredGame game(ep);
            const auto mask = game.legalButtons();
            std::string bytes = "mask|b1(" + std::to_string(mask.size()) + ",)";
            bytes.append(reinterpret_cast<const char *>(mask.data()), mask.size());
            if (sha256(bytes) != ep.expected_mask)
                throw std::runtime_error(
                    "legal mask differs at slot " + std::to_string(combat + upper + anchor) + " screen " +
                    std::to_string(int(game.run.screenState)) + " stage " + std::to_string(int(game.reward)));
            if (argc >= 3 && game.battle && !game.exitAnchor) {
                const auto words = game.battleWords();
                if (number() != words.size())
                    throw std::runtime_error("battle size differs at slot " +
                                             std::to_string(combat + upper + anchor));
                std::vector<unsigned long long> expected(words.size());
                reference.read(reinterpret_cast<char *>(expected.data()),
                               expected.size() * sizeof(expected[0]));
                if (!reference || expected != words)
                    throw std::runtime_error("battle differs at slot " +
                                             std::to_string(combat + upper + anchor));
            }
            if (argc == 4) {
                const int slot = combat + upper + anchor;
                sts::train::RoomCursor cursor{int(game.reviewing), int(game.reward), game.relic, game.key,
                                              game.gold, game.potion};
                if (game.battle) {
                    const int budget = game.run.curRoom == sts::Room::BOSS ? cp.bossBudget : cp.normalBudget;
                    snapshot.capture(slot, game.run, *game.battle, game.prefix, budget, cp.lanes.at(slot), cursor);
                } else {
                    snapshot.captureRoom(slot, game.run, cp.lanes.at(slot), cursor);
                }
                auto &saved = snapshot.rooms.at(slot);
                saved.episodeStart = cp.starts.at(slot);
                const auto clock = cp.episodeClocks.at(slot);
                if (clock.first < 0)
                    throw std::runtime_error("archive omits episode clock at slot " + std::to_string(slot));
                saved.elapsed = clock.first;
                saved.episodeLimit = clock.second;
            }
            buttons += ep.journal.size();
            if (game.exitAnchor)
                ++anchor;
            else if (game.battle)
                ++combat;
            else
                ++upper;
        }
        if (argc >= 3 &&
            (unsigned(combat) != expectedBattles || reference.peek() != std::char_traits<char>::eof()))
            throw std::runtime_error("incorrect number of battles");
        if (argc == 4)
            publish(snapshot, argv[3]);
        std::cout << "rank=" << cp.rank << " journals=" << cp.episodes.size() << " buttons=" << buttons
                  << " combat=" << combat << " upper=" << upper << " exit=" << anchor << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
