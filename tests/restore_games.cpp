#include "../src/journal_restore.h"
#include "../src/episode_seed.h"
#include "../src/checkpoint_digest.h"
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    try {
        if (argc != 2 && argc != 3)
            throw std::runtime_error("expected a rank checkpoint and optional original battle packet");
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
        if (argc == 3) {
            reference.open(argv[2], std::ios::binary);
            expectedBattles = number();
        }
        int combat = 0, upper = 0, anchor = 0;
        std::size_t buttons = 0;
        for (const auto &ep : cp.episodes) {
            sts::train::RestoredGame game(ep);
            const auto mask = game.legalButtons();
            std::string bytes = "mask|b1(" + std::to_string(mask.size()) + ",)";
            bytes.append(reinterpret_cast<const char *>(mask.data()), mask.size());
            if (sha256(bytes) != ep.expected_mask)
                throw std::runtime_error(
                    "legal mask differs at slot " + std::to_string(combat + upper + anchor) + " screen " +
                    std::to_string(int(game.run.screenState)) + " stage " + std::to_string(int(game.reward)));
            if (argc == 3 && game.battle && !game.exitAnchor) {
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
            buttons += ep.journal.size();
            if (game.exitAnchor)
                ++anchor;
            else if (game.battle)
                ++combat;
            else
                ++upper;
        }
        if (argc == 3 &&
            (unsigned(combat) != expectedBattles || reference.peek() != std::char_traits<char>::eof()))
            throw std::runtime_error("incorrect number of battles");
        std::cout << "rank=" << cp.rank << " journals=" << cp.episodes.size() << " buttons=" << buttons
                  << " combat=" << combat << " upper=" << upper << " exit=" << anchor << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
