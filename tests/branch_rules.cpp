#include "combat/BattleContext.h"
#include "game/Game.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "native/include/state_codec.h"
bool executeSingleCardSelectActionHelper(sts::BattleContext &, sts::search::Action);
void executeMultiCardSelectActionHelper(sts::BattleContext &, sts::search::Action);
#include "training/branch_rules.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using Word = unsigned long long;
unsigned number(std::istream &file) {
    std::uint32_t result{};
    file.read(reinterpret_cast<char *>(&result), sizeof(result));
    if (!file)
        throw std::runtime_error("truncated root packet");
    return result;
}
std::vector<Word> snapshot(sts::BattleContext &state) {
    std::vector<Word> buffer(8192);
    device_state::Archive<false> out{buffer.data(), int(buffer.size())};
    out.settled_battle = state.outcome != sts::Outcome::UNDECIDED;
    out.field(state);
    if (!out.portable)
        throw std::runtime_error("opaque live queue during comparison");
    buffer.resize(out.at);
    return buffer;
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("expected a corpus of combat roots");
        std::ifstream file(argv[1], std::ios::binary);
        const auto count = number(file);
        if (!count)
            throw std::runtime_error("empty corpus");
        int compared = 0, effects = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto n = number(file);
            if (!n || n > 8192)
                throw std::runtime_error("invalid battle size");
            std::vector<Word> words(n);
            file.read(reinterpret_cast<char *>(words.data()), n * sizeof(Word));
            if (!file)
                throw std::runtime_error("truncated battle");
            sts::BattleContext root{};
            device_state::Archive<true> in{words.data(), int(n)};
            in.field(root);
            if (in.at != int(n))
                throw std::runtime_error("incomplete decode");
            for (auto action : sts::search::Action::enumerateCombatActions(root)) {
                auto reference = root, queued = root;
                action.execute(reference);
                if (successor_branches::begin(queued, action)) {
                    while (successor_branches::step(queued))
                        ++effects;
                }
                if (reference.loopCount != queued.loopCount || snapshot(reference) != snapshot(queued))
                    throw std::runtime_error("mismatched battle " + std::to_string(i) + " action " +
                                             std::to_string(action.bits));
                ++compared;
            }
        }
        if (file.peek() != std::char_traits<char>::eof() || !compared || !effects)
            throw std::runtime_error("invalid comparison workload");
        std::cout << "battles=" << count << " native_actions=" << compared << " intermediate_steps=" << effects
                  << '\n';
    } catch (const std::exception &ex) {
        std::cerr << ex.what() << '\n';
        return 1;
    }
}
