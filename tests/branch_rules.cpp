#include "combat/BattleContext.h"
#include "game/Game.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "native/include/state_codec.h"
bool executeSingleCardSelectActionHelper(sts::BattleContext &, sts::search::Action);
void executeMultiCardSelectActionHelper(sts::BattleContext &, sts::search::Action);
#include "training/branch_rules.h"
#include "training/normal_projection.h"
#include <array>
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
void compareNormal(const sts::BattleContext &state) {
    using namespace sts::search;
    if (state.inputState != sts::InputState::PLAYER_NORMAL || state.outcome != sts::Outcome::UNDECIDED) return;
    unsigned enemies = 0;
    for (int t = 0; t < state.monsters.monsterCount; ++t)
        if (state.monsters.arr[t].isTargetable()) enemies |= 1u << t;
    const auto native = autoregressiveActions(state, 0);
    for (int mode = -2; mode < 15; ++mode) {
        const int prefix = mode == -2 ? 0 : split_target::mode | ((mode + 1) << 10);
        const int pending = split_target::pending(prefix);
        std::array<unsigned, 91> expected, actual;
        expected.fill(~0u);
        actual.fill(~0u);
        deck_input::ProjectedButtons projected{};
        for (const auto &action : native) {
            auto bits = action.bits;
            const int joint = jointActionId(action, state) - kJointEnd;
            if (joint < 0) continue;
            const int id = split_target::project(joint, prefix, bits);
            if (id >= 0) expected.at(id) = bits;
        }
        if (pending < 0) actual[0] = Action(ActionType::END_TURN).bits;
        for (int group = 0; group < 15; ++group) {
            const unsigned choices = sts::train::normalGroup(state, group, enemies, prefix, projected);
            for (int t = 0; t < 6; ++t) {
                if (!(choices & (1u << t))) continue;
                const int id = (pending >= 0 ? 1 : 1 + 6 * group) + t;
                actual.at(id) = projected.by_id[id];
                if ((actual[id] >> 29) == 7) {
                    if (projected.sourceTargets[group] != enemies) throw std::runtime_error("lost target mask");
                    for (int k = 0; k < 5; ++k) {
                        if (!(enemies & (1u << k))) continue;
                        const auto kind = group < 10 ? ActionType::CARD : ActionType::POTION;
                        const Action original(kind, group < 10 ? group : group - 10, k);
                        if (projected.by_id[1 + 6 * group + k] != original.bits)
                            throw std::runtime_error("lost native target");
                    }
                }
            }
        }
        if (actual != expected) throw std::runtime_error("normal turn differs from native enumeration");
    }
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
            compareNormal(root);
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
                compareNormal(queued);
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
