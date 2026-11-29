#include "combat/BattleContext.h"
#include "combat/Actions.h"
#include "training/player_hit.h"
#include "game/Game.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "native/include/state_codec.h"
bool executeSingleCardSelectActionHelper(sts::BattleContext &, sts::search::Action);
void executeMultiCardSelectActionHelper(sts::BattleContext &, sts::search::Action);
#include "training/branch_rules.h"
#include "training/normal_projection.h"
#include "training/paired_battle.h"
#define __noinline__
#include "public_action.h"
#undef __noinline__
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
// Compare the training hit interpreter with the canonical simulator, including
// mitigation order, lethal hits, shield bypass, and the pre-revival damage record.
template<training_battle::Hit hit>
void compareHit(const sts::BattleContext &root, int amount) {
    auto expected = root, actual = root;
    if constexpr (hit == training_battle::Hit::attack) expected.player.attacked(expected, 0, amount);
    if constexpr (hit == training_battle::Hit::damage) expected.player.damage(expected, amount, true);
    if constexpr (hit == training_battle::Hit::hpLoss) expected.player.loseHp(expected, amount, true);
    training_battle::applyPlayerHit<hit>(actual.player, actual, amount, 0, hit != training_battle::Hit::attack);
    if (snapshot(expected) != snapshot(actual))
        throw std::runtime_error("incoming hit differs from native damage");
}
void checkHits() {
    using namespace sts;
    using training_battle::Hit;
    for (int mask = 0; mask < 32; ++mask) {
        BattleContext b{};
        b.player.curHp = 6;
        b.player.maxHp = 11;
        b.player.block = mask & 16 ? 3 : 0;
        b.potionCapacity = 1;
        b.potions[0] = Potion::FAIRY_POTION;
        if (mask & 1) b.player.buff<PS::INTANGIBLE>(1);
        if (mask & 2) b.player.buff<PS::BUFFER>(1);
        b.player.setHasRelic<R::TUNGSTEN_ROD>(bool(mask & 4));
        b.player.setHasRelic<R::TORII>(bool(mask & 8));
        b.player.buff<PS::PLATED_ARMOR>(2);
        for (int amount : {0, 1, 3, 4, 5, 6, 8, 9, 20}) {
            compareHit<Hit::attack>(b, amount);
            compareHit<Hit::damage>(b, amount);
            compareHit<Hit::hpLoss>(b, amount);
        }
    }
    BattleContext root{};
    root.player.curHp = root.player.maxHp = 20;
    root.player.buff<PS::THORNS>(2);
    root.player.buff<PS::FLAME_BARRIER>(5);
    root.monsters.monsterCount = root.monsters.monstersAlive = 1;
    auto &enemy = root.monsters.arr[0];
    enemy.idx = 0;
    enemy.isDyingB = false;
    enemy.maxHp = enemy.curHp = 30;
    enemy.setHasStatus<MS::PAINFUL_STABS>(true);
    auto expected = root, actual = root;
    expected.player.attacked(expected, 0, 2);
    training_battle::applyPlayerHit<Hit::attack>(actual.player, actual, 2, 0, false);
    // Flame Barrier and Thorns push to the front; the wound goes to the back.
    for (int hp : {25, 23, 23}) {
        if (expected.actionQueue.isEmpty() || actual.actionQueue.isEmpty())
            throw std::runtime_error("missing queued hit reaction");
        expected.actionQueue.runFront(expected);
        actual.actionQueue.runFront(actual);
        if (actual.monsters.arr[0].curHp != hp || expected.monsters.arr[0].curHp != hp)
            throw std::runtime_error("hit reaction order");
    }
    if (!actual.actionQueue.isEmpty() || actual.cards.discardPile.size() != 1 ||
        snapshot(actual) != snapshot(expected)) throw std::runtime_error("wound or retaliation differs");

}
void compareWorlds(const sts::BattleContext &root) {
    using namespace sts;
    const rollout::Decision decision{0x3284ab9e758d953aull, 701};
    constexpr int count = 4;
    training_battle::HiddenWorlds hidden{};
    hidden.open(root.cards.drawPile, count);
    for (int w = count - 1; w >= 0; --w) hidden.generate(decision, w);
    for (int w = 0; w < count; ++w) {
        rollout::U64 words[5];
        rollout::writeWorld(decision, w, words);
        auto seed = [&](int i) { return search::noslMix(words[0] ^ search::noslMix(i)); };
        auto reference = root;
        reference.aiRng = Random(seed(1));
        reference.cardRandomRng = Random(seed(2));
        reference.miscRng = Random(seed(3));
        reference.monsterHpRng = Random(seed(4));
        reference.potionRng = Random(seed(5));
        reference.shuffleRng = Random(seed(6));
        auto &draw = reference.cards.drawPile;
        std::sort(draw.begin(), draw.end(), [](const auto &a, const auto &b) {
            return a.getUniqueId() < b.getUniqueId();
        });
        java::Collections::shuffle(draw.begin(), draw.end(), java::Random(seed(7)));
        for (int sibling = 0; sibling < 2; ++sibling) {
            auto actual = root;
            rollout::U64 policy[4];
            hidden.deal(actual, root, w, policy);
            if (!std::equal(policy, policy + 4, words + 1) || snapshot(actual) != snapshot(reference))
                throw std::runtime_error("paired world differs from independent redetermination");
            actual.aiRng.random(123);
            actual.cards.drawPile.clear();
        }
    }
    hidden.close();
}

void checkDrawHandles() {
    using namespace sts;
    using namespace sts::search;
    using sts::search::Action;
    BattleContext root{};
    root.inputState = InputState::CARD_SELECT;
    root.outcome = Outcome::UNDECIDED;
    const CardId forms[] = {CardId::STRIKE_RED, CardId::DEFEND_RED, CardId::MIND_BLAST,
                            CardId::RITUAL_DAGGER, CardId::GENETIC_ALGORITHM};
    for (int count : {23, 247}) {
        auto &pile = root.cards.drawPile;
        pile.clear();
        for (int i = 0; i < count; ++i) {
            CardInstance card(forms[i % 5]);
            card.uniqueId = i;
            card.freeToPlayOnce = (i % 11 == 0);
            card.cachedBaseDamage = i % 3;
            pile.push_back(card);
        }
        for (auto prompt : {CardSelectTask::SECRET_TECHNIQUE, CardSelectTask::SECRET_WEAPON}) {
            root.cardSelectInfo.cardSelectTask = prompt;
            auto key = [](const BattleContext &b, Action a) {
                return mirror_semantics::publicActionKey<mirror_semantics::StrongPublicHash>(b, a);
            };
            std::vector<rollout::U64> keys;
            for (int i = 0; i < count; ++i) keys.push_back(key(root, Action(ActionType::SINGLE_CARD_SELECT, i)));
            training_battle::HiddenWorlds table{};
            table.open(pile, 1);
            table.generate({9821, 11}, 0);
            auto leaf = root;
            rollout::U64 policy[4];
            table.deal(leaf, root, 0, policy);
            const auto live = completePolicyCombatActions(leaf, CombatChoiceContract::NativeHandles);
            const auto initial = completePolicyCombatActions(root, CombatChoiceContract::NativeHandles);
            if (initial.empty()) throw std::runtime_error("empty draw-choice test");
            for (auto choice : initial) {
                const auto wanted = key(root, choice);
                int expected = choice.getSelectIdx();
                if (!choice.isValidAction(leaf) || key(leaf, choice) != wanted) {
                    auto it = std::find_if(live.begin(), live.end(), [&](Action a){ return key(leaf, a) == wanted; });
                    if (it == live.end()) throw std::runtime_error("lost draw choice in reference");
                    expected = it->getSelectIdx();
                }
                if (table.drawHandle(0, choice.getSelectIdx(), keys.data()) != expected)
                    throw std::runtime_error("paired draw handle differs from native enumeration");
            }
            table.close();
        }
    }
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
        checkHits();
        checkDrawHandles();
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
            compareWorlds(root);
            if (i == 0) {
                auto large = root;
                large.cards.drawPile.clear();
                compareWorlds(large);
                for (int j = 0; j < 161; ++j) {
                    sts::CardInstance card(sts::CardId::STRIKE_RED);
                    card.uniqueId = j % 39;
                    card.specialData = j;
                    large.cards.drawPile.push_back(card);
                }
                compareWorlds(large);
            }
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
