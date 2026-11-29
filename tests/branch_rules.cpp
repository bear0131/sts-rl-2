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
#include "training/selection_projection.h"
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
void compareSelection(const sts::BattleContext &b, int selected = 0) {
    using namespace sts::search;
    if (b.inputState != sts::InputState::CARD_SELECT || b.outcome != sts::Outcome::UNDECIDED) return;
    const auto canonical = combatChoices(b);
    deck_input::ProjectedButtons projected{};
    sts::train::projectSelection(b, split_target::mode | selected, projected);
    const sts::train::SelectionCards published{b, projected};
    if (canonical.zone != projected.selection.zone || int(canonical.cards.size()) != published.size())
        throw std::runtime_error("published selection dimensions differ");
    for (int i = 0; i < published.size(); ++i) {
        const auto a = published[i], e = canonical.cards[i];
        if (a.id != e.id || a.cost != e.cost || a.upgrades != e.upgrades || a.nativeIndex != e.nativeIndex ||
            a.skip != e.skip) throw std::runtime_error("student candidate differs from canonical observation");
    }
    int count = 0;
    for (const auto action : autoregressiveActions(b, selected)) {
        const int id = jointActionId(action, b) - kJointEnd;
        if (id < 0 || id >= 198 || !projected.mask.has(id) || projected.by_id[id] != action.bits)
            throw std::runtime_error("selection button differs from native action");
        ++count;
    }
    int maskSize = 0;
    for (int i = 0; i < 198; ++i) maskSize += projected.mask.has(i);
    if (maskSize != count || projected.count != count) throw std::runtime_error("extra selection button");
}

void checkSelections() {
    using namespace sts;
    using Task = CardSelectTask;
    BattleContext b{};
    b.inputState = InputState::CARD_SELECT;
    b.outcome = Outcome::UNDECIDED;
    for (int i = 0; i < 5; ++i) {
        CardInstance card(i % 2 ? CardId::DEFEND_RED : CardId::STRIKE_RED);
        card.uniqueId = i;
        b.cards.hand[i] = card;
        b.cards.drawPile.push_back(card);
        b.cards.discardPile.push_back(card);
        b.cards.exhaustPile.push_back(card);
    }
    b.cards.cardsInHand = 5;
    b.cardSelectInfo.cards = {CardId::STRIKE_RED, CardId::DEFEND_RED, CardId::HEADBUTT};
    for (auto task : {Task::ARMAMENTS, Task::DUAL_WIELD, Task::EXHUME, Task::EXHAUST_ONE, Task::FORETHOUGHT,
                      Task::WARCRY, Task::HEADBUTT, Task::LIQUID_MEMORIES_POTION, Task::SECRET_TECHNIQUE,
                      Task::SECRET_WEAPON, Task::DISCOVERY, Task::CODEX}) {
        b.cardSelectInfo.cardSelectTask = task;
        compareSelection(b);
    }
    b.cardSelectInfo.cardSelectTask = Task::LIQUID_MEMORIES_POTION;
    b.cardSelectInfo.pickCount = 2;
    b.cardSelectInfo.selectedCount = 1;
    b.cardSelectInfo.selectedUids[0] = 2;
    compareSelection(b);
    b.cardSelectInfo.selectedCount = 0;
    b.cardSelectInfo.canPickAnyNumber = true;
    for (auto task : {Task::GAMBLE, Task::EXHAUST_MANY, Task::FORETHOUGHT}) {
        b.cardSelectInfo.cardSelectTask = task;
        for (int prefix = 0; prefix < 32; ++prefix) {
            if (task == Task::EXHAUST_MANY && std::bitset<5>(prefix).count() > 2) continue;
            compareSelection(b, prefix);
        }
    }
    b.cardSelectInfo.cardSelectTask = Task::SECRET_WEAPON;
    for (int i = 0; i < 100; ++i) {
        CardInstance card(i % 3 ? CardId::STRIKE_RED : CardId::HEADBUTT, i % 4 == 0);
        card.costForTurn = i % 3;
        card.freeToPlayOnce = i % 7 == 0;
        b.cards.drawPile.push_back(card);
    }
    compareSelection(b);
}
} // namespace
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--selections") {
            checkSelections();
            return 0;
        }
        if (argc != 2)
            throw std::invalid_argument("expected a corpus of combat roots");
        checkHits();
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
            compareSelection(root);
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
                compareSelection(queued);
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
