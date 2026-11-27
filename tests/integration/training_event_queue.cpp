#include "combat/BattleContext.h"
#include "state_codec.h"
#include <array>
#include <cassert>
#include <memory>
#include <vector>

using namespace sts;

struct OwnedEffect {
    std::shared_ptr<int> base;
    std::array<int, 16> args{};
    void operator()(BattleContext &battle) const { battle.floorNum += *base + args[7]; }
};

static void growthAndVictory(BattleContext &battle) {
    ActionQueue<3> queue;
    std::vector<int> expected;
    auto owner = std::make_shared<int>(5);
    for (int i = 0; i < 97; ++i) {
        Action action;
        int value;
        if (i % 2 == 0) {
            value = i + 1;
            action = Actions::GainEnergy(value);
        } else {
            OwnedEffect effect{owner};
            effect.args[7] = i;
            action = Action(effect);
            value = -(5 + i);
        }
        action.clearOnCombatVictory = i % 3 == 0;
        if (i % 4 == 0) queue.pushFront(action);
        else queue.pushBack(action);
        if (!action.clearOnCombatVictory) {
            if (i % 4 == 0) expected.insert(expected.begin(), value);
            else expected.push_back(value);
        }
    }
    ActionQueue<3> clone;
    clone = queue;
    queue.clear();
    clone.clearOnCombatVictory();
    assert(clone.size == int(expected.size()));
    for (int value : expected) {
        const int energy = battle.player.energy, floor = battle.floorNum;
        clone.runFront(battle);
        assert(battle.player.energy - energy == (value > 0 ? value : 0));
        assert(battle.floorNum - floor == (value < 0 ? -value : 0));
    }
    assert(owner.use_count() == 1 && clone.isEmpty());
}

static void reentrantGrowth(BattleContext &battle) {
    ActionQueue<1> queue;
    int visits = 0;
    queue.pushBack(Action([&queue, &visits](BattleContext &state) {
        queue.clear();
        for (int i = 0; i < 9; ++i) {
            queue.pushFront(Action([&visits](BattleContext &) { ++visits; }));
        }
        // The running capture must survive replacement and growth of its own slot.
        visits += state.turn + 1;
    }));
    queue.runFront(battle);
    assert(queue.size == 9 && visits == battle.turn + 1);
    while (!queue.isEmpty()) queue.runFront(battle);
    assert(visits == battle.turn + 10);
}

static void portableRoundTrip(BattleContext &battle) {
    battle.actionQueue.pushBack(OpeningAction::create(OpeningAction::Energy, 17));
    std::array<unsigned long long, 8192> words{};
    device_state::Archive<false> writer{words.data(), int(words.size())};
    writer.field(battle.actionQueue);
    assert(writer.portable);
    BattleContext restored{};
    device_state::Archive<true> reader{words.data(), writer.at};
    reader.field(restored.actionQueue);
    const auto *opening = restored.actionQueue.pendingAt(0).actFunc.target<OpeningAction>();
    assert(reader.at == writer.at && restored.actionQueue.size == 1);
    assert(opening && opening->kind == OpeningAction::Energy && opening->a == 17);
    const int energy = restored.player.energy;
    restored.actionQueue.runFront(restored);
    assert(restored.player.energy == energy + 17);
    battle.actionQueue.clear();
}

int main() {
    BattleContext battle{};
    growthAndVictory(battle);
    reentrantGrowth(battle);
    portableRoundTrip(battle);
}
