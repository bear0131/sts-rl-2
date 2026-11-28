#include "game/GameContext.h"
#include "sim/search/GameAction.h"
#include <iostream>
#include <stdexcept>

using namespace sts;

namespace {
void require(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

bool sameRandom(const Random& a, const Random& b) {
    return a.seed0 == b.seed0 && a.seed1 == b.seed1 && a.counter == b.counter;
}

bool sameRewards(const Rewards& a, const Rewards& b) {
    if (a.goldRewardCount != b.goldRewardCount || a.gold != b.gold ||
        a.relicCount != b.relicCount || a.relics != b.relics ||
        a.potionCount != b.potionCount || a.potions != b.potions ||
        a.emeraldKey != b.emeraldKey || a.sapphireKey != b.sapphireKey ||
        a.cardRewardCount != b.cardRewardCount) return false;
    for (int i = 0; i < a.cardRewardCount; ++i) {
        const auto& first = a.cardRewards[i];
        const auto& second = b.cardRewards[i];
        if (first.size() != second.size()) return false;
        for (int j = 0; j < first.size(); ++j) {
            if (first[j].id != second[j].id || first[j].upgraded != second[j].upgraded ||
                first[j].misc != second[j].misc) return false;
        }
    }
    return true;
}

void checkEventReward(int seed) {
    GameContext game(CharacterClass::IRONCLAD, seed, 20);
    auto expected = game.clone();
    Rewards reward;
    reward.addGold(23);
    reward.addRelic(RelicId::CIRCLET);
    // Original order: the event fixes the prize before the fight, then draws
    // potions and card offers from the run that actually leaves the fight.
    expected.addPotionRewards(reward);
    reward.addCardReward(expected.createCardReward(Room::EVENT));
    game.regainControlAction = GameContextAction::eventReward(23, RelicId::CIRCLET);
    game.regainControl();
    require(game.screenState == ScreenState::REWARDS &&
            sameRewards(game.info.rewardsContainer, reward), "event prize changed");
    require(sameRandom(game.potionRng, expected.potionRng) && sameRandom(game.cardRng, expected.cardRng)
            && game.potionChance == expected.potionChance, "event reward draws changed");
    search::GameAction(search::GameAction::RewardsActionType::SKIP).execute(game);
    require(game.screenState == ScreenState::MAP_SCREEN && !game.regainControlAction, "reward skip lost map");
}

void checkNestedRoom() {
    using Kind = GameContextAction::Kind;
    GameContext game(CharacterClass::IRONCLAD, 314, 20);
    Rewards remaining;
    remaining.addGold(31);
    remaining.sapphireKey = true;
    game.regainControlAction = Kind::ShowMap;
    game.regainControlAction.returnToShop();
    game.regainControlAction.returnToRewards(remaining);
    auto fork = game.clone();
    for (auto* copy : {&fork, &game}) {
        copy->regainControl();
        require(copy->screenState == ScreenState::REWARDS &&
                sameRewards(copy->info.rewardsContainer, remaining), "lost saved rewards");
        copy->regainControl();
        require(copy->screenState == ScreenState::SHOP_ROOM, "lost saved shop");
        copy->regainControl();
        require(copy->screenState == ScreenState::MAP_SCREEN &&
                copy->regainControlAction.next == Kind::ShowMap, "lost enclosing room continuation");
    }
}
}

int main() {
    try {
        for (int seed = 0; seed < 64; ++seed) checkEventReward(seed);
        checkNestedRoom();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
