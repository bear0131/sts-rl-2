#include "game/GameContext.h"
#include <stdexcept>
#include <utility>

namespace sts {
    GameContextAction GameContextAction::eventReward(Rewards reward) {
        GameContextAction result{Kind::EventReward};
        result.frame = std::make_shared<Frame>(Frame{Kind::None, std::move(reward), {}});
        return result;
    }

    GameContextAction GameContextAction::eventReward(int gold, RelicId relic) {
        Rewards reward;
        reward.addGold(gold);
        if (relic != RelicId::INVALID) reward.addRelic(relic);
        return eventReward(std::move(reward));
    }

    void GameContextAction::returnToShop() {
        frame = std::make_shared<Frame>(Frame{next, {}, frame});
        next = Kind::RestoreShop;
    }

    void GameContextAction::returnToRewards(const Rewards &remaining) {
        frame = std::make_shared<Frame>(Frame{next, remaining, frame});
        next = Kind::RestoreReward;
    }

    void GameContextAction::operator()(GameContext &game) const {
        switch (next) {
            case Kind::ReturnToMap:
                game.screenState = ScreenState::MAP_SCREEN;
                game.regainControlAction = {};
                return;
            case Kind::ShowMap:
                game.screenState = ScreenState::MAP_SCREEN;
                return;
            case Kind::AfterBattle:
                game.afterBattle();
                return;
            case Kind::NextAct:
                game.transitionToAct(game.act + 1);
                return;
            case Kind::BossTreasure:
                game.enterBossTreasureRoom();
                return;
            case Kind::NeowCurse: {
                const int roll = game.cardRng.random(9);
                game.deck.obtain(game, curseCardPool[roll]);
                game.screenState = ScreenState::MAP_SCREEN;
                game.regainControlAction = Kind::ReturnToMap;
                return;
            }
            case Kind::ColosseumFirstFight: {
                Rewards hidden;
                game.addPotionRewards(hidden);
                game.info.eventData = 1;
                game.screenState = ScreenState::EVENT_SCREEN;
                game.regainControlAction = Kind::ReturnToMap;
                return;
            }
            case Kind::EventReward: {
                if (!frame) throw std::logic_error("missing event reward");
                Rewards reward = frame->rewards;
                game.addPotionRewards(reward);
                reward.addCardReward(game.createCardReward(Room::EVENT));
                game.openCombatRewardScreen(reward);
                game.regainControlAction = Kind::ReturnToMap;
                return;
            }
            case Kind::UpgradeThenMap:
                game.deck.upgradeRandomCards(game.miscRng, 1);
                game.screenState = ScreenState::MAP_SCREEN;
                game.regainControlAction = {};
                return;
            case Kind::RestoreShop:
            case Kind::RestoreReward: {
                // The continuation being dispatched normally lives inside game.
                // Consume its saved frame before replacing it.
                const auto saved = frame;
                if (!saved) throw std::logic_error("missing previous room");
                if (next == Kind::RestoreReward) {
                    game.info.rewardsContainer = saved->rewards;
                    game.screenState = ScreenState::REWARDS;
                } else {
                    game.screenState = ScreenState::SHOP_ROOM;
                }
                game.regainControlAction.next = saved->resume;
                game.regainControlAction.frame = saved->previous;
                return;
            }
            case Kind::None:
                break;
        }
        throw std::logic_error("no valid run continuation for this screen");
    }
}
