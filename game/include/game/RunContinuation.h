#ifndef STS_RUN_CONTINUATION_H
#define STS_RUN_CONTINUATION_H

#include <cstdint>
#include <memory>
#include "game/Rewards.h"

namespace sts {
    class GameContext;

    struct GameContextAction {
        enum class Kind : std::uint8_t {
            None, ReturnToMap, ShowMap, AfterBattle, NextAct, BossTreasure,
            NeowCurse, ColosseumFirstFight, EventReward, UpgradeThenMap, RestoreShop, RestoreReward
        };
        struct Frame {
            Kind resume;
            Rewards rewards;
            std::shared_ptr<const Frame> previous;
        };

        Kind next = Kind::None;
        std::shared_ptr<const Frame> frame;

        GameContextAction() = default;
        GameContextAction(Kind kind) : next(kind) {}
        explicit operator bool() const { return next != Kind::None; }
        static GameContextAction eventReward(Rewards reward);
        static GameContextAction eventReward(int gold, RelicId relic = RelicId::INVALID);
        void returnToShop();
        void returnToRewards(const Rewards &remaining);
        void operator()(GameContext &game) const;
    };
}
#endif
