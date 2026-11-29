#include "journal_restore.h"
#include "episode_seed.h"
#include "sim/search/CombatChoices.h"
#include "sim/search/GameAction.h"
#include "split_targets.cuh"
#include "native/include/state_codec.h"
#include <stdexcept>

namespace sts::train {
namespace {
using Action = search::GameAction;
using Claim = Action::RewardsActionType;
using Stage = RestoredGame::Reward;
// Whole-run action-space v8. Combat buttons have their own projected IDs.
enum Button {
    UsePotion = 11,
    Pick = 21,
    Map = 117,
    TakeGold = 124,
    TakeRelic = 126,
    TakePotion = 129,
    TakeCard = 134,
    SkipCard = 139,
    Camp = 140,
    EventOption = 146,
    NeowOption = 156,
    Chest = 160,
    BossRelic = 162,
    ShopCard = 165,
    ShopRelic = 172,
    ShopPotion = 175,
    Remove = 178,
    Proceed = 179,
    TakeKey = 181
};
void require(bool ok, const std::string &reason) {
    if (!ok)
        throw std::runtime_error(reason);
}
void act(GameContext &run, Action action) {
    require(action.isValidAction(run), "illegal room action " + std::to_string(action.bits));
    action.execute(run);
}
bool hasKey(const Rewards &r) { return r.sapphireKey || r.emeraldKey; }
void review(RestoredGame &game) {
    const auto &run = game.run;
    if (run.screenState != ScreenState::REWARDS) {
        if (run.screenState != ScreenState::CARD_SELECT)
            game.reviewing = false;
        return;
    }
    if (!game.reviewing) {
        game.reviewing = true;
        game.reward = Stage::Relic;
        game.relic = game.key = game.gold = game.potion = 0;
    }
    const auto &r = run.info.rewardsContainer;
    for (;;) {
        switch (game.reward) {
        case Stage::Relic:
            if (game.relic < r.relicCount)
                return;
            game.reward = Stage::Key;
            break;
        case Stage::Key:
            if (!game.key && hasKey(r))
                return;
            game.reward = Stage::Gold;
            break;
        case Stage::Gold:
            if (game.gold < r.goldRewardCount)
                return;
            game.reward = Stage::Potion;
            break;
        case Stage::Potion:
            if (game.potion < r.potionCount)
                return;
            game.reward = Stage::Card;
            break;
        case Stage::Card:
            if (r.cardRewardCount)
                return;
            game.reward = Stage::Done;
            break;
        default:
            return;
        }
    }
}
void drink(GameContext &run, int slot) { act(run, Action(0x80000000u | unsigned(slot))); }
void rewardButton(RestoredGame &game, int id) {
    auto &run = game.run;
    auto &r = run.info.rewardsContainer;
    switch (game.reward) {
    case Stage::Done:
        require(id == Proceed, "expected reward proceed");
        act(run, Action(Claim::SKIP));
        return;
    case Stage::Card: {
        const auto index = r.cardRewardCount - 1;
        if (id == SkipCard) {
            if (run.hasRelic(RelicId::SINGING_BOWL))
                run.playerIncreaseMaxHp(2);
        } else {
            require(id >= TakeCard && id - TakeCard < r.cardRewards[index].size(), "invalid card reward");
            const auto card = r.cardRewards[index][id - TakeCard];
            run.deck.obtain(run, card);
        }
        r.removeCardReward(index);
        return;
    }
    case Stage::Key:
        require(id == Proceed || id == TakeKey, "invalid key review");
        if (id == TakeKey)
            act(run, Action(Claim::KEY));
        game.key = 1;
        return;
    case Stage::Relic:
        if (id == Proceed) {
            ++game.relic;
            if (r.sapphireKey && !r.emeraldKey && game.relic == r.relicCount)
                game.key = 1;
        } else if (id == TakeKey) {
            act(run, Action(Claim::KEY));
            game.key = 1;
        } else {
            require(id == TakeRelic + game.relic, "invalid relic review");
            act(run, Action(Claim::RELIC, game.relic));
        }
        return;
    case Stage::Gold:
        if (id == Proceed)
            ++game.gold;
        else {
            require(id == TakeGold + game.gold, "invalid gold review");
            act(run, Action(Claim::GOLD, game.gold));
        }
        return;
    case Stage::ReplacePotion:
        game.reward = Stage::Potion;
        if (id == Proceed) {
            ++game.potion;
            return;
        }
        require(id >= UsePotion && id < UsePotion + run.potionCapacity, "invalid potion replacement");
        run.discardPotionAtIdx(id - UsePotion);
        act(run, Action(Claim::POTION, game.potion));
        return;
    case Stage::Potion:
        if (id == Proceed) {
            ++game.potion;
            return;
        }
        if (id >= UsePotion && id < UsePotion + run.potionCapacity) {
            drink(run, id - UsePotion);
            return;
        }
        require(id == TakePotion + game.potion, "invalid potion review");
        if (Action(Claim::POTION, game.potion).isValidAction(run))
            act(run, Action(Claim::POTION, game.potion));
        else
            game.reward = Stage::ReplacePotion;
        return;
    }
}
void roomButton(RestoredGame &game, int id) {
    auto &run = game.run;
    if (run.screenState == ScreenState::REWARDS) {
        rewardButton(game, id);
        return;
    }
    if (id >= UsePotion && id < UsePotion + run.potionCapacity) {
        drink(run, id - UsePotion);
        return;
    }
    switch (run.screenState) {
    case ScreenState::EVENT_SCREEN:
        if (id >= NeowOption && id < Chest) {
            run.chooseNeowOption(run.info.neowRewards[id - NeowOption]);
            return;
        }
        if (id >= EventOption && id < NeowOption) {
            run.chooseEventOption(id - EventOption);
            return;
        }
        break;
    case ScreenState::MAP_SCREEN:
        if (id >= Map && id < TakeGold) {
            run.transitionToMapNode(id - Map);
            return;
        }
        break;
    case ScreenState::CARD_SELECT:
        if (id >= Pick && id < Map && id - Pick < run.info.toSelectCards.size()) {
            run.chooseSelectCardScreenOption(id - Pick);
            return;
        }
        break;
    case ScreenState::REST_ROOM:
        if ((id >= Camp && id < EventOption) || id == Proceed) {
            act(run, Action(id == Proceed ? 6 : id - Camp));
            return;
        }
        break;
    case ScreenState::TREASURE_ROOM:
        if (id == Chest || id == Chest + 1) {
            run.chooseTreasureRoomOption(id == Chest);
            return;
        }
        break;
    case ScreenState::BOSS_RELIC_REWARDS:
        if (id >= BossRelic && id < ShopCard) {
            run.chooseBossRelic(id - BossRelic);
            return;
        }
        break;
    case ScreenState::SHOP_ROOM:
        if (id >= ShopCard && id < ShopRelic) {
            act(run, Action(Claim::CARD, id - ShopCard));
            return;
        }
        if (id >= ShopRelic && id < ShopPotion) {
            act(run, Action(Claim::RELIC, id - ShopRelic));
            return;
        }
        if (id >= ShopPotion && id < Remove) {
            act(run, Action(Claim::POTION, id - ShopPotion));
            return;
        }
        if (id == Remove || id == Proceed) {
            act(run, Action(id == Remove ? Claim::CARD_REMOVE : Claim::SKIP));
            return;
        }
        break;
    default:
        break;
    }
    throw std::runtime_error("button " + std::to_string(id) + " on screen " +
                             std::to_string(int(run.screenState)));
}
void combatButton(RestoredGame &game, EpisodeAction action) {
    auto &b = *game.battle;
    auto bits = action.value;
    if (action.kind == EpisodeAction::Kind::PublicButton) {
        bool found = false;
        for (const auto &choice : search::autoregressiveActions(b, game.prefix & split_target::hand_mask)) {
            unsigned native = choice.bits;
            const int joint = search::jointActionId(choice, b) - search::kJointEnd;
            if (split_target::project(joint, game.prefix, native) == int(action.value)) {
                bits = native;
                found = true;
            }
        }
        require(found, "illegal combat button " + std::to_string(action.value));
    }
    if ((bits >> 29) == 7) {
        game.prefix |= int((bits & 0xffff) + 1) << 10;
        return;
    }
    search::Action native(bits);
    if (native.getActionType() == search::kSelectNext) {
        game.prefix |= 1 << native.getSourceIdx();
        return;
    }
    if (native.getActionType() == search::kSelectStop)
        native = search::Action(search::ActionType::MULTI_CARD_SELECT, game.prefix & split_target::hand_mask);
    require(native.isValidAction(b), "illegal combat action " + std::to_string(native.bits));
    native.execute(b);
    game.prefix = split_target::mode;
}
void settle(RestoredGame &game, bool release, bool enableAnchor, bool punishment) {
    auto &b = game.battle;
    if (b && b->outcome != Outcome::UNDECIDED) {
        if (enableAnchor && !release &&
            (b->outcome == Outcome::PLAYER_VICTORY || b->outcome == Outcome::PLAYER_ESCAPE)) {
            game.exitAnchor = true;
            return;
        }
        b->exitBattle(game.run);
        b.reset();
        game.exitAnchor = false;
    }
    if (!b && game.run.outcome == GameOutcome::UNDECIDED && game.run.screenState == ScreenState::BATTLE) {
        b = std::make_unique<BattleContext>();
        b->init(game.run, game.run.info.encounter);
        b->setHeavenlyPunishment(punishment);
    }
    review(game);
}
} // namespace
RestoredGame::RestoredGame(const Episode &episode)
    : run(CharacterClass::IRONCLAD, journalGameSeed(episode.seed), 0), prefix(split_target::mode) {
    for (std::size_t pos = 0; pos < episode.journal.size(); ++pos) {
        try {
            const auto action = episode.journal[pos];
            if (battle && pos == episode.punishmentStart)
                battle->setHeavenlyPunishment(true);
            const bool release = exitAnchor;
            if (release)
                require(action.kind == EpisodeAction::Kind::PublicButton && !action.value,
                        "invalid combat exit");
            else if (battle)
                combatButton(*this, action);
            else {
                require(action.kind == EpisodeAction::Kind::PublicButton, "combat action outside battle");
                roomButton(*this, int(action.value));
            }
            settle(*this, release, pos >= episode.anchorStart, pos >= episode.punishmentStart);
        } catch (const std::exception &e) {
            throw std::runtime_error("journal seed " + std::to_string(episode.seed) + " at " +
                                     std::to_string(pos) + " floor " + std::to_string(run.floorNum) + ": " +
                                     e.what());
        }
    }
    if (battle)
        battle->setHeavenlyPunishment(true);
}
std::vector<unsigned long long> RestoredGame::battleWords() {
    require(battle && !exitAnchor, "expected live combat at a decision");
    std::vector<unsigned long long> words(8192);
    device_state::Archive<false> output{words.data(), int(words.size())};
    output.field(*battle);
    require(output.portable, "opaque effect at live checkpoint");
    words.resize(output.at);
    return words;
}
std::array<unsigned char, rollout::public_buttons> RestoredGame::legalButtons() const {
    std::array<unsigned char, rollout::public_buttons> mask{};
    auto add = [&](int button) { mask.at(button) = 1; };
    if (exitAnchor) {
        add(0);
        return mask;
    }
    if (battle) {
        for (const auto &a : search::autoregressiveActions(*battle, prefix & split_target::hand_mask)) {
            unsigned bits = a.bits;
            int id = split_target::project(search::jointActionId(a, *battle) - search::kJointEnd, prefix, bits);
            if (id >= 0)
                add(id);
        }
        return mask;
    }
    if (run.outcome != GameOutcome::UNDECIDED || run.act > 3)
        return mask;
    auto addDrinks = [&]() {
        for (int i = 0; i < run.potionCapacity; ++i)
            if (Action(0x80000000u | unsigned(i)).isValidAction(run))
                add(UsePotion + i);
    };
    if (run.screenState == ScreenState::REWARDS) {
        const auto &r = run.info.rewardsContainer;
        if (reward != Stage::Card)
            add(Proceed);
        switch (reward) {
        case Stage::Relic:
            if (Action(Claim::RELIC, relic).isValidAction(run))
                add(TakeRelic + relic);
            if (relic == r.relicCount - 1 && r.sapphireKey && Action(Claim::KEY).isValidAction(run))
                add(TakeKey);
            break;
        case Stage::Key:
            if (Action(Claim::KEY).isValidAction(run))
                add(TakeKey);
            break;
        case Stage::Gold:
            if (Action(Claim::GOLD, gold).isValidAction(run))
                add(TakeGold + gold);
            break;
        case Stage::Card:
            for (int i = 0; i < r.cardRewards[r.cardRewardCount - 1].size(); ++i)
                if (Action(Claim::CARD, r.cardRewardCount - 1, i).isValidAction(run))
                    add(TakeCard + i);
            add(SkipCard);
            break;
        case Stage::Potion:
        case Stage::ReplacePotion: {
            const Action claim(Claim::POTION, potion);
            for (int i = 0; i < run.potionCapacity; ++i) {
                if (run.potions[i] == Potion::INVALID || run.potions[i] == Potion::EMPTY_POTION_SLOT)
                    continue;
                auto probe = run.clone();
                probe.discardPotionAtIdx(i);
                if (claim.isValidAction(probe))
                    add(reward == Stage::Potion ? TakePotion + potion : UsePotion + i);
            }
            if (reward == Stage::Potion) {
                if (claim.isValidAction(run))
                    add(TakePotion + potion);
                addDrinks();
            }
            break;
        }
        case Stage::Done:
            break;
        }
        return mask;
    }
    addDrinks();
    if (run.screenState == ScreenState::EVENT_SCREEN && run.curEvent == Event::NEOW) {
        for (int i = 0; i < 4; ++i)
            add(NeowOption + i);
        return mask;
    }
    for (const auto a : Action::getAllActionsInState(run)) {
        const int i = a.getIdx1();
        switch (run.screenState) {
        case ScreenState::EVENT_SCREEN:
            add(EventOption + i);
            break;
        case ScreenState::MAP_SCREEN:
            add(Map + i);
            break;
        case ScreenState::CARD_SELECT:
            add(Pick + i);
            break;
        case ScreenState::REST_ROOM:
            add(i == 6 ? Proceed : Camp + i);
            break;
        case ScreenState::TREASURE_ROOM:
            add(Chest + i);
            break;
        case ScreenState::BOSS_RELIC_REWARDS:
            if (i < 3)
                add(BossRelic + i);
            break;
        case ScreenState::SHOP_ROOM:
            switch (a.getRewardsActionType()) {
            case Claim::CARD:
                add(ShopCard + i);
                break;
            case Claim::RELIC:
                add(ShopRelic + i);
                break;
            case Claim::POTION:
                add(ShopPotion + i);
                break;
            case Claim::CARD_REMOVE:
                add(Remove);
                break;
            case Claim::SKIP:
                add(Proceed);
                break;
            default:
                throw std::runtime_error("unexpected shop operation");
            }
            break;
        default:
            throw std::runtime_error("unexpected upper screen");
        }
    }
    return mask;
}
} // namespace sts::train
