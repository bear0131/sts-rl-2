//
// Created by gamerpuppy on 7/4/2021.
//

#ifndef STS_LIGHTSPEED_ACTIONS_H
#define STS_LIGHTSPEED_ACTIONS_H

#include <utility>
#include <functional>
#include <cstdint>

#include "constants/PlayerStatusEffects.h"
#include "constants/MonsterStatusEffects.h"
#include "constants/MonsterMoves.h"
#include "constants/Cards.h"
#include "constants/Potions.h"

#include "combat/InputState.h"
#include "combat/CardSelectInfo.h"

#include "combat/ActionQueue.h"

namespace sts {

    class BattleContext;
    class CardInstance;
    class CardQueueItem;

    // BEGIN PORTABLE OPENING ACTION
    // A pending opening effect is data. Execution still uses Actions below.
    // Keep this trivially copyable and inside std::function's inline storage.
    struct OpeningAction {
        enum Kind { Unknown, Draw, Block, Energy, DamageAll, TempHand, TempDraw,
            PlayerBuff, PlayerDebuff, EnemyDebuff, Gamble, Upgrade, Toolbox, RedSkull, AfterCardUsed,
            MonsterBlock, ReactiveRoll, EndTurnOrbs, MonsterMove, PlatedArmorDamage,
            PlayerDamage, PlayerHeal, PlayerHpLoss, EnemyDamage, RandomDamage,
            PlayerRemove, Cleanse, Duality, TargetVulnerable, TargetWeak,
            FlightDamage, TransferPoison, StasisReturn, MonsterEscape, VoidEnergy };
        Kind kind = Unknown;
        int a = 0, b = 0, c = 0;
        static const OpeningAction *inspect(const ActionFunction &fn);
        Action materialize() const;
        void operator()(BattleContext &bc) const;
        static Action create(Kind kind, int a=0, int b=0, int c=0);
    };
    // END PORTABLE OPENING ACTION

    using DamageMatrix = std::array<int, 5>;

    struct Actions {
        static Action SetState(InputState state);

        // implemented in BattleContext.h because of template
        template <PlayerStatus s> static Action BuffPlayer(int amount=1);
        template <PlayerStatus s> static Action DebuffPlayer(int amount=1, bool isSourceMonster=true);

        template <PlayerStatus s> static Action DecrementStatus(int amount=1);
        template <PlayerStatus s> static Action RemoveStatus();

        template <MonsterStatus> static Action BuffEnemy(int idx, int amount=1);
        template <MonsterStatus> static Action DebuffEnemy(int idx, int amount, bool isSourceMonster=true);
        template <MonsterStatus> static Action DebuffAllEnemy(int amount, bool isSourceMonster=true);


        // Java DAMAGE actions survive clearPostCombatActions.
        static Action AttackEnemy(int idx, int damage);

        // Card multiDamage is captured at use, not recalculated at settlement.
        static Action AttackAllEnemy(DamageMatrix damageMatrix);

        static Action DamageEnemy(int idx, int damage);

        // all usages of this in game have pureDamage set to true
        static Action DamageAllEnemy(int damage); // todo maybe need to add boolean isPlayerOwner

        static Action AttackPlayer(int idx, int damage);
        static Action RecordStolenGold(int idx, int goldAmount);
        static Action StealingAttackPlayer(int idx, int damage, int goldAmount);
        static Action DamagePlayer(int damage, bool selfDamage=false);
        
        static Action VampireAttack(int damage); // only used by shelled parasite
        
        static Action PlayerLoseHp(int hp, bool selfDamage=false);
        static Action HealPlayer(int amount);
        static Action HealMonster(int idx, int amount);

        static Action MonsterGainBlock(int idx, int amount);
        static Action SetMonsterMove(int idx, MonsterMoveId move);
        static Action RollMove(int monsterIdx);
        static Action ReactiveRollMove(int monsterIdx); // one queued reactive hit
        static Action HexaghostActivateOrb(int monsterIdx);
        static Action HexaghostDeactivateOrbs(int monsterIdx);
        static Action BurnIncrease();

        static Action NoOpRollMove();

        static Action ChangeStance(Stance stance);
        static Action GainEnergy(int amount);
        static Action GainBlock(int amount);
        static Action DrawCards(int amount);
        static Action ConditionalDraw(int amount, CardType restrictedType);


        // the draw pile doesn't actually have to be empty
        // the game calls on shuffle when this is created
        static Action EmptyDeckShuffle();

        // used by Deep Breath and Reboot, does not trigger onShuffle relics
        static Action ShuffleDrawPile();

        static Action ShuffleTempCardIntoDrawPile(CardId id, int count=1);

        static Action PlayTopCard(int monsterTargetIdx, bool exhausts);
        static Action MayhemPlayTopCard();
        static Action MakeTempCardInHand(CardId card, bool upgraded= false, int amount = 1);
        static Action MakeTempCardInHand(CardInstance c, int amount = 1);
        static Action MakeTempCardInDrawPile(const CardInstance &c, int amount, bool shuffleInto);
        static Action MakeTempCardInDiscard(const CardInstance &c, int amount = 1);
        static Action MakeTempCardsInHand(std::vector<CardInstance> cards);

        static Action DiscardNoTriggerCard(); // for doubt, shame, etc, discards the BattleContext.curCard


        static Action ClearCardQueue();
        static Action DiscardAtEndOfTurn();
        static Action DiscardAtEndOfTurnHelper();
        static Action RestoreRetainedCards(int count);

        static Action UnnamedEndOfTurnAction();
        static Action EndTurnAction();
        static Action MonsterStartTurnAction();
        static Action TriggerEndOfTurnOrbsAction();

        static Action ExhaustTopCardInHand();
        static Action ExhaustSpecificCardInHand(int idx, std::int16_t uniqueId);

        // Random Actions

        static Action DamageRandomEnemy(int damage); // juggernaut
        static Action GainBlockRandomEnemy(int sourceMonster, int amount);

        static Action SummonGremlins();
        static Action SpawnTorchHeads();
        static Action SpireShieldDebuff(); // only called if player has orb slots

        static Action ExhaustRandomCardInHand(int count, bool anyNumber=false);
        static Action MadnessAction();
        static Action RandomizeHandCost();
        static Action UpgradeRandomCardAction(); // Warped Tongs Relic

        static Action CodexAction(); // Nilrys Codex onPlayerEndTurn
        static Action ExhaustMany(int limit, Potion source=Potion::INVALID);
        static Action GambleAction(SelectOrigin origin, int originId);
        static Action ToolboxAction();
        static Action FiendFireAction(int targetIdx, int calculatedDamage); // Fiend Fire Card
        static Action SwordBoomerangAction(const CardInstance &card); // AttackDamageRandomEnemyAction

        static Action DiscoveryAction(CardType type, int amount, Potion source=Potion::INVALID);
        static Action TransmutationAction(bool upgraded, int energy, bool useEnergy);
        static Action ViolenceAction(int count);

        static Action BetterDiscardPileToHandAction(int amount, CardSelectTask task); // used by hologram and liquid memories
        static Action ArmamentsAction();
        static Action DualWieldAction(int copyCount);
        static Action ExhumeAction();
        static Action ForethoughtAction(bool upgraded);
        static Action HeadbuttAction();
        static Action ChooseExhaustOne();
        static Action DrawToHandAction(CardSelectTask task, CardType cardType);
        static Action WarcryAction();

        // ************

        static Action ResolveUnplayedCard(const CardQueueItem &item);
        static Action UpgradeAllCardsInHand();
        static Action OnAfterCardUsed(); // called UseCardAction in game
        static Action EssenceOfDarkness(int darkOrbsPerSlot); // handle sacred bark
        static Action IncreaseOrbSlots(int count);

        static Action SuicideAction(int monsterIdx, bool triggerRelics);
        static Action EscapeAction(int monsterIdx);

        static Action PoisonLoseHpAction(int target, int amount);
        static Action RemovePlayerDebuffs(); // Orange Pellets Relic

        static Action DualityAction(); // Duality Relic

        static Action ApotheosisAction();
        static Action DropkickAction(int targetIdx, int damage);
        static Action EnlightenmentAction(bool upgraded);
        static Action EntrenchAction();
        static Action FeedAction(int idx, int damage, bool upgraded);
        static Action HandOfGreedAction(int idx, int damage, bool upgraded);
        static Action LimitBreakAction();
        static Action ReaperAction(DamageMatrix damageMatrix);
        static Action RitualDaggerAction(int idx, int damage, std::int16_t uniqueId, int increaseAmount);
        static Action IncreaseCardSpecialData(std::int16_t uniqueId, int amount);
        static Action SecondWindAction(int blockPerCard);
        static Action SeverSoulExhaustAction();
        static Action SpotWeaknessAction(int target, int strength); // Spot Weakness
        static Action WhirlwindAction(DamageMatrix damageMatrix, int energy, bool useEnergy);

        static Action AttackAllMonsterRecursive(DamageMatrix matrix, int timesRemaining);
    };

}

#endif //STS_LIGHTSPEED_ACTIONS_H
