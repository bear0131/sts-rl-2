// An open policy action carries its original bits and prefix until settlement.
// The loop count belongs to the executor that consumes the next native event.
#pragma once
namespace training_battle {
enum class PlayerStop { settled, native, turn };
bool beginPolicyAction(const sts::search::Action &, sts::BattleContext &);
PlayerStop advancePlayerEvents(sts::BattleContext &);
bool settleNativePlayer(sts::BattleContext &);

inline bool atTurnEvent(sts::BattleContext &b) {
    using namespace sts;
    if (b.inputState != InputState::EXECUTING_ACTIONS || b.outcome != Outcome::UNDECIDED || b.turn > 500 ||
        b.loopCount >= 1000000 || b.monsters.monstersAlive < 0 || !b.actionQueue.isEmpty())
        return false;
    if (!b.cardQueue.isEmpty())
        return b.cardQueue.front().isEndTurn;
    return !b.monsters.areMonstersBasicallyDead() &&
           (b.monsterTurnIdx < b.monsters.monsterCount || b.turnHasEnded || b.endTurnQueued);
}
} // namespace training_battle
