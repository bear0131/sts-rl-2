// Diagnostic module, compiled with the same generated combat code as live_entry.
#include "device_std.h"
#include "src/combat/Actions.cpp"
#include "src/combat/BattleContext.cpp"
#include "src/combat/CardInstance.cpp"
#include "src/combat/CardManager.cpp"
#include "src/combat/CardQueue.cpp"
#include "src/combat/Monster.cpp"
#include "src/combat/MonsterGroup.cpp"
#include "src/combat/MonsterMoveDamage.cpp"
#include "src/combat/MonsterSpecific.cpp"
#include "src/combat/Player.cpp"
#include "src/game/Game.cpp"
#include "src/game/Card.cpp"

namespace {
// Stop before the current dispatch. The resumed dispatch owns its loop tick.
__device__ bool boundary(BattleContext &b, int &phase, int next, int stop) {
    if (phase >= next) return false;
    phase = next;
    if (next < stop) return false;
    --b.loopCount;
    return true;
}

// 0 button entry, 1 first enemy dispatch, 2 end-of-round/new turn setup,
// 3 first queued DrawCards after setup, 4 its continuations, 5 next choice.
__device__ void advanceTurn(BattleContext &b, int &phase, int stop) {
    if (phase >= stop) return;
    if (!phase) {
        b.endTurn();
        b.inputState = InputState::EXECUTING_ACTIONS;
    }
    for (;;) {
        if (++b.loopCount > 1000000 || b.monsters.monstersAlive < 0 || b.turn > 500) {
            b.outcome = Outcome::PLAYER_LOSS;
            break;
        }
        if (b.inputState != InputState::EXECUTING_ACTIONS || b.outcome == Outcome::PLAYER_LOSS ||
            b.outcome == Outcome::PLAYER_ESCAPE) break;
        if (!b.actionQueue.isEmpty()) {
            const bool draw = (phase == 2 || phase == 3) &&
                              b.actionQueue.head().id == emit_DrawCards(0).op.id;
            if (draw && boundary(b, phase, 3, stop)) return;
            b.actionQueue.runFront(b);
            if (draw) {
                phase = 4;
                if (phase >= stop) return;
            }
            continue;
        }
        if (b.outcome != Outcome::UNDECIDED) break;
        if (!b.cardQueue.isEmpty()) {
            b.playCardQueueItem(b.cardQueue.popFront(), true);
            continue;
        }
        if (b.monsters.areMonstersBasicallyDead()) {
            b.outcome = Outcome::PLAYER_VICTORY;
            break;
        }
        if (b.monsterTurnIdx < b.monsters.monsterCount) {
            if (boundary(b, phase, 1, stop)) return;
            b.monsters.doMonsterTurn(b);
            continue;
        }
        b.monsters.skipTurn.reset();
        if (b.turnHasEnded) {
            if (boundary(b, phase, 2, stop)) return;
            if (b.stopAfterEnemyTurn) {
                b.enterPostEnemyTurnBoundary();
                break;
            }
            b.afterMonsterTurns();
            continue;
        }
        if (b.endTurnQueued) {
            b.endTurnQueued = false;
            b.settleTurnEnd();
            continue;
        }
        if (!b.cards.cardsInHand && b.player.hasRelic<R::UNCEASING_TOP>()) {
            b.drawCards(1);
            if (!b.actionQueue.isEmpty()) continue;
        }
        b.inputState = InputState::PLAYER_NORMAL;
        break;
    }
    phase = 5;
}
}

extern "C" __global__ void turn_clone(const BattleContext *source, const int *sourcePhases,
        BattleContext *destination, BattleBranchData *data, int *phases, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        new (destination + i) BattleContext(data + i, source[i]);
        phases[i] = sourcePhases[i];
    }
}
extern "C" __global__ void turn_advance(BattleContext *states, int *phases, int stop, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) advanceTurn(states[i], phases[i], stop);
}
extern "C" __global__ void turn_destroy(BattleContext *states, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) states[i].~BattleContext();
}
