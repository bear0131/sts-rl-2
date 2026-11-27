// Included only in the rule-program translation unit, after the generated
// card and monster rules. The complete engine can continue at any rejected phase.
#include "training/advance.h"
namespace training_battle {
struct Program {
    RuleOperands current{};
    bool accepts(Phase next, BattleContext &b) {
        if (next == Phase::effect) return decode(b.actionQueue.firstEffect(), current);
        if (next == Phase::card) {
            const auto &item = b.cardQueue.front();
            return item.isEndTurn || admits_card(item.card.id);
        }
        if (next == Phase::enemy) {
            const auto &m = b.monsters.arr[b.monsterTurnIdx];
            return m.id == MonsterId::INVALID || m.isDying() || m.isEscaping() ||
                   b.monsters.skipTurn[b.monsterTurnIdx] || admits_enemy(m.moveHistory[0]);
        }
        return true;
    }
    void card(BattleContext &b) const { b.trainingPlayCardQueueItem(b.cardQueue.popFront()); }
    void enemy(BattleContext &b) const { b.monsters.trainingDoMonsterTurn(b); }
    void effect(BattleContext &b) const {
        b.actionQueue.popFront();
        applyHot(current, b);
    }
    void enemyBoundary(BattleContext &b) const { b.enterPostEnemyTurnBoundary(); }
    void nextTurn(BattleContext &b) const { b.afterMonsterTurns(); }
    void endTurn(BattleContext &b) const { b.onTurnEnding(); }
    void drawOne(BattleContext &b) const { b.drawCards(1); }
};
} // namespace training_battle
