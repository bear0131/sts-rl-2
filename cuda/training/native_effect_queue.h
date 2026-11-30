#pragma once
#include "training/ordered_effects.h"
#include "training/pending_instruction.h"

namespace sts {
// A queued instruction is executed by opcode. Only card-list effects own
// variable data. Captured lists survive a fork, insertion or victory filter.
class BattleInstruction {
    training_battle::PendingCards *list = nullptr;
public:
    RuleOperands op{};
    bool clearOnCombatVictory = true;
    BattleInstruction(PendingInstruction p) : op(p.op), clearOnCombatVictory(p.clears) {}
    explicit BattleInstruction(Action a) : BattleInstruction(PendingInstruction::fromAction(a)) {
        if (!op.id) list = a.actFunc.detachCards();
    }
    BattleInstruction(const BattleInstruction &src) : op(src.op), clearOnCombatVictory(src.clearOnCombatVictory) {
        if (src.list) { list = new training_battle::PendingCards(*src.list); assert(list); }
    }
    BattleInstruction(BattleInstruction &&src) : list(src.list), op(src.op), clearOnCombatVictory(src.clearOnCombatVictory) {
        src.list = nullptr;
    }
    BattleInstruction &operator=(BattleInstruction &&src) {
        if (this != &src) {
            delete list;
            list = src.list;
            src.list = nullptr;
            op = src.op;
            clearOnCombatVictory = src.clearOnCombatVictory;
        }
        return *this;
    }
    ~BattleInstruction() { delete list; }
    Action snapshot() const {
        if (list) return Action(ProgramEffect(*list), clearOnCombatVictory);
        return PendingInstruction{op, clearOnCombatVictory}.action();
    }
    void execute(BattleContext &battle) const;
};

template<int capacity> class ActionQueue : private OrderedEffects<capacity, BattleInstruction> {
    using Ring = OrderedEffects<capacity, BattleInstruction>;
public:
    using Ring::clear;
    using Ring::clearOnCombatVictory;
    using Ring::getCapacity;
    using Ring::isEmpty;
    using Ring::size;

    void pushFront(PendingInstruction op) { Ring::pushFront(op); }
    void pushBack(PendingInstruction op) { Ring::pushBack(op); }
    void pushFront(Action a) { Ring::pushFront(BattleInstruction(std::move(a))); }
    void pushBack(Action a) { Ring::pushBack(BattleInstruction(std::move(a))); }
    RuleOperands head() const { return this->at(0).op; }
    void consume() { this->retire(); }
    Action pendingAt(int i) const { return this->at(i).snapshot(); }
    void runFront(BattleContext &battle) { this->takeFront().execute(battle); }
};
} // namespace sts
