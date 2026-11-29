#pragma once
#include "training/ordered_effects.h"
#include "training/pending_instruction.h"

namespace sts {
template<int capacity> class ActionQueue : public OrderedEffects<capacity> {
    using Ring = OrderedEffects<capacity>;
public:
    using Ring::pushBack;
    using Ring::pushFront;
    void pushBack(PendingInstruction op) { Ring::pushBack(op.action()); }
    void pushFront(PendingInstruction op) { Ring::pushFront(op.action()); }

    RuleOperands head() const { return PendingInstruction::fromAction(this->at(0)).op; }
    void consume() { this->retire(); }
    void runFront(BattleContext &battle) {
        // The instruction owns its operands across a recursive clear or insertion.
        auto step = this->popFront();
        step(battle);
    }
};
} // namespace sts
