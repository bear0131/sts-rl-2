#pragma once
namespace sts {
struct PendingInstruction {
    RuleOperands op;
    bool clears = true;

    static PendingInstruction fromAction(const Action &a) {
        if (auto *numbered = a.actFunc.operands())
            return {*numbered, a.clearOnCombatVictory};
        if (auto *opening = a.actFunc.target<OpeningAction>())
            return {{-1 - int(opening->kind), {opening->a, opening->b, opening->c}}, a.clearOnCombatVictory};
        return {{0, {}}, a.clearOnCombatVictory};
    }
    OpeningAction opening() const {
        return {static_cast<OpeningAction::Kind>(-1 - op.id), op.args[0], op.args[1], op.args[2]};
    }
    void actFunc(BattleContext &battle) const {
        if (op.id > 0) ProgramEffect::applyNumbered(op, battle);
        else { assert(op.id < 0); opening()(battle); }
    }
    Action action() const {
        assert(op.id != 0);
        return op.id < 0 ? Action(opening(), clears) : Action(op, clears);
    }
};

} // namespace sts
