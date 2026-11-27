// Pending instructions belong to one battle. Keep ordinary card and turn
// effects as data from production through dispatch. The native deque takes
// over, in order, if a callback or an unusually long sequence is encountered.
#pragma once
namespace sts {
struct PendingInstruction {
    RuleOperands op;
    bool clears;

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
    Action action() const {
        assert(op.id != 0);
        return op.id < 0 ? Action(opening(), clears) : Action(op, clears);
    }
};

template<int capacity>
class ActionQueue {
    static constexpr int width = capacity < 12 ? capacity : 12;
    PendingInstruction instructions[width];
    int first = 0;
    std::unique_ptr<CallbackQueue<capacity>> callbacks;

    int index(int offset) const {
        const int i = first + offset;
        return i < width ? i : i - width;
    }
    void expand() {
        if (callbacks) return;
        auto queue = std::make_unique<CallbackQueue<capacity>>();
        for (int i = 0; i < size; ++i) queue->pushBack(instructions[index(i)].action());
        callbacks = std::move(queue);
    }
    template<bool front> void put(PendingInstruction entry) {
        if constexpr (front) first = first ? first - 1 : width - 1;
        instructions[front ? first : index(size)] = entry;
        ++size;
    }
    template<bool front> void emit(PendingInstruction entry) {
        if (!callbacks && size < width) { put<front>(entry); return; }
        append<front>(entry.action());
    }
    template<bool front> void append(const Action &a) {
        if (!callbacks && size < width) {
            auto entry = PendingInstruction::fromAction(a);
            if (entry.op.id) { put<front>(entry); return; }
        }
        expand();
        if constexpr (front) callbacks->pushFront(a);
        else callbacks->pushBack(a);
        ++size;
    }
    void retired() {
        if (!--size) { callbacks.reset(); first = 0; }
    }
public:
    int size = 0;
    ActionQueue() = default;
    ActionQueue(const ActionQueue &src) { *this = src; }
    ActionQueue &operator=(const ActionQueue &src) {
        if (this != &src) {
            if (src.callbacks) callbacks = std::make_unique<CallbackQueue<capacity>>(*src.callbacks);
            else {
                callbacks.reset();
                for (int i = 0; i < src.size; ++i) instructions[i] = src.instructions[src.index(i)];
            }
            first = 0;
            size = src.size;
        }
        return *this;
    }
    bool isEmpty() const { return size == 0; }
    int getCapacity() const { return callbacks ? callbacks->getCapacity() : width; }
    void pushFront(const Action &a) { append<true>(a); }
    void pushBack(const Action &a) { append<false>(a); }
    void pushFront(PendingInstruction entry) { emit<true>(entry); }
    void pushBack(PendingInstruction entry) { emit<false>(entry); }

    Action pendingAt(int i) const {
        assert(i >= 0 && i < size);
        return callbacks ? callbacks->pendingAt(i) : instructions[index(i)].action();
    }
    RuleOperands head() const {
        if (!callbacks) return instructions[first].op;
        const auto &fn = callbacks->firstEffect();
        if (auto *numbered = fn.operands()) return *numbered;
        if (auto *o = fn.template target<OpeningAction>()) return {-1 - int(o->kind), {o->a, o->b, o->c}};
        return {0, {}};
    }
    void consume() {
        if (callbacks) callbacks->popFront();
        else first = index(1);
        retired();
    }
    ActionFunction popFront() {
        if (!callbacks) {
            auto a = instructions[first].action();
            consume();
            return std::move(a.actFunc);
        }
        auto fn = callbacks->popFront();
        retired();
        return fn;
    }
    void clear() { callbacks.reset(); size = first = 0; }
    void clearOnCombatVictory() {
        if (callbacks) {
            callbacks->clearOnCombatVictory();
            size = callbacks->size;
            if (!size) clear();
            return;
        }
        int kept = 0;
        for (int i = 0; i < size; ++i) {
            const auto &entry = instructions[index(i)];
            if (!entry.clears) instructions[index(kept++)] = entry;
        }
        size = kept;
        if (!size) first = 0;
    }
};
} // namespace sts
