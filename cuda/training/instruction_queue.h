// Pending instructions belong to one battle. Keep ordinary card and turn
// effects as data from production through dispatch. The native deque takes
// over, in order, only when the instruction or callback capacity is exceeded.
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
    // In the four-rank corpus all but two branches had at most four opaque
    // effects pending together. Their place in the sequence is an ordinary slot.
    static constexpr int callbackSlots = 4;
    ActionFunction captured[callbackSlots];
    unsigned occupied = 0;
    std::unique_ptr<CallbackQueue<capacity>> callbacks;

    int index(int offset) const {
        const int i = first + offset;
        return i < width ? i : i - width;
    }
    void release(int slot) {
        captured[slot] = nullptr;
        occupied &= ~(1u << slot);
    }
    void clearCaptured() {
        for (int i = 0; occupied; ++i)
            if (occupied & (1u << i)) release(i);
    }
    Action materialize(const PendingInstruction &entry) const {
        return entry.op.id ? entry.action() : Action(captured[entry.op.args[0]], entry.clears);
    }
    void expand() {
        if (callbacks) return;
        auto queue = std::make_unique<CallbackQueue<capacity>>();
        for (int i = 0; i < size; ++i) queue->pushBack(materialize(instructions[index(i)]));
        callbacks = std::move(queue);
        clearCaptured();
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
            for (int slot = 0; slot < callbackSlots; ++slot) {
                if (occupied & (1u << slot)) continue;
                captured[slot] = a.actFunc;
                occupied |= 1u << slot;
                entry.op.args[0] = slot;
                put<front>(entry);
                return;
            }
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
    // The decision executor admits a complete producer before its first write.
    // These operations never materialize, copy or destroy a native callable.
    bool hasProgramRoom(int entries) const { return !callbacks && entries <= width - size; }
    const PendingInstruction *programHead() const {
        return !callbacks && size && instructions[first].op.id ? &instructions[first] : nullptr;
    }
    void programBack(PendingInstruction entry) { assert(entry.op.id && hasProgramRoom(1)); put<false>(entry); }
    void programFront(PendingInstruction entry) { assert(entry.op.id && hasProgramRoom(1)); put<true>(entry); }
    void consumeProgramHead() {
        assert(programHead());
        first = --size ? index(1) : 0;
    }
    ActionQueue() = default;
    ActionQueue(const ActionQueue &src) { *this = src; }
    ActionQueue &operator=(const ActionQueue &src) {
        if (this == &src) return *this;
        if (src.callbacks) {
            auto copy = std::make_unique<CallbackQueue<capacity>>(*src.callbacks);
            clear();
            callbacks = std::move(copy);
            size = src.size;
        } else {
            clear();
            for (int i = 0; i < src.size; ++i) {
                auto entry = src.instructions[src.index(i)];
                if (!entry.op.id) {
                    const int slot = entry.op.args[0];
                    captured[slot] = src.captured[slot];
                    occupied |= 1u << slot;
                }
                put<false>(entry);
            }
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
        return callbacks ? callbacks->pendingAt(i) : materialize(instructions[index(i)]);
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
        else {
            if (!instructions[first].op.id) release(instructions[first].op.args[0]);
            first = index(1);
        }
        retired();
    }
    ActionFunction popFront() {
        if (!callbacks) {
            const auto &entry = instructions[first];
            ActionFunction fn = entry.op.id ? entry.action().actFunc : std::move(captured[entry.op.args[0]]);
            consume();
            return fn;
        }
        auto fn = callbacks->popFront();
        retired();
        return fn;
    }
    void clear() { callbacks.reset(); clearCaptured(); size = first = 0; }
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
            else if (!entry.op.id) release(entry.op.args[0]);
        }
        size = kept;
        if (!size) first = 0;
    }
};
} // namespace sts
