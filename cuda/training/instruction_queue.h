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

// All pending effects share one instruction ring, including long chains. Only
// an effect with a non-scalar capture owns a callable, referenced by slot.
template<int capacity>
class ActionQueue {
    static constexpr int width = capacity < 12 ? capacity : 12;
    static_assert(width > 0);
    PendingInstruction local[width];
    PendingInstruction *extended = nullptr;
    int bound = width;
    int first = 0;
    ActionFunction firstCapture;
    ActionFunction *moreCaptures = nullptr;
    int captureCapacity = 0;

    int index(int offset) const {
        const int i = first + offset;
        return i < bound ? i : i - bound;
    }
    PendingInstruction *slots() { return extended ? extended : local; }
    const PendingInstruction *slots() const { return extended ? extended : local; }
    const PendingInstruction &at(int i) const { return slots()[index(i)]; }

    int capture(const ActionFunction &fn) {
        if (!firstCapture) { firstCapture = fn; return 0; }
        for (int i = 0; i < captureCapacity; ++i) {
            if (!moreCaptures[i]) { moreCaptures[i] = fn; return i + 1; }
        }
        const int count = captureCapacity ? 2 * captureCapacity : 3;
        auto *larger = new ActionFunction[count];
        assert(larger);
        larger[captureCapacity] = fn;
        for (int i = 0; i < captureCapacity; ++i) larger[i] = std::move(moreCaptures[i]);
        delete[] moreCaptures;
        moreCaptures = larger;
        const int slot = captureCapacity + 1;
        captureCapacity = count;
        return slot;
    }
    ActionFunction &captured(int i) { return i ? moreCaptures[i - 1] : firstCapture; }
    const ActionFunction &captured(int i) const { return i ? moreCaptures[i - 1] : firstCapture; }

    void grow() {
        auto *larger = new PendingInstruction[2 * bound];
        assert(larger);
        for (int i = 0; i < size; ++i) larger[i] = at(i);
        delete[] extended;
        extended = larger;
        bound *= 2;
        first = 0;
    }
    template<bool front> void emit(PendingInstruction entry) {
        if (size == bound) grow();
        if constexpr (front) first = first ? first - 1 : bound - 1;
        slots()[front ? first : index(size)] = entry;
        ++size;
    }
    template<bool front> void append(const Action &a) {
        auto entry = PendingInstruction::fromAction(a);
        if (!entry.op.id) entry.op.args[0] = capture(a.actFunc);
        emit<front>(entry);
    }
    void retire() { first = --size ? index(1) : 0; }

public:
    int size = 0;
    bool hasProgramRoom(int entries) const { return entries <= bound - size; }
    const PendingInstruction *programHead() const {
        return size && at(0).op.id ? &at(0) : nullptr;
    }
    void programBack(PendingInstruction entry) { assert(entry.op.id); emit<false>(entry); }
    void programFront(PendingInstruction entry) { assert(entry.op.id); emit<true>(entry); }
    void consumeProgramHead() { assert(programHead()); retire(); }

    ActionQueue() = default;
    ActionQueue(const ActionQueue &src) { *this = src; }
    ActionQueue &operator=(const ActionQueue &src) {
        if (this == &src) return *this;
        clear();
        for (int i = 0; i < src.size; ++i) {
            auto entry = src.at(i);
            if (!entry.op.id) entry.op.args[0] = capture(src.captured(entry.op.args[0]));
            emit<false>(entry);
        }
        return *this;
    }
    ~ActionQueue() { delete[] extended; delete[] moreCaptures; }
    bool isEmpty() const { return size == 0; }
    int getCapacity() const { return bound; }
    void pushFront(const Action &a) { append<true>(a); }
    void pushBack(const Action &a) { append<false>(a); }
    void pushFront(PendingInstruction entry) { emit<true>(entry); }
    void pushBack(PendingInstruction entry) { emit<false>(entry); }

    Action pendingAt(int i) const {
        assert(i >= 0 && i < size);
        const auto &entry = at(i);
        return entry.op.id ? entry.action() : Action(captured(entry.op.args[0]), entry.clears);
    }
    RuleOperands head() const { assert(size); return at(0).op; }
    void consume() {
        assert(size);
        const auto &entry = at(0);
        if (!entry.op.id) captured(entry.op.args[0]) = nullptr;
        retire();
    }
    ActionFunction popFront() {
        assert(size);
        const auto &entry = at(0);
        auto fn = entry.op.id ? entry.action().actFunc : std::move(captured(entry.op.args[0]));
        consume();
        return fn;
    }
    // Remove the instruction before running it. The rule can interrupt,
    // clear, wrap or grow this very ring before returning.
    void runFront(BattleContext &battle) {
        assert(size);
        const auto entry = at(0);
        if (!entry.op.id) {
            auto fn = std::move(captured(entry.op.args[0]));
            captured(entry.op.args[0]) = nullptr;
            retire();
            fn(battle);
        } else {
            retire();
            if (entry.op.id > 0) ProgramEffect::applyNumbered(entry.op, battle);
            else entry.opening()(battle);
        }
    }
    void clear() {
        while (size) consume();
        delete[] extended;
        extended = nullptr;
        first = 0;
        bound = width;
        delete[] moreCaptures;
        moreCaptures = nullptr;
        captureCapacity = 0;
    }
    void clearOnCombatVictory() {
        int kept = 0;
        for (int i = 0; i < size; ++i) {
            const auto &entry = at(i);
            if (!entry.clears) slots()[index(kept++)] = entry;
            else if (!entry.op.id) captured(entry.op.args[0]) = nullptr;
        }
        size = kept;
        if (!size) first = 0;
    }
};
} // namespace sts
