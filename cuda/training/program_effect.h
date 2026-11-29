// OpeningAction is defined before this header. Only callbacks that cannot be
// expressed as a numbered rule keep a callable. The slow and fast executors
// consume the same operands and can pass pending work without re-enqueueing it.
#pragma once
namespace sts {
struct RuleOperands {
    int id;
    int args[8];
    template<int Id, class... T> static RuleOperands make(T... values) {
        static_assert(Id > 0 && sizeof...(T) <= 8);
        return {Id, {int(values)...}};
    }
};
class ProgramEffect {
    using Callback = std::function<void(BattleContext &)>;
    enum class Kind { callback, numbered, opening };
    Kind kind;
    union {
        Callback callback;
        RuleOperands rule;
        OpeningAction opening;
    };
    void destroy() {
        if (kind == Kind::callback) callback.~Callback();
    }
    template<class Other> void assign(Other &&src) {
        kind = src.kind;
        switch (kind) {
        case Kind::numbered: new (&rule) RuleOperands(src.rule); break;
        case Kind::opening: new (&opening) OpeningAction(src.opening); break;
        case Kind::callback: new (&callback) Callback(static_cast<Other&&>(src).callback); break;
        }
    }
public:
    ProgramEffect() : kind(Kind::callback), callback() {}
    ProgramEffect(decltype(nullptr)) : ProgramEffect() {}
    ProgramEffect(OpeningAction op) : kind(Kind::opening), opening(op) {}
    ProgramEffect(RuleOperands op) : kind(Kind::numbered), rule(op) {}
    template<class F> ProgramEffect(F fn) : kind(Kind::callback), callback(std::move(fn)) {}
    ProgramEffect(const ProgramEffect &src) { assign(src); }
    ProgramEffect(ProgramEffect &&src) { assign(std::move(src)); }
    ProgramEffect &operator=(const ProgramEffect &src) {
        if (this != &src) {
            ProgramEffect copy(src);
            *this = std::move(copy);
        }
        return *this;
    }
    ProgramEffect &operator=(ProgramEffect &&src) {
        if (this != &src) { destroy(); assign(std::move(src)); }
        return *this;
    }
    ProgramEffect &operator=(decltype(nullptr)) {
        destroy();
        new (&callback) Callback();
        kind = Kind::callback;
        return *this;
    }
    ~ProgramEffect() { destroy(); }
    explicit operator bool() const { return kind != Kind::callback || bool(callback); }
    template<class T> const T *target() const {
        return kind == Kind::opening ? &opening : nullptr;
    }
    const RuleOperands *operands() const { return kind == Kind::numbered ? &rule : nullptr; }
    static void applyNumbered(const RuleOperands &rule, BattleContext &b);
    void operator()(BattleContext &b) const;
};
} // namespace sts
