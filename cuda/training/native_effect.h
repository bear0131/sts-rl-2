// The native battle can carry only the effects declared here. A variable-length
// list of cards is captured when issued and belongs to one logical instruction.
#pragma once
#include "training/pending_cards.h"
#include "training/rule_operands.h"

namespace sts {
class ProgramEffect {
    enum class Kind { empty, numbered, opening, cards };
    Kind kind = Kind::empty;
    union {
        RuleOperands rule;
        OpeningAction opening;
        training_battle::PendingCards *cards;
    };
    void release() {
        if (kind == Kind::cards) delete cards;
        kind = Kind::empty;
    }
    void take(ProgramEffect &&other) {
        kind = other.kind;
        switch (kind) {
        case Kind::numbered: new (&rule) RuleOperands(other.rule); break;
        case Kind::opening: new (&opening) OpeningAction(other.opening); break;
        case Kind::cards: cards = other.cards; break;
        case Kind::empty: break;
        }
        other.kind = Kind::empty;
    }
public:
    ProgramEffect() {}
    ProgramEffect(OpeningAction op) : kind(Kind::opening), opening(op) {}
    ProgramEffect(RuleOperands op) : kind(Kind::numbered), rule(op) {}
    explicit ProgramEffect(training_battle::PendingCards list) : kind(Kind::cards),
        cards(new training_battle::PendingCards(std::move(list))) { assert(cards); }
    ProgramEffect(const ProgramEffect &other) : kind(other.kind) {
        switch (kind) {
        case Kind::numbered: new (&rule) RuleOperands(other.rule); break;
        case Kind::opening: new (&opening) OpeningAction(other.opening); break;
        case Kind::cards: cards = new training_battle::PendingCards(*other.cards); assert(cards); break;
        case Kind::empty: break;
        }
    }
    ProgramEffect(ProgramEffect &&other) { take(std::move(other)); }
    ProgramEffect &operator=(ProgramEffect &&other) {
        if (this != &other) { release(); take(std::move(other)); }
        return *this;
    }
    ProgramEffect &operator=(const ProgramEffect &other) {
        if (this != &other) *this = ProgramEffect(other);
        return *this;
    }
    ~ProgramEffect() { release(); }
    explicit operator bool() const { return kind != Kind::empty; }
    template<class T> const T *target() const {
        return kind == Kind::opening ? &opening : nullptr;
    }
    const RuleOperands *operands() const { return kind == Kind::numbered ? &rule : nullptr; }
    training_battle::PendingCards *detachCards() {
        assert(kind == Kind::cards);
        auto *result = cards;
        kind = Kind::empty;
        return result;
    }
    static void applyNumbered(const RuleOperands &, BattleContext &);
    void operator()(BattleContext &) const;
};
} // namespace sts
