// Search rules own the cards. The student can keep the derived pile vector
// until a rule obtains write access. Writable iterators live within one move.
#pragma once
namespace training_battle {
template<class Storage> class StudentPile {
    Storage cards_;
    unsigned long long revision_ = 0;

public:
    unsigned long long revision() const { return revision_; }
    auto size() const { return cards_.size(); }
    bool empty() const { return cards_.empty(); }
    auto begin() const { return cards_.begin(); }
    auto end() const { return cards_.end(); }
    decltype(auto) operator[](decltype(sizeof(0)) i) const { return cards_[i]; }
    decltype(auto) back() const { return cards_.back(); }

    auto begin() { ++revision_; return cards_.begin(); }
    auto end() { ++revision_; return cards_.end(); }
    decltype(auto) operator[](decltype(sizeof(0)) i) { ++revision_; return cards_[i]; }
    decltype(auto) back() { ++revision_; return cards_.back(); }
    template<class Card> void push_back(const Card& card) { ++revision_; cards_.push_back(card); }
    decltype(auto) pop_back() { ++revision_; return cards_.pop_back(); }
    template<class Position, class Card> decltype(auto) insert(Position pos, const Card& card) {
        ++revision_;
        return cards_.insert(pos, card);
    }
    template<class Position> decltype(auto) erase(Position pos) {
        ++revision_;
        return cards_.erase(pos);
    }
    void clear() { if (!empty()) { ++revision_; cards_.clear(); } }
    void resize(decltype(sizeof(0)) n) { if (n != size()) { ++revision_; cards_.resize(n); } }
    StudentPile() = default;
    StudentPile(const StudentPile& other) : cards_(other.cards_) {}
    StudentPile& operator=(const StudentPile& other) {
        if (this != &other) { ++revision_; cards_ = other.cards_; }
        return *this;
    }

    // Keep the portable game state byte-for-byte compatible. Reading a saved
    // pile replaces the cards and invalidates the student's previous input.
    template<class Archive> friend void visit(Archive& a, StudentPile& pile) {
        if constexpr (Archive::reading) ++pile.revision_;
        a.field(pile.cards_);
    }
};
}
