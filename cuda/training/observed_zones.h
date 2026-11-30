#pragma once
#include "training/student_pile.h"

namespace training_battle {
// A mutable reference is valid only during its rule call. Issuing it records
// every slot it can change, including aliases used by ordered card effects.
template<class T, unsigned N> class ObservedSlots {
    static_assert(N > 0 && N < 32);
    using Storage = std::array<T, N>;
    Storage slots;
    static constexpr unsigned all = (1u << N) - 1;
    unsigned written = all;
public:
    ObservedSlots() = default;
    ObservedSlots(const ObservedSlots &other) : slots(other.slots) {}
    ObservedSlots &operator=(const Storage &source) {
        slots = source;
        written = all;
        return *this;
    }
    ObservedSlots &operator=(const ObservedSlots &source) { return *this = source.slots; }
    operator const Storage &() const { return slots; }
    auto size() const { return slots.size(); }
    const T &operator[](unsigned i) const { return slots[i]; }
    T &operator[](unsigned i) { written |= 1u << i; return slots[i]; }
    auto begin() const { return slots.begin(); }
    auto end() const { return slots.end(); }
    auto begin() { written = all; return slots.begin(); }
    auto end() { written = all; return slots.end(); }
    unsigned takeWrites() {
        const unsigned result = written;
        written = 0;
        return result;
    }
    template<class Archive> friend void visit(Archive &a, ObservedSlots &zone) {
        if constexpr (Archive::reading) zone.written = all;
        a.field(zone.slots);
    }
};

// The three pile vectors depend on the order, identity and upgrades of their
// cards. Multiple mutations between decisions require one invalidation.
struct PileWrites {
    unsigned pending = 1;
    void touch() { pending = 1; }
    unsigned takeWrites() { const unsigned result = pending; pending = 0; return result; }
};

template<class Battle> unsigned takeEntityWrites(Battle &b) {
    return (b.cards.hand.takeWrites() << 1) | (b.monsters.arr.takeWrites() << 11) | (b.potions.takeWrites() << 16) |
           (b.cards.drawPile.takeWrites() << 22) | (b.cards.discardPile.takeWrites() << 23) |
           (b.cards.exhaustPile.takeWrites() << 24);
}
constexpr unsigned zoneSlots = (1023u << 1) | (31u << 11) | (31u << 16) | (7u << 22);
} // namespace training_battle
