// Pending effects are the only live Action objects. Each search branch owns
// its ring, including any captures and storage for unusually long chains.
#pragma once

namespace sts {
template<int capacity>
class OrderedEffects {
  static constexpr int initial = capacity < 12 ? capacity : 12;
  struct Slot { alignas(Action) unsigned char bytes[sizeof(Action)]; };
  Slot local[initial];
  Slot *overflow = nullptr;
  int bound = initial;
  int first = 0;

  Slot *slots() { return overflow ? overflow : local; }
  const Slot *slots() const { return overflow ? overflow : local; }
  int index(int offset) const {
    const int i = first + offset;
    return i < bound ? i : i - bound;
  }
protected:
  Action &at(int offset) {
    return *reinterpret_cast<Action *>(slots()[index(offset)].bytes);
  }
  const Action &at(int offset) const {
    return *reinterpret_cast<const Action *>(slots()[index(offset)].bytes);
  }
  void grow() {
    Slot *larger = new Slot[bound * 2];
    assert(larger);
    for (int i = 0; i < size; ++i) {
      new (larger[i].bytes) Action(std::move(at(i)));
      at(i).~Action();
    }
    delete[] overflow;
    overflow = larger;
    bound *= 2;
    first = 0;
  }
  void retire() {
    at(0).~Action();
    first = index(1);
    --size;
  }

public:
  int size = 0;
  OrderedEffects() = default;
  OrderedEffects(const OrderedEffects &src) : OrderedEffects() {
    for (int i = 0; i < src.size; ++i) pushBack(src.at(i));
  }
  OrderedEffects &operator=(const OrderedEffects &src) {
    if (this != &src) {
      // Reserve and copy before replacing the old branch, including on failure.
      OrderedEffects copy(src);
      clear();
      if (copy.overflow) {
        overflow = copy.overflow;
        bound = copy.bound;
        size = copy.size;
        copy.overflow = nullptr;
        copy.size = 0;
      } else {
        for (int i = 0; i < copy.size; ++i) pushBack(std::move(copy.at(i)));
      }
    }
    return *this;
  }
  ~OrderedEffects() { clear(); }
  bool isEmpty() const { return size == 0; }
  int getCapacity() const { return bound; }
  const Action &pendingAt(int i) const {
    assert(i >= 0 && i < size);
    return at(i);
  }
  void pushBack(Action a) {
    if (size == bound) grow();
    new (slots()[index(size)].bytes) Action(std::move(a));
    ++size;
  }
  void pushFront(Action a) {
    if (size == bound) grow();
    first = first ? first - 1 : bound - 1;
    new (slots()[first].bytes) Action(std::move(a));
    ++size;
  }
  void clear() {
    while (size) retire();
    delete[] overflow;
    overflow = nullptr;
    bound = initial;
    first = 0;
  }
  void clearOnCombatVictory() {
    int kept = 0;
    for (int i = 0; i < size; ++i) {
      Action &a = at(i);
      if (!a.clearOnCombatVictory) {
        if (kept != i) at(kept) = std::move(a);
        ++kept;
      }
    }
    for (int i = kept; i < size; ++i) at(i).~Action();
    size = kept;
  }
  ActionFunction popFront() {
    assert(size);
    ActionFunction effect(std::move(at(0).actFunc));
    retire();
    return effect;
  }

};
} // namespace sts
