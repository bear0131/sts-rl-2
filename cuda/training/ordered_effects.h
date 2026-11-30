// Pending effects are the only live Action objects. Each search branch owns
// its ring, including any captures and storage for unusually long chains.
#pragma once

namespace sts {
template<int capacity, class Entry = Action>
class OrderedEffects {
  static constexpr int initial = capacity < 12 ? capacity : 12;
  struct Slot { alignas(Entry) unsigned char bytes[sizeof(Entry)]; };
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
  Entry &at(int offset) {
    return *reinterpret_cast<Entry *>(slots()[index(offset)].bytes);
  }
  const Entry &at(int offset) const {
    return *reinterpret_cast<const Entry *>(slots()[index(offset)].bytes);
  }
  void grow() {
    Slot *larger = new Slot[bound * 2];
    assert(larger);
    for (int i = 0; i < size; ++i) {
      new (larger[i].bytes) Entry(std::move(at(i)));
      at(i).~Entry();
    }
    delete[] overflow;
    overflow = larger;
    bound *= 2;
    first = 0;
  }
  void retire() {
    at(0).~Entry();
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
  const Entry &pendingAt(int i) const {
    assert(i >= 0 && i < size);
    return at(i);
  }
  void pushBack(Entry a) {
    if (size == bound) grow();
    new (slots()[index(size)].bytes) Entry(std::move(a));
    ++size;
  }
  void pushFront(Entry a) {
    if (size == bound) grow();
    first = first ? first - 1 : bound - 1;
    new (slots()[first].bytes) Entry(std::move(a));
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
      Entry &a = at(i);
      if (!a.clearOnCombatVictory) {
        if (kept != i) at(kept) = std::move(a);
        ++kept;
      }
    }
    for (int i = kept; i < size; ++i) at(i).~Entry();
    size = kept;
  }
  Entry takeFront() {
    assert(size);
    Entry effect(std::move(at(0)));
    retire();
    return effect;
  }
  ActionFunction popFront() { return std::move(takeFront().actFunc); }

};
} // namespace sts
