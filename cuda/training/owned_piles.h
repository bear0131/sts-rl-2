// All three battle zones own their cards in the same branch-local storage.
#pragma once
#ifndef __CUDACC_RTC__
#include <cassert>
#include <cstdint>
#include <iterator>
#include <new>
#include <vector>
#endif
namespace training_battle {
template <class Card> class CardPool {
public:
  static constexpr int capacity = 64;

private:
  alignas(Card) unsigned char slots_[capacity * sizeof(Card)];
  unsigned long long free_ = ~0ull;

public:
  CardPool() = default;
  CardPool(const CardPool &) = delete;
  CardPool &operator=(const CardPool &) = delete;
  bool full() const { return !free_; }
  Card &at(unsigned pos) {
    return *reinterpret_cast<Card *>(slots_ + pos * sizeof(Card));
  }
  const Card &at(unsigned pos) const {
    return *reinterpret_cast<const Card *>(slots_ + pos * sizeof(Card));
  }
  unsigned char acquire(const Card &value) {
    assert(free_);
#ifdef __CUDACC_RTC__
    const int slot = __ffsll(static_cast<long long>(free_)) - 1;
#else
    const int slot = __builtin_ctzll(free_);
#endif
    new (slots_ + slot * sizeof(Card)) Card(value);
    free_ &= ~(1ull << slot);
    return static_cast<unsigned char>(slot);
  }
  void release(unsigned char slot) {
    assert(slot < capacity && !(free_ & (1ull << slot)));
    at(slot).~Card();
    free_ |= 1ull << slot;
  }
};

template <class Card> class Pile {
  CardPool<Card> *pool_;
  unsigned char slots_[CardPool<Card>::capacity];
  std::vector<Card> *overflow_ = nullptr;
  int n_ = 0;
  void spill() {
    assert(!overflow_);
    auto *replacement = new std::vector<Card>();
    assert(replacement);
    replacement->reserve(n_ + 1);
    for (int i = 0; i < n_; ++i)
      replacement->push_back(pool_->at(slots_[i]));
    for (int i = 0; i < n_; ++i)
      pool_->release(slots_[i]);
    overflow_ = replacement;
  }
  void append_private(const Card &card) {
    if (!overflow_ && pool_->full())
      spill();
    if (overflow_)
      overflow_->push_back(card);
    else
      slots_[n_] = pool_->acquire(card);
    ++n_;
  }

public:
  explicit Pile(CardPool<Card> &pool) : pool_(&pool) {}
  Pile(const Pile &) = delete;
  Pile &operator=(const Pile &src) {
    if (this != &src) {
      // Zones in one CardManager may share a pool. Released slots belong only
      // to this zone.
      clear();
      for (const auto &card : src)
        append_private(card);
    }
    return *this;
  }
  ~Pile() { clear(); }
  size_t size() const { return size_t(n_); }
  bool empty() const { return !n_; }
  const Card &operator[](size_t i) const {
    assert(i < size());
    if (overflow_)
      return (*static_cast<const std::vector<Card> *>(overflow_))[i];
    return static_cast<const CardPool<Card> *>(pool_)->at(slots_[i]);
  }
  Card &operator[](size_t i) {
    assert(i < size());
    return overflow_ ? (*overflow_)[i] : pool_->at(slots_[i]);
  }
  const Card &back() const { return (*this)[size() - 1]; }
  Card &back() { return (*this)[size() - 1]; }
  template <class Zone, class Value> class Cursor {
    Zone *zone_;
    int i_;

  public:
#ifndef __CUDACC_RTC__
    using iterator_category = std::random_access_iterator_tag;
#endif
    using difference_type = ptrdiff_t;
    using value_type = Card;
    using pointer = Value *;
    using reference = Value &;
    Cursor(Zone *zone, int i) : zone_(zone), i_(i) {}
    reference operator*() const { return (*zone_)[i_]; }
    reference operator[](difference_type delta) const {
      return (*zone_)[i_ + delta];
    }
    pointer operator->() const { return &**this; }
    Cursor &operator++() {
      ++i_;
      return *this;
    }
    Cursor &operator--() {
      --i_;
      return *this;
    }
    Cursor operator++(int) {
      auto old = *this;
      ++*this;
      return old;
    }
    Cursor operator--(int) {
      auto old = *this;
      --*this;
      return old;
    }
    Cursor &operator+=(difference_type d) {
      i_ += int(d);
      return *this;
    }
    Cursor &operator-=(difference_type d) {
      i_ -= int(d);
      return *this;
    }
    Cursor operator+(difference_type d) const {
      return Cursor(zone_, i_ + int(d));
    }
    Cursor operator-(difference_type d) const {
      return Cursor(zone_, i_ - int(d));
    }
    friend Cursor operator+(difference_type d, Cursor c) { return c + d; }
    difference_type operator-(Cursor o) const { return i_ - o.i_; }
    bool operator==(Cursor o) const { return zone_ == o.zone_ && i_ == o.i_; }
    bool operator!=(Cursor o) const { return !(*this == o); }
    bool operator<(Cursor o) const { return i_ < o.i_; }
    bool operator>(Cursor o) const { return o < *this; }
    bool operator<=(Cursor o) const { return !(o < *this); }
    bool operator>=(Cursor o) const { return !(*this < o); }
  };
  using Mutable = Cursor<Pile, Card>;
  using Read = Cursor<const Pile, const Card>;
  Mutable begin() { return Mutable(this, 0); }
  Mutable end() { return Mutable(this, n_); }
  Read begin() const { return Read(this, 0); }
  Read end() const { return Read(this, n_); }
  void clear() {
    if (overflow_)
      delete overflow_;
    else
      for (int j = 0; j < n_; ++j)
        pool_->release(slots_[j]);
    n_ = 0;
    overflow_ = nullptr;
  }
  void resize(size_t n) {
    assert(n <= 2147483647u);
    if (n <= size()) {
      while (size() > n)
        pop_back();
    } else {

      while (size() < n)
        append_private(Card{});
    }
  }
  void push_back(const Card &c) {
    // Retain aliases into this zone across spill and heap growth.
    Card saved = c;
    append_private(saved);
  }
  void pop_back() {
    assert(n_ > 0);
    --n_;
    if (overflow_)
      overflow_->pop_back();
    else
      pool_->release(slots_[n_]);
  }
  Mutable insert(Mutable at, const Card &c) {
    const int j = int(at - begin());
    assert(j >= 0 && j <= n_);
    Card saved = c;
    if (!overflow_ && pool_->full())
      spill();
    if (overflow_)
      overflow_->insert(overflow_->begin() + j, saved);
    else {
      for (int k = n_; k > j; --k)
        slots_[k] = slots_[k - 1];
      slots_[j] = pool_->acquire(saved);
    }
    ++n_;
    return Mutable(this, j);
  }
  Mutable erase(Mutable at) {
    const int j = int(at - begin());
    assert(j >= 0 && j < n_);
    if (j + 1 == n_) {
      pop_back();
      return end();
    }

    if (overflow_)
      overflow_->erase(overflow_->begin() + j);
    else {
      pool_->release(slots_[j]);
      for (int k = j + 1; k < n_; ++k)
        slots_[k - 1] = slots_[k];
    }
    --n_;
    return Mutable(this, j);
  }
};
} // namespace training_battle
