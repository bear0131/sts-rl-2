// Normal queued effects carry their rule function and its integer operands. Other
// closures preserve their exact capture types, including ownership, when the
// queue grows, copies or wraps.
#pragma once
namespace sts {
class BattleContext;
struct TrainingEffect {
  enum class Operation { copy, move, destroy, invoke };
  union Payload {
    int args[8];
    alignas(8) unsigned char local[32];
    void *heap;
    Payload() : args{} {}
  };
  using Handler = void (*)(Operation, Payload &, const Payload &,
                           BattleContext *);
  using Rule = void (*)(const int *, BattleContext &);
  Rule executeRule = nullptr;
  Handler handler = nullptr;
  Payload value;
  TrainingEffect() = default;
  TrainingEffect(decltype(nullptr)) {}
  template <Rule fn, class... Args>
  static TrainingEffect rule(Args... args) {
    static_assert(sizeof...(args) <= 8);
    TrainingEffect out;
    out.executeRule = fn;
    int data[sizeof...(args) + 1] = {int(args)..., 0};
    for (unsigned i = 0; i < sizeof...(args); ++i)
      out.value.args[i] = data[i];
    return out;
  }
  template <class F>
  static constexpr bool small =
      sizeof(F) <= 32 && alignof(F) <= alignof(Payload) &&
      __is_nothrow_constructible(F, F &&);
  template <class F> static const F *get(const Payload &p) {
    if constexpr (small<F>)
      return reinterpret_cast<const F *>(p.local);
    else
      return static_cast<const F *>(p.heap);
  }
  template <class F> static void construct(Payload &p, const F &f) {
    if constexpr (small<F>)
      new (p.local) F(f);
    else {
      p.heap = new F(f);
      assert(p.heap);
    }
  }
  template <class F>
  static void operate(Operation op, Payload &out, const Payload &in,
                      BattleContext *battle) {
    if (op == Operation::copy)
      construct(out, *get<F>(in));
    else if (op == Operation::move) {
      if constexpr (small<F>) {
        auto *src = const_cast<F *>(get<F>(in));
        new (out.local) F(std::move(*src));
        src->~F();
      } else {
        out.heap = in.heap;
      }
    } else if (op == Operation::destroy) {
      if constexpr (small<F>)
        reinterpret_cast<F *>(out.local)->~F();
      else
        delete static_cast<F *>(out.heap);
    } else
      (*get<F>(in))(*battle);
  }
  template <class F> TrainingEffect(F f) {
    construct(value, f);
    handler = &operate<F>;
  }
  template <class F> const F *target() const {
    return handler == &operate<F> ? get<F>(value) : nullptr;
  }
  TrainingEffect(const TrainingEffect &other) { *this = other; }
  TrainingEffect(TrainingEffect &&other) { *this = std::move(other); }
  TrainingEffect &operator=(const TrainingEffect &other) {
    if (this != &other) {
      clear();
      if (other.handler) {
        other.handler(Operation::copy, value, other.value, nullptr);
        handler = other.handler;
      } else
        for (int j = 0; j < 8; ++j)
          value.args[j] = other.value.args[j];
      executeRule = other.executeRule;
    }
    return *this;
  }
  TrainingEffect &operator=(TrainingEffect &&other) {
    if (this != &other) {
      clear();
      if (other.handler) {
        other.handler(Operation::move, value, other.value, nullptr);
        handler = other.handler;
        other.handler = nullptr;
        new (&other.value) Payload();
      } else {
        for (int i = 0; i < 8; ++i) value.args[i] = other.value.args[i];
      }
      executeRule = other.executeRule;
      other.executeRule = nullptr;
    }
    return *this;
  }
  void clear() {
    if (handler) {
      handler(Operation::destroy, value, value, nullptr);
      new (&value) Payload();
    }
    handler = nullptr;
    executeRule = nullptr;
  }
  TrainingEffect &operator=(decltype(nullptr)) {
    clear();
    return *this;
  }
  explicit operator bool() const { return executeRule || handler; }
  void operator()(BattleContext &battle) const {
    if (executeRule)
      executeRule(value.args, battle);
    else {
      assert(handler);
      handler(Operation::invoke, const_cast<Payload &>(value), value, &battle);
    }
  }
  ~TrainingEffect() { clear(); }
};
} // namespace sts
