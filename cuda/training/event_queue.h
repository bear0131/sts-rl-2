#pragma once
#include "training/ordered_effects.h"
namespace sts {
template<int capacity> class ActionQueue : public OrderedEffects<capacity> {
  using OrderedEffects<capacity>::at;
  using OrderedEffects<capacity>::retire;
public:
  void runFront(BattleContext &battle) {
    assert(this->size);
    // An effect can push to the front, clear or grow its own queue.
    auto &effect = at(0).actFunc;
    if (auto fn = effect.executeRule) {
      int args[8];
      for (int i = 0; i < 8; ++i) args[i] = effect.value.args[i];
      retire();
      fn(args, battle);
    } else {
      this->popFront()(battle);
    }
  }
};
} // namespace sts
