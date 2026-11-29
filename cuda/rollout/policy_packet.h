#pragma once
#include "random.h"
namespace sts::rollout {
struct ReadyPolicy {
    U64 ordinal;
    int game;
    int model_row;
};
enum class Stage : U64 { WaitingPolicy, Scored, Sampling, Chosen, Applying, ObserveCombat, SettleCombat };
} // namespace sts::rollout
