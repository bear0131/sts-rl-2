// Generated cards in an effect are an owned list, independent of the battle's
// draw and discard piles. Keep a small inline list on the GPU; vector grows
// normally for X-cost cards at any energy.
#pragma once
#include "combat/CardInstance.h"
namespace training_battle {
struct PendingCard { sts::CardInstance card; };
}
#ifdef __CUDACC_RTC__
namespace std {
template<> struct vector_capacity<training_battle::PendingCard> {
    static constexpr int value = 4;
};
}
#endif
namespace training_battle {
using PendingCards = std::vector<PendingCard>;
}
