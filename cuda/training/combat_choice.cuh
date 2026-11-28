#pragma once
#include "split_targets.cuh"

namespace deck_chain {
inline bool select_source(unsigned bits, int& prefix) {
    if ((bits >> 29) == 7) {
        const unsigned group = bits & 0xffff;
        device_state::require(prefix == split_target::mode && group < 15);
        prefix |= int(group + 1) << 10;
        return true;
    }
    const sts::search::Action action(bits);
    if (action.getActionType() == sts::search::kSelectNext) {
        prefix |= 1 << action.getSourceIdx();
        return true;
    }
    return false;
}

inline sts::search::Action resolve_choice(sts::search::Action action, int prefix) {
    if (action.getActionType() == sts::search::kSelectStop)
        return sts::search::Action(sts::search::ActionType::MULTI_CARD_SELECT, prefix & split_target::hand_mask);
    return action;
}
}
