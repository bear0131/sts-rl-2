#pragma once
#include "training/resource_row.h"

namespace sts::train {
// The sampler owns these arrays for one frozen model. A room entry advances the
// owner's scope. Packet rows have immutable keys until all consumers finish.
struct ExitMemo {
    ExitRow *keys, *raw, *unique;
    float *values;
    int *scopes, *storedScopes, *winners;
    int *slots, *table, *representative, *position, *rawCount;
    unsigned long long *delivered;
    int capacity, slotsPerOwner;
};
}
