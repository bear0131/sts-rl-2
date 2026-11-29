#pragma once
#include "training/student_tiles.h"
#include "training/student_admission.h"
namespace sts::train {
// The encoder owns a frame until it retires its FIFO range. The consumer
// holds the frame and all named battle pages through model execution and
// choice publication. Its work count stays sealed across teacher receipts.
// The six totals are the ragged model ABI; only matrix scratch is shared.
struct PackedStudent {
    int capacity, tokenCapacity;
    int *totals, *meta, *keys, *actionOwners, *queryMap, *blocks1, *blocks2;
    int *legal, *remaining, *identity, *prefixOwners, *tasks;
    long long *starts, *lengths, *symbols, *slots, *queries;
    bool *present;
    float *features, *selected, *scores;
    unsigned *masks;
};
struct PrefixVariant { int owner, destination, scope, misc[sts::Deck::MAX_SIZE]; };
struct VariantCache {
    PrefixVariant *current, *slots, *pending, *input;
    int *changed;
    int owners, perOwner;
};
} // namespace sts::train
