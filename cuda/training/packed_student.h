#pragma once
#include "training/student_tiles.h"
#include "training/student_admission.h"
namespace sts::train {
// Row and action indices belong to one device queue pass. Static prefix slots
// outlive that pass. The six totals match the deployed ragged model ABI.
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
