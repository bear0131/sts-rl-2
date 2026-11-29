#pragma once
#include "game/Deck.h"
namespace sts::train {
constexpr int studentSlots = 121, studentButtons = 198;
struct StudentRow {
    int owner, task, prefix, remaining;
    int positions[studentSlots], legal[studentButtons];
    unsigned bits[studentButtons];
    int misc[sts::Deck::MAX_SIZE], changed;
};
// One owner at a time. The rule queue and student queue release/acquire this
// record together with the corresponding battle page.
struct SearchLeaf {
    unsigned long long rng[4];
    int depth, transitions, draws, forced, prefix, stage;
    unsigned chosen;
    int outcome;
};
struct SearchQueues {
    unsigned long long *rules, *student;
    int *ruleNext, *studentNext;
    int shards;
};
struct RealReceipt {
    int button, started, moved, otherWork;
    unsigned bits;
    unsigned long long nextOrdinal;
    float value, logp;
};
struct RealWork {
    unsigned long long *head;
    int *next;
    RealReceipt *rows;
    unsigned long long *boundaryWords;
    int *boundaryHeaders;
};
struct ScoreWork {
    unsigned long long *exitHeads, *rootHead;
    int *exitNext, *rootNext, *received, *publicOrder, *visits, *published;
    float *values, *means;
    unsigned long long *policyHead, *cutHead;
    int *policyNext, *cutNext;
    float *behavior;
};
} // namespace sts::train
