#pragma once
#include "game/Deck.h"
#include "training/room_result.h"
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
    int outcome, page;
};
struct BattlePages {
    unsigned long long *freeHeads, *newHeads;
    int *freeNext;
    int count, shards;
};
struct SearchQueues {
    unsigned long long *rules, *student;
    int *ruleNext, *studentNext;
    int shards;
    BattlePages pages;
};
struct RealReceipt {
    int button, started, moved, otherWork;
    unsigned bits;
    unsigned long long nextOrdinal;
    float value, logp;
};
struct CombatStep {
    RealReceipt action;
    int leaves, firstMoves, buttons, moves, draws, forced, cuts, losses;
    int outcome, whileFirstOpen, published;
};
struct CombatWindow {
    int games, limit, anchorCount;
    int *position, *arrivals, *initialPending;
    unsigned long long *open, *retire;
    int *openNext, *retireNext;
    CombatStep *steps;
    float *behavior;
    int *visits;
};
struct RealWork {
    unsigned long long *head;
    int *next;
    RealReceipt *rows;
    unsigned long long *boundaryWords;
    int *boundaryHeaders;
    CombatWindow window;
    RoomFlow rooms;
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
