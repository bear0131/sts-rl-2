#pragma once

namespace sts::train {
struct BattlePages {
    unsigned *freeWords, *unseeded;
    int count, games;
};
struct ReadyPages {
    unsigned *words;
    int *tasks;
    int count;
};

struct RuleBatch {
    unsigned *count;
    int *tasks;
};
struct RuleBatches {
    RuleBatch actions, effects, normal, decisions;
};

struct StudentCursor {
    unsigned long long head, tail;
};

// A battle page is owned by exactly one leaf until that leaf retires. Rules
// can publish any page concurrently. Only the student graph drains this FIFO.
struct StudentReady {
    ReadyPages pages;
    int *fifo;
    StudentCursor *cursor;
    unsigned ringMask;
};
} // namespace sts::train
