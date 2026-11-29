#pragma once

namespace sts::train {
struct ReadyPages {
    unsigned *words;
    int *tasks;
    int count;
};

struct RuleBatch {
    unsigned *count;
    int *tasks;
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
