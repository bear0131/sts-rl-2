#pragma once

namespace sts::train {
// A pending descriptor table owns no mutable battle pages. Ordinary positive
// counts are the number of leaf tickets remaining after publication.
constexpr unsigned prepareWorlds = ~0u;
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
struct SearchQueues {
    ReadyPages rules, effects, normal, decisions;
    StudentReady student;
    int shards;
    BattlePages pages;
};
// Only one graph takes student rows. While the teacher owns a receipt, this
// graph may consume search work but must not collect into the receipt buffers.
struct SearchService {
    unsigned teacherOwnsReceipt, teacherFinished, independentRulesRunning;
    unsigned long long overlapPackets, overlapDecisions;
};
} // namespace sts::train
