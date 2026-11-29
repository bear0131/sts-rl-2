#pragma once
#include "training/student_frame.h"
namespace sts::train {
constexpr int studentGroups = 6;
constexpr int commonPrefix = 144;
constexpr int maxPrefix = 1 + sts::Deck::MAX_SIZE + 208 + 105;
struct StudentTile {
    int rows, width, prefix;
    bool changed;
};
constexpr StudentTile studentTiles[studentGroups] = {
    {256, 16, commonPrefix, false}, {256, 32, commonPrefix, false},
    {128, 64, commonPrefix, false}, {64, studentSlots, commonPrefix, false},
    {64, studentSlots, maxPrefix, false}, {4, studentSlots, maxPrefix, true}
};
struct StudentWork {
    int counts[3], sizes[studentGroups], offsets[studentGroups];
};
struct StudentTraffic {
    int sinceReceipt, issued;
    unsigned long long packets, decisions, prefetchedPackets, prefetchedRows;
};
}
