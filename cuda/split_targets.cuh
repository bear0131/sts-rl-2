#pragma once

// Lower ten bits carry the existing hand selection. The following four carry
// the selected card/potion group + 1. The mode bit persists across transitions.
namespace split_target {
constexpr int mode = 1 << 15;
constexpr int hand_mask = (1 << 10) - 1;
constexpr unsigned select_source = 7u << 29;
inline int pending(int prefix) { return ((prefix >> 10) & 15) - 1; }
inline int source(int group) { return group < 10 ? 1 + group : 16 + group - 10; }

// Project one legal native choice. Equal projected source IDs are deduplicated
// before any random draw. A selected enemy always executes the original bits.
inline int project(int id, int prefix, unsigned &bits) {
    if (!(prefix & mode)) return id;
    const int chosen = pending(prefix);
    if (id < 1 || id > 90) return chosen < 0 ? id : -1;
    const int group = (id - 1) / 6, target = (id - 1) % 6;
    if (chosen >= 0) return group == chosen && target < 5 ? 1 + target : -1;
    if (target < 5) bits = select_source | unsigned(group);
    return 6 * (group + 1);
}
}
