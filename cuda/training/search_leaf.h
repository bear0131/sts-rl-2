#pragma once
namespace sts::train {
// One owner at a time. The rule queue and student queue release/acquire this
// record together with the corresponding battle page.
struct SearchLeaf {
    unsigned long long rng[4];
    int depth, transitions, draws, forced, prefix;
    bool beginEffect, selectionScreen, turnPending;
    unsigned chosen;
    int outcome, page;
};
}
