// Single-transition benchmark on positions selected from an existing rule trace.
#include "device_std.h"
#include "combat/BattleContext.h"
#include "native/include/state_codec.h"
#include "training/ready_pages.h"
#include "training/search_leaf.h"
#include "split_targets.cuh"

using namespace sts;
using namespace sts::train;
using U64 = unsigned long long;

extern "C" __global__ void capture_rule_inputs(RuleBatch batch, BattleContext *states,
        const SearchLeaf *progress, const int *position, const int *keys, int n, int cap, int leaves,
        U64 *words, int *lengths, SearchLeaf *initial) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= *batch.count) return;
    const int task = batch.tasks[row];
    const auto &leaf = progress[task];
    const int key = (position[task / cap] * leaves + task) * 200 + leaf.depth;
    int lo = 0, hi = n;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo == n || keys[lo] != key) return;
    device_state::Archive<false> output{words + U64(lo) * 8192, 8192};
    output.field(states[leaf.page]);
    if (!output.portable || atomicCAS(lengths + lo, 0, output.at) != 0) asm("trap;");
    initial[lo] = leaf;
}

// Modes 1..4 omit card, end turn, potion or selection. Modes 5..7 omit
// matched counts of longest, shortest or randomly chosen transitions. Modes
// 8..10 omit cards plus turns, all rules, or as many cards as there are turns.
extern "C" __global__ void stage_rule_cases(const SearchLeaf *initial, SearchLeaf *progress,
        const unsigned *expected, const unsigned *masks, int mode, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto leaf = initial[i];
    if (leaf.chosen != expected[i]) asm("trap;");
    leaf.page = i;
    if (masks[i] & (1u << mode)) {
        leaf.chosen = split_target::select_source;
        leaf.prefix = split_target::mode;
    }
    progress[i] = leaf;
}

extern "C" __global__ void check_rule_successors(const U64 *initial, const int *initialLengths,
        const U64 *reference, const int *referenceHeaders, const U64 *observed, const int *headers,
        const unsigned *masks, int mode, int n) {
    const int i = blockIdx.x;
    if (i >= n) return;
    const bool skip = masks[i] & (1u << mode);
    const auto *want = (skip ? initial : reference) + U64(i) * 8192;
    const int len = skip ? initialLengths[i] : referenceHeaders[5*i];
    if (headers[5*i] != len) asm("trap;");
    for (int j = threadIdx.x; j < len; j += blockDim.x)
        if (observed[U64(i)*8192 + j] != want[j]) asm("trap;");
}
