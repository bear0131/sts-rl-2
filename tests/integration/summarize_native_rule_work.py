"""Count rule work in a complete fixed-window trace, without measuring GPU time.

One little-endian u64 per [real step, physical owner, leaf, depth]. The low
word contains the selected native action. The high word is zero for unused
slots, otherwise it contains the validity bit, draw/RNG changes and the
logical loopCount delta (including steps charged by native fused rules).
"""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

TYPES = ("card", "potion", "single_select", "multi_select", "end_turn",
         "select_next", "select_stop", "select_source")
COLUMNS = ("buttons", "loops", "changed_rng", "drew_cards")


def root_work(records, student):
    high = records >> 32
    live = (high >> 31) != 0
    if np.any((records != 0) != live):
        raise ValueError("invalid rule record")
    # rollout_student_choose consumes a source-only button in place. It can
    # skip the rule stage only before another button, never at the depth cap.
    # Recover those policy steps from the independently fixed student tape.
    occupied = np.maximum.accumulate(live[:, ::-1], axis=1)[:, ::-1].copy()
    fused = occupied & ~live
    public = student.astype(np.int32) - 1
    if np.any(fused[:, 0]) or np.any(fused & ((public < 6) | (public > 90) | (public % 6 != 0))):
        raise ValueError("missing rule row is not an in-place student source selection")
    if np.any((student != 0) & ~occupied):
        raise ValueError("student tape extends past the last action")
    if np.any(live[1:, 0] & ~live[:-1, 0]):
        raise ValueError("missing leaf")
    low = records.astype(np.uint32)
    row, depth = np.nonzero(fused)
    group = public[row, depth] // 6 - 1
    next_action = low[row, depth + 1]
    expected_kind = (group >= 10).astype(np.uint32)
    expected_source = np.where(group < 10, group, group - 10)
    if np.any(next_action >> 29 != expected_kind) or np.any((next_action & 0xffff) != expected_source):
        raise ValueError("fused source and following simulator action disagree")
    low[fused] = (7 << 29) | (public[fused] // 6 - 1).astype(np.uint32)
    live = occupied
    kinds = low >> 29
    loops = (high & ((1 << 22) - 1)).astype(np.int64)
    changed = (high & (63 << 22)) != 0
    drawn = (high & (1 << 28)) != 0
    by_type = np.zeros((8, len(COLUMNS)), dtype=np.int64)
    for k in range(8):
        sel = live & (kinds == k)
        by_type[k] = [sel.sum(), loops[sel].sum(), changed[sel].sum(), drawn[sel].sum()]
    if by_type[[5, 7], 1:].any():
        raise ValueError("a policy-only choice changed the simulator")
    # A single-state prefix cache can merge two branches only while all
    # previous native buttons match. Ignore every hidden-state difference
    # to count an optimistic bound on duplicate rule calls. The second
    # bound stops sharing once any simulator RNG or draw count changes.
    bounds = np.zeros((2, 2), dtype=np.int64)
    path = np.zeros(len(records), dtype=np.int64)
    exposed = np.zeros(len(records), dtype=bool)
    for depth in range(records.shape[1]):
        rows = np.flatnonzero(live[:, depth])
        if not len(rows):
            break
        action = low[rows, depth]
        # The parent ids are ranks from the previous depth, bounded by
        # the number of leaves. Combining with a 32-bit button is exact.
        key = (path[rows].astype(np.uint64) << 32) | action.astype(np.uint64)
        _, child = np.unique(key, return_inverse=True)
        path[rows] = child
        moved = (kinds[rows, depth] != 5) & (kinds[rows, depth] != 7)
        exposed[rows] |= changed[rows, depth] | drawn[rows, depth]
        for target, usable in zip(bounds, (moved, moved & ~exposed[rows])):
            if not usable.any():
                continue
            ids, inverse = np.unique(child[usable], return_inverse=True)
            costs = loops[rows[usable], depth]
            cheapest = np.full(len(ids), np.iinfo(np.int64).max, dtype=np.int64)
            np.minimum.at(cheapest, inverse, costs)
            target += [int(usable.sum()) - len(ids), int(costs.sum() - cheapest.sum())]
    return int(live[:, 0].sum()), by_type, bounds


def summarize(path, actions, horizon, games, capacity, collection):
    by_type = np.zeros((8, len(COLUMNS)), dtype=np.int64)
    bounds = np.zeros((2, 2), dtype=np.int64)
    roots = leaves = choices = 0
    root_bytes = capacity * 200 * 8
    opener = gzip.open if path.suffix == ".gz" else open
    open_actions = gzip.open if actions.suffix == ".gz" else open
    with opener(path, "rb") as source, open_actions(actions, "rb") as student:
        for _ in range(horizon * games):
            raw = source.read(root_bytes)
            picks = student.read(capacity * 200)
            if len(raw) != root_bytes or len(picks) != capacity * 200:
                raise ValueError("truncated rule history")
            choices += int(np.count_nonzero(np.frombuffer(picks, dtype=np.uint8)))
            count, kinds, sharing = root_work(np.frombuffer(raw, dtype="<u8").reshape(capacity, 200),
                                              np.frombuffer(picks, dtype=np.uint8).reshape(capacity, 200))
            roots += count > 0
            leaves += count
            by_type += kinds
            bounds += sharing
        if source.read(1) or student.read(1):
            raise ValueError("unexpected rule history after last root")
    work = dict(search_roots=roots, search_leaves=leaves, search_decisions=choices,
                search_game_actions=int(by_type[:, 0].sum()),
                search_transitions=int(by_type[[0, 1, 2, 3, 4, 6], 0].sum()))
    if any(collection[k] != n for k, n in work.items()):
        raise ValueError(f"work differs from recorded collection: {work}")
    return dict(verified=work, per_action={name: dict(zip(COLUMNS, map(int, row))) for name, row in zip(TYPES, by_type)},
                optimistic_shared_prefix=dict(duplicate_transitions=int(bounds[0, 0]), duplicate_loops=int(bounds[0, 1])),
                until_rng_or_draw=dict(duplicate_transitions=int(bounds[1, 0]), duplicate_loops=int(bounds[1, 1])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("student_actions", type=Path)
    p.add_argument("schema", type=Path)
    p.add_argument("collection", type=Path)
    p.add_argument("--capacity", type=int, required=True, help="physical leaf stride passed to the recorder")
    args = p.parse_args()
    schema = json.loads(args.schema.read_bytes())
    print(json.dumps(summarize(args.trace, args.student_actions, schema["horizon"], len(schema["slots"]), args.capacity,
                               json.loads(args.collection.read_bytes())), indent=2))
