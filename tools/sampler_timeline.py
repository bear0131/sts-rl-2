"""Measure CUDA activity within a marked sampler interval in an Nsight Systems SQLite export."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3


KERNEL_GROUPS = {
    "rules": {"packed_apply_dynamic", "packed_apply_selected", "packed_player_actions", "packed_turn_actions",
              "packed_resume_turns", "packed_route_decisions", "packed_settle_turns", "packed_finish_decisions",
              "packed_advance_decisions", "packed_resume_decisions"},
    "decision_and_inputs": {"training_decision", "training_policy_inputs", "training_plan_inputs",
                            "training_encode_tokens", "branch_live_decision", "branch_button_decision",
                            "branch_turn_decision", "branch_live_vectors", "branch_live_input_view"},
    "student": {"input_tokens", "qkv_project", "attend_bucket", "mix_feed", "final_head", "state_head",
                "action_head", "deck_global", "deck_subset", "deck_actions"},
    "sample_action": {"packed_select_dynamic", "packed_select_events"},
}


def union(spans):
    merged = []
    for start, end in sorted(spans):
        if end <= start:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(merged[-1][1], end)
        else:
            merged.append((start, end))
    return merged


def duration(spans):
    return sum(b - a for a, b in union(spans))


def intersection(left, right):
    left, right = union(left), union(right)
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def ranges(db, label):
    return db.execute("SELECT start, end FROM NVTX_EVENTS WHERE text = ? AND end > start", (label,)).fetchall()


def summarize(db, window, *, device=0, host_ranges=()):
    matches = ranges(db, window)
    if len(matches) != 1:
        raise ValueError(f"expected one completed NVTX range {window!r}, found {len(matches)}")
    start, end = matches[0]
    table_names = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    names = defaultdict(list)
    geometry = defaultdict(Counter)
    query = """SELECT k.start, k.end, s.value, blockX, blockY, blockZ, gridX, gridY, gridZ, registersPerThread
               FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
               WHERE deviceId = ? AND k.end > ? AND k.start < ?"""
    for begin, stop, name, *config in db.execute(query, (device, start, end)):
        span = max(start, begin), min(end, stop)
        names[name].append(span)
        geometry[name][tuple(config)] += span[1] - span[0]
    if not names:
        raise ValueError(f"no kernels on device {device} in {window!r}")
    for suffix in ("MEMCPY", "MEMCPY2", "MEMSET"):
        table = "CUPTI_ACTIVITY_KIND_" + suffix
        if table not in table_names:
            continue
        for a, b in db.execute(f"SELECT start, end FROM {table} WHERE deviceId=? AND end>? AND start<?",
                               (device, start, end)):
            names[suffix].append((max(a, start), min(b, end)))
    busy = union(s for spans in names.values() for s in spans)
    groups = {g: union(s for k in kernels for s in names.get(k, ())) for g, kernels in KERNEL_GROUPS.items()}
    primary = union(groups["rules"] + groups["decision_and_inputs"])
    occupied = duration(busy)
    host = {}
    for label in host_ranges:
        spans = [(max(a, start), min(b, end)) for a, b in ranges(db, label) if b > start and a < end]
        hidden = intersection(spans, busy)
        host[label] = {"calls": len(spans), "wall_ms": duration(spans) / 1e6,
                       "gpu_active_ms": hidden / 1e6, "gpu_idle_ms": (duration(spans) - hidden) / 1e6}
    kernels = {}
    for name, spans in names.items():
        kernels[name] = {"calls": len(spans), "union_ms": duration(spans) / 1e6}
        if name in set.union(*KERNEL_GROUPS.values()):
            kernels[name]["launches"] = [
                {"block": key[:3], "grid": key[3:6], "registers_per_thread": key[6], "sum_ms": ns / 1e6}
                for key, ns in geometry[name].most_common()
            ]
    return dict(window_ms=(end - start) / 1e6, gpu_active_ms=occupied / 1e6, gpu_idle_ms=(end - start - occupied) / 1e6,
                group_union_ms={k: duration(v) / 1e6 for k, v in groups.items()},
                rules_and_inputs_union_ms=duration(primary) / 1e6,
                rules_and_inputs_fraction_of_gpu_active=duration(primary) / occupied,
                rules_inputs_and_idle_fraction_of_window=(duration(primary) + end - start - occupied) / (end - start),
                host=host, kernels=kernels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("window")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--host-range", action="append", default=[])
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        print(json.dumps(summarize(db, args.window, device=args.device, host_ranges=args.host_range)))
