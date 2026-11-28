"""Join root readiness on the host to idle intervals across the sampler's CUDA streams."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3


def account(start, end, activity, marks):
    changes = [(start, 0, ""), (end, 0, "")]
    for a, b in activity:
        if a < end and b > start and a < b:
            changes.extend(((max(a, start), 1, ""), (min(b, end), -1, "")))
    for t, label in marks:
        if start <= t <= end:
            changes.append((t, 0, label))
    changes.sort(key=lambda item: item[0])
    previous = start
    streams = 0
    step = None
    prefix = issuing = independent = False
    waiting = {}
    seen = set()
    idle = Counter()
    weighted = Counter()
    steps = roots = peak_roots = peak_leaves = 0
    actions = action_step = exit_rows = exit_step = 0
    sizing = False
    actor_ids = set()
    useful = Counter()
    work_ms = Counter()
    counts = Counter()
    for when, change, label in changes:
        elapsed = when - previous
        if streams == 0 and elapsed:
            if actions:
                useful["confirmed_actions_pending"] += elapsed
                work_ms["confirmed_actions"] += actions * elapsed
            if exit_rows:
                phase = "inside_exit_value_call" if sizing else "all_exit_inputs_ready_before_call"
                useful[phase] += elapsed
                work_ms[phase] += exit_rows * elapsed
            if actions or exit_rows:
                useful["union"] += elapsed
            # The exit evaluator can enter its own dependencies after it accepts the batch.
            # Only count published tasks that a consumer has yet to take in this union.
            if (waiting and (prefix or independent)) or actions or (exit_rows and not sizing):
                useful["unclaimed_ready_work"] += elapsed
            if step is None:
                stage = "outside_root_admission"
            elif not waiting:
                stage = "submitting" if issuing else "no_root_plan_ready"
            elif not prefix:
                stage = (
                    "ready_before_independent_native_submission" if independent else "ready_before_prefix"
                )
            elif issuing:
                stage = "more_ready_during_submission"
            else:
                stage = "ready_before_submission"
            idle[stage] += elapsed
            weighted[stage] += elapsed * sum(waiting.values())
        previous = when
        streams += change
        if not label:
            continue
        if label.startswith("work_ready."):
            _, nr, kind, *args = label.split(".")
            nr = int(nr)
            if kind == "actions":
                if actions or int(args[0]) < 1:
                    raise ValueError("overlapping real action sets")
                action_step, actions = nr, int(args[0])
                counts["confirmed_actions"] += actions
                counts["max_pending_actions"] = max(counts["max_pending_actions"], actions)
                actor_ids.clear()
            elif kind == "take_action":
                slot = int(args[0])
                if nr != action_step or not actions or slot in actor_ids:
                    raise ValueError("invalid real action delivery")
                actor_ids.add(slot)
                actions -= 1
            elif kind == "exits":
                if exit_rows or int(args[0]) < 1:
                    raise ValueError("overlapping exit inputs")
                exit_step, exit_rows = nr, int(args[0])
                counts["completed_exit_rows"] += exit_rows
            elif kind == "take_exits":
                if nr != exit_step or not exit_rows or sizing:
                    raise ValueError("exit input is not ready")
                sizing = True
            elif kind == "valued":
                if nr != exit_step or not sizing:
                    raise ValueError("unexpected completed exit value")
                exit_rows = 0
                sizing = False
            else:
                raise ValueError("unknown work ready event")
            continue
        _, number, kind, *args = label.split(".")
        number = int(number)
        if kind == "open":
            if step is not None:
                raise ValueError("two overlapping root admission intervals")
            step = number
            prefix = issuing = independent = False
            seen.clear()
            steps += 1
        elif number != step:
            raise ValueError("root event outside its admission interval")
        elif kind == "prefix":
            prefix = True
        elif kind == "independent":
            independent = True
        elif kind == "ready":
            owner, budget = map(int, args)
            if owner in seen or budget < 1:
                raise ValueError("duplicate root or invalid search budget")
            seen.add(owner)
            waiting[owner] = budget
            roots += 1
            peak_roots = max(peak_roots, len(waiting))
            peak_leaves = max(peak_leaves, sum(waiting.values()))
        elif kind == "take":
            owner, count = map(int, args)
            if not (independent or prefix) or issuing or count < 1:
                raise ValueError("native submission before prerequisites")
            for i in range(owner, owner + count):
                if i not in waiting:
                    raise ValueError("root issued before its plan was ready")
                del waiting[i]
            issuing = True
        elif kind == "issued":
            if not issuing:
                raise ValueError("native submission was not started")
            issuing = False
        elif kind == "closed":
            if waiting or issuing:
                raise ValueError("unconsumed ready roots")
            step = None
        else:
            raise ValueError(f"unknown root event {kind}")
    if step is not None or streams or not roots or actions or exit_rows or sizing:
        raise ValueError("incomplete capture of CUDA activity or root submission")
    return dict(
        window_ms=(end - start) / 1e6,
        idle_ms=sum(idle.values()) / 1e6,
        steps=steps,
        roots=roots,
        idle_by_stage_ms={k: v / 1e6 for k, v in idle.items()},
        queued_leaf_budget_ms={k: v / 1e6 for k, v in weighted.items()},
        max_ready_roots=peak_roots,
        max_ready_leaf_budget=peak_leaves,
        published_work=dict(
            counts=counts,
            idle_ms={k: v / 1e6 for k, v in useful.items()},
            row_milliseconds={k: v / 1e6 for k, v in work_ms.items()},
        ),
    )


def timeline(path):
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        windows = db.execute(
            "SELECT start,end FROM NVTX_EVENTS WHERE text='sampler_steps_65_80' AND end>start"
        ).fetchall()
        if len(windows) != 1:
            raise ValueError("expected one measured sampling window")
        start, end = windows[0]
        marks = db.execute(
            "SELECT start,text FROM NVTX_EVENTS WHERE (text LIKE 'root_feed.%' OR text LIKE 'work_ready.%') "
            "AND start>=? AND start<? ORDER BY start,rowid",
            (start, end),
        ).fetchall()
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        activity = []
        recorded = {}
        for suffix in ("KERNEL", "MEMCPY", "MEMCPY2", "MEMSET"):
            table = f"CUPTI_ACTIVITY_KIND_{suffix}"
            if table in tables:
                rows = db.execute(
                    f"SELECT start,end FROM {table} WHERE deviceId=0 AND end>? AND start<?", (start, end)
                ).fetchall()
                activity.extend(rows)
                recorded[suffix] = len(rows)
        if not activity:
            raise ValueError("missing CUDA activity")
        return dict(account(start, end, activity, marks), activity_counts=recorded)


if __name__ == "__main__":
    import sys

    print(json.dumps(timeline(sys.argv[1]), indent=2))
