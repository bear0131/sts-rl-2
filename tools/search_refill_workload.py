"""Dependency-preserving wave schedules from per-root branch lifetimes."""
from collections import Counter, defaultdict, deque
import numpy as np


def compare(roots, physical_slots):
    if not roots or physical_slots < 1:
        raise ValueError("positive capacity and a nonempty root capture are required")
    by_step, by_env = defaultdict(list), defaultdict(list)
    seen = set()
    for root in roots:
        step, env = root["step"], root["env"]
        if (step, env) in seen:
            raise ValueError("one environment can supply only one root per real step")
        seen.add((step, env))
        hist = np.asarray(root["hist"], dtype=np.int64)
        if not len(hist) or min(hist) < 0 or not hist.sum():
            raise ValueError("invalid branch lifetimes")
        live = np.cumsum(hist[:0:-1])[::-1]
        by_step[step].append(live)
        if len(live):
            by_env[env].append((step, live))
    barrier = []
    for _, group in sorted(by_step.items()):
        if len(group) > physical_slots:
            raise ValueError("cohort exceeds physical root limit")
        counts = np.zeros(max(map(len, group)), dtype=np.int64)
        for live in group:
            counts[:len(live)] += live
        barrier.extend(counts.tolist())
    cap = max(barrier, default=0)
    waiting = {env: deque(live for _, live in sorted(items, key=lambda x: x[0]))
               for env, items in by_env.items()}
    ready = deque(sorted(waiting))
    active, refill = {}, []
    peak_roots = 0
    while ready or active:
        used = sum(int(live[i]) for live, i in active.values())
        for _ in range(len(ready)):
            env = ready.popleft()
            live = waiting[env][0]
            if len(active) < physical_slots and live[0] <= cap - used:
                active[env] = waiting[env].popleft(), 0
                used += int(live[0])
            else:
                ready.append(env)
        if not active:
            raise AssertionError("root cannot enter empty pool")
        peak_roots = max(peak_roots, len(active))
        refill.append(used)
        for env, (live, i) in list(active.items()):
            if i + 1 < len(live):
                active[env] = live, i + 1
            else:
                del active[env]
                if waiting[env]:
                    ready.append(env)
    if sum(refill) != sum(barrier) or max(refill, default=0) > cap:
        raise AssertionError("refill changed work or peak row capacity")

    def summary(series):
        counts = Counter(next((n for n in (256, 2048, 8192, 32768) if v <= n), 131072)
                         for v in series)
        return dict(waves=len(series), rows=sum(series), peak=max(series, default=0),
                    wave_buckets=dict(counts))

    return dict(barrier=summary(barrier), refill=summary(refill), capacity=cap,
                physical_slots=physical_slots, peak_refill_roots=peak_roots)
