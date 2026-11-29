"""Count student batches on an archived native action tape, assuming zero time for non-student services."""
import argparse
from collections import deque
from pathlib import Path
import json

import numpy as np


def schedule(lengths, pages, rows):
    steps, games, stride = lengths.shape
    if rows < 1 or pages < stride:
        raise ValueError("the schedule needs a positive model capacity and space for at least one root")
    # One packet takes a FIFO snapshot. Its own output can only join the next
    # packet. Oracle lengths simulate completions; selection never uses them.
    pending = deque((0, g) for g in range(games))
    active = {}
    ready = deque()
    packets = []
    while pending or ready:
        while pending and len(active) < pages // stride:
            step, game = pending.popleft()
            root = lengths[step, game]
            active_leaves = np.flatnonzero(root)
            if len(active_leaves):
                active[game] = [step, len(active_leaves)]
                ready.extend((game, int(root[j])) for j in active_leaves)
            elif step + 1 < steps:
                pending.append((step + 1, game))
        count = min(rows, len(ready))
        if not count:
            assert not active and not pending
            break
        packets.append(count)
        for _ in range(count):
            game, left = ready.popleft()
            if left > 1:
                ready.append((game, left - 1))
            else:
                entry = active[game]
                entry[1] -= 1
                if not entry[1]:
                    step, _ = active.pop(game)
                    if step + 1 < steps:
                        pending.append((step + 1, game))
    assert sum(packets) == lengths.sum() and not active
    return {
        "packet_rows": rows,
        "waves": len(packets),
        "full": packets.count(rows),
        "mean_rows": sum(packets) / len(packets) if packets else 0,
        "small_lt_32": sum(n < 32 for n in packets),
    }


def analyze(path, steps, games, stride, pages, packet_rows):
    depth = 200
    data = np.memmap(path, mode="r", dtype="u1")
    if data.size != steps * games * stride * depth:
        raise ValueError("action tape size differs from its logical dimensions")
    lens = np.count_nonzero(data.reshape(steps, games, stride, depth), axis=-1)
    return {
        "student_rows": int(lens.sum()),
        "roots_with_student": int(np.any(lens, axis=-1).sum()),
        "max_chain": int(lens.max(axis=-1).sum(axis=0).max()),
        "max_leaf": int(lens.max()),
        "physical_pages": pages,
        "root_reserved_pages": stride,
        "schedules": [schedule(lens, pages, rows) for rows in packet_rows],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tape", type=Path)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--games", type=int, default=128)
    parser.add_argument("--stride", type=int, default=1024)
    parser.add_argument("--pages", type=int, default=32768)
    parser.add_argument("--packet-rows", type=int, nargs="+", default=[512, 1024, 2048, 16384])
    args = parser.parse_args()
    print(json.dumps(analyze(args.tape, args.steps, args.games, args.stride, args.pages, args.packet_rows), indent=2))
