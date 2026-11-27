"""Measure the search-wave work available for continuous refill on actual trajectories."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl

from benchmark_sampling_without_forward import run
from search_refill_workload import compare
from sts2.search.flex_stream import StreamingPool
from sts2.search.step_pipeline import StepPipeline
from sts2.search.token_search import TokenSearch


@triton.jit
def count_rows(LIVE, DISPATCH, CONTROL, SUMMARY, VISITS, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = (i < tl.load(DISPATCH)) & (tl.load(CONTROL + 2) != 0) & (tl.load(CONTROL + 3) == 0) & (tl.load(SUMMARY + 2) == 0)
    lane = tl.load(LIVE + i, valid, 0)
    previous = tl.load(VISITS + lane, valid, 0)
    tl.store(VISITS + lane, previous + 1, valid)


def capture(checkpoint, steps):
    roots, observed_rows = [], 0
    physical_slots = None
    environment = []
    tick = StepPipeline.tick
    apply = StepPipeline.apply_frame
    prepare = TokenSearch.prepare_roots
    release = StreamingPool.release_results

    def begin(search, slots, observation):
        nonlocal environment, physical_slots
        environment = list(map(int, slots))
        result = prepare(search, slots, observation)
        pool = search.pool
        physical_slots = pool.m
        if not hasattr(pool, "_trace_frames"):
            pool._trace_frames = torch.zeros(pool.n, dtype=torch.int32, device="cuda")
        pool._trace_step = int(search.steps)
        return result

    def frame(pipeline):
        w, p = pipeline.buffers, pipeline.pool
        count_rows[(triton.cdiv(pipeline.launch_rows, 256),)](
            w["live"], w["dispatch"], p.step_status, w["summary"], p._trace_frames, 256)
        return apply(pipeline)

    def track(pipeline, *, deferred=False, steps=1):
        nonlocal observed_rows
        before = pipeline.pool.step_last[6]
        done = tick(pipeline, deferred=deferred, steps=steps)
        def account():
            nonlocal observed_rows
            observed_rows += int(pipeline.pool.step_last[6] - before)
        if deferred:
            def finish():
                done()
                account()
            return finish
        account()

    def collect(pool, handles, output):
        visits = pool._trace_frames.view(pool.m, pool.budget_cap)
        indices = torch.tensor([h.slot for h in handles], device="cuda")
        saved = visits[indices].cpu().numpy()
        for h, row in zip(handles, saved, strict=True):
            budget = pool.bank[h.slot]["budget"]
            hist = np.bincount(row[:budget])
            roots.append(dict(env=environment[h.key], step=pool._trace_step, hist=hist.tolist()))
        visits.index_fill_(0, indices, 0)
        return release(pool, handles, output)

    with ExitStack() as stack:
        for cls, name, function in [(TokenSearch, "prepare_roots", begin),
                                    (StepPipeline, "apply_frame", frame),
                                    (StepPipeline, "tick", track),
                                    (StreamingPool, "release_results", collect)]:
            stack.enter_context(patch.object(cls, name, function))
        result = run(checkpoint, steps, "normal", [], [], 4, False)
    visits = sum(sum(i * n for i, n in enumerate(r["hist"])) for r in roots)
    if visits != observed_rows or len(roots) != result["work"]["search_roots"]:
        raise AssertionError((visits, observed_rows, len(roots), result["work"]["search_roots"]))
    if sum(sum(r["hist"]) for r in roots) != result["work"]["search_leaves"]:
        raise AssertionError("missing search leaves")
    return roots, result, physical_slots


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--steps", type=int, default=96)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    trajectories, reference, physical_slots = capture(torch.load(args.checkpoint, map_location="cpu", weights_only=False), args.steps)
    summary = compare(trajectories, physical_slots)
    with gzip.open(args.output, "wt", encoding="utf-8") as f:
        json.dump(dict(roots=trajectories, capture=reference, schedule=summary), f)
    print(json.dumps(summary), flush=True)
