"""Replay both recorded full480 lanes of a rank under the calibrated MPS server."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np


def compare(a, b):
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("reply fields differ")
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif a is None:
        if b is not None:
            raise ValueError("unexpected reply")
    else:
        a, b = np.asarray(a), np.asarray(b)
        if a.dtype != b.dtype or a.shape != b.shape:
            raise ValueError("reply geometry differs")
        if a.dtype.kind == "f":
            np.testing.assert_allclose(a, b, rtol=3e-5, atol=3e-6)
        else:
            np.testing.assert_array_equal(a, b)


class Audit:
    def __init__(self, tape, expected, replies, side, scale):
        self.tape, self.expected, self.replies, self.side = (
            tape,
            expected,
            replies,
            side,
        )
        self.scale = scale
        self.pending = {}
        self.kinds = {}
        self.roots = self.upper = 0
        self.closed = False
        self.budgets = Counter()
        self.started = None
        self.elapsed = None
        self.pool_counts = {}

    def batch(self):
        group = pickle.load(self.tape)
        for raw in group:
            kind, _, ident = pickle.loads(raw)
            if kind in ("upper", "upper_reference"):
                self.kinds[ident] = kind
        return group

    def dependencies(self, kind, payload):
        if kind == "load":
            return set(payload[0])
        if kind in ("step", "submit", "drop"):
            return set(payload)
        return set(self.pending) if kind == "close" else set()

    def submitted(self, rows):
        for slot, row in rows.items():
            if slot in self.pending:
                raise RuntimeError("fixed root has not drained")
            self.pending[slot] = int(row["nonce"])
            self.budgets[int(row["budget"])] += 1

    def put(self, event, timeout=None):
        from sts2.search.decision import search_filtered_choice
        from sts2.learning.objective import teacher_logits
        import torch

        kind, ident, value = event
        if kind == "error":
            raise RuntimeError(value)
        if kind == "ready":
            self.started = time.perf_counter()
        if kind == "closed":
            self.closed = True
            self.elapsed = time.perf_counter() - self.started
            pool = value["pool"]
            self.pool_counts = dict(pool["counts"], logical_rows=pool["real_neural_rows"],
                                    shared_rows=pool["graph"]["shared_policy_rows"], frames=pool["model_calls"])
        if kind == "reply" and ident in self.kinds:
            name, index, answer = pickle.load(self.replies)
            if (name, index) != (self.kinds.pop(ident), ident):
                raise ValueError("reply order changed")
            compare(answer, value)
            self.upper += 1
        if kind == "roots":
            for slot, result in value.items():
                nonce = self.pending.pop(slot)
                ref = self.expected.pop((slot * 2 + self.side, nonce))
                compare(ref, {k: result[k] for k in ref})

                def outcomes(row):
                    pri, q, n = row["root_logits"], row["values"], row["visits"]
                    choice = search_filtered_choice(
                        pri, q, n, nonce, value_tolerance=0.05
                    )
                    p = torch.from_numpy(pri).reshape(1, -1)
                    target = teacher_logits(
                        p,
                        torch.tensor(q, dtype=torch.float32).reshape_as(p),
                        torch.ones_like(p, dtype=torch.bool),
                        torch.tensor([n[0]]),
                        self.scale,
                    )
                    return choice, target.numpy()

                compare(outcomes(ref), outcomes(result))
                self.roots += 1


class WindowAudit(Audit):
    """Record a bounded GPU trace window while checking the same golden replies."""
    def __init__(self, *args, window):
        super().__init__(*args)
        self.first, self.count = window
        self.groups = 0
        self.gpu_us = Counter()

    def batch(self):
        import torch

        if self.groups == self.first:
            torch.cuda.synchronize()
            self.profile = torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            self.profile.start()
        if self.groups == self.first + self.count:
            torch.cuda.synchronize()
            self.profile.stop()
            for event in self.profile.events():
                if event.device_type == torch.autograd.DeviceType.CUDA:
                    self.gpu_us[event.name] += event.device_time_total
            del self.profile
            if not self.gpu_us:
                raise RuntimeError("no device events in the recorded window")
        self.groups += 1
        return super().batch()


@contextmanager
def repeat_branch_attention(enabled):
    """Repeat the deterministic QKV and attention writes inside the captured chain step."""
    if not enabled:
        yield
        return
    from unittest.mock import patch
    from sts2.search.combo_model import GraphScorer
    from sts2.search.step_pipeline import StepPipeline

    launch = GraphScorer.launch
    execute_step = StepPipeline.execute_step

    def repeat(scorer, name, *args, **kwargs):
        if name.startswith(("qkv", "attention")):
            launch(scorer, name, *args, **kwargs)
        return launch(scorer, name, *args, **kwargs)

    def step(pipeline):
        with patch.object(GraphScorer, "launch", repeat):
            return execute_step(pipeline)

    with patch.object(StepPipeline, "execute_step", step):
        yield


def side(a):
    if a.reference_runtime:
        runtime = a.reference_runtime.resolve()
        if not (runtime / "sts2/search/worker.py").is_file():
            raise ValueError("the reference runtime must contain the archived sts2 search worker")
        sys.path[:0] = [str(runtime), str(runtime / "build")]
    from sts2.search.worker import run_worker
    from sts2.checkpoint import load_rank

    folder = a.materials / "fixed"
    refs = json.loads(
        (
            Path(__file__).resolve().parents[1] / "tests/round501/replay-inputs.json"
        ).read_text()
    )[a.rank]
    for name in [
        f"side{a.side}.pkl",
        f"best-repo-v1-fixed-{a.side}.roots",
        "answers.pkl",
    ]:
        with (folder / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != refs["fixed/" + name]:
                raise ValueError(name)
    os.environ["STS_FULL480_ARTIFACT_DIR"] = str(a.kernels.resolve())
    os.environ["STS_FULL480_RUN_DIR"] = str(a.registry / "worker")
    scale = load_rank(a.source, a.rank)["model"]["deck_search_config"]["target_std"]
    with (
        (folder / f"side{a.side}.pkl").open("rb") as stream,
        (folder / "answers.pkl").open("rb") as replies,
    ):
        cfg = pickle.load(stream)
        # Before physical and environment slots were separated, each tape reserved its lane capacity.
        cfg.setdefault("search_slots", cfg["capacity"])
        cfg.update(
            parent_cuda=False,
            parent_pid=os.getpid(),
            frame=16384,
            policy_path=str(a.source.resolve()),
            split_id=a.side,
            registry=str(a.registry),
        )
        with (folder / f"best-repo-v1-fixed-{a.side}.roots").open("rb") as f:
            old = pickle.load(f)
        args = stream, old, replies, a.side, scale
        profile = a.profile_window and a.side == a.profile_side
        audit = WindowAudit(*args, window=a.profile_window) if profile else Audit(*args)
        with repeat_branch_attention(a.repeat_attention):
            run_worker(None, audit, cfg, replay=audit)
        if (
            not audit.closed
            or stream.read(1)
            or audit.expected
            or audit.pending
            or audit.kinds
        ):
            raise ValueError("incomplete fixed tape")
        if a.side == 0 and replies.read(1):
            raise ValueError("unconsumed upper replies")
        if a.report:
            report = dict(rank=a.rank, side=a.side, roots=audit.roots, replies=audit.upper,
                          repeat_branch_attention=a.repeat_attention,
                          ready_monotonic=audit.started, closed_monotonic=audit.started + audit.elapsed,
                          ready_to_closed_seconds=audit.elapsed, budgets=audit.budgets, search=audit.pool_counts)
            if profile:
                if not audit.gpu_us:
                    raise ValueError("tape ended before the requested profiling window")
                report.update(profile_window=a.profile_window, kernel_microseconds=audit.gpu_us)
            a.report.mkdir(exist_ok=True, parents=True)
            (a.report / f"rank{a.rank}-side{a.side}.json").write_text(json.dumps(report), encoding="utf-8")
        print(
            json.dumps(
                dict(rank=a.rank, side=a.side, roots=audit.roots, replies=audit.upper)
            ),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["source", "kernels", "materials"]:
        p.add_argument(k, type=Path)
    p.add_argument("--rank", required=True, type=int, choices=range(4))
    p.add_argument("--side", type=int, choices=[0, 1])
    p.add_argument("--registry", type=Path)
    p.add_argument("--report", type=Path, help="write one timing and workload report per rank and lane")
    p.add_argument("--reference-runtime", type=Path,
                   help="use the policy and search implementation that produced the golden tape")
    p.add_argument("--profile-window", type=int, nargs=2, metavar=("FIRST", "COUNT"))
    p.add_argument("--profile-side", default=0, type=int, choices=[0, 1])
    p.add_argument("--repeat-attention", action="store_true",
                   help="measure extra branch QKV and attention work on exactly the recorded paths")
    a = p.parse_args()
    if a.profile_window and (not a.report or a.profile_window[0] < 0 or a.profile_window[1] < 1):
        p.error("profiling requires --report, a nonnegative first group and a positive group count")
    if a.side is not None:
        side(a)
        return
    with tempfile.TemporaryDirectory() as scratch:
        workers = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tools.fixed_search",
                    *sys.argv[1:],
                    "--side",
                    str(i),
                    "--registry",
                    scratch,
                ]
            )
            for i in range(2)
        ]
        try:
            if any(w.wait(timeout=720) for w in workers):
                raise RuntimeError("a replay lane failed")
        finally:
            for w in workers:
                if w.poll() is None:
                    w.terminate()
            for w in workers:
                w.wait()


if __name__ == "__main__":
    main()
