"""Replay both recorded full480 lanes of a rank under the calibrated MPS server."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile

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

    def put(self, event, timeout=None):
        from sts2.search.decision import search_filtered_choice
        from sts2.learning.objective import teacher_logits
        import torch

        kind, ident, value = event
        if kind == "error":
            raise RuntimeError(value)
        if kind == "closed":
            self.closed = True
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


def side(a):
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
        audit = Audit(stream, old, replies, a.side, scale)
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
    a = p.parse_args()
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
