"""Record raw parameter movement from explicit, trusted joint checkpoints.

The deployed rank-0 teacher contains both parameters and buffers. The ordered
floating names tracked in the checkpoint's shadow state define the parameter
list. Only the current (raw) weights enter the trajectory. No EMA is scored.
Single invocation for a supplied list of snapshots, without any training calls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def fixed_indices(key, size):
    count = min(size, max(96, round(size / 100)))
    seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little")
    return np.random.default_rng(seed).choice(size, count, replace=False)


def record(src, output):
    import torch

    def read(p):
        return torch.load(p, weights_only=False, map_location="cpu", mmap=True)

    def flatten(sd):
        return torch.cat([sd[k].float().reshape(-1) for k in keys])

    def total(x):
        return np.array([float(t.sum(dtype=torch.float64)) for t in x.split(sizes)])

    if len(src) < 2:
        raise ValueError("Provide an anchor followed by later rounds in increasing order")
    output.mkdir(exist_ok=False, parents=True)
    first = read(src[0])
    ref = first["teacher"]
    keys = [k for k in sorted(first["teacher_ema"]["shadow"]) if ref[k].is_floating_point()]
    sizes = [ref[k].numel() for k in keys]
    sample = [torch.from_numpy(fixed_indices(k, size)) for k, size in zip(keys, sizes)]
    layout = {k: [list(ref[k].shape), len(j)] for k, j in zip(keys, sample)}
    (output/"layout.json").write_text(json.dumps(layout), encoding="utf-8")
    np.savez(output/"geometry.npz", names=keys, sizes=sizes)
    origin = flatten(ref)
    last, previous, prior = origin, None, None
    for pos, path in enumerate(src):
        ck = first if pos == 0 else read(path)
        r = int(ck["round"])
        model = ck["teacher"]
        if sorted(ck["teacher_ema"]["shadow"]) != sorted(first["teacher_ema"]["shadow"]):
            raise ValueError("Parameter sets differ")
        if any(model[k].shape != ref[k].shape for k in keys):
            raise ValueError("Parameter shapes differ")
        if previous is not None and r <= previous:
            raise ValueError("Rounds must be strictly increasing")
        raw = torch.cat([model[k].reshape(-1).index_select(0, j).float()
                         for k, j in zip(keys, sample)])
        np.savez(output/f"r{r}.npz", raw=raw.numpy(), r=r)
        if previous is not None:
            x = flatten(model)
            change = x - last
            dot = total(change*prior) if prior is not None else np.zeros(len(keys))
            np.savez(output/f"e{r}.npz", previous=previous, r=r, step_dot=dot,
                     start2=total((x-origin).square()), step2=total(change.square()))
            last, prior = x, change
        previous = r


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    ap.add_argument("checkpoints", type=Path, nargs="+")
    args = ap.parse_args()
    record(args.checkpoints, args.output)
