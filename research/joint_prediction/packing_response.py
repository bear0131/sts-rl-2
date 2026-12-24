"""Offline sensitivity of direct enemy-HP estimates to inference packing.

Use a trusted raw joint checkpoint, complete game panels, and the deployed
CUDA model. Never train on these rows. Keep all valid single-enemy states
at 200+ HP in the batch and split changed/unchanged targets after scoring.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from health_response import TRUNK_PRECISIONS, precision
from prediction_panel import digest, load, read_raw, select, unpack_panel


MODES = ("fp32", "bf16", *TRUNK_PRECISIONS)


def orders(n, size, within_seed, shuffles):
    """Yield indices into a panel, preserving the final partial batch."""
    if n <= 0 or size <= 0 or not shuffles:
        raise ValueError("Empty panel, zero batch size or no shuffles")
    index = np.arange(n)
    within = np.random.default_rng(within_seed)
    local = [within.permutation(index[i:i + size]) for i in range(0, n, size)]
    yield "base", index
    yield "repeat", index.copy()
    yield "within", np.concatenate(local)
    for i, rng in enumerate(shuffles, 1):
        yield f"shuffle{i}", rng.permutation(n)


def restore(pred, order):
    """Re-pair predictions by original action row, rejecting partial results."""
    if (pred.ndim != 1 or not np.isfinite(pred).all() or order.shape != pred.shape
            or not np.issubdtype(order.dtype, np.integer)
            or not np.array_equal(np.sort(order), np.arange(len(pred)))):
        raise ValueError("Bad permutation or prediction")
    out = np.empty_like(pred)
    out[order] = pred
    return out


def summarize(base, shuffled, target):
    """Include both directions of answer changes, including wrong-to-wrong."""
    if (not len(base) or base.ndim != 1 or target.shape != base.shape
            or shuffled.ndim != 2 or not len(shuffled) or shuffled.shape[1:] != base.shape
            or not all(np.isfinite(a).all() for a in (base, shuffled, target))
            or not np.array_equal(target, np.rint(target))):
        raise ValueError("Expected paired estimates and integer labels")
    old, new = np.rint(base), np.rint(shuffled)
    ok, now = old == target, new == target
    flip = new != old
    mixed = np.any(now != ok, axis=0)
    error = np.abs(shuffled.astype(np.float64) - base)
    return dict(n=len(base), alternatives=len(shuffled),
                exact=float(ok.mean()), alternative_exact=float(now.mean()),
                flips=float(flip.mean()), lost=float((ok & ~now).mean()),
                gained=float((~ok & now).mean()), wrong_changed=float((flip & ~ok & ~now).mean()),
                mixed_correct=float(mixed.mean()), always_correct=float((ok & ~mixed).mean()),
                mae_between=float(error.mean()), p95_between=float(np.quantile(error, 0.95)),
                max_between=float(error.max()))


def eligible(panel, arm, names, n):
    c = names.index("sum_enemy_hp")
    e = [names.index(f"e{i}_hp") for i in range(5)]
    with np.load(panel, allow_pickle=False) as d:
        start, games = int(d["first_seed"]), int(d["games"])
        x, y, mask = (d[arm + "_" + k] for k in ("cur", "nxt", "mask"))
        g = d[arm + "_game_id"]
        if (games <= 0 or g.shape != (n,) or not np.issubdtype(g.dtype, np.integer)
                or np.any((g < 0) | (g >= games))
                or any(z.shape != (n, len(names)) for z in (x, y, mask))):
            raise ValueError("Invalid game IDs or labels")
        one = (x[:, e] > 0).sum(1) == 1
        rows = np.flatnonzero(one & (x[:, c] >= 200) & mask[:, c].astype(bool))
        if not len(rows) or not np.isfinite(y[rows, c]).all():
            raise ValueError("No eligible rows or invalid HP")
        return range(start, start + games), dict(row=rows, game_seed=start + g[rows].astype(np.int64),
                                                hp=x[rows, c], target=y[rows, c])


def run(checkpoint, panels, output, arm, modes, size):
    import torch
    from sts2.v2 import pred91_addon as pa

    if output.exists():
        raise FileExistsError(output)
    if not modes or len(set(modes)) != len(modes) or size < 1:
        raise ValueError("Expect unique modes and a positive batch size")
    device = torch.device("cuda")
    names = list(pa.TARGET_NAMES_91)
    c = names.index("sum_enemy_hp")
    model = load(read_raw(checkpoint), "raw", device)
    if not getattr(model, "return_pred91_pre_norm", False):
        raise ValueError("This probe requires the final pre-norm readout")
    seeds = [20261225, 20261226, 20261227]
    rngs = [np.random.default_rng(seed) for seed in seeds]
    parts, hashes, seen = [], [], set()
    for i, path in enumerate(panels):
        ds = unpack_panel(path, arm)
        ids, part = eligible(path, arm, names, ds["n_rows"])
        if seen.intersection(ids):
            raise ValueError("Overlapping game panels")
        seen.update(ids)
        hashes.append(digest(path))
        rows = part["row"]
        part["panel"] = np.full(len(rows), i)
        for key, order in orders(len(rows), size, 27711 + i, rngs):
            block = select(ds, rows[order])
            for mode in modes:
                with precision(model, mode) as mixed:
                    p = pa.predict_all_91_teacher(model, block, None, device,
                                                  use_bf16=mixed, batch_size=size)
                part[mode + "_" + key] = restore(p[:, c], order)
        parts.append(part)
        print(path.name, len(rows), flush=True)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    changed = d["target"] != d["hp"]
    results = {}
    for mode in modes:
        base = d[mode + "_base"]
        stats = dict(repeat_equal=bool(np.array_equal(base, d[mode + "_repeat"])))
        for label, mask in (("changed", changed), ("same", ~changed)):
            if not mask.any():
                continue
            def compare(keys):
                return summarize(base[mask], np.stack([d[mode + "_" + k][mask] for k in keys]),
                                 d["target"][mask])
            stats[label] = dict(within=compare(["within"]),
                                regrouped=compare([f"shuffle{i}" for i in range(1, len(seeds) + 1)]))
        results[mode] = stats
    metadata = dict(arm=arm, weights="raw", checkpoint=digest(checkpoint), panels=hashes,
                    batch_size=size, shuffle_seeds=seeds, results=results)
    with output.open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(metadata, allow_nan=False), **d)


if __name__ == "__main__":
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("panels", type=Path, nargs="+")
    parser.add_argument("--arm", choices=("ex", "cf"), required=True)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    with torch.inference_mode():
        run(args.checkpoint, args.panels, args.output, args.arm, args.modes, args.batch_size)
