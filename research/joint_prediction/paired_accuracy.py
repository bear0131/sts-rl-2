"""Compare absolute predictions on identical full games, with game-clustered intervals.

One panel NPZ contains first_seed, games, truncations and {ex,cf}_{cur,nxt,mask,
game_id}. Each model supplies one NPZ per panel/arm with pred [rows,fields],
names [fields], panel_sha, model_sha and arm. Name files <panel stem>_<arm>_
<model>_<precision>.npz. SHA-256 is over the original unmodified panel file.
Changed rows compare rounded current and next values under their validity mask.
The two model runs may explicitly name different inference precisions. Use
--same-weights to isolate inference and reject any model hash difference.
The default requires an exact rounded integer. With a tolerance the bound is
inclusive, applied after rounding to nearest (ties to even), or before rounding
the prediction with --raw-error. MAE and bias always use original predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def count_games(cur, nxt, mask, game_id, games, names, a, b, *, tolerance=0, raw_error=False):
    """Per-game sufficient statistics for paired micro accuracies and error."""
    if (not isinstance(games, (int, np.integer)) or games <= 0
            or cur.shape != (len(game_id), len(names)) or len(set(names)) != len(names)
            or any(t.shape != cur.shape for t in (a, b, nxt, mask))
            or game_id.ndim != 1 or not np.issubdtype(game_id.dtype, np.integer)
            or np.any((game_id < 0) | (game_id >= games))
            or not np.isin(mask, (0, 1)).all()
            or not all(np.isfinite(t).all() for t in (cur, nxt, a, b))):
        raise ValueError("Invalid paired data")
    mask = mask.astype(bool)
    c, y = np.rint(cur), np.rint(nxt)
    changed = mask & (c != y)
    same = mask & ~changed
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")

    def correct(p):
        estimate = p.astype(np.float64) if raw_error else np.rint(p)
        return np.abs(estimate - y) <= tolerance

    aa, bb = correct(a), correct(b)
    ae, be = a.astype(np.float64) - nxt, b.astype(np.float64) - nxt
    arrays = (aa, bb, aa & ~bb, bb & ~aa, np.abs(ae), np.abs(be), ae, be)
    out = {}

    def add(label, include, col=None):
        inds = tuple(np.nonzero(include))
        rows = inds[0]
        sel = inds if col is None else (rows, col)
        cols = [np.bincount(game_id[rows], minlength=games)]
        for v in arrays:
            cols.append(np.bincount(game_id[rows], weights=v[sel], minlength=games))
        out[label] = np.stack(cols, axis=1)

    add("all", mask)
    add("changed", changed)
    add("unchanged", same)
    for j, name in enumerate(names):
        add("all/" + name, mask[:, j], j)
        add("changed/" + name, changed[:, j], j)
        add("unchanged/" + name, same[:, j], j)
    idx = {k: i for i, k in enumerate(names)}
    df = (c[:, idx["p_dex"]] != 0) | (c[:, idx["p_frail"]] > 0)
    slot_ids = [idx[f"e{k}_hp"] for k in range(5)]
    alive = (c[:, slot_ids] > 0).sum(axis=1)
    j = idx["sum_enemy_hp"]
    high = (alive == 1) & (c[:, j] >= 200)
    for k, valid in [("all", mask), ("changed", changed), ("unchanged", same)]:
        add(k + "/block_dex_or_frail", valid[:, idx["p_block"]] & df, idx["p_block"])
        add(k + "/single", valid[:, j] & (alive == 1), j)
        out[k + "/enemy_slots"] = sum(out[k + "/" + names[cid]] for cid in slot_ids)
        add(k + "/single_ge200", valid[:, j] & high, j)
        add(k + "/single_lt200", valid[:, j] & (alive == 1) & ~high, j)
        add(k + "/multiple", valid[:, j] & (alive > 1), j)
    return out


def summarize(counts, draws=5000, seed=1225):
    """All intervals resample entire games, using the same draws on both sides."""
    if draws < 1:
        raise ValueError("At least one bootstrap draw required")
    g = len(counts["all"])
    weights = np.random.default_rng(seed).multinomial(g, np.full(g, 1 / g), size=draws)
    out = {}
    for label, arr in counts.items():
        n, hits_a, hits_b, broken, fixed, mae_a, mae_b, bias_a, bias_b = arr.sum(axis=0)
        ng = int((arr[:, 0] > 0).sum())
        stats = {"n": int(n), "games": ng}
        out[label] = stats
        if not n:
            continue
        stats.update(a=hits_a/n, b=hits_b/n, diff_pp=100*(hits_b-hits_a)/n,
                     fixed=int(fixed), broken=int(broken), mae_a=mae_a/n, mae_b=mae_b/n,
                     bias_a=bias_a/n, bias_b=bias_b/n)
        if ng >= 2:
            den, num = (weights @ np.stack([arr[:, 0], arr[:, 2]-arr[:, 1]], axis=1)).T
            ok = den > 0
            if ok.any():
                stats["ci95_pp"] = np.quantile(100*num[ok]/den[ok], [.025, .975]).tolist()
                stats["valid_draws"] = int(ok.sum())
    return out


def compare(paths, arm, old, new, model, precision, *, tolerance=0, raw_error=False,
            new_precision=None, same_weights=False):
    modes = (precision, precision if new_precision is None else new_precision)
    if not all(isinstance(mode, str) and mode and mode.replace("_", "").isalnum() for mode in modes):
        raise ValueError("Invalid inference precision")
    results, ids, panels, seeds = [], None, [], set()
    for p in paths:
        with p.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        with np.load(p, allow_pickle=False) as d:
            if int(d["truncations"]) != 0:
                raise ValueError("Truncated games")
            start, n = int(d["first_seed"]), int(d["games"])
            current = set(range(start, start+n))
            if n < 1 or seeds.intersection(current):
                raise ValueError("Overlapping or invalid panel")
            seeds.update(current)
            panels.append(dict(panel_sha=sha, first_seed=start, games=n))
            args = [d[f"{arm}_{s}"] for s in ("cur", "nxt", "mask", "game_id")]
        pair, hashes, layouts = [], [], []
        for folder, mode in zip((old, new), modes):
            path = folder / f"{p.stem}_{arm}_{model}_{mode}.npz"
            with np.load(path, allow_pickle=False) as pred:
                if (str(pred["panel_sha"]) != sha or str(pred["arm"]) != arm
                        or str(pred["model"]) != model or str(pred["precision"]) != mode):
                    raise ValueError(f"Unpaired predictions for {p}")
                hashes.append(str(pred["model_sha"]))
                layouts.append(pred["names"].tolist())
                pair.append(pred["pred"])
        if layouts[0] != layouts[1] or (ids is not None and ids != (hashes, layouts[0])):
            raise ValueError("Weights or field layout changed within a comparison")
        if same_weights and (not hashes[0] or hashes[0] != hashes[1]):
            raise ValueError("Expected identical model weights")
        ids = hashes, layouts[0]
        results.append(count_games(*args, n, layouts[0], *pair, tolerance=tolerance, raw_error=raw_error))
    if not results:
        raise ValueError("Missing panels")
    by_game = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
    return dict(arm=arm, model=model, precision=precision if modes[0] == modes[1] else None,
                inference_precisions=list(modes), model_sha=ids[0],
                panels=panels, tolerance=tolerance, raw_error=raw_error, metrics=summarize(by_game))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("panels", nargs="+", type=Path)
    ap.add_argument("--model", choices=["raw", "ema"], required=True)
    ap.add_argument("--precision", default="fp32")
    ap.add_argument("--new-precision", help="New checkpoint inference mode, defaults to --precision")
    ap.add_argument("--same-weights", action="store_true", help="Require equal checkpoint hashes")
    ap.add_argument("--arm", choices=["ex", "cf"], required=True)
    ap.add_argument("--tolerance", type=float, default=0, help="Inclusive error bound, in target units")
    ap.add_argument("--raw-error", action="store_true", help="Do not round the forecast before comparison")
    args = ap.parse_args()
    report = compare(args.panels, args.arm, args.old, args.new, args.model, args.precision,
                     tolerance=args.tolerance, raw_error=args.raw_error,
                     new_precision=args.new_precision, same_weights=args.same_weights)
    print(json.dumps(report, allow_nan=False))
