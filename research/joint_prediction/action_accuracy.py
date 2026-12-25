"""Exact predictions for an entire action, without counting correlated HP labels as votes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def count_actions(cur, nxt, mask, game_id, games, names, old, new):
    """Count actions once. All selected valid fields must be correct after rounding."""
    if (not isinstance(games, (int, np.integer)) or games < 1
            or len(set(names)) != len(names) or game_id.ndim != 1
            or cur.shape != (len(game_id), len(names))
            or not np.issubdtype(game_id.dtype, np.integer)
            or not np.isin(mask, (0, 1)).all()
            or any(v.shape != cur.shape for v in (nxt, mask, old, new))
            or (game_id < 0).any() or (game_id >= games).any()
            or not all(np.isfinite(x).all() for x in (cur, nxt, old, new))):
        raise ValueError("Invalid action or game layout")
    idx = {name: j for j, name in enumerate(names)}
    actual, before = np.rint(nxt), np.rint(cur)
    valid = mask.astype(bool)
    changed = valid & (actual != before)
    da, db = [np.abs(np.rint(x) - actual) for x in (old, new)]
    table = {}

    def count(key, rows, a, b):
        cols = (np.ones_like(a), a, b, ~a & b, a & ~b)
        table[key] = np.column_stack([
            np.bincount(game_id[rows & keep], minlength=games) for keep in cols])

    def subset(key, fields):
        of_interest = fields.any(axis=1)
        a = np.max(da, axis=1, where=fields, initial=0)
        b = np.max(db, axis=1, where=fields, initial=0)
        count(key, of_interest, a == 0, b == 0)

    subset("all_valid", valid)
    subset("changed", changed)
    slots = [idx[f"e{j}_hp"] for j in range(5)]
    t = idx["sum_enemy_hp"]
    enemy = slots + [t, idx["target_hp"]]
    only_hp = np.zeros_like(changed)
    only_hp[:, enemy] = changed[:, enemy]
    subset("enemy_hp_changed", only_hp)
    other = changed.copy()
    other[:, enemy] = False
    subset("other_changed", other)
    high = (before[:, slots] > 0).sum(1) == 1
    high &= (before[:, t] >= 200) & changed[:, t]
    count("high_single_hp_exact", high, da[:, t] == 0, db[:, t] == 0)
    count("high_single_hp_within_one", high, da[:, t] <= 1, db[:, t] <= 1)
    subset("high_single_all_changed", changed & high[:, None])
    subset("remaining_all_changed", changed & ~high[:, None])
    return table


def summarize(table, *, seed=1225, draws=5000):
    """Join actions by game across arms before resampling."""
    size = len(table["changed"])
    w = np.random.default_rng(seed).multinomial(size, np.full(size, 1/size), size=draws)
    out = {}
    for key, arr in table.items():
        n, a, b, fixed, broken = map(int, arr.sum(axis=0))
        active = int((arr[:, 0] > 0).sum())
        stat = out[key] = dict(n=n, games=active, hits=[a, b], fixed=fixed, broken=broken)
        if n:
            stat.update(accuracy_pct=[100*a/n, 100*b/n], diff_pp=100*(b-a)/n)
        if active > 1:
            den, d = (w @ np.stack([arr[:, 0], arr[:, 2]-arr[:, 1]], axis=1)).T
            ok = den > 0
            if ok.any():
                stat.update(ci95_pp=np.quantile(100*d[ok]/den[ok], [.025, .975]).tolist(),
                            valid_draws=int(ok.sum()))
    return out


def evaluate(paths, folder, modes=("bf", "fp32_float")):
    """Compare two already saved inference results of exactly the same original model."""
    if (len(modes) != 2 or modes[0] == modes[1]
            or not all(x.replace("_", "").isalnum() for x in modes)):
        raise ValueError("Expected two different precision identifiers")
    report = dict(modes=list(modes), panels=[])
    seeds, layout = set(), None
    by_arm = {"ex": [], "cf": []}
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        with np.load(path, allow_pickle=False) as ds:
            start, n = int(ds["first_seed"]), int(ds["games"])
            ids = range(start, start+n)
            if n < 1 or int(ds["truncations"]) or not seeds.isdisjoint(ids):
                raise ValueError("Empty, truncated or duplicated games")
            seeds.update(ids)
            report["panels"].append(dict(first_seed=start, games=n, panel_sha=digest))
            for arm, parts in by_arm.items():
                pair = []
                for mode in modes:
                    location = folder/f"{path.stem}_{arm}_raw_{mode}.npz"
                    with np.load(location, allow_pickle=False) as x:
                        columns = x["names"].tolist()
                        model_sha = str(x["model_sha"])
                        if (str(x["panel_sha"]) != digest or str(x["arm"]) != arm
                                or str(x["model"]) != "raw" or str(x["precision"]) != mode
                                or not model_sha or model_sha != report.setdefault("model_sha", model_sha)
                                or (layout is not None and layout != columns)):
                            raise ValueError("Predictions from different models or panels")
                        layout = columns
                        pair.append(x["pred"])
                data = [ds[arm+"_"+k] for k in ("cur", "nxt", "mask", "game_id")]
                parts.append(count_actions(*data, n, layout, *pair))
    if not seeds:
        raise ValueError("No games")
    tables = {arm: {k: np.concatenate([p[k] for p in items]) for k in items[0]}
              for arm, items in by_arm.items()}
    tables["combined"] = {k: v + tables["cf"][k] for k, v in tables["ex"].items()}
    report["metrics"] = {name: summarize(data) for name, data in tables.items()}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("panels", nargs="+", type=Path)
    parser.add_argument("--modes", nargs=2, default=["bf", "fp32_float"])
    args = parser.parse_args()
    print(json.dumps(evaluate(args.panels, args.folder, args.modes), allow_nan=False))
