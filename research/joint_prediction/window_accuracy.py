"""Contrast two consecutive equal-budget changes on the same held-out games.

Segments contain per-game [valid, old_hits, new_hits] from paired_accuracy
for both ex and cf. The denominator may differ between arms, never between
checkpoints. Each draw resamples games jointly across arms and windows.
This is a within-run change of pace, not an estimate from randomized runs.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def _valid_hash(s):
    return isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s)


def _validate(segment):
    start, end = segment["rounds"]
    if not (type(start) is int and type(end) is int and 0 <= start < end):
        raise ValueError("Invalid training rounds")
    h0, h1 = segment["model_sha"]
    if not (_valid_hash(h0) and _valid_hash(h1)):
        raise ValueError("Missing checkpoint hashes")
    if segment["model"] not in ("raw", "ema") or segment["precision"] != "fp32":
        raise ValueError("Expected raw or EMA with fixed FP32 readout")
    ids, hashes = set(), set()
    for panel in segment["panels"]:
        start_seed, n, digest = panel["first_seed"], panel["games"], panel["panel_sha"]
        if (type(start_seed) is not int or type(n) is not int or n < 1
                or not _valid_hash(digest) or digest in hashes):
            raise ValueError("Invalid or duplicated panel")
        seeds = range(start_seed, start_seed + n)
        if not ids.isdisjoint(seeds):
            raise ValueError("Overlapping game seeds")
        ids.update(seeds)
        hashes.add(digest)
    if not ids:
        raise ValueError("Missing games")
    ex, cf = segment["ex"], segment["cf"]
    if not ex or ex.keys() != cf.keys():
        raise ValueError("Mismatched arm labels")
    counts = {}
    for name in ex:
        data = np.asarray([ex[name], cf[name]])
        if (data.shape != (2, len(ids), 3) or data.dtype.kind not in "iu"
                or (data < 0).any() or (data[..., 1:] > data[..., :1]).any()):
            raise ValueError("Invalid hits or denominators")
        counts[name] = data.astype(np.int64)
    return counts


def contrast(early, late, *, draws=5000, seed=1225, allow_anchor_drift=False):
    """Report early and late changes and paired intervals for their difference."""
    a, b = _validate(early), _validate(late)
    r0, r1 = early["rounds"]
    r2, r3 = late["rounds"]
    if (r1 != r2 or r1 - r0 != r3 - r2 or early["model_sha"][1] != late["model_sha"][0]
            or early["panels"] != late["panels"] or early["model"] != late["model"]
            or a.keys() != b.keys()):
        raise ValueError("Expected adjacent equal-length windows on identical ordered panels")
    if type(draws) is not int or draws < 1:
        raise ValueError("Positive bootstrap draw count required")
    size = next(iter(a.values())).shape[1]
    w = np.random.default_rng(seed).multinomial(size, np.full(size, 1 / size), size=draws)
    result = {arm: {} for arm in ("ex", "cf", "combined")}
    for name, first in a.items():
        last = b[name]
        if not np.array_equal(first[..., 0], last[..., 0]):
            raise ValueError("Unpaired denominators")
        anchor = last[..., 1] - first[..., 2]
        if np.any(anchor) and not allow_anchor_drift:
            raise ValueError("Anchor counts changed between evaluations")
        raw = np.stack([first[..., 0], first[..., 1], first[..., 2],
                        last[..., 1], last[..., 2], np.abs(anchor)], axis=2)
        for arm, table in zip(result, (raw[0], raw[1], raw.sum(0))):
            n, h0, h1, h2, h3, drift = map(int, table.sum(0))
            active = int(np.count_nonzero(table[:, 0]))
            cell = result[arm][name] = dict(n=n, games=active, hits=[h0, h1, h2, h3],
                                            anchor_game_l1=drift)
            if not n:
                continue
            cell.update(early_pp=100*(h1-h0)/n, late_pp=100*(h3-h2)/n,
                        extra_pp=100*(h3-h2-h1+h0)/n)
            if active >= 2:
                by_game = (table[:, 4] - table[:, 3]) - (table[:, 2] - table[:, 1])
                den, num = (w @ np.stack([table[:, 0], by_game], axis=1)).T
                ok = den > 0
                cell["valid_draws"] = int(ok.sum())
                if ok.any():
                    cell["extra_ci95_pp"] = np.quantile(100*num[ok]/den[ok], [.025, .975]).tolist()
    return dict(rounds=[r0, r1, r3], model=early["model"], precision="fp32",
                model_sha=[*early["model_sha"], late["model_sha"][1]],
                panels=early["panels"], seed=seed, draws=draws, metrics=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("early", type=Path)
    parser.add_argument("late", type=Path)
    parser.add_argument("--allow-anchor-drift", action="store_true",
                        help="Use the matching FP32 anchor within each window, report L1 drift")
    args = parser.parse_args()
    info = contrast(json.loads(args.early.read_bytes()), json.loads(args.late.read_bytes()),
                    allow_anchor_drift=args.allow_anchor_drift)
    print(json.dumps(info, allow_nan=False))
