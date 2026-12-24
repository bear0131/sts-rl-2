"""Compare raw training parameters in a shared, sampled PCA and by full-tensor norms.

The initial model is shared. r*.npz holds fixed sampled coordinates in tensor
order. layout.json maps names to [shape, sample_count]. e*.npz holds exact
per-tensor sums computed at adjacent committed rounds. A time gap is never
treated as a single optimizer step.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


def selected(name, group):
    if group == "all":
        return True
    if group == "blocks":
        return name.startswith("blocks.")
    if group == "prediction":
        return name.startswith("pred91_head.")
    if group == "prediction_muon":
        return name == "pred91_head.res_fc13.weight"
    if group == "prediction_out":
        return name in ("pred91_head.weight", "pred91_head.res_fc2.weight")
    if group == "value":
        return name.startswith("value_head.")
    if group == "combat_policy":
        return name.startswith("combat_prior_head.")
    if group.startswith("block") and group[5:].isdigit():
        return name.startswith(f"blocks.{int(group[5:])}.")
    if group == "embedding":
        return "emb" in name
    raise ValueError(group)


def weights(layout, group):
    # Stratified sampling. The expectation of each squared norm equals the
    # original full-tensor squared norm, including tensors sampled completely.
    result = []
    for name, (shape, n) in layout.items():
        size = math.prod(shape)
        if not 0 < n <= size:
            raise ValueError("Bad sample size")
        value = math.sqrt(size / n) if selected(name, group) else 0
        result.extend([value]*n)
    return np.asarray(result, dtype=np.float64)


def common_pca(folders, start, group="all"):
    if len(folders) < 2:
        raise ValueError("Two or more runs required")
    layouts = [list(json.loads((d/"layout.json").read_text()).items()) for d in folders]
    if not all(x == layouts[0] for x in layouts):
        raise ValueError("Field order or sampling changed")
    scale = weights(dict(layouts[0]), group)
    mask = scale != 0
    if not mask.any():
        raise ValueError("No sampled lanes for this group")
    sets = [{int(p.stem[1:]) for p in d.glob("r[0-9]*.npz")} for d in folders]
    rounds = sorted(set.intersection(*sets))
    if len(rounds) < 3 or rounds[0] != start:
        raise ValueError("Missing origin or too few matched rounds")
    origin = None
    matrix = np.empty((len(folders), len(rounds), mask.sum()), dtype=np.float64)
    for j, folder in enumerate(folders):
        for i, r in enumerate(rounds):
            with np.load(folder/f"r{r}.npz", allow_pickle=False) as data:
                x = data["raw"]
                if int(data["r"]) != r or x.shape != mask.shape or not np.isfinite(x).all():
                    raise ValueError("Snapshot mismatch")
                if origin is None:
                    origin = x
                if i == 0 and not np.array_equal(x, origin):
                    raise ValueError("Starting models differ")
                matrix[j, i] = (x[mask].astype(np.float64) - origin[mask])*scale[mask]
    # The shared origin is included once per arm, with equal time weighting.
    v = matrix.reshape(-1, mask.sum())
    gram = v @ v.T
    per = len(rounds)
    norm = np.sqrt(gram.diagonal().clip(0)).reshape(len(folders), per)
    centered = gram - gram.mean(0) - gram.mean(1)[:, None] + gram.mean()
    eigen, axes = np.linalg.eigh(centered)
    eigen = eigen[::-1].clip(0)
    if not eigen.sum():
        raise ValueError("No changes to project")
    xy = axes[:, ::-1][:, :2] * np.sqrt(eigen[:2])
    xy -= xy[0].copy()
    # Choose stable signs. Neither run determines the optimal plane.
    xy[:, 0] *= 1 if xy[per-1, 0] >= 0 else -1
    xy[:, 1] *= 1 if xy[-1, 1] >= 0 else -1
    return dict(rounds=rounds, sampled=int(mask.sum()), group=group,
                xy=xy.reshape(len(folders), per, 2).tolist(), norm=norm.tolist(),
                explained=(eigen[:2]/eigen.sum()).tolist())


def exact_rows(folder: Path, start: int, group="all"):
    with np.load(folder/"geometry.npz", allow_pickle=False) as d:
        keys = d["names"].tolist()
        mask = np.array([selected(k, group) for k in keys])
        if not mask.any():
            raise ValueError("Empty group")
    rows = []
    last = None
    for path in sorted(folder.glob("e[0-9]*.npz"), key=lambda p: int(p.stem[1:])):
        with np.load(path, allow_pickle=False) as d:
            r = int(d["r"])
            previous = int(d["previous"])
            if not (start <= previous < r and r == int(path.stem[1:])):
                raise ValueError("Time index mismatch")
            def total(k):
                values = d[k]
                if values.shape != mask.shape or not np.isfinite(values).all():
                    raise ValueError("Bad geometry")
                return float(values[mask].sum())
            norm = math.sqrt(total("start2"))
            distance = math.sqrt(total("step2"))
            if previous == start and not math.isclose(norm, distance, abs_tol=1e-6):
                raise ValueError("First difference does not start at anchor")
            step = distance if r == previous+1 else None
            cosine = None
            if (last and previous == last["r"] and step and last["step"]):
                cosine = total("step_dot") / (step * last["step"])
                if abs(cosine) > 1.00001:
                    raise ValueError("Invalid angle")
                cosine = float(np.clip(cosine, -1, 1))
            last = dict(r=r, previous=previous, norm=norm, step=step, cosine=cosine)
            rows.append(last)
    return rows


def matched_summary(folders, start, group):
    rows = [{v["r"]: v for v in exact_rows(d, start, group)} for d in folders]
    matched = sorted(set.intersection(*(set(x) for x in rows)))
    if len(matched) < 3:
        raise ValueError("Insufficient common data")
    res = []
    for path in rows:
        steps = [path[r]["step"] for r in matched if all(x[r]["step"] is not None for x in rows)]
        cos = [path[r]["cosine"] for r in matched if all(x[r]["cosine"] is not None for x in rows)]
        res.append(dict(end=path[matched[-1]]["norm"], count=len(steps),
                        mean_step=float(np.mean(steps)) if steps else None,
                        cos_n=len(cos), mean_cos=float(np.mean(cos)) if cos else None))
    return dict(first=matched[0], last=matched[-1], group=group, arms=res)


def motion_parts(rows, start, first, last):
    """Compute path length and signed cross terms from exact squared norms.

    Use one chord from the common anchor to 'first'. All subsequent rows must be
    consecutive, real round steps. Forward projection and shrinkage of the
    distance to the anchor are distinct. Neither tests per-coordinate reversals.
    """
    seq = [row for row in rows if first <= row["r"] <= last]
    if not start < first < last or [r["r"] for r in seq] != list(range(first, last + 1)):
        raise ValueError("Need an unbroken overlapping interval after the anchor")
    if any(r["previous"] != r["r"] - 1 or r["step"] is None for r in seq[1:]):
        raise ValueError("Missing single-round step")
    lengths = [seq[0]["norm"]] + [r["step"] for r in seq[1:]]
    if not all(math.isfinite(v) and v >= 0 for v in lengths + [r["norm"] for r in seq]):
        raise ValueError("Invalid distance")
    back = inward = 0
    for a, b in zip(seq, seq[1:]):
        x, y, s = a["norm"], b["norm"], b["step"]
        tol = 2e-6 * max(x, y, s)
        if abs(x-y) > s+tol or s > x+y+tol:
            raise ValueError("Inconsistent step and displacement")
        back += int(y < x-tol)
        # 2 <theta_t - theta_0, d_t> from polarization, d_t is one round.
        inward += int(y*y-x*x-s*s < -tol*(x+y+s))
    distance = seq[-1]["norm"]
    total = math.fsum(lengths)
    squares = math.fsum(s*s for s in lengths)
    return dict(first=first, last=last, rounds=last-first, chord_rounds=first-start,
                path=total, net=distance, sum_squares=squares,
                twice_sum_pair_dots=distance*distance-squares,
                net_over_path=distance/total if total else None,
                closer_rounds=back, inward_rounds=inward)
