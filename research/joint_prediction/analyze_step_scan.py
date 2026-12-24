"""Raw optimizer-level trajectory, objective and fixed-panel checks."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

NAMES = ("policy", "value", "executed", "cf", "total", "prediction")
FIELDS = ("block", "dex_frail", "hp", "target", "sum", "high", "high_static")


def losses(row):
    a = row["loss"]
    if len(a) != 5 or abs(sum(a[:4])-a[-1]) > 2e-6 or not np.isfinite(a).all():
        raise ValueError("Objective mismatch")
    return np.array([*a, a[2]+a[3]])


def geometry(rows, group):
    keys = list(rows[0]["geometry"])
    if group == "head":
        keys = [k for k in keys if k in {"fc13", "out", "out_res", "pred_other"}]
    elif group == "blocks":
        keys = [k for k in keys if k.startswith("block_")]
    elif group != "all":
        keys = [group]
    m = np.array([[r["geometry"][k] for k in keys] for r in rows]).sum(1)
    step = np.sqrt(m[:, 0])
    net = np.sqrt(m[:, 2])
    if np.any(step <= 0) or not np.isfinite(m).all():
        raise ValueError("Invalid geometry")
    cosine = m[1:, 1] / (step[1:]*step[:-1])
    if np.any(np.abs(cosine) > 1.00001):
        raise ValueError("Not a cosine")
    pairs = np.sqrt(np.maximum(0, step[1:]**2 + step[:-1]**2 + 2*m[1:,1]))
    norm = step.sum()
    return dict(net=net[-1], length=norm, fraction=net[-1]/norm, first=step[0],
                avg_step=step.mean(), cosine=cosine.mean(), n_negative=int((cosine < 0).sum()),
                n_strong_negative=int((cosine < -.5).sum()),
                pair_retained=(pairs/(step[1:]+step[:-1])).mean(),
                mean_grad_dot=m[:, 3].mean(), n_uphill=int((m[:, 3]>0).sum()),
                step=step.tolist(), cumulative_net=net.tolist(), adjacent=cosine.tolist())


def compare_grid(grid, loss, eps):
    grid = np.asarray(grid)
    if len(set(grid)) != len(grid) or not {0., .5, 1., 2.} <= set(grid):
        raise ValueError("Bad scan grid")
    if loss.shape[1] != len(grid) or not np.all(np.isfinite(loss)):
        raise ValueError("Non-finite or misaligned grid")
    partial = loss[:,(grid > 0) & (grid < 1)].min(axis=1)
    zero = loss[:, grid == 0][:,0]
    full = loss[:, grid == 1][:,0]
    half = loss[:, grid == .5][:,0]
    double = loss[:, grid == 2.][:,0]
    better = full < zero - eps
    worse = full > zero + eps
    return dict(n=len(loss), tolerance=eps, improved=int(better.sum()), worsened=int(worse.sum()),
                strict=int(((partial < zero-eps) & worse).sum()),
                partial_beats_full=int((partial < full-eps).sum()),
                half_beats_full=int((half < full-eps).sum()),
                double_beats_full=int((double < full-eps).sum()),
                full_mean_delta=float(np.mean(full-zero)),
                mean_delta={str(a): float(x) for a,x in zip(grid,(loss-zero[:,None]).mean(axis=0))},
                full_deltas=(full-zero).tolist())

def scan_arm(rows, scale):
    data = [x for x in rows if x.get("scale") == scale and "i" in x]
    real = {(r["epoch"], r["i"]):r for r in data if r["kind"] == "real"}
    if sorted(real) != [(ep,j) for ep in range(2) for j in range(8)]:
        raise ValueError("16 optimizer updates required")
    ordered = [real[k] for k in sorted(real)]
    geometry_by_group = {k:geometry(ordered,k) for k in ["all", "head", "blocks", *ordered[0]["geometry"]]}
    curves = {}
    reconstruction = [x["relative_reconstruction_error"] for x in data if "relative_reconstruction_error" in x]
    for which in ("same","next"):
        cells = [x for x in data if x["kind"]==which and x["mask"]=="all"]
        grid = sorted({x["alpha"] for x in cells})
        chosen = sorted(real) if which=="same" else [(0,j) for j in range(7)]
        by_key = {(r["epoch"],r["i"],r["alpha"]):r for r in cells}
        if len(cells)!=len(by_key) or len(cells)!=len(chosen)*len(grid):
            raise ValueError("Replay observations missing or duplicated")
        for r in cells:
            if r["j"] != r["i"] + (which=="next") or (which=="next" and r["epoch"]):
                raise ValueError("Unseen group contaminated")
        a = np.stack([[losses(by_key[e,i,t]) for t in grid] for e,i in chosen])
        control = np.stack([losses(real[e,i+(which=="next")]) for e,i in chosen])
        match = grid.index(float(which=="next"))
        error = np.max(np.abs(a[:,match] - control),axis=0)
        curves[which] = {key:compare_grid(grid, a[:,:,k], float(max(1e-8, 3*error[k]))) for k,key in enumerate(NAMES)}
    return dict(scale=scale, geometry=geometry_by_group, curves=curves,
                grad_relative_error=reconstruction, reference=[r.get("control_check") for r in ordered])


def analyze(rows):
    if rows[-1]["kind"]!="done":
        raise ValueError("Partial scan")
    if sum(x["kind"]=="control" for x in rows) != 16:
        raise ValueError("No reference training run")
    return [scan_arm(rows,k) for k in rows[-1]["scales"]]


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", type=Path)
    args=ap.parse_args()
    doc=analyze([json.loads(l) for l in args.source.read_text().splitlines()])
    args.output.write_text(json.dumps(doc,indent=2,allow_nan=False))
    for item in doc:
        h=item["geometry"]["fc13"]
        print(item["scale"], h["first"], h["cosine"], h["fraction"])
