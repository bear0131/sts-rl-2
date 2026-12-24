"""Measure sign reversals and step-to-step swings on the exact same rows."""
from pathlib import Path
import argparse
import json

import numpy as np

from analyze_step_scan import FIELDS


def summarize(err):
    # Time major. Error is in game units. Exact hits elsewhere use round(pred)
    # vs round(target), so avoid counting half-integer ties using abs(err) here.
    if err.ndim != 2 or len(err) < 3 or not np.isfinite(err).all():
        raise ValueError("Bad errors")
    if err.shape[1] == 0:
        return {"n": 0}
    x = np.asarray(err,dtype=np.float64)
    bias = x.mean(1)
    steps = np.diff(x,axis=0)
    flips = (x[1:] * x[:-1] < 0)
    strong = flips & (np.abs(x[1:]) > .5) & (np.abs(x[:-1]) > .5)
    a,b = steps[:-1],steps[1:]
    norms = np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    cos = (a*b).sum(1) / np.maximum(1e-15,norms)
    # Separate a shared offset across the batch from changes specific to each row.
    energy = np.mean(steps**2)
    common = np.mean(steps.mean(1)**2)
    return dict(n=x.shape[1],n_updates=len(steps),bias=bias.tolist(),
                mae=np.abs(x).mean(1).tolist(),rms_update=float(energy**.5),
                common_energy_share=float(common/max(1e-15,energy)),
                mean_abs_bias_change=float(np.abs(np.diff(bias)).mean()),
                bias_flips=int((bias[1:]*bias[:-1] < 0).sum()),
                row_sign_flip_rate=float(flips.mean()),row_wrong_both_sides_rate=float(strong.mean()),
                mean_delta_cos=float(cos.mean()),n_negative_cos=int((cos<0).sum()),
                mean_abs_change=float(np.mean(np.abs(steps))),
                abs_error_median=float(np.median(np.abs(x))),
                mean_wobble=float(np.std(x,axis=0).mean()))


def read_panel(folder,scale,world_size=4):
    result = {side:[] for side in range(2)}
    ref = {side:[] for side in range(2)}
    for rank in range(world_size):
        for tick in range(17):
            with np.load(folder/f"panel_{scale}_{tick}_{rank}.npz",allow_pickle=False) as z:
                for side in range(2):
                    err=z[f"err{side}"]
                    if tick==0:
                        mask=z[f"mask{side}"]
                        if mask.shape!=err.shape or err.ndim!=2 or err.shape[1]!=len(FIELDS):
                            raise ValueError("Row mismatch")
                        ref[side].append(mask)
                        result[side].append([])
                    result[side][-1].append(err)
    out = {}
    for side in range(2):
        x=np.concatenate([np.stack(v) for v in result[side]],axis=1)
        m=np.concatenate(ref[side],axis=0)
        rec={}
        for j,name in enumerate(FIELDS):
            e=x[:,m[:,j],j]
            rec[name]={"all":summarize(e),"before_reuse":summarize(e[:8])}
        out[("executed","cf")[side]]=rec
    return out


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("output",type=Path)
    args=ap.parse_args()
    summary={str(k):read_panel(args.folder,k) for k in [100,50,25]}
    args.output.write_text(json.dumps(summary,indent=2,allow_nan=False))
    for k,arms in summary.items():
        for arm in arms:
            for field in ("high","high_static","block","hp"):
                m=arms[arm][field]["all"]
                if m["n"]==0:
                    continue
                print(k,arm,field,m["n"],m["bias_flips"],*[round(m[t],4) for t in
                      ("mean_abs_bias_change","row_sign_flip_rate","row_wrong_both_sides_rate",
                       "mean_delta_cos","common_energy_share","mean_wobble")])
