"""Paired, one-step ablation. Compare each candidate only with its own start."""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
from analyze_step_scan import losses, NAMES, FIELDS


def summarize(rows,scale):
    data=[r for r in rows if r.get('scale')==scale and r.get("epoch")==0 and r.get("i",8)<7]
    steps=[r for r in data if r["kind"]=="real"]
    if sorted(r["i"] for r in steps)!=list(range(7)):
        raise ValueError("Need all seven updates")
    values={}
    norms={}
    for r in data:
        if r["kind"]=="next":
            if r["j"]!=r["i"]+1 or r["i"] in values.setdefault(r["mask"],{}):
                raise ValueError("Invalid or duplicate paired observation")
            values[r["mask"]][r["i"]]=r
        if r["kind"]=="virtual":
            norms.setdefault(r["mask"],[]).append(r["grad_norm"])
    wanted={"all","unchanged","momentum","prediction","rl","no_policy","no_value","full_repeat"}
    if scale==1:
        wanted.update(("no_ex","no_cf"))
    if set(values)!=wanted or any(set(g)!=set(range(7)) for g in values.values()):
        raise ValueError("Missing paired masks")
    if set(norms)!=wanted-{"all","unchanged"} or any(len(g)!=7 for g in norms.values()):
        raise ValueError("Missing optimizer diagnostics")
    norms["all"]=[r["gn"] for r in steps]
    base=values["unchanged"]
    y0=np.stack([losses(base[i]) for i in range(7)])
    e0=np.array([base[i]["slice"] for i in range(7)])
    out={}
    for mask,g in values.items():
        loss=np.stack([losses(g[i]) for i in range(7)])
        e=np.array([g[i]["slice"] for i in range(7)])
        if not np.array_equal(e[:,:,:,0],e0[:,:,:,0]):
            raise ValueError("Different row counts")
        v=dict(grad_norm=norms.get(mask,[]),
               mean_loss_change=dict(zip(NAMES,(loss-y0).mean(0))),
               by_step_loss_change=(loss-y0).tolist())
        for j,side in enumerate(("ex","cf")):
            m={}
            for k,key in enumerate(FIELDS):
                count=e[:,j,k,0]
                if not np.all(count>0):
                    continue
                hp=(e[:,j,k,2]-e0[:,j,k,2])/count
                hits=(e[:,j,k,1]-e0[:,j,k,1])
                mae=(e[:,j,k,3]-e0[:,j,k,3])
                m[key]=dict(mean_abs_bias_change=np.abs(hp).mean(),bias_change=hp.tolist(),
                            accuracy_change_pp=float(hits.sum()/count.sum()*100),
                            mae_change=float(mae.sum()/count.sum()))
            v[side]=m
        out[mask]=v
    return dict(scale=scale, max_gradient_error=max(max(r["grad_identities_relative_error"]) for r in steps),
                max_repeat_direction_error=max(r["numerical_delta_error"] for r in steps),
                max_grad_norm=max(max(ns) for ns in norms.values()),masks=out)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path",type=Path)
    ap.add_argument("dest",type=Path)
    args=ap.parse_args()
    rows=[json.loads(r) for r in args.path.read_text().splitlines()]
    if rows[-1]["kind"]!="done":
        raise ValueError("Not complete")
    res=[summarize(rows,k) for k in rows[-1]["scales"]]
    args.dest.write_text(json.dumps(res,indent=2,allow_nan=False))
    for entry in res:
        print("scale gradient_error repeat_error max_g",entry["scale"],entry["max_gradient_error"],
              entry["max_repeat_direction_error"],entry["max_grad_norm"])
        for key,stats in entry["masks"].items():
            if key=="unchanged":
                continue
            loss=stats["mean_loss_change"]
            print(key,*[round(loss[k]*1e6,2) for k in ("policy","value","prediction","total")],
                  *[round(stats["ex"][f]["mean_abs_bias_change"],4) for f in ("high","high_static","block","hp")],
                  round(stats["ex"]["high"]["accuracy_change_pp"],3))


if __name__=="__main__":
    main()
