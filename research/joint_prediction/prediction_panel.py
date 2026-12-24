"""Produce held-out full-game panels or score a checkpoint on identical rows.

Requires the deployed joint research Python path, native simulator and input stats.
Only trusted training checkpoints may be loaded. This is an offline verifier.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def unpack_panel(path, arm):
    with np.load(path, allow_pickle=False) as data:
        if int(data["truncations"]):
            raise ValueError("Only complete games are comparable")
        obs = {k[len(arm)+2:]: data[k] for k in data if k.startswith(arm+"__")}
        prefixes = {k[6:]: data[k] for k in data if k.startswith("pref__")}
        act = data[f"{arm}_act_idx"]
        refs = data[f"{arm}_pref_idx"]
        if not obs or not prefixes or not len(act) or len(act) != len(refs):
            raise ValueError("Invalid action/prefix tables")
        if not all(len(x) == len(act) for x in obs.values()):
            raise ValueError("Mismatched observations")
        if refs.min() < 0 or any(refs.max() >= len(x) for x in prefixes.values()):
            raise ValueError("Invalid prefix reference")
        if np.any((act < 0) | (act >= obs["n_legal"])):
            raise ValueError("Invalid action reference")
        return dict(n_rows=len(act), prefixes=prefixes, obs=obs, pref_idx=refs, act_idx=act)


def select(ds, idx):
    unique, inv = np.unique(ds["pref_idx"][idx], return_inverse=True)
    return dict(n_rows=len(idx), pref_idx=inv, act_idx=ds["act_idx"][idx],
                prefixes={k: v[unique] for k, v in ds["prefixes"].items()},
                obs={k: v[idx] for k, v in ds["obs"].items()})


def pack_panel(ds):
    if ds["truncations"]:
        raise ValueError("Do not save truncated panels")
    out = {k: v for k, v in ds.items() if not isinstance(v, dict)}
    out.update({"pref__"+k: v for k, v in ds["exec_ds"]["prefixes"].items()})
    for arm, key in (("ex", "exec_ds"), ("cf", "cf_ds")):
        for k, value in ds[key]["prefixes"].items():
            if not np.array_equal(out["pref__"+k], value):
                raise ValueError("Prefix tables differ between arms")
        out.update({arm+"__"+k: v for k, v in ds[key]["obs"].items()})
        for k in ("pref_idx", "act_idx"):
            out[arm+"_"+k] = ds[key][k]
    return out


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_raw(path):
    """Support trusted compact checkpoints and locally copied committed rank 0."""
    import torch
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if "args" not in state:
        folder = path.parent.parent
        proof = json.loads((folder / "rolling_integrity.json").read_bytes())
        manifest = (folder / "launch_manifest.json").read_bytes()
        if (path.parent.name != "rank0" or state["round"] != proof["round"]
                or digest(path) != next(r["sha256"] for r in proof["ranks"] if r["rank"] == 0)
                or hashlib.sha256(manifest).hexdigest() != proof["context"]["launch_manifest.json"]):
            raise ValueError("Rolling checkpoint mismatch")
        opts = json.loads(manifest)["argv"]
        enc, head = "res_swiglu_ms_fres", "fp32_swiglu_res"
        if not {"--pred-sub-mode=joint_pred91", "--sparse-final", f"--pred91-enc-mode={enc}",
                f"--pred91-head-mode={head}"}.issubset(opts):
            raise ValueError("Unsupported rolling model layout")
        state["args"] = dict(pred91_enc_mode=enc, pred91_head_mode=head, sparse_final=True)
    return state


def load(ck, variant, device):
    from sts2.v2 import model, pred91_addon as pa
    args = ck["args"]
    m = pa.TeacherV2(model.ModelConfig(**ck["mcfg"]))
    m = pa.patch_teacher_pred91(m, args["pred91_enc_mode"], args["pred91_head_mode"],
                                 joint_mode=True, builtin_rms_nz=True)
    m.sparse_final = args["sparse_final"]
    m.load_state_dict(ck["teacher"] | (ck["teacher_ema"]["shadow"] if variant == "ema" else {}))
    for block in m.modules():
        if hasattr(block, "use_bf16_gemm"):
            block.use_bf16_gemm = False
    return m.to(device).eval()


def collect(ck, device, seed, games, threads):
    from sts2.v2 import pred91_addon as pa, wmt_stage2 as tr
    actor = load(ck, "raw", device)
    anneal = tr.IntermediateRewardAnnealer()
    if ck.get("annealer") is not None:
        anneal.load_state_dict(ck["annealer"])
    cfg = anneal.build_reward_config(
        tr.get_reward_preset(ck.get("reward_preset", "ad_ladder_v1")),
        public_event_memory=bool(actor.cfg.public_event_memory))
    ds = pa.collect_iid_dataset_91(actor, reward_config=cfg, first_seed=seed, games=games,
                                    device=device, use_bf16_rollout=False, policy_temperature=1.0,
                                    num_threads=threads, ascension=20)
    return pack_panel(ds)


def score(ck, ck_sha, panel, output, device, variant):
    from sts2.v2 import pred91_addon as pa
    m = load(ck, variant, device)
    panel_sha = digest(panel)
    for arm in ("ex", "cf"):
        ds = unpack_panel(panel, arm)
        pred = pa.predict_all_91_teacher(m, ds, None, device, use_bf16=False, batch_size=256)
        dest = output / f"{panel.stem}_{arm}_{variant}_fp32.npz"
        with dest.open("xb") as f:
            np.savez(f, pred=pred, names=np.array(pa.TARGET_NAMES_91), arm=arm, model=variant,
                     precision="fp32", model_sha=ck_sha, panel_sha=panel_sha)


if __name__ == "__main__":
    import torch
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", type=Path)
    ap.add_argument("output", type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--first-seed", type=int)
    group.add_argument("--panels", type=Path, nargs="+")
    ap.add_argument("--games", type=int, default=32)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    opts = ap.parse_args()
    torch.set_num_threads(opts.threads)
    torch.set_float32_matmul_precision("highest")
    dev = torch.device(opts.device)
    checkpoint = torch.load(opts.ckpt, weights_only=False, map_location="cpu")
    checksum = digest(opts.ckpt)
    if opts.first_seed is not None:
        entries = collect(checkpoint, dev, opts.first_seed, opts.games, opts.threads)
        with opts.output.open("xb") as fp:
            np.savez_compressed(fp, **entries, actor_sha=checksum)
    else:
        opts.output.mkdir(parents=True, exist_ok=True)
        for path in opts.panels:
            for variant in ("raw", "ema"):
                score(checkpoint, checksum, path, opts.output, dev, variant)
