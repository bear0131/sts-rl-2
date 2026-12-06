"""Replay the R450 paired continuations and compute the critic target of the production dual-clock GAE."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
import sts_v2_native as C

from sts2.v2.wmt_stage2 import (
    TeacherPrefixBank,
    _map_max_len_np,
    _to_device_dict,
    compute_dual_clock_gae,
)
from stage2_return_modes import metadata, read_model, restore, root_key


@torch.inference_mode()
def replay_batch(model, root, samples, gae_args, device, bf16, collect_probs=False):
    n = len(samples)
    env = restore([root] * n)
    bank = TeacherPrefixBank(n, device)
    lengths = np.array([row["steps"] for row in samples])
    h = int(lengths.max())
    assert h < gae_args["horizon"]
    phases = np.full((h, n), C.PHASE_UPPER, np.int8)
    rewards = np.zeros((h, n), np.float32)
    values = np.zeros_like(rewards)
    probs = (
        np.zeros((h, n, model.value_head.n_bins), np.float32) if collect_probs else None
    )
    multi = np.zeros((h, n), bool)
    terminal = np.zeros_like(multi)
    trunc = np.zeros_like(multi)
    for t in range(h):
        ph, version, *_ = env.get_phases_and_versions()
        alive = t < lengths
        phases[t, alive] = ph[alive]
        actions = np.full(n, -1, np.int32)
        for slot in np.flatnonzero(alive):
            actions[slot] = samples[slot]["actions"][t]
        u, c, e = (
            np.flatnonzero(alive & (ph == p)).astype(np.int32)
            for p in (C.PHASE_UPPER, C.PHASE_COMBAT, C.PHASE_EXIT_ANCHOR)
        )
        bank.sync_slots(
            env, model, np.concatenate([e, c]), version, bf16, store_cpu=False
        )

        def tensorize(obs):
            return _to_device_dict(obs, device)

        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=bf16
        ):
            if len(u):
                obs = env.encode_upper_batch(u)
                multi[t, u] = obs["n_legal"] >= 2
                out = model.forward_upper(
                    tensorize(obs), map_max_len=_map_max_len_np(obs)
                )
                values[t, u] = out["value"].float().cpu().numpy()
                if collect_probs:
                    probs[t, u] = out["value_logits"].float().softmax(-1).cpu().numpy()
            if len(c):
                obs = env.encode_combat_batch(c)
                out = model.forward_combat_prior(bank.gather_teacher(c), tensorize(obs))
                values[t, c] = out["value"].float().cpu().numpy()
                if collect_probs:
                    probs[t, c] = out["value_logits"].float().softmax(-1).cpu().numpy()
            if len(e):
                obs = env.encode_exit_batch(e)
                v, logits = model.forward_exit(
                    bank.gather_teacher(e), tensorize(obs), return_logits=True
                )
                values[t, e] = v.float().cpu().numpy()
                if collect_probs:
                    probs[t, e] = logits.float().softmax(-1).cpu().numpy()
        rw, done, cut, *_ = env.step_all(actions, False)
        rewards[t] = rw
        terminal[t] = done != 0
        trunc[t] = cut != 0
        assert not trunc[t].any() and np.array_equal(terminal[t], t + 1 == lengths)
    final = {
        row["slot"]: row["result"] for row in env.inventory_rows() if row["terminal"]
    }
    verified = np.array([s["return_to_go"] for s in samples])
    assert np.allclose(
        rewards.sum(axis=0, dtype=np.float64), verified, atol=1e-8, rtol=0
    )
    assert [final[i] for i in range(n)] == [s["outcome"] for s in samples]
    return phases, rewards, values, multi, terminal, trunc, probs


def batch_targets(model, root, samples, gae_args, device, bf16):
    phases, rewards, values, multi, terminal, trunc, _ = replay_batch(
        model, root, samples, gae_args, device, bf16
    )
    n = len(samples)

    # The true terminal mask severs all later padding. No horizon or environment truncation here.
    def targets(r, v):
        return compute_dual_clock_gae(
            phases,
            r,
            v,
            np.zeros(n, np.float32),
            terminal,
            trunc,
            combat_lambda=gae_args["combat_lambda"],
            outer_lambda=gae_args["outer_lambda"],
            outer_value_lambda=gae_args["outer_value_lambda"],
            upper_multi_buf=multi,
            skip_trivial_upper_lambda=not gae_args["no_skip_trivial_upper_lambda"],
            next_phases=np.full(n, C.PHASE_UPPER, np.int8),
        )[0][0]

    target = targets(rewards, values)
    # Sensitivity to a +1 terminal reward, keeping every state value fixed.
    coeff = targets(terminal.astype(np.float32), np.zeros_like(values))
    assert np.allclose(
        targets(rewards + terminal, values) - target, coeff, atol=3e-6, rtol=0
    )
    assert np.all((coeff >= 0) & (coeff <= 1))
    return target, coeff, values[0]


def run(data, checkpoint, settings, device, batch_size, check_fp32):
    code_hash = hashlib.sha256(
        inspect.getsource(compute_dual_clock_gae).rstrip().encode()
    ).hexdigest()
    assert code_hash == settings["gae_source_sha256"]
    with checkpoint.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == data["checkpoint_sha256"]
    a = settings["args"] if "args" in settings else settings["settings"]
    assert a["gae_mode"] == "dual"
    model, number = read_model(checkpoint, device)
    assert number == data["model"]
    torch.set_num_threads(2)
    assert metadata(data["roots"]) == {
        k: x["prediction"]["digest"] for k, x in data["results"].items()
    }
    results = {}
    for root in data["roots"]:
        k = root_key(root)
        case = data["results"][k]
        samples = case["samples"]
        rows = []
        for i in range(0, len(samples), batch_size):
            batch = samples[i : i + batch_size]
            y, f, v = batch_targets(model, root, batch, a, device, True)
            if check_fp32:
                fp, f2, _ = batch_targets(model, root, batch, a, device, False)
                assert np.array_equal(f, f2)
            for j, trial in enumerate(batch):
                row = dict(
                    trial=trial["trial"],
                    outcome=trial["outcome"],
                    return_to_go=trial["return_to_go"],
                    steps=trial["steps"],
                    gae=float(y[j]),
                    terminal_coefficient=float(f[j]),
                )
                if check_fp32:
                    row["gae_fp32"] = float(fp[j])
                rows.append(row)
        pred = case["prediction"]
        edges = np.asarray(pred["edges"])
        centers = np.asarray(pred["centers"])
        p = np.asarray(pred["probs"])
        labels = np.asarray([r["gae"] for r in rows])
        wins = np.asarray([r["outcome"] == "won" for r in rows])
        returns = np.asarray([r["return_to_go"] for r in rows])
        assert np.all((labels >= edges[0]) & (labels <= edges[-1]))
        soft = (
            model.value_head.target_probs(
                torch.as_tensor(labels, dtype=torch.float32, device=device)
            )
            .cpu()
            .numpy()
            .astype(np.float64)
        )
        smooth = soft.mean(axis=0)

        def histogram(arr):
            return (np.histogram(arr, bins=edges)[0] / len(arr)).tolist()

        ref = float(np.median(returns[wins]))
        band = np.abs(centers - ref) <= 0.1
        groups = {}
        for mask, name in ((wins, "won"), (~wins, "lost")):
            cond = labels[mask]
            coeff = np.asarray([r["terminal_coefficient"] for r in rows])[mask]
            groups[name] = dict(
                n=int(mask.sum()),
                mean=float(cond.mean()),
                percentiles=np.percentile(cond, [0, 10, 50, 90, 100]).tolist(),
                coefficient_range=[float(coeff.min()), float(coeff.max())],
                hist=histogram(cond),
                smooth=soft[mask].mean(0).tolist(),
            )
        # Distribution overlap is 0 for disjoint labels, 1 for identical labels.
        overlap = float(
            np.minimum(groups["won"]["smooth"], groups["lost"]["smooth"]).sum()
        )
        results[k] = dict(
            seed=root["seed"],
            floor=root["floor"],
            hp=root["hp"],
            max_hp=root["max_hp"],
            critic_probs=p.tolist(),
            centers=centers.tolist(),
            edges=edges.tolist(),
            root_value_bf16=float(v[0]),
            monte_carlo_hist=histogram(returns),
            gae_hist=histogram(labels),
            gae_hl=smooth.tolist(),
            groups=groups,
            conditional_overlap=overlap,
            win_target=ref,
            near_win=dict(
                mc=float((abs(returns - ref) <= 0.1).mean()),
                gae_scalar=float((abs(labels - ref) <= 0.1).mean()),
                gae_hl=float(smooth[band].sum()),
                critic=float(p[band].sum()),
            ),
            trials=rows,
        )
    return dict(
        model=number,
        source_run=data["run"],
        checkpoint_sha256=data["checkpoint_sha256"],
        gae_source_sha256=code_hash,
        settings=a,
        batch_size=batch_size,
        values="R450 BF16 autocast, FP32 value head",
        results=results,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("trajectories", "checkpoint", "settings", "output"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--check-fp32", action="store_true")
    args = ap.parse_args()
    out = run(
        json.loads(args.trajectories.read_bytes()),
        args.checkpoint,
        json.loads(args.settings.read_bytes()),
        torch.device("cuda"),
        args.batch_size,
        args.check_fp32,
    )
    args.output.write_bytes(
        (json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n").encode()
    )
