"""Reweight frozen R450 histograms on the archived complete trajectories, at the original dual-clock stops."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch
import sts_v2_native as C

from stage2_gae_labels import replay_batch
from stage2_return_modes import metadata, read_model, root_key
from sts2.v2.wmt_stage2 import compute_dual_clock_gae


def shift_probs(p, centers, reward):
    """Move mass in raw return units, linearly interpolate adjacent centers, saturate endpoints."""
    if reward == 0:
        return p
    y = np.clip(centers + reward, centers[0], centers[-1])
    hi = np.clip(centers.searchsorted(y), 1, len(centers) - 1)
    lo = hi - 1
    w = (y - centers[lo]) / (centers[hi] - centers[lo])
    return np.bincount(lo, p * (1 - w), len(p)) + np.bincount(hi, p * w, len(p))


def root_mixture(phases, rewards, probs, multi, centers, terminal_label, settings):
    """Forward view for one complete trajectory. Stop weights follow the production critic."""
    combat_clock = phases[0] == C.PHASE_COMBAT
    remaining = 1.0
    reward = 0.0
    boot = np.zeros_like(centers)
    boundary = np.zeros_like(centers)
    raw_mean = 0.0
    for t, ph in enumerate(phases):
        if t > 0:
            prev = phases[t - 1]
            cut = combat_clock and (
                (prev == C.PHASE_EXIT_ANCHOR and ph == C.PHASE_UPPER)
                or (prev != C.PHASE_COMBAT and ph == C.PHASE_COMBAT)
            )
            if cut:
                weight = remaining
            elif combat_clock:
                weight = (
                    0.0
                    if ph == C.PHASE_EXIT_ANCHOR
                    else remaining * (1 - settings["combat_lambda"])
                )
            elif ph == C.PHASE_UPPER and (
                multi[t] or settings["no_skip_trivial_upper_lambda"]
            ):
                lam = settings["outer_value_lambda"]
                weight = remaining * (
                    1 - (settings["outer_lambda"] if lam is None else lam)
                )
            else:
                weight = 0.0
            if weight:
                p = probs[t].astype(np.float64)
                p /= p.sum()
                raw_mean += weight * (reward + p @ centers)
                component = weight * shift_probs(p, centers, reward)
                if cut:
                    boundary += component
                else:
                    boot += component
                remaining -= weight
            if cut:
                break
        reward += float(rewards[t])
    # Encode the observed terminal atom once with the same HL-Gauss kernel as the old labels.
    terminal = remaining * terminal_label
    raw_mean += remaining * reward
    return boot, boundary, terminal, raw_mean


@torch.inference_mode()
def run(archive, old, checkpoint):
    with checkpoint.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert sha == old["checkpoint_sha256"] == archive["checkpoint_sha256"]
    assert (
        hashlib.sha256(
            inspect.getsource(compute_dual_clock_gae).rstrip().encode()
        ).hexdigest()
        == old["gae_source_sha256"]
    )
    settings = old["settings"]
    device = torch.device("cuda")
    torch.set_num_threads(2)
    model, number = read_model(checkpoint, device)
    assert number == old["model"] == archive["model"]
    assert metadata(archive["roots"]) == {
        k: x["prediction"]["digest"] for k, x in archive["results"].items()
    }
    results = {}
    for root in archive["roots"]:
        key = root_key(root)
        baseline = old["results"][key]
        case = archive["results"][key]
        samples = case["samples"]
        centers = np.array(baseline["centers"])
        band = np.abs(centers - baseline["win_target"]) <= 0.1
        rows = []
        sums = np.zeros((3, len(centers)))
        batch_size = old["batch_size"]
        for i in range(0, len(samples), batch_size):
            batch = samples[i : i + batch_size]
            ph, rw, _, multi, done, _, probs = replay_batch(
                model, root, batch, settings, device, True, True
            )
            terminal_labels = (
                model.value_head.target_probs(
                    torch.tensor(
                        [s["return_to_go"] for s in batch],
                        device=device,
                        dtype=torch.float32,
                    )
                )
                .double()
                .cpu()
                .numpy()
            )
            for j, s in enumerate(batch):
                ref = baseline["trials"][i + j]
                for field in ("trial", "outcome", "return_to_go", "steps"):
                    assert s[field] == ref[field]
                h = s["steps"]
                assert done[h - 1, j]
                boot, cut, terminal, mean = root_mixture(
                    ph[:h, j],
                    rw[:h, j],
                    probs[:h, j],
                    multi[:h, j],
                    centers,
                    terminal_labels[j],
                    settings,
                )
                total = boot + cut + terminal
                assert total.min() >= 0 and abs(total.sum() - 1) < 4e-7
                assert abs(terminal.sum() - ref["terminal_coefficient"]) < 3e-7
                assert abs(mean - ref["gae"]) < 3e-5, (key, i + j, mean, ref["gae"])
                sums += np.stack([boot, cut, terminal])
                rows.append(
                    dict(
                        trial=s["trial"],
                        outcome=s["outcome"],
                        target=total.tolist(),
                        terminal_weight=float(terminal.sum()),
                        boundary_weight=float(cut.sum()),
                        raw_mean=mean,
                        archived_gae=ref["gae"],
                    )
                )
        ordinary, boundary, terminal = sums / len(rows)
        label = ordinary + boundary + terminal
        results[key] = dict(
            seed=root["seed"],
            floor=root["floor"],
            hp=root["hp"],
            max_hp=root["max_hp"],
            centers=centers.tolist(),
            edges=baseline["edges"],
            win_target=baseline["win_target"],
            actual=baseline["monte_carlo_hist"],
            prediction=baseline["critic_probs"],
            old=baseline["gae_hl"],
            new=label.tolist(),
            new_by_source=dict(
                bootstrap=ordinary.tolist(),
                boundary=boundary.tolist(),
                terminal=terminal.tolist(),
            ),
            near_win=dict(
                actual=baseline["near_win"]["mc"],
                prediction=baseline["near_win"]["critic"],
                old=baseline["near_win"]["gae_hl"],
                new=float(label[band].sum()),
                bootstrap=float(ordinary[band].sum()),
                boundary=float(boundary[band].sum()),
                terminal=float(terminal[band].sum()),
            ),
            trials=rows,
        )
        print(key, results[key]["near_win"], flush=True)
    return dict(
        model=number,
        checkpoint_sha256=sha,
        gae_source_sha256=old["gae_source_sha256"],
        settings={
            k: settings[k]
            for k in (
                "combat_lambda",
                "outer_value_lambda",
                "outer_lambda",
                "no_skip_trivial_upper_lambda",
                "horizon",
            )
        },
        band_halfwidth=0.1,
        gamma=1,
        terminal_encoding="training HL-Gauss once",
        bootstrap_encoding="raw return centers; linear mass interpolation only for nonzero prefix reward",
        results=results,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("trajectories", "old_labels", "checkpoint", "output"):
        ap.add_argument(name, type=Path)
    a = ap.parse_args()
    result = run(
        json.loads(a.trajectories.read_bytes()),
        json.loads(a.old_labels.read_bytes()),
        a.checkpoint,
    )
    a.output.write_text(
        json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )
