"""Separate movement of teacher targets and cached inputs from student learning on common games."""

import argparse
from pathlib import Path

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from sts2.learning.token_ppo import (
    TokenAgent,
    TokenConfig,
    device_obs,
    token_optimizers,
)
from sts2.session import Session
from sts2.token_train import restore_optimizer
from tools.student_capacity import StudentPanel, load_index
from tools.student_distill_holdout import compare, digest, update_groups, write_json


def decompose(old, student_changed, target_changed, current):
    """Positive gain lowers KL. Positive target or prefix costs raise it."""
    return dict(
        student_gain=old - student_changed,
        target_cost=target_changed - student_changed,
        prefix_cost=current - target_changed,
        net=current - old,
    )


def teacher_index(moving, step, steps):
    """The labels for a PPO round come from the snapshot at its start."""
    return min(2, (step - 1) // steps) if moving else 0


def student_scores(student, teacher, obs):
    with torch.no_grad():
        prefix = teacher.prepare_prefix(obs, EXIT)
    return student(obs, student._project(prefix))


@torch.no_grad()
def cross(agents, panel, indices):
    parts = {}
    for ids in np.array_split(indices, (len(indices) + 255) // 256):
        obs = panel.observation(ids)
        legal = obs["combat_legal"].bool()
        labels = [a.teacher._combat(obs)[0] for a in agents]
        values = {}
        for i, (a, b) in enumerate(zip(agents, agents[1:])):
            old, new = labels[i : i + 2]
            prefix_a = a.teacher.prepare_prefix(obs, EXIT)
            prefix_b = b.teacher.prepare_prefix(obs, EXIT)
            s0 = a.student(obs, a.student._project(prefix_a))
            s1 = b.student(obs, b.student._project(prefix_a))
            s2 = b.student(obs, b.student._project(prefix_b))
            def div(target, student):
                return a.student.policy_divergence(student, legal, target)[0]
            first, switched, moved, last = (
                div(old, s0),
                div(old, s1),
                div(new, s1),
                div(new, s2),
            )
            metrics = decompose(first, switched, moved, last)
            metrics.update(
                old=first,
                current=last,
                teacher_kl=div(old, new),
                teacher_tv=(old.softmax(1) - new.softmax(1)).abs().sum(1) / 2,
                teacher_flip=(old.argmax(1) != new.argmax(1)).float(),
            )
            for k, v in metrics.items():
                values[f"{i}_{k}"] = v
        stored = panel.labels[
            panel.label_ids[torch.as_tensor(ids, device=panel.device)]
        ].cuda()
        values["replay_tv"] = (stored.softmax(1) - labels[-1].softmax(1)).abs().sum(
            1
        ) / 2
        for k, v in values.items():
            parts.setdefault(k, []).append(v.cpu().numpy())
    return {k: np.concatenate(v) for k, v in parts.items()}


@torch.no_grad()
def score_replayed_search(folder, agents, teacher_id):
    """Save paired distributions for authentic search, including identical states with new search draws."""
    rows = {}
    for path in sorted((folder / "research").glob("panel-*.npz")):
        with np.load(path) as part:
            arrays = {k: part[k] for k in part.files}
        for start in range(0, len(arrays["_seed"]), 128):
            chunk = slice(start, start + 128)
            obs = device_obs(
                {k: v[chunk] for k, v in arrays.items() if not k.startswith("_")},
                "cuda",
            )
            t = agents[teacher_id].teacher._combat(obs)[0].log_softmax(1)
            values = dict(
                seed=arrays["_seed"][chunk],
                position=arrays["_position"][chunk],
                teacher=t.cpu().numpy(),
                legal=obs["combat_legal"].bool().cpu().numpy(),
            )
            if teacher_id == 2:
                for i, a in enumerate(agents):
                    for j in range(max(0, i - 1), i + 1):
                        logits = student_scores(a.student, agents[j].teacher, obs)
                        values[f"s{i}_p{j}"] = logits.log_softmax(1).cpu().numpy()
            for key, v in values.items():
                rows.setdefault(key, []).append(v)
    if not rows:
        raise ValueError("paired search has no verified roots")
    np.savez_compressed(
        folder / "research" / "predictions.npz",
        **{k: np.concatenate(v) for k, v in rows.items()},
    )


def run(args):
    folder = args.folder
    files = sorted((folder / "panels").glob("panel-*.npz"))
    saved = [
        torch.load(p, weights_only=False, map_location="cpu")
        for p in sorted(
            folder.glob("checkpoint-*.pt"), key=lambda p: int(p.stem.split("-")[-1])
        )
    ]
    if len(saved) != 3 or any(
        b["round"] != a["round"] + 1 or a["signature"] != b["signature"]
        for a, b in zip(saved, saved[1:])
    ):
        raise ValueError(
            "expected three consecutive production checkpoints of the same run"
        )
    game = Session(None, split_targets=True)
    try:
        agents = [
            TokenAgent.from_checkpoint(game.env.observation_space, ck).cuda().eval()
            for ck in saved
        ]
    finally:
        game.close()
    for a in agents:
        a.teacher.requires_grad_(False)
    if args.mode == "replay":
        score_replayed_search(folder, agents, args.teacher_index)
        return
    receipts, sha, seeds, pos, _, train, _, test = load_index(
        files, digest(agents[-1]), digest(agents[-1].teacher), args.seed
    )
    panel = StudentPanel(files, include_search=True)
    meta = dict(
        panel=sha,
        mode=args.mode,
        split_seed=args.seed,
        rows=sum(r["rows"] for r in receipts),
        train=len(train),
        test=len(test),
        test_games=len(np.unique(seeds[test])),
        train_games=len(np.unique(seeds[train])),
        choices=args.choices,
        steps_per_round=args.steps,
        rounds=[ck["round"] for ck in saved],
        models=[digest(a) for a in agents],
    )
    out = folder / args.mode
    out.mkdir(exist_ok=True)
    results = dict(seed=seeds[test], position=pos[test])
    if args.mode == "cross":
        scores = cross(agents, panel, test)
        meta["means"] = {k: float(v.mean(dtype=np.float64)) for k, v in scores.items()}
        meta["uncertainty"] = {
            k: compare(np.zeros_like(v), v, seeds[test]) for k, v in scores.items()
        }
        results.update(scores)
    else:
        start = 2 if args.mode == "freeze-latest" else 0
        moving = args.mode == "moving"
        agent, ck = agents[start], saved[start]
        cfg = TokenConfig(**ck["signature"]["config"])
        adam, muon = token_optimizers(agent, cfg, ck["signature"]["muon_lr"])
        restore_optimizer(agent, adam, ck, muon)
        if muon is None or len(muon.param_groups) != 2:
            raise ValueError("expected inherited teacher and student Muon groups")
        student = agent.student
        teacher_hashes = [digest(a.teacher) for a in agents]
        # The newest frozen arm uses the actual recorded post-search behavior.
        labels = {}
        order = np.arange(len(seeds))
        for j in [0, 1, 2] if start == 0 else [start]:
            if j == 2:
                labels[j] = panel.labels[panel.label_ids.long()].cuda()
            else:
                with torch.no_grad():
                    labels[j] = torch.cat(
                        [
                            agents[j].teacher._combat(panel.observation(ids))[0]
                            for ids in np.array_split(order, (len(order) + 255) // 256)
                        ]
                    )

        def scores(j, ids):
            obs = panel.observation(ids)
            logits = student_scores(student, agents[j].teacher, obs)
            return student.policy_divergence(
                logits, obs["combat_legal"].bool(), labels[j][ids]
            )

        @torch.no_grad()
        def measure(step, js):
            student.eval()
            for j in js:
                rows = [
                    scores(j, ids)
                    for ids in np.array_split(test, (len(test) + 511) // 512)
                ]
                kl = torch.cat([v for v, _ in rows]).cpu().numpy()
                key = f"kl_{step}_{j}"
                results[key] = kl
                meta["curve"][key] = dict(
                    kl=float(kl.mean(dtype=np.float64)),
                    match=float(torch.cat([m for _, m in rows]).float().mean()),
                )
            print("measured", step, meta["curve"][key], flush=True)

        meta.update(
            curve={},
            normalization=cfg.batch,
            adam_lr=adam.param_groups[0]["lr"],
            muon_lr=muon.param_groups[1]["lr"],
            start_student=digest(student),
        )
        updates = args.steps * (4 if start == 2 else 3)
        groups = update_groups(train, args.choices, args.steps, updates, args.seed + 1)
        # Both arms report the same fixed targets so changes in the ruler can be seen.
        js = list(labels)
        measure(0, js)
        for step, group in enumerate(groups, 1):
            j = start + teacher_index(moving, step, args.steps)
            student.train()
            student.zero_grad(set_to_none=True)
            for k in range(0, len(group), 512):
                kl, _ = scores(j, group[k : k + 512])
                (kl.sum() / cfg.batch).backward()
            torch.nn.utils.clip_grad_norm_(
                student.parameters(), cfg.max_grad_norm, error_if_nonfinite=True
            )
            adam.step()
            muon.step()
            if step % args.steps == 0:
                measure(step, js)
        if teacher_hashes != [digest(a.teacher) for a in agents]:
            raise RuntimeError("teacher changed during student-only training")
        meta.update(
            end_student=digest(student),
            presentations=args.choices * (updates // args.steps),
        )
    np.savez_compressed(out / "held.npz", **results)
    write_json(out / "result.json", meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "mode", choices=("freeze-latest", "freeze-old", "moving", "cross", "replay")
    )
    p.add_argument("--teacher-index", type=int, choices=(0, 1, 2), default=2)
    p.add_argument("--choices", type=int, default=0)
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--seed", type=int, default=5041126)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    args = p.parse_args()
    if args.mode != "replay" and (args.steps < 1 or args.choices < args.steps):
        p.error("supply the production number of choices and optimizer steps")
    run(args)
