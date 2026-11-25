"""Offline student-only distillation on recorded games, with fixed search labels and a game-level split."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.decision.upper_tokens import EXIT
from sts2.learning.token_ppo import (
    TokenAgent,
    TokenConfig,
    device_obs,
    token_optimizers,
)
from sts2.learning.token_rollout import stacked
from sts2.session import Session
from sts2.token_train import restore_optimizer, weight_vector
from tools.paired_search_returns import RootStreams


def digest(model):
    return hashlib.sha256(weight_vector(model).numpy().tobytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf8"
    )
    tmp.replace(path)


def split_games(groups, seed):
    """Assign seeds once within each rank, independently of labels and trajectory lengths."""
    rng = np.random.default_rng(seed)
    used, held = set(), set()
    for group in groups:
        seeds = sorted(group)
        if len(seeds) < 2 or len(set(seeds)) != len(seeds) or used.intersection(seeds):
            raise ValueError("expected distinct game seeds in each rank")
        used.update(seeds)
        indices = rng.permutation(len(seeds))[: max(1, len(seeds) // 4)]
        held.update(seeds[i] for i in indices)
    return held


def replay(record, game, rate, salt, counts):
    base = record["base"]
    seed, journal = int(base["backend_seed"]), base["actions"]
    obs = game.reset(seed)
    sample = np.random.default_rng([salt, seed]).random(len(journal)) < rate
    for i, entry in enumerate(journal):
        if entry["kind"] != "thin" or entry.get("native_pending") is not None:
            raise ValueError("unsupported recorded action")
        action = entry["action"]
        if not obs["combat_legal"][action]:
            raise ValueError("illegal recorded action")
        if (
            sample[i]
            and obs["phase"][0] == EXIT
            and not obs["combat_exit_anchor"].any()
            and obs["combat_legal"].sum() > 1
        ):
            yield obs, seed, i, "Runic Dome" not in game.env.thick.gc.relic_ids()
        obs, _, term, trunc, info = game.step(action, previous_observation=obs)
        counts["replayed_decisions"] += 1
        counts["replayed_simulator_transitions"] += int(
            info.get("simulator_transition") is not False
        )
        if term or trunc:
            raise ValueError("early endpoint in a saved live episode")
    if observation_digest(obs) != record["visible_observation_sha256"]:
        raise ValueError(f"trajectory replay mismatch for seed {seed}")


@torch.no_grad()
def collect(args):
    from sts2.search.token_search import TokenSearch

    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = TokenConfig(**source["signature"]["config"])
    games = [Session(None, split_targets=True) for _ in range(args.slots)]
    agent = (
        TokenAgent.from_checkpoint(games[0].env.observation_space, source).eval().cuda()
    )
    assert (
        source["signature"]["entity_student_depth"] == 2
        and source["signature"]["split_targets"]
    )
    assert digest(agent) == args.weights and source["round"] + 1 >= cfg.anchor_round
    records, by_rank, receipts = [], [], []
    for path in args.trajectories:
        arc = torch.load(path, map_location="cpu", weights_only=False)
        assert (
            arc["signature"] == source["signature"]
            and arc["round"] == source["round"] + 1
        )
        # A journal shorter than the rollout horizon must have begun inside this rollout.
        active = [
            (i, r)
            for i, r in enumerate(arc["games"])
            if 0 < len(r["base"]["actions"]) < cfg.horizon
        ]
        by_rank.append([int(r["base"]["backend_seed"]) for _, r in active])
        records.extend((arc["rank"], i, r) for i, r in active)
        receipts.append(
            dict(
                rank=arc["rank"],
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                games=len(active),
            )
        )
    holdout = split_games(by_rank, args.seed)
    identity = dict(
        version=1,
        round=source["round"],
        weights=args.weights,
        trajectory_files=receipts,
        seed=args.seed,
        rate=args.rate,
        physical_slots=args.slots,
        holdout=sorted(holdout),
        budgets=[cfg.normal_budget, cfg.boss_budget],
    )
    meta = out / "input.json"
    if meta.exists() and json.loads(meta.read_bytes()) != identity:
        raise ValueError("different experiment already exists at output")
    write_json(meta, identity)
    engine = TokenSearch(
        agent,
        replace(cfg, slots=args.slots),
        np.random.default_rng(0),
        batch_completed_roots=True,
        step_batch=8,
    )
    aggregate = Counter()
    try:
        for chunk_start in range(0, len(records), 12):
            path = out / f"panel-{chunk_start:03d}.npz"
            report = path.with_suffix(".json")
            if path.exists() and report.exists():
                aggregate.update(json.loads(report.read_bytes()))
                continue
            rows, seeds, positions, ranks, action_visits = [], [], [], [], []
            stats = Counter()
            chunk = records[chunk_start : chunk_start + 12]
            for offset in range(0, len(chunk), args.slots):
                pack = chunk[offset : offset + args.slots]
                streams = [
                    replay(r, g, args.rate, args.seed + 1, stats)
                    for (_, _, r), g in zip(pack, games)
                ]
                while True:
                    live = [
                        (i, x)
                        for i, it in enumerate(streams)
                        if (x := next(it, None)) is not None
                    ]
                    if not live:
                        break
                    samples = [x for _, x in live]
                    obs = stacked([o for o, _, _, _ in samples])
                    searched = [
                        SimpleNamespace(seed=s, actions=range(t))
                        for _, s, t, eligible in samples
                        if eligible
                    ]
                    engine.random = RootStreams(searched)
                    q, visits, counts = engine([games[i] for i, _ in live], obs)
                    engine.random.check()
                    for (i, (o, s, t, eligible)), score, v in zip(
                        live, q, visits, strict=True
                    ):
                        budget = (
                            cfg.boss_budget
                            if o["combat_is_boss"].any()
                            else cfg.normal_budget
                        )
                        assert int(v.sum()) == (budget if eligible else 0)
                        assert np.array_equal(
                            v > 0, o["combat_legal"].astype(bool) & eligible
                        )
                        rows.append(
                            dict(o, search_mean=score.copy(), search_seen=(v > 0))
                        )
                        seeds.append(s)
                        positions.append(t)
                        ranks.append(pack[i][0])
                        action_visits.append(v.copy())
                    stats.update(
                        {
                            k: int(counts.get(k, 0))
                            for k in (
                                "search_roots",
                                "search_boss_roots",
                                "search_leaves",
                                "search_transitions",
                                "search_game_actions",
                            )
                        }
                    )
                stats["verified_games"] += len(pack)
            data = stacked(rows)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                **data,
                _seed=np.array(seeds, np.uint64),
                _position=positions,
                _rank=ranks,
                _visits=action_visits,
            )
            tmp.replace(path)
            stats["rows"] = len(rows)
            write_json(report, dict(stats))
            aggregate.update(stats)
            print(
                "verified games",
                aggregate["verified_games"],
                "fixed roots",
                aggregate["rows"],
                flush=True,
            )
    finally:
        engine.close()
        for g in games:
            g.close()
    write_json(out / "collection.json", dict(aggregate))


def compare(base, new, seeds, repeats=5000):
    """Root-weighted paired KL change, resampling whole games."""
    games, groups = np.unique(seeds, return_inverse=True)
    counts = np.bincount(groups)
    delta = new.astype(np.float64) - base
    sums = np.bincount(groups, weights=delta)
    draw = np.random.default_rng(125091).integers(
        len(games), size=(repeats, len(games))
    )
    means = sums[draw].sum(1) / counts[draw].sum(1)
    return dict(
        change=float(delta.mean()),
        ci95=np.quantile(means, [0.025, 0.975]).tolist(),
        games_better=int((sums < 0).sum()),
        games=len(games),
    )


def update_groups(train, total_choices, online_steps, updates, seed):
    """Replay shuffled whole passes with the online mean number of student roots per optimizer step."""
    if not len(train) or not (0 < online_steps <= total_choices) or updates <= 0:
        raise ValueError("expected nonempty training rows and positive update counts")
    rng = np.random.default_rng(seed)
    remaining = np.empty(0, dtype=train.dtype)
    for step in range(1, updates + 1):
        size = round(step * total_choices / online_steps) - round(
            (step - 1) * total_choices / online_steps
        )
        while len(remaining) < size:
            remaining = np.concatenate((remaining, rng.permutation(train)))
        yield remaining[:size]
        remaining = remaining[size:]


class ExtraHidden(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.extra = torch.nn.Linear(
            original.in_features,
            original.out_features,
            device=original.weight.device,
            dtype=original.weight.dtype,
        )

    def forward(self, x):
        return torch.cat((self.original(x), self.extra(x)), dim=-1)


class ExtraReadout(torch.nn.Module):
    def __init__(self, original):
        super().__init__()
        self.original = original
        self.extra = torch.nn.Linear(
            original.in_features,
            original.out_features,
            bias=False,
            device=original.weight.device,
            dtype=original.weight.dtype,
        )
        torch.nn.init.zeros_(self.extra.weight)

    def forward(self, x):
        original, extra = x.chunk(2, dim=-1)
        return self.original(original) + self.extra(extra)


def double_ffn(blocks, optimizer, seed):
    """Exactly a wider ReLU FFN. Existing units retain their tensors and Adam history; new units get a fresh clock."""
    new_parameters = []
    device = blocks[0].ff1.weight.device
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        for block in blocks:
            block.ff1 = ExtraHidden(block.ff1)
            block.ff2 = ExtraReadout(block.ff2)
            new_parameters.extend(block.ff1.extra.parameters())
            new_parameters.extend(block.ff2.extra.parameters())
    optimizer.add_param_group(dict(optimizer.param_groups[0], params=new_parameters))
    return sum(p.numel() for p in new_parameters)


def switch_student_matrices(adam, muon, matrices, lr):
    """Transfer only the specified matrix weights and their gradient EMAs to the checkpoint's FP32 Muon."""
    if muon is None or not np.isfinite(lr) or lr <= 0:
        raise ValueError(
            "expected a checkpoint with a Muon group and a positive student LR"
        )
    matrix_ids = {id(p) for p in matrices}
    selected_ids = [
        id(p)
        for group in adam.param_groups
        for p in group["params"]
        if id(p) in matrix_ids
    ]
    if (
        not matrices
        or len(matrix_ids) != len(matrices)
        or len(selected_ids) != len(matrices)
        or set(selected_ids) != matrix_ids
    ):
        raise ValueError("each selected student matrix must belong to Adam")
    for p in matrices:
        avg = adam.state.get(p, {}).get("exp_avg")
        if (
            p.ndim != 2
            or p.dtype != torch.float32
            or avg is None
            or avg.shape != p.shape
            or avg.dtype != p.dtype
            or avg.device != p.device
        ):
            raise ValueError(
                "expected an FP32 student matrix and its saved Adam first moment"
            )
    muon.add_param_group(dict(muon.param_groups[0], params=list(matrices), lr=lr))
    for group in adam.param_groups:
        group["params"] = [p for p in group["params"] if id(p) not in matrix_ids]
    for p in matrices:
        muon.state[p]["momentum_buffer"] = adam.state.pop(p)["exp_avg"].detach().clone()


def fit(args):
    from sts2.learning.token_ppo import transformer_matrices

    src, out = args.panel, args.output
    meta = json.loads((src / "input.json").read_bytes())
    collection = json.loads((src / "collection.json").read_bytes())
    parts = []
    for path in sorted(src.glob("panel-*.npz")):
        with np.load(path, allow_pickle=False) as raw:
            parts.append({k: raw[k] for k in raw.files})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    del parts
    seeds = data.pop("_seed")
    pos = data.pop("_position")
    ranks = data.pop("_rank")
    visits = data.pop("_visits")
    assert len(seeds) == collection["rows"] and len(
        set(zip(seeds.tolist(), pos.tolist()))
    ) == len(seeds)
    assert (
        np.array_equal(visits > 0, data["search_seen"])
        and (data["combat_legal"].sum(1) > 1).all()
    )
    held = np.isin(seeds, np.array(meta["holdout"], dtype=np.uint64))
    train, test = np.flatnonzero(~held), np.flatnonzero(held)
    assert len(test) and len(train) and not set(seeds[test]).intersection(seeds[train])
    game = Session(None, split_targets=True)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    agent = TokenAgent.from_checkpoint(game.env.observation_space, ck).cuda()
    game.close()
    assert digest(agent) == meta["weights"] and ck["round"] == meta["round"]
    agent.teacher.eval().requires_grad_(False)
    cfg = TokenConfig(**ck["signature"]["config"])
    opt, muon = token_optimizers(agent, cfg, ck["signature"]["muon_lr"])
    restore_optimizer(agent, opt, ck, muon)
    blocks = agent.student.combat.blocks
    matrices = transformer_matrices(blocks)
    initial_matrices = torch.nn.utils.parameters_to_vector(matrices).detach().clone()
    if args.student_muon_lr is not None:
        switch_student_matrices(opt, muon, matrices, args.student_muon_lr)
    counts = json.loads(args.round_counts.read_bytes())
    assert len({r["rank"] for r in counts}) == len(counts) == ck["signature"]["world"]
    assert {r["round"] for r in counts} == {ck["round"] + 1}
    (online_steps,) = {r["steps"] for r in counts}
    total_choices = sum(r["choices"] for r in counts)
    assert sum(r["rows"] for r in counts) == online_steps * cfg.batch
    original_teacher = digest(agent.teacher)
    device = "cuda"
    obs = device_obs(data, device)

    def take(ids):
        idx = torch.as_tensor(ids, device=device)
        return {k: v.index_select(0, idx) for k, v in obs.items()}

    if args.labels is not None:
        with np.load(args.labels, allow_pickle=False) as frozen:
            if not np.array_equal(seeds, frozen["seed"]) or not np.array_equal(
                pos, frozen["position"]
            ):
                raise ValueError("frozen labels use a different set or order of roots")
            labels = torch.as_tensor(frozen["logits"], device=device)
        reference = json.loads((args.labels.parent / "results.json").read_bytes())
        if reference["teacher"] != original_teacher or not reference["verified_frozen"]:
            raise ValueError("different teacher in the supplied labels")
    else:
        with torch.no_grad():
            labels = torch.cat(
                [
                    agent.teacher._combat(take(g))[0]
                    for g in np.array_split(
                        np.arange(len(seeds)), (len(seeds) + 63) // 64
                    )
                ]
            )
    assert torch.equal(torch.isfinite(labels), obs["combat_legal"].bool())
    target_hash = hashlib.sha256(labels.cpu().numpy().tobytes()).hexdigest()
    if args.labels is not None and target_hash != reference["target_sha256"]:
        raise ValueError("frozen teacher label digest mismatch")
    out.mkdir(exist_ok=True, parents=True)
    if args.labels is None:
        np.savez_compressed(
            out / "labels.npz", logits=labels.cpu().numpy(), seed=seeds, position=pos
        )

    def score(ids):
        part = take(ids)
        with torch.no_grad():
            prefix = agent.teacher.prepare_prefix(part, EXIT)
        root = SimpleNamespace(observation=part, prefix=prefix)
        return agent.student.distillation_rows(
            root, labels[torch.as_tensor(ids, device=device)]
        )

    @torch.no_grad()
    def evaluate(ids):
        values, matches = [], []
        for chunk in np.array_split(ids, (len(ids) + 127) // 128):
            v, m = score(chunk)
            values.append(v.cpu().numpy())
            matches.append(m.cpu().numpy())
        return np.concatenate(values), float(np.concatenate(matches).mean())

    take_check = test[:64]
    added, initial_policy_error = 0, 0.0
    with torch.no_grad():
        captured = agent.teacher._combat(take(take_check), capture=True)
        if args.widen_seed is not None:
            student = agent.student
            memory = student._project(captured.prefix)
            before = student(captured.observation, memory).softmax(1)
            added = double_ffn(student.combat.blocks, opt, args.widen_seed)
            after = student(captured.observation, memory).softmax(1)
            initial_policy_error = (after - before).abs().max().item()
            if initial_policy_error > 5e-7:
                raise ValueError(
                    "FFN widening changed the initial action probabilities"
                )
        expected = agent.student.distillation_rows(captured, labels[take_check])[0]
        prefix_kl_error = (expected - score(take_check)[0]).abs().max().item()
    assert prefix_kl_error < 2e-5
    summary = dict(
        round=meta["round"],
        weights=meta["weights"],
        teacher=original_teacher,
        target_sha256=target_hash,
        online_counts=counts,
        normalization=cfg.batch,
        roots_per_update=total_choices / online_steps,
        lr=opt.param_groups[0]["lr"],
        eps=opt.param_groups[0]["eps"],
        prefix_kl_error=prefix_kl_error,
        train_rows=len(train),
        test_rows=len(test),
        train_seeds=len(np.unique(seeds[train])),
        test_seeds=len(np.unique(seeds[test])),
        split_seed=meta["seed"],
        fit_seed=args.seed,
        collection=collection,
        updates={},
        student_start=digest(agent.student),
    )
    summary["ranks"] = sorted(np.unique(ranks).tolist())
    summary.update(
        added_parameters=added,
        widen_seed=args.widen_seed,
        initial_policy_error=initial_policy_error,
        student_parameters=sum(p.numel() for p in agent.student.parameters()),
        matrix_parameters=initial_matrices.numel(),
        student_muon_lr=args.student_muon_lr,
    )
    if args.student_muon_lr is not None:
        summary["student_muon"] = {
            k: v for k, v in muon.param_groups[-1].items() if k != "params"
        }
        summary["momentum_source"] = "checkpoint Adam exp_avg"
    per_root = dict(seed=seeds[test], position=pos[test], rank=ranks[test])
    seen = 0
    batches = update_groups(train, total_choices, online_steps, args.updates, args.seed)
    current_matrices = initial_matrices
    for step in range(args.updates + 1):
        before_step = current_matrices
        if step:
            agent.student.train()
            group = next(batches)
            agent.student.zero_grad(set_to_none=True)
            for j in range(0, len(group), 64):
                kl, _ = score(group[j : j + 64])
                (kl.sum() / cfg.batch).backward()
            torch.nn.utils.clip_grad_norm_(
                agent.student.parameters(), cfg.max_grad_norm, error_if_nonfinite=True
            )
            opt.step()
            if args.student_muon_lr is not None:
                muon.step()
            current_matrices = torch.nn.utils.parameters_to_vector(matrices).detach()
            seen += len(group)
        if step in (0, 1, 2, 4, 8, 16, args.updates):
            agent.student.eval()
            train_kl, train_match = evaluate(train)
            test_kl, test_match = evaluate(test)
            per_root[f"kl_{step}"] = test_kl
            row = dict(
                steps=step,
                train_presentations=seen,
                passes=seen / len(train),
                train_kl=float(train_kl.mean(dtype=np.float64)),
                test_kl=float(test_kl.mean(dtype=np.float64)),
                train_top1=train_match,
                test_top1=test_match,
                matrix_update_rms=(current_matrices - before_step)
                .double()
                .square()
                .mean()
                .sqrt()
                .item(),
                matrix_displacement_rms=(current_matrices - initial_matrices)
                .double()
                .square()
                .mean()
                .sqrt()
                .item(),
                paired=compare(per_root["kl_0"], test_kl, seeds[test]),
            )
            summary["updates"][step] = row
            write_json(out / "results.json", summary)
            print("step", step, json.dumps(row), flush=True)
    assert (
        digest(agent.teacher) == original_teacher
        and hashlib.sha256(labels.cpu().numpy().tobytes()).hexdigest() == target_hash
    )
    summary["student_end"] = digest(agent.student)
    assert summary["student_end"] != summary["student_start"]
    summary["verified_frozen"] = True
    write_json(out / "results.json", summary)
    np.savez_compressed(out / "heldout.npz", **per_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("collect")
    c.add_argument("checkpoint", type=Path)
    c.add_argument("output", type=Path)
    c.add_argument("trajectories", nargs="+", type=Path)
    c.add_argument("--weights", required=True)
    c.add_argument("--slots", default=2, type=int)
    c.add_argument("--rate", default=0.15, type=float)
    c.add_argument("--seed", type=int, default=2511125)
    f = sub.add_parser("fit")
    f.add_argument("checkpoint", type=Path)
    f.add_argument("panel", type=Path)
    f.add_argument("output", type=Path)
    f.add_argument("--round-counts", type=Path, required=True)
    f.add_argument("--updates", type=int, default=16)
    f.add_argument(
        "--labels",
        type=Path,
        help="reuse the immutable teacher logits from the reference fit",
    )
    variant = f.add_mutually_exclusive_group()
    variant.add_argument(
        "--widen-seed",
        type=int,
        help="double only the two FFN hidden widths, starting with identical outputs",
    )
    variant.add_argument(
        "--student-muon-lr",
        type=float,
        help="switch the two student blocks' matrix weights to the checkpoint Muon settings at this LR",
    )
    f.add_argument("--seed", type=int, default=2515531)
    args = parser.parse_args()
    if args.mode == "collect" and (not 1 <= args.slots <= 12 or not 0 < args.rate <= 1):
        parser.error(
            "expected 1 to 12 physical slots and a sampling probability in (0, 1]"
        )
    if args.mode == "fit" and args.updates <= 0:
        parser.error("updates must be positive")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    (collect if args.mode == "collect" else fit)(args)


if __name__ == "__main__":
    main()
