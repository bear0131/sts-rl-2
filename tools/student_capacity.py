"""Freeze real post-search teacher probabilities and fit search-blind students by game."""

import argparse
from collections import deque
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from sts2.learning.token_ppo import TokenAgent, TokenConfig
from sts2.learning.token_rollout import collect_tokens
from sts2.session import Session
from tools.student_distill_holdout import compare, digest, update_groups, write_json


@torch.no_grad()
def collect(checkpoint, output, horizon, min_roots):
    from sts2.search.token_search import TokenSearch

    ck = torch.load(checkpoint, weights_only=False, map_location="cpu")
    cfg = replace(TokenConfig(**ck["signature"]["config"]), horizon=horizon)
    if ck["round"] + 1 < cfg.anchor_round or not ck["signature"]["split_targets"]:
        raise ValueError("requires a split-target checkpoint with active search")
    games = [Session(None, split_targets=True) for _ in ck["games"]]
    search = None
    try:
        obs = [game.restore(rec) for game, rec in zip(games, ck["games"], strict=True)]
        agent = (
            TokenAgent.from_checkpoint(games[0].env.observation_space, ck).cuda().eval()
        )
        streams = [np.random.default_rng() for _ in ck["rng"]]
        for stream, state in zip(streams, ck["rng"], strict=True):
            stream.bit_generator.state = state
        search = TokenSearch(
            agent, cfg, streams[-2], batch_completed_roots=True, step_batch=8
        )
        seeds, positions = [], []
        starts, balances = ck["starts"].copy(), ck["balances"].copy()
        recent = deque(ck["recent"], maxlen=100)
        output.mkdir(parents=True, exist_ok=True)
        if list(output.glob(f"panel-{ck['rank']}-*.npz")):
            raise ValueError("a continuous collection requires a fresh rank output")
        write_json(
            output / f"origin-{ck['rank']}.json",
            dict(
                rank=ck["rank"],
                round=ck["round"],
                seeds=[int(record["base"]["backend_seed"]) for record in ck["games"]],
            ),
        )

        def record(games, batch):
            seeds.append([g.env._episode_backend_seed for g in games])
            positions.append([len(g.env._episode_action_journal) for g in games])
            return search.sample_with_timings(games, batch)

        total = shard = 0
        while total < min_roots:
            seeds.clear()
            positions.clear()
            buf, stats, _ = collect_tokens(
                agent,
                games,
                obs,
                starts,
                balances,
                recent,
                cfg,
                ck["round"] + 1,
                streams[:-2],
                lambda _: None,
                search=record,
                reuse_target_observation=True,
            )
            keep = (
                (buf.obs["phase"][..., 0] == EXIT)
                & ~buf.obs["combat_exit_anchor"].any(-1)
                & (buf.obs["combat_legal"].sum(-1) > 1)
            )
            fields = {key: v[keep] for key, v in buf.obs.items()}
            labels = buf.behavior[keep]
            if not np.array_equal(
                np.isfinite(labels), fields["combat_legal"].astype(bool)
            ):
                raise ValueError("teacher probabilities do not match legal actions")
            path = output / f"panel-{ck['rank']}-{shard:03d}.npz"
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                **fields,
                _seed=np.asarray(seeds, np.uint64)[keep],
                _position=np.asarray(positions, np.int32)[keep],
                _behavior=labels,
            )
            tmp.replace(path)
            write_json(
                path.with_suffix(".json"),
                dict(
                    rank=ck["rank"],
                    model=digest(agent),
                    teacher=digest(agent.teacher),
                    round=ck["round"],
                    rows=len(labels),
                    actions=horizon * len(games),
                    optimizer_updates=0,
                    budgets=[cfg.normal_budget, cfg.boss_budget],
                    horizon=horizon,
                    counts={
                        k: int(stats[k])
                        for k in (
                            "transitions",
                            "search_roots",
                            "search_leaves",
                            "search_game_actions",
                            "search_transitions",
                        )
                    },
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ),
            )
            total += len(labels)
            shard += 1
            del buf, fields, labels
            print(
                "completed", shard, "shards,", total, "multi-action roots", flush=True
            )
        write_json(
            output / f"complete-{ck['rank']}.json", dict(rows=total, shards=shard)
        )
    finally:
        if search is not None:
            search.close()
        for game in games:
            game.close()


def split_games(seeds, ranks, salt, inherited=()):
    """Stratify distinct games by rank before shuffling. Keep a game in only one split."""
    rng = np.random.default_rng(salt)
    used = set()
    partition = np.zeros(len(seeds), dtype=np.int8)
    for rank in np.unique(ranks):
        games = np.unique(seeds[ranks == rank])
        if len(games) < 6 or used.intersection(games.tolist()):
            raise ValueError("expected at least six independent games in each rank")
        used.update(games.tolist())
        n = max(1, round(0.15 * len(games)))
        # The checkpoint has seen the prefix of each ongoing game. Validation
        # and test use only games that began after freezing the model.
        eligible = games[~np.isin(games, np.asarray(inherited, dtype=seeds.dtype))]
        if len(eligible) < 2 * n:
            raise ValueError("too few newly started games for independent evaluation")
        games = rng.permutation(eligible)
        partition[np.isin(seeds, games[:n])] = 1
        partition[np.isin(seeds, games[n : 2 * n])] = 2
    return [np.flatnonzero(partition == i) for i in range(3)]


def deepen(student):
    """Insert an identity residual block reading layer three, retaining the original outer blocks."""
    if student.teacher_layers != (1, 3):
        raise ValueError("expected the two-layer entity student")
    middle = deepcopy(student.combat.blocks[0])
    with torch.no_grad():
        for layer in (middle.mix, middle.ff2):
            layer.weight.zero_()
            layer.bias.zero_()
    student.combat.blocks.insert(1, middle)
    student.keys.insert(1, deepcopy(student.keys[0]))
    student.values.insert(1, deepcopy(student.values[0]))
    student.teacher_layers = (1, 2, 3)


def load_index(paths, weights, teacher_hash, seed):
    receipts, seeds, positions, ranks = [], [], [], []
    panel_hash = hashlib.sha256()
    for path in sorted(paths):
        meta = json.loads(path.with_suffix(".json").read_bytes())
        with path.open("rb") as stream:
            checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            meta["model"] != weights
            or meta["teacher"] != teacher_hash
            or meta["sha256"] != checksum
        ):
            raise ValueError("panel has different weights or contents")
        panel_hash.update(bytes.fromhex(checksum))
        with np.load(path, allow_pickle=False) as raw:
            seeds.append(raw["_seed"])
            positions.append(raw["_position"])
        ranks.append(np.full(meta["rows"], meta["rank"], np.int16))
        if len(seeds[-1]) != meta["rows"] or len(positions[-1]) != meta["rows"]:
            raise ValueError("incomplete shard")
        receipts.append(meta)
    seeds, pos, ranks = map(np.concatenate, (seeds, positions, ranks))
    order = np.lexsort((pos, seeds))
    if np.any(
        (seeds[order[1:]] == seeds[order[:-1]]) & (pos[order[1:]] == pos[order[:-1]])
    ):
        raise ValueError("a game decision occurs twice")
    inherited = []
    for path in sorted(
        {
            p.parent / f"origin-{m['rank']}.json"
            for p, m in zip(sorted(paths), receipts, strict=True)
        }
    ):
        origin = json.loads(path.read_bytes())
        if origin["round"] != receipts[0]["round"]:
            raise ValueError("origin game list belongs to a different checkpoint")
        inherited.extend(origin["seeds"])
    train, valid, test = split_games(seeds, ranks, seed, inherited)
    return (
        receipts,
        panel_hash.hexdigest(),
        seeds,
        pos,
        ranks,
        train,
        valid,
        test,
    )


def training_subset(train, seeds, ranks, fraction, seed):
    if fraction == 1:
        return train
    if not 0 < fraction < 1:
        raise ValueError("training fraction must be in (0, 1]")
    rng = np.random.default_rng(seed)
    selected = []
    for rank in np.unique(ranks):
        games = np.unique(seeds[train[ranks[train] == rank]])
        selected.extend(
            rng.permutation(games)[: max(1, round(len(games) * fraction))].tolist()
        )
    return train[np.isin(seeds[train], np.array(selected, dtype=seeds.dtype))]


def pack_rows(array):
    """An exact row dictionary. Preserve floating-point bit patterns, including signed zero."""
    array = np.ascontiguousarray(array)
    n = len(array)
    if array[0].nbytes > 4:
        records = (
            array.reshape(n, -1).view(np.dtype((np.void, array[0].nbytes))).ravel()
        )
        _, first, inverse = np.unique(records, return_index=True, return_inverse=True)
        if len(first) * array[0].nbytes + 4 * n < array.nbytes:
            return array[first], inverse.astype(np.int32)
    return array, np.arange(n, dtype=np.int32)


class StudentPanel:
    """Index a global shuffle on GPU without expanding all 1.5M dense observations."""

    def __init__(self, paths):
        tables, codes, offsets = {}, {}, {}
        searched, gaps, target_steps = [], [], []
        for path in paths:
            with np.load(path, allow_pickle=False) as raw:
                labels, legal = raw["_behavior"], raw["combat_legal"].astype(bool)
                if not np.array_equal(np.isfinite(labels), legal):
                    raise ValueError("invalid teacher label support")
                for key in raw.files:
                    if key in ("search_mean", "search_seen") or (
                        key.startswith("_") and key != "_behavior"
                    ):
                        continue
                    array = labels if key == "_behavior" else raw[key]
                    table, ids = pack_rows(array)
                    offsets.setdefault(key, 0)
                    ids += offsets[key]
                    offsets[key] += len(table)
                    tables.setdefault(key, []).append(torch.from_numpy(table).cuda())
                    codes.setdefault(key, []).append(torch.from_numpy(ids).cuda())
                seen, score = raw["search_seen"], raw["search_mean"]
                searched.append(seen.any(1))
                gaps.append(
                    np.where(
                        searched[-1],
                        np.where(seen, score, -np.inf).max(1)
                        - np.where(seen, score, np.inf).min(1),
                        0,
                    )
                )
                target_steps.append(
                    (raw["pending_card_slot"][:, 0] > 0)
                    | (raw["pending_potion_slot"][:, 0] > 0)
                )
        self.fields = {
            k: (torch.cat(tables.pop(k)), torch.cat(codes.pop(k))) for k in list(tables)
        }
        self.labels, self.label_ids = self.fields.pop("_behavior")
        self.searched, self.gaps, self.target_step = map(
            np.concatenate, (searched, gaps, target_steps)
        )

    def scores(self, indices, student, teacher):
        idx = torch.as_tensor(indices, device="cuda")
        obs = {
            k: table.index_select(0, codes.index_select(0, idx))
            for k, (table, codes) in self.fields.items()
        }
        with torch.no_grad():
            prefix = teacher.prepare_prefix(obs, EXIT)
        return (
            student(obs, student._project(prefix)),
            self.labels.index_select(0, self.label_ids[idx]),
            obs["combat_legal"].bool(),
        )


def summarize(rows):
    return {k: float(rows[k].mean(dtype=np.float64)) for k in ("kl", "tv", "match")}


def update_budget(full_rows, passes, batch):
    """Share the same sample count and expose exact equal-step comparisons across arms."""
    unit = math.lcm(8192, batch)
    presentations = ((full_rows * passes + unit - 1) // unit) * unit
    steps = presentations // batch
    checks = {0, steps, *(max(1, steps // d) for d in (16, 4, 2))}
    checks.update(presentations // b for b in (2048, 8192) if batch <= b)
    return steps, checks


def backward_batch(panel, indices, student, teacher, microbatch):
    for start in range(0, len(indices), microbatch):
        logits, behavior, legal = panel.scores(
            indices[start : start + microbatch], student, teacher
        )
        kl, _ = student.policy_divergence(logits, legal, behavior)
        (kl.sum() / len(indices)).backward()


def fit(args):
    paths = sorted(args.panels)
    ck = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    game = Session(None, split_targets=True)
    try:
        agent = TokenAgent.from_checkpoint(game.env.observation_space, ck).cuda().eval()
    finally:
        game.close()
    cfg = TokenConfig(**ck["signature"]["config"])
    teacher, student = agent.teacher.requires_grad_(False), agent.student
    teacher_hash = digest(teacher)
    receipts, panel_hash, seeds, pos, ranks, full, val, test = load_index(
        paths, digest(agent), teacher_hash, args.seed
    )
    train = training_subset(full, seeds, ranks, args.fraction, args.seed + 3)
    diagnostic = np.sort(
        np.random.default_rng(args.seed + 4).choice(
            train, min(len(train), 8192), replace=False
        )
    )
    panel = StudentPanel(paths)

    @torch.no_grad()
    def evaluate(ids):
        student.eval()
        rows = {k: [] for k in ("kl", "tv", "match")}
        for start in range(0, len(ids), args.microbatch):
            chunk = ids[start : start + args.microbatch]
            logits, behavior, legal = panel.scores(chunk, student, teacher)
            kl, match = student.policy_divergence(logits, legal, behavior)
            tv = (behavior.softmax(1) - logits.softmax(1)).abs().sum(1) / 2
            for key, v in (("kl", kl), ("tv", tv), ("match", match)):
                rows[key].append(v.cpu().numpy())
        return {k: np.concatenate(v) for k, v in rows.items()}

    with torch.no_grad():
        check = train[:64]
        before = panel.scores(check, student, teacher)[0].softmax(1)
        if args.depth == 3:
            deepen(student)
        error = (
            (panel.scores(check, student, teacher)[0].softmax(1) - before)
            .abs()
            .max()
            .item()
        )
        if error > 1e-6:
            raise ValueError("expansion changed initial policy")
    opt = torch.optim.Adam(student.parameters(), lr=args.lr, eps=cfg.adam_eps)
    total_steps, checkpoints = update_budget(len(full), args.epochs, args.batch)
    run = dict(
        depth=args.depth,
        lr=args.lr,
        batch=args.batch,
        microbatch=args.microbatch,
        fraction=args.fraction,
        split_seed=args.seed,
        params=sum(p.numel() for p in student.parameters() if p.requires_grad),
        teacher=teacher_hash,
        panel_sha=panel_hash,
        inputs=receipts,
        initial_error=error,
        games=[len(np.unique(seeds[i])) for i in (train, val, test)],
        rows=list(map(len, (train, val, test))),
        available_train_rows=len(full),
        train_probe_rows=len(diagnostic),
        curve=[],
        optimizer_steps=0,
        step_budget=total_steps,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    def inspect_model():
        nonlocal best
        tr, valid = summarize(evaluate(diagnostic)), summarize(evaluate(val))
        step = run["optimizer_steps"]
        row = dict(
            step=step,
            presentations=step * args.batch,
            passes=step * args.batch / len(train),
            train=tr,
            validation=valid,
        )
        run["curve"].append(row)
        if valid["kl"] < best:
            best = valid["kl"]
            run["best_step"] = step
            torch.save(student.state_dict(), args.output / "best.pt")
        write_json(args.output / "progress.json", run)
        print("validation", json.dumps(row), flush=True)
        student.train()

    start_test = evaluate(test)
    inspect_model()
    batches = update_groups(train, args.batch, 1, total_steps, args.seed + 1)
    for step, indices in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        backward_batch(panel, indices, student, teacher, args.microbatch)
        torch.nn.utils.clip_grad_norm_(
            student.parameters(), cfg.max_grad_norm, error_if_nonfinite=True
        )
        opt.step()
        run["optimizer_steps"] = step
        if step in checkpoints:
            inspect_model()
        elif step % 256 == 0:
            print("optimizer step", step, "of", total_steps, flush=True)
    student.load_state_dict(torch.load(args.output / "best.pt", weights_only=True))
    final = evaluate(test)
    run.update(
        test=summarize(final),
        test_start=summarize(start_test),
        test_kl_change=compare(start_test["kl"], final["kl"], seeds[test]),
        teacher_unchanged=(digest(teacher) == teacher_hash),
    )
    if not run["teacher_unchanged"]:
        raise ValueError("teacher changed during student training")
    np.savez_compressed(
        args.output / "test.npz",
        seed=seeds[test],
        position=pos[test],
        rank=ranks[test],
        start_kl=start_test["kl"],
        searched=panel.searched[test],
        q_gap=panel.gaps[test],
        target_step=panel.target_step[test],
        **final,
    )
    write_json(args.output / "results.json", run)


def paired_gain(reference, candidate, seeds, ranks, samples=5000):
    """Root-weighted gain. Resample entire games within their collection rank."""
    ref_total = np.zeros(samples, np.float64)
    new_total = np.zeros_like(ref_total)
    row_count = np.zeros_like(ref_total)
    rng = np.random.default_rng(3131127)
    for rank in np.unique(ranks):
        mask = ranks == rank
        games, ids = np.unique(seeds[mask], return_inverse=True)
        counts = np.bincount(ids)
        ref = np.bincount(ids, weights=reference[mask])
        new = np.bincount(ids, weights=candidate[mask])
        for lo in range(0, samples, 128):
            size = min(samples - lo, 128)
            draw = rng.integers(len(games), size=(size, len(games)))
            ref_total[lo : lo + size] += ref[draw].sum(1)
            new_total[lo : lo + size] += new[draw].sum(1)
            row_count[lo : lo + size] += counts[draw].sum(1)
    ref_mean, new_mean = (
        float(np.mean(v, dtype=np.float64)) for v in (reference, candidate)
    )
    return dict(
        kl_reduction=ref_mean - new_mean,
        relative_reduction=1 - new_mean / ref_mean,
        kl_ci95=np.quantile(
            (ref_total - new_total) / row_count, [0.025, 0.975]
        ).tolist(),
        relative_ci95=np.quantile(1 - new_total / ref_total, [0.025, 0.975]).tolist(),
    )


def report(folders, output):
    runs, rows = {}, {}
    for folder in folders:
        run = json.loads((folder / "results.json").read_bytes())
        key = (run["depth"], run["fraction"], run["batch"])
        if key in runs or not run["teacher_unchanged"]:
            raise ValueError("expected distinct, completed student-only fits")
        runs[key] = run
        with np.load(folder / "test.npz", allow_pickle=False) as shard:
            rows[key] = dict(shard)
    base = runs[2, 1.0, 512]
    reference = rows[2, 1.0, 512]
    for key, run in runs.items():
        for field in (
            "teacher",
            "panel_sha",
            "lr",
            "microbatch",
            "split_seed",
        ):
            if run[field] != base[field]:
                raise ValueError(f"arms differ on {field}")
        if (
            run["optimizer_steps"] * run["batch"]
            != base["optimizer_steps"] * base["batch"]
        ):
            raise ValueError("arms used different sample budgets")
        for field in ("seed", "position", "rank", "searched", "target_step", "q_gap"):
            np.testing.assert_array_equal(reference[field], rows[key][field])
        np.testing.assert_allclose(
            reference["start_kl"], rows[key]["start_kl"], atol=1e-5, rtol=1e-5
        )

    def gain(a, b):
        return paired_gain(
            rows[a]["kl"], rows[b]["kl"], reference["seed"], reference["rank"]
        )

    searched = reference["searched"]
    large = np.quantile(reference["q_gap"][searched], 0.75)
    sections = {
        "target": reference["target_step"],
        "other": ~reference["target_step"],
        "upper_quartile_q_gap": searched & (reference["q_gap"] >= large),
    }
    result = dict(
        frozen_teacher=base["teacher"],
        inputs=base["inputs"],
        panel_sha=base["panel_sha"],
        full_depth_gain=gain((2, 1.0, 512), (3, 1.0, 512)),
        quarter_depth_gain=gain((2, 0.25, 512), (3, 0.25, 512)),
        data_gain_2=gain((2, 0.25, 512), (2, 1.0, 512)),
        data_gain_3=gain((3, 0.25, 512), (3, 1.0, 512)),
        test_games=int(len(np.unique(reference["seed"]))),
        q_gap_q75=float(large),
        arms=[],
    )
    result["batch_comparisons"] = []
    for depth, fraction, batch in sorted(runs):
        if batch == 512 or fraction != 1.0:
            continue
        small, large = (depth, 1.0, 512), (depth, 1.0, batch)
        small_by_step = {r["step"]: r["validation"]["kl"] for r in runs[small]["curve"]}
        end = runs[large]["curve"][-1]
        result["batch_comparisons"].append(
            dict(
                depth=depth,
                batch=batch,
                paired_test_gain=gain(small, large),
                common_steps=end["step"],
                val_kl_at_common_steps=[
                    small_by_step[end["step"]],
                    end["validation"]["kl"],
                ],
                paired_depth_gain=gain((2, 1.0, batch), (3, 1.0, batch))
                if depth == 3 and (2, 1.0, batch) in runs
                else None,
            )
        )
    for key, run in sorted(runs.items()):
        result["arms"].append(
            {
                **{k: v for k, v in run.items() if k != "inputs"},
                "sections": {
                    name: dict(
                        rows=int(mask.sum()),
                        **summarize(
                            {k: rows[key][k][mask] for k in ("kl", "tv", "match")}
                        ),
                    )
                    for name, mask in sections.items()
                    if mask.any()
                },
            }
        )
    write_json(output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    collect_args = commands.add_parser("collect")
    collect_args.add_argument("checkpoint", type=Path)
    collect_args.add_argument("output", type=Path)
    collect_args.add_argument("--horizon", type=int, default=256)
    collect_args.add_argument("--min-roots", type=int, default=370000)
    fit_args = commands.add_parser("fit")
    fit_args.add_argument("checkpoint", type=Path)
    fit_args.add_argument("output", type=Path)
    fit_args.add_argument("panels", type=Path, nargs="+")
    fit_args.add_argument("--depth", type=int, choices=(2, 3), required=True)
    fit_args.add_argument("--lr", type=float, required=True)
    fit_args.add_argument(
        "--epochs",
        type=int,
        default=4,
        help="optimizer budget in passes over the FULL training partition",
    )
    fit_args.add_argument("--fraction", type=float, choices=(0.25, 1.0), default=1.0)
    fit_args.add_argument("--batch", type=int, default=512)
    fit_args.add_argument(
        "--microbatch",
        type=int,
        default=512,
        help="physical rows per backward pass; Adam steps once per effective batch",
    )
    fit_args.add_argument("--seed", type=int, default=3131126)
    rep = commands.add_parser("report")
    rep.add_argument("output", type=Path)
    rep.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if args.mode == "collect":
        collect(args.checkpoint, args.output, args.horizon, args.min_roots)
    elif args.mode == "fit":
        fit(args)
    else:
        report(args.folders, args.output)


if __name__ == "__main__":
    main()
