"""Compare authentic and shuffled action Qs in paired complete token-policy games."""

import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.decision.upper_tokens import EXIT
from sts2.learning.token_ppo import TokenAgent, TokenConfig, device_obs
from sts2.learning.token_rollout import stacked
from sts2.session import Session
from sts2.token_train import weight_vector


def stream(seed, turn, purpose):
    return np.random.default_rng(np.random.SeedSequence([seed, turn, purpose]))


def shuffle_scores(means, visits, rng):
    result = means.copy()
    seen = np.flatnonzero(visits)
    result[seen] = means[rng.permutation(seen)]
    return result


class RootStreams:
    """Supply the production dispatcher's two draws from each root's own stream."""

    def __init__(self, roots, purpose=1):
        self.generators = iter(stream(g.seed, len(g.actions), purpose) for g in roots)
        self.active = None

    def integers(self, high):
        assert self.active is None
        self.active = next(self.generators)
        return self.active.integers(high)

    def permutation(self, count):
        assert self.active is not None
        perm = self.active.permutation(count)
        self.active = None
        return perm

    def check(self):
        assert self.active is None and next(self.generators, None) is None


class Game:
    def __init__(self, seed, arm, split, previous=None):
        self.seed, self.arm = seed, arm
        self.session = Session(None, split_targets=split)
        self.obs = self.session.reset(seed)
        self.reward, self.done, self.censored = 0.0, False, False
        self.actions, self.transitions, self.work = [], 0, Counter()
        if previous is not None:
            for action in previous["actions"]:
                self.step(action)
            assert self.record()["digest"] == previous["digest"]
            assert self.reward == previous["reward"] and self.done == previous["done"]
            self.work.update(previous["work"])

    def step(self, action):
        assert not self.done and self.obs["combat_legal"][action]
        self.obs, reward, term, trunc, info = self.session.step(action)
        self.transitions += int(info.get("simulator_transition") is not False)
        self.reward += float(reward)
        self.censored = bool(trunc or info.get("dead_screen"))
        self.done = bool(term or self.censored)
        self.actions.append(int(action))

    def needs_search(self):
        return (
            self.obs["phase"][0] == EXIT
            and not self.obs["combat_exit_anchor"].any()
            and self.obs["combat_legal"].sum() > 1
            and "Runic Dome" not in self.session.env.thick.gc.relic_ids()
        )

    def record(self):
        pos = self.session._position()
        won = (
            (pos["act"] > 3 or pos["outcome"] == "PLAYER_VICTORY")
            if self.done and not self.censored
            else None
        )
        return dict(
            seed=self.seed,
            arm=self.arm,
            reward=self.reward,
            done=self.done,
            censored=self.censored,
            won=won,
            **pos,
            actions=self.actions,
            transitions=self.transitions,
            work=dict(self.work),
            digest=observation_digest(self.obs),
        )


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, separators=(",", ":"), allow_nan=False), encoding="utf-8"
    )
    tmp.replace(path)


@torch.no_grad()
def run(args):
    from sts2.search.token_search import TokenSearch

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sig = saved["signature"]
    split = sig.get("split_targets", False)
    assert split and saved["round"] == args.round
    cfg = replace(TokenConfig(**sig["config"]), slots=args.slots)
    assert args.round + 1 >= cfg.anchor_round
    seeds = np.random.default_rng(args.seed).integers(0, 2**31 - 1, args.pairs).tolist()
    assert len(set(seeds)) == len(seeds)
    old = json.loads(args.output.read_bytes()) if args.output.is_file() else {}
    previous = {(g["seed"], g["arm"]): g for g in old.get("games", [])}
    games = [
        Game(s, arm, split, previous.get((s, arm)))
        for s in seeds
        for arm in ("true", "shuffled")
    ]
    model = TokenAgent.from_checkpoint(
        games[0].session.env.observation_space, saved
    ).eval()
    weight = hashlib.sha256(weight_vector(model).numpy()).hexdigest()
    if weight != args.weight_sha256:
        raise ValueError("checkpoint weight digest mismatch")
    if saved.get("precision", {}).get("search_teacher") != "float32":
        raise ValueError("this experiment expects FP32 search")
    model.cuda()
    del saved
    engine = TokenSearch(model, cfg, np.random.default_rng(0))
    counts = Counter(old.get("search", {}))
    meta = dict(
        version=1,
        run_id=sig["run_id"],
        round=args.round,
        weight=weight,
        seed=args.seed,
        seeds=seeds,
        normal_budget=cfg.normal_budget,
        boss_budget=cfg.boss_budget,
    )
    if old and old["meta"] != meta:
        raise ValueError("different paired experiment at output path")

    def save():
        write(
            args.output,
            dict(meta=meta, games=[g.record() for g in games], search=dict(counts)),
        )

    save()
    print(
        "Seeds:",
        seeds,
        "round:",
        args.round,
        "GPU:",
        torch.cuda.get_device_name(),
        flush=True,
    )
    started = time.monotonic()
    try:
        while live := [g for g in games if not g.done]:
            groups = {}
            for g in live:
                groups.setdefault((g.seed, tuple(g.actions)), []).append(g)
            representatives = [
                group[0] for group in groups.values() if group[0].needs_search()
            ]
            results = {}
            for start in range(0, len(representatives), args.slots):
                roots = representatives[start : start + args.slots]
                engine.random = RootStreams(roots)
                q, v, work = engine(
                    [g.session for g in roots], stacked([g.obs for g in roots])
                )
                engine.random.check()
                counts.update(
                    {
                        k: int(work[k])
                        for k in (
                            "search_roots",
                            "search_boss_roots",
                            "search_leaves",
                            "search_transitions",
                            "search_game_actions",
                        )
                    }
                )
                for g, means, visits in zip(roots, q, v, strict=True):
                    budget = (
                        cfg.boss_budget
                        if g.obs["combat_is_boss"].any()
                        else cfg.normal_budget
                    )
                    assert visits.sum() == budget and np.array_equal(
                        visits > 0, g.obs["combat_legal"].astype(bool)
                    )
                    group = groups[g.seed, tuple(g.actions)]
                    if len(group) > 1:
                        assert observation_digest(group[0].obs) == observation_digest(
                            group[1].obs
                        )
                    for h in group:
                        h.work.update(
                            roots=1,
                            leaves=int(visits.sum()),
                            boss_roots=int(budget == cfg.boss_budget),
                        )
                        scores = means
                        if h.arm == "shuffled":
                            scores = shuffle_scores(
                                means, visits, stream(h.seed, len(h.actions), 2)
                            )
                            h.work["effective_shuffles"] += int(
                                not np.array_equal(scores, means)
                            )
                        results[h] = (scores, visits > 0)
            batch = stacked([g.obs for g in live])
            legal = batch["combat_legal"]
            batch["search_mean"] = np.zeros_like(legal, dtype=np.float32)
            batch["search_seen"] = np.zeros_like(legal, dtype=bool)
            for i, g in enumerate(live):
                if g in results:
                    batch["search_mean"][i], batch["search_seen"][i] = results[g]
            logits, _ = model.teacher(device_obs(batch, "cuda"))
            cdf = np.exp(
                logits.float().log_softmax(1).cpu().numpy().astype(np.float64)
            ).cumsum(1)
            for g, values in zip(live, cdf, strict=True):
                u = stream(g.seed, len(g.actions), 0).random()
                g.step(int((values <= u * values[-1]).sum()))
                if g.censored:
                    raise RuntimeError(
                        f"non-natural endpoint: {g.seed}, {g.arm}, step {len(g.actions)}"
                    )
            turn = max(len(g.actions) for g in live)
            if turn % 10 == 0 or any(g.done for g in live):
                save()
                print(
                    f"decision {turn}, finished {sum(g.done for g in games)}/{len(games)}, roots {counts['search_roots']}, {time.monotonic() - started:.1f}s",
                    flush=True,
                )
        save()
    finally:
        engine.close()
        for g in games:
            g.session.env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--weight-sha256", required=True)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--seed", type=int, default=202611250212)
    p.add_argument("--slots", type=int, default=2)
    run(p.parse_args())
