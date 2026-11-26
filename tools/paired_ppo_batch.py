"""Compare two effective batch sizes on one unmodified distributed rollout and independent games."""

import argparse
from collections import Counter, deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from sts2.learning.cluster import Cluster
from sts2.learning.token_ppo import (
    TokenAgent,
    TokenConfig,
    device_obs,
    evaluate_screen,
    normalize_advantages,
    screens,
    token_optimizers,
    update_tokens,
)
from sts2.learning.token_rollout import collect_tokens
from sts2.search.run_device import optimizer_stack
from sts2.search.token_search import TokenSearch
from sts2.session import Session
from sts2.token_train import gather, restore_optimizer, weight_vector
from tools.student_distill_holdout import digest, write_json


def sample(agent, ck, cfg, fresh_seed=None, journals=None):
    games = [Session(None, split_targets=True) for _ in range(cfg.slots)]
    search = None
    try:
        if fresh_seed is None:
            obs = [g.restore(s) for g, s in zip(games, ck["games"], strict=True)]
            streams = [np.random.default_rng() for _ in ck["rng"]]
            for stream, state in zip(streams, ck["rng"], strict=True):
                stream.bit_generator.state = state
            starts, balances = ck["starts"].copy(), ck["balances"].copy()
        else:
            seq = np.random.SeedSequence([fresh_seed, ck["rank"]])
            worlds, choices = seq.spawn(2)
            obs = [
                g.reset(int(s.generate_state(1, dtype=np.uint64)[0]) % (2**63 - 1))
                for g, s in zip(games, worlds.spawn(cfg.slots), strict=True)
            ]
            streams = [np.random.default_rng(s) for s in choices.spawn(cfg.slots + 2)]
            starts, balances = np.ones(cfg.slots, bool), np.zeros(cfg.slots)
        search = TokenSearch(
            agent, cfg, streams[-2], batch_completed_roots=True, step_batch=8
        )
        buf, counts, _ = collect_tokens(
            agent,
            games,
            obs,
            starts,
            balances,
            deque(maxlen=100),
            cfg,
            ck["round"] + 1,
            streams[:-2],
            lambda _: None,
            search=search.sample_with_timings,
            reuse_target_observation=True,
        )
        if journals is not None:
            torch.save(
                dict(
                    signature=ck["signature"],
                    rank=ck["rank"],
                    round=ck["round"],
                    games=[g.snapshot(o) for g, o in zip(games, obs, strict=True)],
                ),
                journals,
            )
        return buf, {
            k: int(counts[k])
            for k in (
                "transitions",
                "search_roots",
                "search_leaves",
                "search_game_actions",
                "search_transitions",
            )
        }
    finally:
        if search is not None:
            search.close()
        for game in games:
            game.close()


def clipped_gain(advantage, ratio, clip):
    """Change in the PPO surrogate relative to the rollout policy on the sampled action."""
    return torch.minimum(advantage * ratio, advantage * ratio.clamp(1 - clip, 1 + clip)) - advantage


@torch.no_grad()
def measure(agent, buf, cfg, cluster):
    phase = screens(buf.obs).ravel()
    rows = len(phase)
    advantage = normalize_advantages(
        buf.advantages,
        phase,
        separate=cfg.combat_return == "dual-gae",
        exchange=cluster,
    )
    obs = {k: v.reshape(rows, *v.shape[2:]) for k, v in buf.obs.items()}
    totals = Counter()
    for screen in np.unique(phase):
        scope = "combat" if screen == EXIT else "anchor" if screen == -1 else "upper"
        selected = np.flatnonzero(phase == screen)
        for start in range(0, len(selected), 256):
            ids = selected[start : start + 256]
            part = device_obs({k: v[ids] for k, v in obs.items()}, "cuda")
            logits, value, root = evaluate_screen(
                agent.teacher, part, screen, capture=screen == EXIT
            )
            behavior = torch.from_numpy(buf.behavior.reshape(rows, -1)[ids]).cuda()
            legal = part["combat_legal"].bool()
            choice = legal.sum(1) > 1
            kl, _ = agent.student.policy_divergence(logits, legal, behavior)
            actions = torch.from_numpy(buf.actions.ravel()[ids]).cuda()
            old = torch.from_numpy(buf.logp.ravel()[ids]).cuda()
            ratio = (
                logits.log_softmax(1).gather(1, actions[:, None]).flatten() - old
            ).exp()
            adv = torch.from_numpy(advantage[ids]).cuda()
            gain = clipped_gain(adv, ratio, cfg.clip)
            target = torch.from_numpy(buf.returns.ravel()[ids]).cuda()
            totals[scope + "_rows"] += len(ids)
            totals[scope + "_choices"] += choice.sum().item()
            totals[scope + "_mse"] += (value.flatten() - target).square().sum().item()
            totals[scope + "_kl"] += kl.sum().item()
            totals[scope + "_surrogate_gain"] += gain[choice].sum().item()
            if root is not None:
                totals["student_kl"] += (
                    agent.student.distillation_rows(root, behavior)[0].sum().item()
                )
    all_ranks = gather(cluster, dict(totals))
    return {
        key: sum(r.get(key, 0.0) for r in all_ranks)
        for key in sorted(set().union(*all_ranks))
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("cluster", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--larger-batch", type=int, required=True)
    parser.add_argument("--fresh-seed", type=int, required=True)
    parser.add_argument("--cluster-id", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = TokenConfig(**ck["signature"]["config"])
    if cfg.epochs != 1 or args.larger_batch <= cfg.batch:
        raise ValueError("requires one pass and an increased effective batch")
    args.output.mkdir(exist_ok=True, parents=True)
    cluster = Cluster(args.cluster, args.cluster_id)
    try:
        if cluster.rank != ck["rank"] or cluster.world_size != ck["signature"]["world"]:
            raise ValueError("wrong checkpoint or cluster")
        game = Session(None, split_targets=True)
        try:
            agent = (
                TokenAgent.from_checkpoint(game.env.observation_space, ck).cuda().eval()
            )
        finally:
            game.close()
        start = weight_vector(agent)
        result = dict(
            start=digest(agent), round=ck["round"], fresh_seed=args.fresh_seed, arms={}
        )
        print("collecting independent games", flush=True)
        held, counts = sample(
            agent,
            ck,
            replace(cfg, horizon=192),
            args.fresh_seed,
            args.output / "fresh-games.pt",
        )
        result["held_work"] = gather(cluster, counts)
        print("collecting shared full rollout", flush=True)
        buf, counts = sample(agent, ck, cfg)
        result["train_work"] = gather(cluster, counts)
        with optimizer_stack("cuda"):
            result["before"] = measure(agent, held, cfg, cluster)
            for batch in (cfg.batch, args.larger_batch):
                agent.load_state_dict(ck["agent"])
                adam, muon = token_optimizers(agent, cfg, ck["signature"]["muon_lr"])
                # Adam's scalar step may stay on CPU and alias a loaded checkpoint tensor.
                restored = torch.load(
                    args.checkpoint, map_location="cpu", weights_only=False
                )
                restore_optimizer(agent, adam, restored, muon)
                del restored
                rng = np.random.default_rng()
                rng.bit_generator.state = ck["rng"][-1]
                agent.train()
                losses, steps, _ = update_tokens(
                    agent, adam, buf, replace(cfg, batch=batch), cluster, rng, muon=muon
                )
                hashes = gather(cluster, digest(agent))
                if len(set(hashes)) != 1:
                    raise RuntimeError("ranks disagree after update")
                agent.eval()
                row = dict(
                    steps=steps,
                    hash=hashes[0],
                    parameter_l2=float((weight_vector(agent) - start).norm()),
                    held=measure(agent, held, cfg, cluster),
                    training=gather(cluster, dict(losses)),
                )
                result["arms"][batch] = row
                write_json(args.output / "batch-results.json", result)
                print("completed paired batch", batch, steps, flush=True)
    finally:
        cluster.close()


if __name__ == "__main__":
    main()
