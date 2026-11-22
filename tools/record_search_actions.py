"""Record the real actions of a frozen legacy policy with its full combat search."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from sts2.checkpoint import Generation, observation_digest, sha256
from sts2.decision.temperature import training_temperature
from sts2.learning.collect import collect, stack
from sts2.policy import restore_policy
from sts2.search.randoms import GameRandomStreams
from sts2.search.support import state_digest
from sts2.session import Session
from sts2.train import full_search_config, log, tail_values


def restore_games(state):
    games = [Session(state["model"]) for _ in state["environment"]["states"]]
    obs = [g.restore(s) for g, s in zip(games, state["environment"]["states"], strict=True)]
    if observation_digest(stack(obs)) != observation_digest(state["model"]["_last_obs"]):
        raise ValueError("initial observations differ from the saved games")
    return games, obs


def action_digest(actions):
    return hashlib.sha256(np.asarray(actions, dtype="<i4").tobytes()).hexdigest()


def shared_digest(observations, keys):
    return observation_digest({k: observations[k] for k in keys})


def time_old_roots(owner, games, obs, cfg, tape, checkpoint):
    """Submit the same first real roots in one group, using the token search's world seeds."""
    from copy import deepcopy
    from sts2.decision.deck_latent import RunContextEncoder
    from sts2.search.decision import root_request

    with np.load(tape, allow_pickle=False) as rows:
        active = np.flatnonzero(rows["searched"][0]).tolist()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)["rng"][-2]
    references = None
    elapsed = []
    for repeat in range(5):
        random = np.random.default_rng()
        random.bit_generator.state = deepcopy(saved)
        start = time.perf_counter()
        roots, loads = {}, {}
        for i in active:
            boss = bool(obs[i]["combat_is_boss"].any())
            nonce = int(random.integers(2**63 - 1))
            random.permutation(int(obs[i]["combat_legal"].sum()))
            request = root_request(
                games[i].env,
                obs[i],
                nonce,
                cfg["boss_budget"] if boss else cfg["normal_budget"],
                boss=boss,
            )
            loads[i] = request["snapshot"]
            request["observation"] = {
                k: obs[i][k] for k in (*RunContextEncoder.keys, "run_keys", "ascension")
            }
            roots[i] = request
        owner.arena.load(loads)
        for i, root in roots.items():
            root["mirror"] = (i, *owner.arena.versions[i])
        owner.submit(roots)
        replies = {}
        while len(replies) < len(roots):
            replies.update(owner.receive(0.001))
        wall = time.perf_counter() - start
        owner.arena.drop(active)
        digest = state_digest({i: (r["visits"], r["values"]) for i, r in replies.items()})
        if references is not None and digest != references:
            raise ValueError("legacy roots changed across repetitions")
        references = digest
        if repeat:
            elapsed.append(wall)
    owner.close()
    return dict(
        roots=len(active),
        boss_roots=sum(int(obs[i]["combat_is_boss"].any()) for i in active),
        leaves=sum(int(np.sum(r["visits"])) for r in replies.values()),
        results_sha256=references,
        warm_wall_seconds=elapsed,
        median_seconds=float(np.median(elapsed)),
        owner_counts_five_runs=dict(owner.status["pool"]["counts"]),
    )


def record(args):
    from sts2.search.split_service import search_service_type

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    generation = Generation(args.source)
    state = generation.rank(args.rank)
    model = state["model"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    os.environ["STS_FULL480_ARTIFACT_DIR"] = str(args.kernels.resolve())
    os.environ["STS_FULL480_RUN_DIR"] = str(args.output.parent / "old-search")
    policy = torch.nn.Module()
    policy.core, _ = restore_policy(generation, args.rank, optimizer=False)
    policy.eval()
    games, obs = restore_games(state)
    n = len(games)
    streams = GameRandomStreams(model["seed"], 0, n)
    streams.load_state_dict(model["_independent_rollout_rng"])
    starts = model["_last_episode_starts"].copy()
    cfg = full_search_config(model["deck_search_config"])
    temp = training_temperature(model, None)
    template = Session(None)
    keys = sorted(template.keys)
    template.close()
    owner_type = search_service_type(n)
    started = time.perf_counter()
    owner = owner_type(
        n,
        args.source,
        expected_digest=state_digest(policy.state_dict()),
        frozen_policy=policy,
        prototypes=obs[0],
        budget_cap=cfg["boss_budget"],
        frame=min(n * 1024, 32768),
        tile=16384,
        shared_gpu_pids=args.shared_gpu_pid,
    )
    ready = time.perf_counter()
    if args.first_root_tape:
        if args.token_checkpoint is None:
            raise ValueError("the token checkpoint supplies paired world seeds")
        try:
            result = time_old_roots(
                owner, games, obs, cfg, args.first_root_tape, args.token_checkpoint
            )
        except BaseException:
            if not getattr(owner, "closed", False):
                owner.close(cancel="first root timing interrupted")
            raise
        finally:
            for game in games:
                game.close()
        args.output.write_text(json.dumps(result, allow_nan=False))
        log(dict(event="old_roots_timed", **result))
        return
    log(dict(event="recording", slots=n, horizon=args.steps, round=generation.meta["round"]))
    try:
        buf, episodes = collect(
            owner,
            games,
            obs,
            starts,
            streams,
            args.steps,
            config=cfg,
            upper_temperature=temp,
            report=log,
            deadline=float("inf"),
            bootstrap=lambda o: float(tail_values(policy.core, stack([o]))[0]),
        )
    except BaseException:
        owner.close(cancel="action capture interrupted")
        raise
    else:
        owner.close()
    finished = time.perf_counter()
    counts = dict(owner.status["pool"]["counts"])
    if counts.get("roots", 0) != int(buf.searched.sum()):
        raise RuntimeError("legacy search count disagrees with the rollout")
    actions = buf.actions.astype("<i4")
    evidence = dict(
        format=1,
        source_round=generation.meta["round"],
        rank=args.rank,
        slots=n,
        horizon=args.steps,
        source_manifest=sha256(args.source / "manifest.json"),
        source_policy=generation.meta["files"]["policy.pt"],
        upper_temperature=temp,
        value_tolerance=cfg["action_value_tolerance"],
        budget=[cfg["normal_budget"], cfg["boss_budget"]],
        actions_sha256=action_digest(actions),
        keys=keys,
        observations_sha256=shared_digest(buf.obs, keys),
        final_sha256=shared_digest(stack(obs), keys),
        games=len(episodes),
        searched_roots=int(buf.searched.sum()),
        boss_roots=int((buf.searched & buf.obs["combat_is_boss"].any(-1)).sum()),
        search=counts,
        owner=owner_type.__name__,
        seconds=finished - started,
        setup_seconds=ready - started,
        shared_gpu_pids=args.shared_gpu_pid,
        optimizer_updates=0,
    )
    temp_path = args.output.with_suffix(".partial")
    with temp_path.open("wb") as out:
        np.savez_compressed(
            out, actions=actions, searched=buf.searched, metadata=json.dumps(evidence)
        )
    temp_path.replace(args.output)
    log(
        dict(event="recorded", **{k: v for k, v in evidence.items() if k not in ("keys", "search")})
    )
    for game in games:
        game.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("kernels", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--steps", type=int, default=768)
    parser.add_argument("--shared-gpu-pid", action="append", type=int, default=[])
    parser.add_argument("--first-root-tape", type=Path)
    parser.add_argument("--token-checkpoint", type=Path)
    record(parser.parse_args())
