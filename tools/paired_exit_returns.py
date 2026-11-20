"""Score two reachable pre-reward fight exits, then play independent paired continuations."""
import argparse
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np


def replay_step(game, record):
    action, pending = record
    if pending is not None:
        game.env._nosl_cpp_pending = tuple(pending)
    if not game.env.action_masks()[action]:
        raise ValueError(f"illegal action in recorded branch: {action}")
    obs, reward, terminated, truncated, _ = game.step(action)
    if terminated or truncated:
        raise ValueError("expected a live pre-reward exit in this panel")
    return obs, reward


def prepare_pair(model, policy, case):
    import torch
    from sts2.checkpoint import observation_digest
    from sts2.learning.collect import stack
    from sts2.session import Session

    game = Session(model)
    try:
        obs = game.reset(int(case["seed"]))
        for record in case["prefix"]:
            obs, _ = replay_step(game, record)
        saved = game.snapshot(obs)
        if case["factual"][0][0] == case["alternative_action"]:
            raise ValueError("the two first actions must differ")
        branches = []
        exit_obs = []
        paths = [case["factual"], [[case["alternative_action"], None]]]
        for path, expected_hp in zip(paths, (case["factual_hp"], case["alternative_hp"]), strict=True):
            obs = game.restore(saved)
            if observation_digest(obs) != saved["visible_observation_sha256"]:
                raise ValueError("decision replay mismatch")
            battle = game.env.thick.bc
            prefix_reward = 0.
            for steps, record in enumerate(path, 1):
                obs, reward = replay_step(game, record)
                prefix_reward += reward
                if obs["combat_exit_anchor"].any():
                    break
                if game.env.thick.bc is not battle:
                    raise ValueError("crossed the fight boundary without its anchor")
            else:
                raise ValueError("recorded path did not reach an exit")
            hp = int(game.env.thick.bc.to_dict()["player"]["hp"])
            if hp != expected_hp:
                raise ValueError(f"exit HP mismatch: {hp} vs {expected_hp}")
            branches.append(dict(snapshot=game.snapshot(obs), hp=hp, first_action=path[0][0],
                                 prefix_reward=prefix_reward, actions_to_exit=steps))
            exit_obs.append({key: value.copy() for key, value in obs.items()})
        device = next(policy.parameters()).device
        batch = {key: torch.as_tensor(value, device=device) for key, value in stack(exit_obs).items()}
        with torch.inference_mode():
            values = policy.actor_critic(batch)[1].flatten().cpu().tolist()
        for branch, value in zip(branches, values, strict=True):
            branch["anchor"] = value
        return saved["visible_observation_sha256"], branches
    finally:
        game.close()


def matched_streams(seed, block, pairs):
    from sts2.search.randoms import GameRandomStreams

    streams = GameRandomStreams(seed, 2 * block * pairs, 2 * pairs)
    for channel in (streams.upper, streams.search):
        for index in range(0, 2 * pairs, 2):
            channel[index + 1].bit_generator.state = channel[index].bit_generator.state
    return streams


def evaluate(args):
    import torch
    from sts2.checkpoint import Generation, observation_digest
    from sts2.learning.collect import collect
    from sts2.policy import restore_policy
    from sts2.search import split_service
    from sts2.search.service import GpuService
    from sts2.search.support import state_digest
    from sts2.session import Session
    from sts2.train import full_search_config

    class Continuation(Session):
        total_reward = 0.

        def step(self, action):
            result = super().step(action)
            self.total_reward += result[1]
            return result

    torch.set_num_threads(1)
    generation = Generation(args.checkpoint)
    model = generation.rank(0)["model"]
    core, _ = restore_policy(generation, device="cuda", optimizer=False)
    policy = torch.nn.Module()
    policy.core = core
    policy.eval()
    digest = state_digest(policy.state_dict())
    config = full_search_config(model["deck_search_config"], args.tolerance)
    with gzip.open(args.cases, "rt", encoding="utf-8") as stream:
        cases = json.load(stream)
    os.environ["STS_FULL480_ARTIFACT_DIR"] = str(args.kernels.resolve())
    args.runtime.mkdir(parents=True, exist_ok=True)
    os.environ["STS_FULL480_RUN_DIR"] = str(args.runtime.resolve())
    games, observations, metadata, roots = [], [], [], []
    try:
        for case in cases:
            root, branches = prepare_pair(model, core, case)
            roots.append(dict(case=case["case"], seed=case["seed"], step=case["step"],
                              encounter=case["encounter"], decision_digest=root,
                              branches=[{**{k: v for k, v in b.items() if k != "snapshot"},
                                         "exit_digest": b["snapshot"]["visible_observation_sha256"]}
                                        for b in branches]))
            for repeat in range(case["replicates_per_rank"]):
                for arm, branch in enumerate(branches):
                    game = Continuation(model)
                    games.append(game)
                    obs = game.restore(branch["snapshot"])
                    if observation_digest(obs) != branch["snapshot"]["visible_observation_sha256"]:
                        raise ValueError("continuation did not restore its own exit")
                    observations.append(obs)
                    metadata.append(dict(case=case["case"], repeat=repeat, arm=arm,
                                         start_step=game.steps))
        count = len(games)
        streams = matched_streams(args.seed, args.block, count // 2)
        starts = np.zeros(count, bool)
        active = np.ones(count, bool)
        actions = np.zeros(count, np.int64)
        searches = np.zeros(count, np.int64)
        print(f"READY {len(roots)} roots, {count} continuations", flush=True)
        deadline = time.monotonic() + args.seconds
        with torch.inference_mode():
            # Early frozen releases selected their 128-slot MPS owner inside evaluate_search.
            if hasattr(split_service, "search_service_type"):
                service_type = split_service.search_service_type(count)
            else:
                service_type = split_service.SplitService if count == 128 and os.getenv("STS_FULL480_MPS_PLANS") else GpuService
            service = service_type(
                count, generation.root.resolve(), expected_digest=digest, frozen_policy=policy,
                prototypes=observations[0], budget_cap=1024, frame=min(32768, count * 1024), tile=16384)
            try:
                while active.any():
                    counts, episodes = collect(service, games, observations, starts, streams, 64,
                                               config=config, report=lambda event: None, deadline=deadline,
                                               bootstrap=None, first_game_slots=active.tolist())
                    actions += counts.actions
                    searches += counts.search_roots
                    for ep in episodes:
                        i = ep["slot"]
                        if (not active[i] or ep["truncated"] or
                                ep["steps"] != metadata[i]["start_step"] + actions[i]):
                            raise ValueError(f"invalid paired end at slot {i}: {ep}")
                        active[i] = False
                        metadata[i].update(win=int(ep["won"]), future_return=games[i].total_reward,
                                           actions=int(actions[i]), searches=int(searches[i]))
                    print(f"FINISHED {count - active.sum()}/{count}", flush=True)
            except BaseException:
                service.close(cancel="paired continuation interrupted")
                raise
            service.close()
            if not service.status["weights_unchanged"]:
                raise ValueError("frozen policy changed")
            work = service.status["pool"]["counts"]
            if int(work["roots"]) != int(searches.sum()):
                raise ValueError("continuation search count mismatch")
        return dict(format="sts2.paired-exit-returns/1", policy=digest, block=args.block,
                    policy_seed=args.seed, tolerance=args.tolerance, upper_temperature=1.,
                    budget=[config["normal_budget"], config["normal_budget"], config["boss_budget"]],
                    roots=roots, continuations=metadata, actions=int(actions.sum()),
                    search_roots=int(searches.sum()), search_leaves=int(work["simulations"]),
                    simulator_transitions=int(work["actual_transitions"]), optimizer_updates=0)
    finally:
        for game in games:
            game.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("checkpoint", "cases", "kernels", "runtime", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--block", required=True, type=int)
    parser.add_argument("--seed", default=2026112101, type=int)
    parser.add_argument("--tolerance", default=.005, type=float)
    parser.add_argument("--seconds", default=1200, type=int)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(args)
    tmp = args.output.with_suffix(".part")
    tmp.write_text(json.dumps(result, allow_nan=False))
    os.replace(tmp, args.output)
