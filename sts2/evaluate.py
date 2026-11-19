"""Evaluate frozen policies on seeded whole games, optionally with the training search."""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import Generation, load_rank
from .policy import predict, restore_policy
from .game.vocab import PHASE_VOCAB_INDEX
from .search.randoms import GameRandomStreams


DEFAULT_SEARCH_UPPER_TEMPERATURE = 0.5


def evaluate(checkpoint, seed, max_actions, device):
    from .session import Session

    if max_actions < 1:
        raise ValueError("positive action budget required")
    state = load_rank(checkpoint, 0)
    core, _ = restore_policy(checkpoint, device=device, optimizer=False)
    game = Session(state["model"])
    try:
        observation = game.reset(seed)
        for step in range(1, max_actions + 1):
            actions, _ = predict(core, {k: v[None] for k, v in observation.items()}, game.env.action_masks()[None])
            observation, _, terminated, truncated, _ = game.step(actions[0])
            if terminated or truncated:
                break
        return dict(seed=seed, actions=step, terminated=terminated, truncated=truncated,
                    budget_exhausted=not (terminated or truncated), **game.previous)
    finally:
        game.close()


class FrozenStreams(GameRandomStreams):
    def __init__(self, seed, first_seed, observations, temperature):
        super().__init__(seed, first_seed, len(observations))
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("upper temperature must be finite and positive")
        self.observations = observations
        self.temperature = temperature

    def action(self, index, probabilities):
        phase = self.observations[index]["phase"][0]
        if self.temperature != 1.0 and phase != PHASE_VOCAB_INDEX["combat"]:
            p = np.asarray(probabilities, dtype=np.float64)
            probabilities = (p / p.max()) ** (1 / self.temperature)
        return super().action(index, probabilities)


def evaluate_search(checkpoint, kernels, *, seed, policy_seed, games, rank, max_actions,
                    seconds, upper_temperature=DEFAULT_SEARCH_UPPER_TEMPERATURE, action_value_tolerance=None,
                    combat_exit_evaluator="learned"):
    from .learning.collect import FightOpeningAnchors, collect
    from .search.split_service import search_service_type
    from .search.support import state_digest
    from .session import Session
    from .train import full_search_config

    if min(max_actions, seconds, games) < 1 or min(seed, policy_seed) < 0:
        raise ValueError("expected nonnegative seeds and positive game count and budgets")
    if combat_exit_evaluator not in ("learned", "hp-boss-win", "learned-hp-only"):
        raise ValueError("unknown combat exit evaluator")
    generation = Generation(checkpoint)
    model = generation.rank(rank)["model"]
    cfg = full_search_config(model["deck_search_config"], action_value_tolerance)
    cfg["combat_exit_evaluator"] = combat_exit_evaluator
    if combat_exit_evaluator == "learned-hp-only":
        cfg["fight_openings"] = FightOpeningAnchors(games)
    core, _ = restore_policy(generation, rank, device="cuda", optimizer=False)
    policy = torch.nn.Module()
    policy.core = core
    policy.eval()
    digest = state_digest(policy.state_dict())
    sessions, first = [], {}
    started = time.monotonic()
    previous_env = {k: os.environ.get(k) for k in ("STS_FULL480_ARTIFACT_DIR", "STS_FULL480_RUN_DIR")}
    searched = np.zeros(games, dtype=np.int64)
    actions = np.zeros(games, dtype=np.int64)
    os.environ["STS_FULL480_ARTIFACT_DIR"] = str(Path(kernels).resolve())
    try:
        for _ in range(games):
            sessions.append(Session(model))
        obs = [game.reset(seed + i) for i, game in enumerate(sessions)]
        seeds = [int(game.env.thick.gc.seed) for game in sessions]
        rng = FrozenStreams(policy_seed, seed, obs, upper_temperature)
        starts = np.ones(games, bool)
        with tempfile.TemporaryDirectory(prefix="sts2-frozen-") as runtime:
            os.environ["STS_FULL480_RUN_DIR"] = runtime
            service = search_service_type(games)(
                games, generation.root.resolve(), expected_digest=digest, frozen_policy=policy,
                prototypes=obs[0], budget_cap=1024, frame=min(games * 1024, 32768), tile=16384,
            )
            try:
                for offset in range(0, max_actions, 64):
                    length = min(64, max_actions - offset)
                    counts, episodes = collect(
                        service, sessions, obs, starts, rng, length, config=cfg,
                        report=lambda event: None, deadline=started + seconds,
                        bootstrap=None, first_game_slots=[i not in first for i in range(games)],
                    )
                    actions += counts.actions
                    searched += counts.search_roots
                    for ep in episodes:
                        i = ep["slot"]
                        if i in first or ep["seed"] != seed + i:
                            raise RuntimeError("first episode seed changed")
                        if ep["steps"] != actions[i] or not 0 < counts.actions[i] <= length:
                            raise RuntimeError("first episode length disagrees with the collection clock")
                        first[i] = dict(seed=seeds[i], win=int(ep["won"]), floor=ep["floor"],
                                        act=ep["act"], outcome=ep["outcome"], actions=ep["steps"],
                                        truncated=ep["truncated"])
                    if len(first) == games:
                        break
            except BaseException:
                service.close(cancel="frozen evaluation interrupted")
                raise
            else:
                service.close()
                status = service.status
                if not status["weights_unchanged"]:
                    raise RuntimeError("frozen search worker modified the policy")
                search_work = status["pool"]["counts"]
                if search_work.get("roots", 0) != int(searched.sum()):
                    raise RuntimeError("worker and first-game search root counts disagree")
                if combat_exit_evaluator == "hp-boss-win" and (
                    search_work.get("manual_exit_leaves", 0) + search_work.get("cuts", 0)
                    != search_work.get("simulations", 0)
                ):
                    raise RuntimeError("unaccounted manual combat search leaves")
                if combat_exit_evaluator == "learned-hp-only" and (
                    search_work.get("hp_only_anchor_leaves", 0) + search_work.get("hp_only_deaths", 0)
                    + search_work.get("cuts", 0) != search_work.get("simulations", 0)
                ):
                    raise RuntimeError("unaccounted HP-only combat search leaves")
    finally:
        for key, previous in previous_env.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        for game in sessions:
            game.close()
    return dict(
        format="sts2.frozen-search/1", rank=rank, seed=seed, policy_rng_seed=policy_seed,
        game_seeds=seeds, first_completed=first, games=games,
        environment_actions=int(actions.sum()), search_roots=int(searched.sum()),
        search_leaves=int(search_work.get("simulations", 0)),
        combat_exit_evaluator=combat_exit_evaluator, manual_exit_leaves=int(search_work.get("manual_exit_leaves", 0)),
        depth_cutoffs=int(search_work.get("cuts", 0)),
        hp_only_anchor_leaves=int(search_work.get("hp_only_anchor_leaves", 0)),
        hp_only_deaths=int(search_work.get("hp_only_deaths", 0)),
        masked_fights=cfg["fight_openings"].fights if "fight_openings" in cfg else 0,
        simulator_transitions=int(search_work.get("actual_transitions", 0)),
        natural=sum(not row["truncated"] for row in first.values()),
        wins=sum(row["win"] for row in first.values()), unfinished=games-len(first),
        max_actions_per_slot=max_actions, updates=0, model_digest=digest,
        tolerance=cfg["action_value_tolerance"], upper_temperature=upper_temperature,
        search_budget=[cfg["normal_budget"], cfg["normal_budget"], cfg["boss_budget"]],
        action_selection=cfg["action_selection"], value_mix=0.0, seconds=time.monotonic()-started,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-actions", type=int, default=6000)
    p.add_argument("--device", help="device for greedy policy evaluation")
    p.add_argument("--kernels", type=Path, help="enable the CUDA battle search")
    p.add_argument("--games", type=int, default=1)
    p.add_argument("--policy-seed", type=int, default=0)
    p.add_argument("--rank", type=int, default=0, choices=range(4))
    p.add_argument("--seconds", type=int, default=2400)
    p.add_argument("--upper-temperature", type=float,
                   help=f"noncombat sampling temperature with --kernels (default {DEFAULT_SEARCH_UPPER_TEMPERATURE})")
    p.add_argument("--action-value-tolerance", type=float)
    p.add_argument("--combat-exit-evaluator", choices=("learned", "hp-boss-win", "learned-hp-only"), default="learned",
                   help="checkpoint anchor, ordinary HP/binary boss victory, or checkpoint anchor with only HP varying")
    p.add_argument("--output", type=Path, help="also save the JSON result at a new path")
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("--output must be a new path")
    torch.set_num_threads(2)
    if args.kernels:
        if args.device not in (None, "cuda"):
            p.error("battle search requires CUDA")
        result = evaluate_search(
            args.checkpoint, args.kernels, seed=args.seed, policy_seed=args.policy_seed,
            games=args.games, rank=args.rank, max_actions=args.max_actions, seconds=args.seconds,
            upper_temperature=DEFAULT_SEARCH_UPPER_TEMPERATURE if args.upper_temperature is None else args.upper_temperature,
            action_value_tolerance=args.action_value_tolerance,
            combat_exit_evaluator=args.combat_exit_evaluator,
        )
    else:
        if (args.games != 1 or args.rank or args.policy_seed or args.upper_temperature not in (None, 1.0)
                or args.action_value_tolerance is not None or args.combat_exit_evaluator != "learned"):
            p.error("batch and sampling options require --kernels")
        result = evaluate(args.checkpoint, args.seed, args.max_actions, args.device or "cpu")
    text = json.dumps(result)
    if args.output:
        with args.output.open("x") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
