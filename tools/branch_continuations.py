"""Measure returns at factual, forced-action and literal GPU search exits under one frozen policy."""
import argparse
from collections import Counter
import copy
import gzip
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

if __package__:
    from .export_branch_leaves import load_model, replay_root
    from .paired_exit_returns import replay_step
else:
    from export_branch_leaves import load_model, replay_root
    from paired_exit_returns import replay_step
from sts2.checkpoint import observation_digest
from sts2.learning.collect import collect, stack
from sts2.search.randoms import GameRandomStreams
from sts2.session import Session


class PanelSession(Session):
    stop_at_exit = False
    total_reward = 0.

    def step(self, action):
        obs, reward, end, trunc, info = super().step(action)
        self.total_reward += reward
        if self.stop_at_exit and obs["combat_exit_anchor"].any() and not end and not trunc:
            # Stop the internal route-to-exit collector while the underlying game remains live.
            return obs, reward, True, False, dict(info, run_stats=self._position())
        return obs, reward, end, trunc, info


def fork(game):
    child = copy.copy(game)
    child.env = game.env.fork_run()
    # The archived policy runtime predates independent reward cursors on complete forks.
    if child.env._sequential_rewards is not None and child.env._sequential_rewards is game.env._sequential_rewards:
        child.env._sequential_rewards = copy.deepcopy(game.env._sequential_rewards)
    child.previous = dict(game.previous)
    child.total_reward = 0.
    child.stop_at_exit = False
    return child


def observation(game):
    full = game.env._obs()
    return {k: full[k] for k in game.keys}


def from_words(root, words):
    import gpu_search_bridge
    state = gpu_search_bridge.State(words)
    if not np.array_equal(state.snapshot()["words"], words):
        raise ValueError("native search tape failed its CPU round trip")
    game = fork(root)
    game.env.thick.bc = state.battle_copy()
    if not game.env.thick.bc.is_battle_over:
        raise ValueError("a cutoff has no fight-exit anchor")
    game.env._pending = game.env._multi = game.env._nosl_cpp_pending = None
    game.env._invalidate_backend_cache()
    game.env.thick._settle()
    game.previous = game._position()
    obs = observation(game)
    if not obs["combat_exit_anchor"].any():
        raise ValueError("restored live leaf lacks its pre-reward anchor")
    return game, obs


def write_json(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, allow_nan=False, separators=(",", ":")))
    tmp.replace(path)


def complete(service, games, observations, streams, active, config):
    active = np.array(active, dtype=bool, copy=True)
    starts = np.zeros(len(active), bool)
    actions = np.zeros(len(active), np.int64)
    searches = np.zeros_like(actions)
    completed = {}
    deadline = time.monotonic() + 1200
    while active.any():
        counts, episodes = collect(service, games, observations, starts, streams, 64, config=config,
                                   report=lambda event: None, deadline=deadline, bootstrap=None,
                                   first_game_slots=active.tolist())
        actions += counts.actions
        searches += counts.search_roots
        for ep in episodes:
            i = ep["slot"]
            if not active[i] or ep["truncated"]:
                raise ValueError(f"repeated or censored ending {ep}")
            active[i] = False
            completed[i] = ep
    return completed, actions, searches


def owner(args, policy, digest, prototype, count=128):
    from sts2.search.service import GpuService
    from sts2.search.split_service import SplitService
    service = SplitService if count == 128 and os.getenv("STS_FULL480_MPS_PLANS") else GpuService
    return service(count, args.checkpoint, expected_digest=digest, frozen_policy=policy, prototypes=prototype,
                   budget_cap=1024, frame=min(32768, count * 1024), tile=16384)


def forced_routes(args, model, policy, digest, config, roots):
    games, observations = [None] * len(roots), [None] * len(roots)
    streams = GameRandomStreams(args.seed, 0, len(roots))
    active = np.zeros(len(roots), bool)
    routes = {}
    for row in roots:
        if "exclusion" in row:
            continue
        i = row["slot"]
        game, _ = replay_root(model, row, PanelSession)
        games[i] = game
        game.stop_at_exit = True
        obs, _, end, trunc, _ = game.step(row["alternate"])
        if trunc:
            raise ValueError("forced first action hit time limit")
        observations[i] = obs
        active[i] = not end
        streams.upper[i].bit_generator.state = row["policy_rng"]
        streams.search[i].bit_generator.state = row["search_rng"]
    service = owner(args, policy, digest, next(o for o in observations if o is not None), len(roots))
    try:
        _, actions, searches = complete(service, games, observations, streams, active, config)
        for row in roots:
            if "exclusion" in row:
                continue
            i = row["slot"]
            game, obs = games[i], observations[i]
            journal = game.env._episode_action_journal[row["root_step"]:]
            live = bool(obs["combat_exit_anchor"].any())
            if len(journal) != 1 + actions[i] or not (live or game.env.thick.is_over):
                raise ValueError("incomplete forced path")
            routes[i] = dict(slot=i, live=live, suffix=[[a["action"], a.get("native_pending")] for a in journal],
                             exit_digest=observation_digest(obs) if live else None)
    except BaseException:
        service.close(cancel="forced route interrupted")
        raise
    finally:
        for game in games:
            if game is not None:
                game.close()
    service.close()
    if not service.status["weights_unchanged"] or service.status["pool"]["counts"]["roots"] != searches.sum():
        raise ValueError("forced-route counts disagree")
    write_json(args.output / "routes.json", dict(policy=digest, routes=routes, actions=int(actions.sum()) + len(routes),
                                                 work=service.status["pool"]["counts"]))


def actual_exit(root, suffix, expected):
    game = fork(root)
    for record in suffix:
        obs, _ = replay_step(game, record)
    if observation_digest(obs) != expected or not obs["combat_exit_anchor"].any():
        raise ValueError("actual path did not restore the original anchor")
    return game, obs


def transport_control(root, factual, obs):
    import gpu_search_bridge
    words = np.asarray(gpu_search_bridge.State(factual.env.thick.bc).snapshot()["words"], np.uint64)
    check, restored = from_words(root, words)
    reference = fork(factual)
    try:
        before = [k for k in obs if not np.array_equal(obs[k], restored[k])]
        choices = np.flatnonzero(reference.env.action_masks())
        if len(choices) != 1 or not np.array_equal(reference.env.action_masks(), check.env.action_masks()):
            raise ValueError("transport changed anchor Proceed")
        a, b = reference.step(choices[0]), check.step(choices[0])
        after = [k for k in a[0] if not np.array_equal(a[0][k], b[0][k])]
        if before or after or a[1:4] != b[1:4] or (not a[2] and not np.array_equal(reference.env.action_masks(), check.env.action_masks())):
            raise ValueError(f"transport changed settlement at {root.env.thick.gc.seed}: {a[1:4]} vs {b[1:4]}, {before}, {after}")
        return dict(before=before, after=after)
    finally:
        reference.close()
        check.close()


def make_exits(args, row, route, model, core):
    root, _ = replay_root(model, row, PanelSession)
    branches, details = {}, {}
    arm_names = ("natural", "forced", "search_chosen", "search_alternate")
    try:
        for arm, live, path, digest in (
                ("natural", "exit_step" in row, row["journal"][row["root_step"]:], row.get("exit_digest")),
                ("forced", route["live"], route["suffix"], route["exit_digest"])):
            details[arm] = dict(live=live, outcome="live" if live else "death")
            if live:
                branches[arm] = actual_exit(root, path, digest)
        control = None
        if "natural" in branches:
            control = transport_control(root, *branches["natural"])
        with np.load(args.leaves / f"{row['slot']}.npz") as tape:
            for i, arm in enumerate(arm_names[2:]):
                outcome = int(tape["outcomes"][i])
                live = outcome in (1, 3)
                details[arm] = dict(live=live, outcome=["cutoff", "win", "death", "escape"][outcome],
                                    native_value=float(tape["values"][i]))
                if live:
                    branches[arm] = from_words(root, tape[("chosen", "alternate")[i]])
                    if bool(branches[arm][1]["combat_exit_anchor"][1]) != (outcome == 3):
                        raise ValueError("restored combat outcome differs from the scored search job")
        if branches:
            batch = {k: torch.as_tensor(v, device=next(core.parameters()).device)
                     for k, v in stack([obs for _, obs in branches.values()]).items()}
            vals = core.actor_critic(batch)[1].flatten().cpu().tolist()
            for (arm, (game, obs)), value in zip(branches.items(), vals, strict=True):
                details[arm].update(value=details[arm].get("native_value", value), restored_value=value,
                                    hp=int(game.env.thick.bc.to_dict()["player"]["hp"]), digest=observation_digest(obs))
        return branches, details, control
    finally:
        root.close()


def measure(args, model, policy, digest, config, roots):
    routes = json.loads((args.forced / "routes.json").read_bytes())["routes"]
    leaf_index = {r["slot"]: r for r in json.loads((args.leaves / "index.json").read_bytes())["roots"]}
    roots = [r for r in roots if "exclusion" not in r]
    service = None
    total_actions = total_search = 0
    previous_work, archived_work = Counter(), Counter()
    try:
        for start in range(0, len(roots), 8):
            path = args.output / f"wave-{start // 8:02d}.json"
            if path.exists():
                saved = json.loads(path.read_bytes())
                if [r["seed"] for r in saved["roots"]] != [r["seed"] for r in roots[start:start+8]]:
                    raise ValueError("output directory contains a different root panel")
                if "work" not in saved or saved.get("policy") != digest or saved.get("seed") != args.seed:
                    raise ValueError("existing batch lacks matching sampling metadata or native work counts")
                archived_work.update(saved["work"])
                total_actions += sum(r["actions"] for r in saved["samples"])
                continue
            games, observations, ids = [None] * 128, [None] * 128, []
            streams = GameRandomStreams(args.seed, 0, 128)
            meta, samples = [], []
            try:
                for row in roots[start:start + 8]:
                    r = leaf_index[row["slot"]]
                    branches, detail, control = make_exits(args, row, routes[str(row["slot"])], model, policy.core)
                    try:
                        meta.append(dict(seed=row["seed"], slot=row["slot"], arms=detail, control=control,
                                         reproduced=r["reproduced"], q=r["q"]))
                        for arm, (source, obs) in branches.items():
                            for repeat in range(4):
                                i = len(ids)
                                ids.append((row["seed"], arm, repeat))
                                games[i], observations[i] = fork(source), obs
                                for kind, channel in enumerate((streams.upper, streams.search)):
                                    channel[i] = np.random.default_rng([args.seed, row["seed"], repeat, kind])
                    finally:
                        for game, _ in branches.values():
                            game.close()
                if ids:
                    if service is None:
                        service = owner(args, policy, digest, observations[0])
                    completed, actions, searches = complete(service, games, observations, streams,
                                                            np.arange(128) < len(ids), config)
                    for i, (seed, arm, repeat) in enumerate(ids):
                        ep = completed[i]
                        samples.append(dict(seed=seed, arm=arm, repeat=repeat, win=int(ep["won"]),
                                            future_return=games[i].total_reward, floor=ep["floor"],
                                            actions=int(actions[i]), searches=int(searches[i])))
                    total_actions += int(actions.sum())
                    total_search += int(searches.sum())
                current_work = Counter(service.statistics()["pool"]["counts"]) if service is not None else Counter()
                write_json(path, dict(roots=meta, samples=samples, work=dict(current_work - previous_work),
                                      policy=digest, seed=args.seed))
                previous_work = current_work
                print(f"finished wave {start // 8} with {len(samples)} natural ends", flush=True)
            finally:
                for game in games:
                    if game is not None:
                        game.close()
    except BaseException:
        if service is not None:
            service.close(cancel="panel continuations interrupted")
        raise
    if service is not None:
        service.close()
        work = service.status["pool"]["counts"]
        if not service.status["weights_unchanged"] or int(work["roots"]) != total_search:
            raise ValueError("continuation accounting mismatch")
        if Counter(work) != previous_work:
            raise ValueError("final service counts differ from completed batches")
    write_json(args.output / "work.json", dict(policy=digest, actions=total_actions,
               work=dict(archived_work + previous_work), optimizer_updates=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["forced", "measure"])
    for arg in ("checkpoint", "kernels", "roots", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("--forced", type=Path)
    p.add_argument("--leaves", type=Path)
    p.add_argument("--seed", default=2035321201, type=int)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True)
    os.environ.update(STS_FULL480_ARTIFACT_DIR=str(args.kernels), STS_FULL480_RUN_DIR=str(args.output))
    torch.set_num_threads(1)
    from sts2.train import full_search_config
    scout = json.loads(gzip.decompress(args.roots.read_bytes()))
    model, policy, digest = load_model(args.checkpoint, "cuda")
    if digest != scout["rollout"]["model_digest"]:
        raise ValueError("weights differ from sampled policy")
    with torch.inference_mode():
        (forced_routes if args.stage == "forced" else measure)(
            args, model, policy, digest, full_search_config(model["deck_search_config"], .005), scout["roots"])
