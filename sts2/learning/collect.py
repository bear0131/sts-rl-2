"""Collect real, position-indexed transitions with a frozen paired-search service."""

import time
from typing import NamedTuple

import numpy as np
import torch

from sts2.game import vocab, encode
from sts2.decision.deck_latent import RunContextEncoder
from sts2.search.decision import root_request, search_filtered_choice
from .objective import teacher_logits
from .returns import room_gae, combat_anchor_returns


class Rollout:
    def __init__(self, sample, horizon, slots, action_count):
        shape = (horizon, slots)
        self.obs = {k: np.empty((*shape, *v.shape), v.dtype) for k, v in sample.items()}
        self.masks = np.empty((*shape, action_count), bool)
        self.targets = np.zeros((*shape, action_count), np.float32)
        self.searched = np.zeros(shape, bool)
        self.actions = np.empty(shape, np.int64)
        self.values = np.empty(shape, np.float32)
        self.logp = np.empty(shape, np.float32)
        self.rewards = np.empty(shape, np.float32)
        self.env_rewards = np.empty(shape, np.float32)
        self.starts = np.empty(shape, bool)

    def finish(self, last, starts, last_values, room_lambda):
        def ids(obs, key, scale):
            return np.rint(obs[key][..., 0] * scale).astype(np.int64)

        _, returns, _ = room_gae(
            self.rewards,
            self.values,
            self.starts,
            ids(self.obs, "act", encode.ACT_SCALE),
            ids(self.obs, "floor", encode.FLOOR_SCALE),
            last_values=last_values,
            last_dones=starts,
            last_acts=ids(last, "act", encode.ACT_SCALE),
            last_floors=ids(last, "floor", encode.FLOOR_SCALE),
            room_lambda=room_lambda,
        )
        a, r = combat_anchor_returns(
            self.rewards,
            self.values,
            self.starts,
            self.obs["phase"][..., 0],
            self.obs["combat_exit_anchor"].any(-1),
            returns,
            last_values=last_values,
            last_dones=starts,
            last_phases=last["phase"][:, 0],
            last_anchors=last["combat_exit_anchor"].any(-1),
        )
        self.advantages, self.returns = a.astype(np.float32), r.astype(np.float32)


def stack(rows):
    return {key: np.stack([r[key] for r in rows]) for key in rows[0]}


class FirstGameCounts(NamedTuple):
    actions: np.ndarray
    search_roots: np.ndarray


class FightOpeningAnchors:
    """Hold the immutable non-HP inputs at the first visible state of each fight."""

    def __init__(self, slots):
        self.battles = [None] * slots
        self.inputs = [None] * slots
        self.fights = 0

    def observe(self, slot, battle, obs):
        if self.battles[slot] is not battle:
            self.battles[slot] = battle
            if battle is None:
                self.inputs[slot] = None
            else:
                keys = (*RunContextEncoder.keys, "run_keys", "gold", "potions", "relic_counters")
                opening = {key: obs[key].copy() for key in keys}
                # Both kinds of live exit use the ordinary victory token.
                opening["combat_exit_anchor"] = np.array([1, 0], dtype=obs["combat_exit_anchor"].dtype)
                self.inputs[slot] = opening
                self.fights += 1
        return self.inputs[slot]


def collect(
    service,
    games,
    observations,
    starts,
    randoms,
    horizon,
    *,
    config,
    report,
    deadline,
    bootstrap,
    upper_temperature=1.0,
    first_game_slots=None,
):
    """Collect a training rollout or count the active slots up to their first episode end."""
    count = len(games)
    limits = np.full(count, horizon, np.int32)
    buf = None
    first_searches = None
    if first_game_slots is None:
        buf = Rollout(observations[0], horizon, count, games[0].env.action_space.n)
    else:
        active = np.asarray(first_game_slots)
        if active.dtype != np.bool_ or active.shape != (count,):
            raise ValueError("first-game slots must be a boolean mask for the entire service")
        limits[~active] = 0
        first_searches = np.zeros(count, np.int32)
    pos = np.zeros(count, np.int32)
    ready = set(np.flatnonzero(limits).tolist())
    pending, queued, battle_ids = {}, {}, {}
    queued_at = {}
    rpc = None
    total = 0
    target_rows = int(limits.sum())
    done_episodes = []
    next_report = time.monotonic() + 15
    fight_openings = config.get("fight_openings")

    def step(i, action, logp, value):
        nonlocal total, target_rows
        t = pos[i]
        if buf is not None:
            buf.actions[t, i], buf.logp[t, i], buf.values[t, i] = action, logp, value
        game = games[i]
        obs, reward, terminated, truncated, info = game.step(action)
        if i in battle_ids and info.get("simulator_transition") is not False:
            ep, rev = service.arena.versions[i]
            service.arena.step({i: (ep, rev, int(info["native_action"]))})
        if buf is not None:
            buf.env_rewards[t, i] = reward
        if terminated or truncated:
            if buf is not None and truncated and not terminated:
                reward += bootstrap(obs)
            done_episodes.append(
                dict(
                    slot=i,
                    rollout_step=int(t),
                    seed=game.env._episode_backend_seed,
                    steps=game.steps,
                    truncated=bool(truncated),
                    won=bool(info["run_stats"]["act"] > 3 or info["run_stats"]["outcome"] == "PLAYER_VICTORY") if terminated and not truncated else False,
                    **game._position(),
                )
            )
            if buf is None:
                target_rows -= int(limits[i] - t - 1)
                limits[i] = t + 1
            else:
                obs = game.reset(None)
        if i in battle_ids and (
            (buf is None and (terminated or truncated))
            or game.env._phase() != "combat" or game.env.thick.bc is not battle_ids[i]
        ):
            service.arena.drop([i])
            del battle_ids[i]
        starts[i] = bool(terminated or truncated)
        if buf is not None:
            buf.rewards[t, i] = reward
        observations[i] = obs
        pos[i] += 1
        total += 1
        if pos[i] < limits[i]:
            ready.add(i)

    while total < target_rows:
        now = time.monotonic()
        if now > deadline:
            raise TimeoutError(f"collection timed out after {total} transitions")
        if now > next_report:
            report(dict(event="sampling", rows=total, target=target_rows))
            next_report = now + 15
        roots, loads = {}, {}
        for i in sorted(ready):
            game = games[i].env
            obs = observations[i]
            mask = game.action_masks()
            t = pos[i]
            if buf is not None:
                for key, array in buf.obs.items():
                    array[t, i] = obs[key]
                buf.masks[t, i], buf.starts[t, i] = mask, starts[i]
            combat = obs["phase"][0] == vocab.PHASE_VOCAB_INDEX["combat"]
            if fight_openings is not None:
                opening = fight_openings.observe(i, game.thick.bc if combat else None, obs)
            if (
                not combat
                or mask.sum() == 1
                or obs["combat_exit_anchor"].any()
                or randoms.search[i].random() >= config["fraction"]
                or "Runic Dome" in game.thick.gc.relic_ids()
            ):
                queued_at[i] = time.monotonic()
                queued[i] = mask
                continue
            boss = bool(obs["combat_is_boss"].any())
            nonce = randoms.nonce(i)
            request = root_request(
                game,
                obs,
                nonce,
                config["boss_budget"] if boss else config["normal_budget"],
                boss=boss,
            )
            if config.get("combat_exit_evaluator") == "hp-boss-win":
                request["combat_exit_evaluator"] = "hp-boss-win"
            if fight_openings is not None:
                if opening is None:
                    raise RuntimeError("combat search is missing its fight opening")
                request["anchor_opening"] = opening
            if i not in battle_ids:
                loads[i] = request["snapshot"]
                battle_ids[i] = game.thick.bc
            if not request["eligible"]:
                raise ValueError(f"unrepresentable live combat at slot {i}")
            pending[i] = (np.flatnonzero(mask), nonce)
            request["observation"] = {
                k: obs[k] for k in (*RunContextEncoder.keys, "run_keys", "ascension")
            }
            roots[i] = request
        ready.clear()
        if loads:
            service.arena.load(loads)
        if roots:
            for i, row in roots.items():
                row["mirror"] = (i, *service.arena.versions[i])
            service.submit(roots)
        if (
            rpc is None
            and queued
            and (
                len(queued) >= 64
                or not pending
                or time.monotonic() - min(queued_at.values()) >= 0.002
            )
        ):
            ids = sorted(queued)[:64]
            rows = [observations[i] for i in ids]
            if fight_openings is not None:
                rows = [dict(obs, **fight_openings.inputs[i]) if obs["combat_exit_anchor"].any() else obs
                        for i, obs in zip(ids, rows)]
            payload = (stack(rows), np.stack([queued[i] for i in ids]))
            if upper_temperature != 1.0:
                payload += (upper_temperature,)
            ident = service.begin_call("upper", payload)
            for i in ids:
                del queued[i], queued_at[i]
            rpc = (ident, ids)
        if rpc is not None:
            done, packet = service.take_reply(rpc[0])
            if done:
                for j, i in enumerate(rpc[1]):
                    action = randoms.action(i, packet["probabilities"][j])
                    step(i, action, packet["logprobs"][j, action], packet["values"][j])
                rpc = None
        for i, result in service.receive(0 if ready else 0.001).items():
            choices, nonce = pending.pop(i)
            q, prior, visits = result["values"], result["root_logits"], result["visits"]
            if not (len(choices) == len(prior) and (visits == visits[0]).all()):
                raise ValueError("paired root visits or legal action count changed")
            selection, logp = search_filtered_choice(
                prior,
                q,
                visits,
                nonce,
                value_tolerance=config["action_value_tolerance"],
            )
            if buf is None:
                first_searches[i] += 1
            else:
                t = pos[i]
                buf.searched[t, i] = True
                width = len(choices)
                target = teacher_logits(
                    torch.as_tensor(prior).reshape(1, width),
                    torch.tensor(q, dtype=torch.float32).reshape(1, width),
                    torch.ones(1, width, dtype=torch.bool),
                    torch.tensor([visits[0]]),
                    config["target_std"],
                )
                buf.targets[t, i, choices] = target.numpy()[0]
            step(i, int(choices[selection]), logp, result["root_value"])
    if rpc is not None or pending or queued or not np.array_equal(pos, limits):
        raise RuntimeError("incomplete rollout")
    if battle_ids:
        service.arena.drop(list(battle_ids))
    return (FirstGameCounts(pos, first_searches) if buf is None else buf), done_episodes
