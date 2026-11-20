"""Whole-game stopping and real-row batching for the shared native PPO learner."""

import hashlib
import math
import os

import numpy as np


def configure(model, rank, world):
    mode = os.environ.get("STS_PPO_COLLECTION_UNIT")
    if mode is None:
        return
    if mode not in ("steps", "games") or model.nosl_supervision_contract != "shared-wholerun-ppo-room-v1":
        raise ValueError("unsupported PPO collection mode or objective")
    cfg = dict(mode=mode, first_seed=int(os.environ["STS_PPO_GAME_SEED"]),
               parent_round=int(os.environ["STS_PPO_GAME_PARENT"]), slots=model.env.num_envs,
               world=world, rank=rank, max_actions=int(os.environ.get("STS_PPO_GAME_LIMIT", "3000")))
    if (cfg["first_seed"] < 0 or cfg["parent_round"] < 0 or cfg["max_actions"] < 1
            or not 0 <= rank < world or cfg["slots"] < 1):
        raise ValueError("invalid PPO game cohort configuration")
    if getattr(model, "ppo_game_config", cfg) != cfg:
        raise ValueError("collection configuration differs from the checkpoint")
    model.ppo_game_config = cfg


def begin(model, env):
    cfg = getattr(model, "ppo_game_config", None)
    if cfg is None:
        return None
    iteration = model.ppo_rollouts_completed - cfg["parent_round"]
    if iteration < 0 or env.num_envs != cfg["slots"]:
        raise ValueError("invalid game seed allocation")
    if cfg["mode"] == "steps" and iteration:
        return None
    first = cfg["first_seed"] + (iteration * cfg["world"] + cfg["rank"]) * env.num_envs
    vec = env.venv
    if cfg["mode"] == "games":
        model._last_obs = vec.begin_episode_rollout(first, censored_games="error")
    else:
        vec.seed(first)
        model._last_obs = vec.reset()
    model._last_episode_starts = np.ones(env.num_envs, dtype=bool)
    env.episode_lengths.fill(0)
    env.episode_returns.fill(0)
    actual = [int(engine.thick.gc.seed) for engine in vec.native_search_batch.envs]
    if len(set(actual)) != env.num_envs:
        raise ValueError("duplicate game within a rank")
    obs_digest = hashlib.sha256()
    for key, values in sorted(model._last_obs.items()):
        obs_digest.update(key.encode() + b"\0")
        obs_digest.update(np.ascontiguousarray(values).tobytes())
    model.ppo_game_start = dict(fresh_start_round=model.ppo_rollouts_completed+1, first_seed=first, engine_seeds_sha256=hashlib.sha256(
        np.asarray(actual, dtype="<u8").tobytes()).hexdigest(), observations_sha256=obs_digest.hexdigest())
    return dict(first_seed=first) if cfg["mode"] == "games" else None


ROW_FIELDS = ("actions", "rewards", "episode_starts", "values", "log_probs", "action_masks")


def reserve(buffer, maximum, slots):
    """Reserve address space. The sampler writes only the rows actually played."""
    def allocate(array):
        return np.empty((maximum, slots, *array.shape[2:]), dtype=array.dtype)
    buffer.observations = {key: allocate(arr) for key, arr in buffer.observations.items()}
    for key in ROW_FIELDS:
        setattr(buffer, key, allocate(getattr(buffer, key)))
    buffer.buffer_size, buffer.n_envs = maximum, slots


def compact(buffer, lengths):
    """Retain every real row in episode order, including its search action and teacher."""
    lengths = np.asarray(lengths, dtype=np.int64)
    if (lengths.shape != (buffer.n_envs,) or (lengths <= 0).any()
            or (lengths > buffer.buffer_size).any()):
        raise ValueError("invalid complete-game lengths")
    offsets = np.r_[0, np.cumsum(lengths)]
    slots = np.repeat(np.arange(len(lengths)), lengths)
    times = np.arange(offsets[-1]) - offsets[slots]
    starts = buffer.episode_starts[times, slots].astype(bool)
    if not np.array_equal(starts, times == 0):
        raise ValueError("a recorded slot does not contain exactly one whole game")
    for key, arr in buffer.observations.items():
        buffer.observations[key] = arr[times, slots][:, None, ...]
    for key in ROW_FIELDS:
        setattr(buffer, key, getattr(buffer, key)[times, slots][:, None, ...])
    for key in ("search_targets", "search_actions"):
        remapped = {}
        for (t, slot), item in getattr(buffer, key).items():
            if not 0 <= slot < len(lengths) or not 0 <= t < lengths[slot]:
                raise ValueError("search data lies outside its actual game")
            remapped[(int(offsets[slot]) + t, 0)] = item
        setattr(buffer, key, remapped)
    buffer.buffer_size = buffer.pos = int(offsets[-1])
    buffer.n_envs, buffer.full = 1, True
    buffer.advantages = np.empty_like(buffer.values)
    buffer.returns = np.empty_like(buffer.values)
    return offsets


def offset_diagnostic(buffer, offsets, horizon, prior_slot_actions, combat_phase):
    """Score fixed action boundaries on the real game, retaining the slot's phase across rounds."""
    if horizon <= 0 or len(prior_slot_actions) != len(offsets)-1 or any(n < 0 for n in prior_slot_actions):
        raise ValueError("invalid rollout boundary clock")
    rewards = buffer.rewards[:, 0]
    values = buffer.values[:, 0]
    phases = buffer.observations["phase"][:, 0, 0]
    anchor = buffer.observations["combat_exit_anchor"][:, 0].any(axis=-1)
    groups = {}
    for left, right, previous in zip(offsets[:-1], offsets[1:], prior_slot_actions):
        for scheme, distance in (("fresh", horizon), ("slot_grid", horizon - int(previous) % horizon)):
            for boundary in range(left + distance, right + 1, horizon):
                if boundary == right:
                    kind, error = "terminal", 0.
                else:
                    kind = "anchor" if anchor[boundary] else ("combat" if phases[boundary] == combat_phase else "upper")
                    error = float(values[boundary]) - float(rewards[boundary:right].sum(dtype=np.float64))
                row = groups.setdefault(scheme + "/" + kind, dict(cuts=0, error_sum=0., absolute_error_sum=0.,
                                                                  squared_error_sum=0.))
                row["cuts"] += 1
                row["error_sum"] += error
                row["absolute_error_sum"] += abs(error)
                row["squared_error_sum"] += error * error
    return groups


def distributed_cut_metrics(groups, average, world):
    phases = [f"{scheme}/{kind}" for scheme in ("fresh", "slot_grid")
              for kind in ("upper", "combat", "anchor", "terminal")]
    fields = ("cuts", "error_sum", "absolute_error_sum", "squared_error_sum")
    reduced = average({f"{phase}/{field}": groups.get(phase, {}).get(field, 0.)
                       for phase in phases for field in fields})
    metrics = {}
    for phase in phases:
        count = reduced[f"{phase}/cuts"]
        prefix = f"episode_rollout/cuts/{phase}/"
        metrics[prefix+"count"] = int(round(count*world))
        if count:
            for field, name in zip(fields[1:], ("mean_error", "mae", "mse")):
                metrics[prefix+name] = reduced[f"{phase}/{field}"] / count
    return metrics


def optimizer_groups(rank_counts, global_batch):
    """Apportion real rows across synchronous steps, preserving the nominal global batch."""
    remaining = np.asarray(rank_counts, dtype=np.int64)
    world = len(remaining)
    if not world or (remaining <= 0).any() or global_batch < world:
        raise ValueError("each rank must contribute a real row to a synchronous batch")
    steps = min(math.ceil(int(remaining.sum()) / global_batch), int(remaining.min()))
    groups = []
    for later in range(steps-1, -1, -1):
        total = int(remaining.sum())
        # Reserve one real row per remaining rank and step, including a tiny final batch.
        target = min(global_batch, total - later*world) if later else total
        capacity = remaining - later
        numerator = target * remaining
        share = np.clip(numerator // total, 1, capacity)
        while share.sum() != target:
            if share.sum() < target:
                index = np.argmax(np.where(share < capacity, numerator - share*total, -np.inf))
                share[index] += 1
            else:
                index = np.argmax(np.where(share > 1, share*total - numerator, -np.inf))
                share[index] -= 1
        groups.append(tuple(map(int, share)))
        remaining = remaining - share
    if remaining.any():
        raise RuntimeError("some rollout rows were not assigned to Adam")
    return groups


def native_groups(model, local_rows, local_batch, average):
    cfg = getattr(model, "ppo_game_config", None)
    if not cfg or cfg["mode"] != "games":
        return None
    world, rank = cfg["world"], cfg["rank"]
    counters = {f"game_rows_{i}": float(local_rows if i == rank else 0) for i in range(world)}
    if average is not None:
        counters = average(counters)
    sizes = [int(round(counters[f"game_rows_{i}"] * world)) for i in range(world)]
    if sizes[rank] != local_rows:
        raise RuntimeError("rank counts disagree with the sampled rows")
    groups = optimizer_groups(sizes, local_batch*world)
    model.ppo_game_update = dict(rows_by_rank=sizes, global_batch_sizes=[sum(g) for g in groups])
    return [g[rank] for g in groups], [world*g[rank]/sum(g) for g in groups]
