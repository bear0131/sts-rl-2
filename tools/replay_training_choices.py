"""Compare recorded training actions with the same actor and the original sampling draws."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.decision.upper_tokens import EXIT
from sts2.learning.token_ppo import TokenAgent, device_obs
from sts2.learning.token_rollout import stacked
from sts2.token_train import weight_vector, write_json


def episode_draws(before, after, horizon, journal_length):
    """Align the end of a live episode with the last draws from the completed rollout."""
    rng = np.random.default_rng()
    rng.bit_generator.state = before
    draws = rng.random(horizon)
    if rng.bit_generator.state != after:
        raise ValueError("saved streams do not bracket one uniform draw per rollout step")
    count = min(horizon, journal_length)
    return journal_length - count, draws[horizon - count:]


def recorded_rows(game, previous, current, *, slot_stride, action_stride, tail):
    config = previous["signature"]["config"]
    horizon = config["horizon"]
    enabled = current["round"] >= config["anchor_round"]
    rank = current["rank"]
    selected = []
    verified = forced = 0
    for slot in range(0, len(current["games"]), slot_stride):
        episode = current["games"][slot]
        journal = episode["base"]["actions"]
        elapsed = next(w["state"]["elapsed_steps"] for w in episode["wrappers"] if w["kind"] == "time_limit")
        if elapsed != len(journal) or any(entry["kind"] != "thin" for entry in journal):
            raise ValueError("expected one recorded whole-game action per environment step")
        offset, draws = episode_draws(previous["rng"][slot], current["rng"][slot], horizon, len(journal))
        first = max(offset, len(journal) - tail)
        env = game.env
        step = env._step_impl
        index = 0
        inside = False

        def read_step(action):
            nonlocal index, forced, inside
            if inside:
                return step(action)
            inside = True
            try:
                i = index
                index += 1
                if journal[i]["action"] != action:
                    raise ValueError("native restore and the recorded action differ")
                t = horizon - len(journal) + i
                if i >= first and (t + slot // slot_stride + rank) % action_stride == 0:
                    obs = env._obs()
                    legal = obs["combat_legal"].astype(bool)
                    if not legal[action]:
                        raise ValueError("recorded action is illegal in its reconstructed state")
                    if legal.sum() == 1:
                        forced += 1
                    else:
                        searched = (enabled and int(obs["phase"][0]) == EXIT and not obs["combat_exit_anchor"].any()
                                    and "Runic Dome" not in env.thick.gc.relic_ids())
                        scope = "control"
                        if searched:
                            scope = "boss" if obs["combat_is_boss"].any() else "combat"
                        selected.append((rank, slot, t, action, float(draws[i - offset]), scope,
                                         {k: np.copy(v) for k, v in obs.items()}))
                return step(action)
            finally:
                inside = False

        # Restore uses the saved backend seed, pending choices, rules and action journal.
        # Capture immediately before its ordinary transition and check the normal final digest.
        with patch.object(env, "_step_impl", new=read_step):
            final = game.restore(episode)
        if index != len(journal) or observation_digest(final) != episode["visible_observation_sha256"]:
            raise ValueError("recorded episode did not replay to its saved observation")
        verified += 1
    return selected, verified, forced


def choices_and_gaps(logits, actual, uniforms):
    """Return the coupled choice and the uniform's distance to the recorded action's interval."""
    log_probs = logits.float().log_softmax(1).numpy()
    cdf = np.exp(log_probs.astype(np.float64)).cumsum(1)
    total = cdf[:, -1]
    chosen = (cdf <= (uniforms * total)[:, None]).sum(1)
    row = np.arange(len(cdf))
    low = np.where(actual > 0, cdf[row, np.maximum(0, actual - 1)] / total, 0.)
    high = cdf[row, actual] / total
    # Distance in probability units to the interval that would sample the recorded action.
    gap = np.maximum(0., np.maximum(low - uniforms, uniforms - high))
    return list(zip(chosen.tolist(), gap.tolist()))


@torch.inference_mode()
def measure(teacher, samples):
    result = []
    for start in range(0, len(samples), 24):
        batch = samples[start:start + 24]
        obs = device_obs(stacked([r[-1] for r in batch]), "cpu")
        actual, uniforms = np.array([r[3] for r in batch]), np.array([r[4] for r in batch])
        seen = obs["combat_legal"].bool() & torch.tensor([r[5] != "control" for r in batch])[:, None]
        variants = []
        for bf16 in (True, False):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                bare, value = teacher(obs)
                equal_scores = value.float().reshape(-1, 1).expand_as(seen)
                neutral, _ = teacher(dict(obs, search_mean=equal_scores, search_seen=seen))
            variants.extend(choices_and_gaps(scores, actual, uniforms) for scores in (bare, neutral))
        for j, row in enumerate(batch):
            result.append([*row[:-1], *[v[j] for v in variants]])
    return result


def replay(before, after, *, slot_stride=2, action_stride=5, tail=160):
    from sts2.session import Session

    if min(slot_stride, action_stride, tail) < 1:
        raise ValueError("sampling strides and episode tail must be positive")
    before, after = Path(before), Path(after)
    previous = torch.load(before, map_location="cpu", weights_only=False)
    current = torch.load(after, map_location="cpu", weights_only=False)
    n, rank = current["round"], current["rank"]
    if (previous["round"] != n - 1 or previous["rank"] != rank or previous["signature"] != current["signature"]
            or len(previous["games"]) != len(current["games"])):
        raise ValueError("expected consecutive same-rank checkpoints of the same training run")
    report = json.loads(before.with_name(f"round-{n - 1}.json").read_bytes())
    game = Session(None)
    try:
        agent = TokenAgent.from_checkpoint(game.env.observation_space, previous).eval()
        weights = hashlib.sha256(weight_vector(agent).numpy()).hexdigest()
        if (report["run_id"], report["round"], report["rank"], report["weight_sha256"]) != (
            previous["signature"]["run_id"], n - 1, rank, weights
        ):
            raise ValueError("behavior policy differs from the committed training report")
        samples, verified, forced = recorded_rows(game, previous, current, slot_stride=slot_stride,
                                                 action_stride=action_stride, tail=tail)
    finally:
        game.close()
    return dict(
        round=n, behavior_round=n - 1, rank=rank, weights=weights, verified_slots=verified,
        forced_skipped=forced, slot_stride=slot_stride, action_stride=action_stride, tail=tail,
        columns=["rank", "slot", "rollout_step", "recorded_action", "uniform", "scope",
                 "bf16_bare", "bf16_equal_scores", "fp32_bare", "fp32_equal_scores"],
        variant_fields=["sampled_action", "distance_to_recorded_action_interval"],
        rows=measure(agent.teacher, samples),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--slot-stride", type=int, default=2)
    parser.add_argument("--action-stride", type=int, default=5)
    parser.add_argument("--tail", type=int, default=160)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = replay(args.before, args.after, slot_stride=args.slot_stride,
                    action_stride=args.action_stride, tail=args.tail)
    if args.output is None:
        print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    else:
        write_json(args.output, result)
