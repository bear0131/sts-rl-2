"""Open a published generation and verify every saved game and its next policy action."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sts2.checkpoint import load_rank, observation_digest, read_generation
from sts2.policy import predict, restore_policy
from sts2.session import Session


def check(path, rank):
    meta = read_generation(path)
    state = load_rank(path, rank)
    model = state["model"]
    core, adam = restore_policy(path, rank)
    masks = []
    game = Session(model)
    try:
        for i, record in enumerate(state["environment"]["states"]):
            observation = game.restore(record)
            if observation_digest(observation) != record["visible_observation_sha256"]:
                raise ValueError(f"observation changed at slot {i}")
            for key, values in observation.items():
                np.testing.assert_array_equal(values, model["_last_obs"][key][i])
            masks.append(game.env.action_masks())
    finally:
        game.close()
    legal = np.stack(masks)
    actions, values = predict(core, model["_last_obs"], legal)
    if (
        len(actions) != meta["slots_per_rank"]
        or not legal[np.arange(len(actions)), actions].all()
    ):
        raise ValueError("invalid restored actions")
    if not np.isfinite(values).all():
        raise ValueError("invalid restored value")
    if (
        model["num_timesteps"] != meta["global_step"]
        or model["ppo_rollouts_completed"] != meta["round"]
    ):
        raise ValueError("rank counters disagree with manifest")
    steps = {int(v["step"]) for v in adam["state"].values()}
    # Single-rank Adam only advances parameters which received a gradient.
    # The four-rank reducer supplies every parameter on each update.
    if not steps or min(steps) < 0 or (len(meta["ranks"]) == 4 and len(steps) != 1):
        raise ValueError("invalid Adam step counters")
    if not all(
        torch.isfinite(v[key]).all()
        for v in adam["state"].values()
        for key in ("exp_avg", "exp_avg_sq")
    ):
        raise ValueError("invalid Adam state")
    return dict(
        rank=rank,
        round=meta["round"],
        step=meta["global_step"],
        legal_actions=len(actions),
        adam_states=len(adam["state"]),
        adam_step=next(iter(steps)) if len(steps) == 1 else None,
        adam_step_values=sorted(steps),
        observation=observation_digest(model["_last_obs"]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--rank", type=int, choices=range(4), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(check(args.checkpoint, args.rank)))
