"""Play one seeded game with a frozen policy."""
import argparse
import json
from pathlib import Path

import torch

from .checkpoint import load_rank
from .policy import predict, restore_policy
from .session import Session


def evaluate(checkpoint, seed, max_actions, device):
    if max_actions < 1:
        raise ValueError("positive action budget required")
    state = load_rank(checkpoint, 0)
    core, _ = restore_policy(checkpoint, device=device)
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--max-actions", type=int, default=6000)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(evaluate(args.checkpoint, args.seed, args.max_actions, args.device)))
