"""Restore every slot, compare public observations, masks and the first frozen move."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from sts2.checkpoint import load_rank, observation_digest
from sts2.policy import predict, restore_policy
from sts2.session import Session


def verify(checkpoint, references, device):
    model, adam = restore_policy(checkpoint, device=device)
    counts = []
    for rank in range(4):
        state = load_rank(checkpoint, rank)
        model_state = state["model"]
        game = Session(model_state)
        masks = []
        with np.load(references / f"rank{rank}.npz") as reference:
            try:
                for slot, record in enumerate(state["environment"]["states"]):
                    obs = game.restore(record)
                    if observation_digest(obs) != record["visible_observation_sha256"]:
                        raise ValueError(f"rank {rank}, slot {slot}: observation mismatch")
                    for key, value in obs.items():
                        np.testing.assert_array_equal(model_state["_last_obs"][key][slot], value, err_msg=key)
                    masks.append(game.env.action_masks())
                np.testing.assert_array_equal(masks, reference["masks"])
                actions, _ = predict(model, model_state["_last_obs"], np.stack(masks))
                np.testing.assert_array_equal(actions, reference["actions"])
                if str(reference["obs"]) != state["environment"]["last_observation_sha256"]:
                    raise ValueError("reference observation mismatch")
                counts.append(len(actions))
            finally:
                game.close()
    optimizer = torch.optim.Adam(model.parameters())
    optimizer.load_state_dict(adam)
    return dict(first_actions_per_rank=counts, adam_parameter_states=len(optimizer.state),
                adam_step_values=sorted({float(v["step"]) for v in optimizer.state.values()}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(verify(args.checkpoint, Path(__file__).resolve().parents[1]/"tests/round501", args.device)))
