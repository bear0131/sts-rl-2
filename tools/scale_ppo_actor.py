"""Run the native distributed PPO trainer with a specified multiplier for its actor objective."""

from functools import wraps
import json
import math
import os
from unittest.mock import patch


def scaled_forward(native, coefficient, *, first_forward=None):
    if not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("the PPO actor coefficient must be positive and finite")
    if coefficient == 1 and first_forward is None:
        return native

    @wraps(native)
    def forward(*args, **kwargs):
        nonlocal first_forward
        components, loss = native(*args, **kwargs)
        effective = loss if coefficient == 1 else loss + (coefficient - 1) * components.policy_loss
        if first_forward is not None:
            first_forward(args[0] if args else kwargs["model"], components, loss, effective)
            first_forward = None
        return components, effective

    return forward


if __name__ == "__main__":
    from rl.algorithms import updates
    from rl.training import distributed_sb3
    multiplier = float(os.environ["STS_PPO_ACTOR_COEFFICIENT"])

    def record(model, components, native, effective):
        row = dict(actor=multiplier, value=float(model.vf_coef), entropy=float(model.ent_coef),
                   raw_policy_loss=components.policy_loss.detach().item(), native_total=native.detach().item(),
                   weighted_total=effective.detach().item())
        print("PPO coefficients applied " + json.dumps(row), flush=True)

    with patch.object(updates, "ppo_forward", scaled_forward(updates.ppo_forward, multiplier, first_forward=record)):
        distributed_sb3.main()
