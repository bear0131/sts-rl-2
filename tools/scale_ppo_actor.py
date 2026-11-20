"""Run the native distributed PPO trainer with a specified multiplier for its actor objective."""

from functools import wraps
import math
import os
from unittest.mock import patch


def scaled_forward(native, coefficient):
    if not math.isfinite(coefficient) or coefficient <= 0:
        raise ValueError("the PPO actor coefficient must be positive and finite")
    if coefficient == 1:
        return native

    @wraps(native)
    def forward(*args, **kwargs):
        components, loss = native(*args, **kwargs)
        return components, loss + (coefficient - 1) * components.policy_loss

    return forward


if __name__ == "__main__":
    from rl.algorithms import updates
    from rl.training import distributed_sb3
    multiplier = float(os.environ["STS_PPO_ACTOR_COEFFICIENT"])
    print("PPO actor objective coefficient", multiplier, flush=True)
    with patch.object(updates, "ppo_forward", scaled_forward(updates.ppo_forward, multiplier)):
        distributed_sb3.main()
