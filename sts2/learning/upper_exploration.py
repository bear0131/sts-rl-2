"""Rollout-time temperature selection for multi-action upper decisions."""

import numpy as np
import torch

HOT_TEMPERATURE = 30.0
HOT_START = 0.99
HOT_MAX_RATE = 0.05


def trigger_probability(confidence):
    x = np.clip((confidence - HOT_START) / (1.0 - HOT_START), 0.0, 1.0)
    return HOT_MAX_RATE * x * x * (3.0 - 2.0 * x)


def select_upper_temperature(base_logp, draws, eligible):
    """Split one persistent game draw into a mode and a uniform draw within that mode."""
    trigger = np.zeros(len(draws), np.float64)
    ids = np.flatnonzero(eligible)
    if len(ids):
        p = np.exp(base_logp[ids].astype(np.float64))
        trigger[ids] = trigger_probability(p.max(1) / p.sum(1))
    hot = draws < trigger
    if not trigger.any():
        return base_logp, draws, hot, trigger

    # Given the selected interval [0,q) or [q,1), its relative position is uniform.
    action_draws = (draws - trigger) / (1.0 - trigger)
    action_draws[hot] = draws[hot] / trigger[hot]
    np.minimum(action_draws, np.nextafter(1.0, 0.0), out=action_draws)
    behavior = base_logp
    if hot.any():
        scaled = base_logp[hot].astype(np.float64) / HOT_TEMPERATURE
        scaled -= scaled.max(1, keepdims=True)
        behavior = base_logp.copy()
        behavior[hot] = scaled - np.log(np.exp(scaled).sum(1, keepdims=True))
    return behavior, action_draws, hot, trigger


def conditional_logp(logits, hot):
    # PPO conditions on the temperature selected during collection, including across epochs.
    scaled = logits.float() / torch.where(hot[:, None], HOT_TEMPERATURE, 1.0)
    return scaled.log_softmax(1)
