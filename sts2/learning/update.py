"""Accumulate one original optimizer group before clipping and advancing Adam."""

import numpy as np
import torch

from .objective import rollout_advantage_moments, loss


def context_ids(observations, keys):
    """Number consecutive rows in each game with identical strategic inputs."""
    horizon, slots = observations["phase"].shape[:2]
    changes = np.ones((horizon, slots), dtype=bool)
    changes[1:] = False
    for key in keys:
        data = observations[key].reshape(horizon, slots, -1)
        for start in range(1, horizon, 32):
            end = min(horizon, start + 32)
            changes[start:end] |= np.any(
                data[start:end] != data[start - 1 : end - 1], axis=2
            )
    return changes.T.flatten().cumsum().reshape(slots, horizon).T


def update(core, adam, batch, state, *, group, microbatch, exchange=None):
    horizon, slots = batch.values.shape
    total = horizon * slots
    if not 1 <= microbatch <= group or total % group:
        raise ValueError("every optimizer group must be complete")
    moments = rollout_advantage_moments(
        batch.advantages,
        average=None if exchange is None else exchange.scalars,
        world_size=1 if exchange is None else exchange.world_size,
    )
    advantages = (batch.advantages - moments["mean"]) / (moments["std"] + 1e-8)
    contexts = context_ids(batch.obs, core.context.keys)
    permutation = np.random.permutation(total)
    device = next(core.parameters()).device
    core.train()
    history = []
    for start in range(0, total, group):
        group_indices = permutation[start : start + group]
        # SB3 flattens environment-major when it shuffles the rollout.
        indices = (group_indices % horizon, group_indices // horizon)
        # Both optimizer group membership and its denominator survive phase packing.
        order = np.lexsort((contexts[indices], batch.obs["phase"][indices][:, 0]))
        group_indices = group_indices[order]
        count = float(batch.searched[indices].sum())
        if exchange:
            count = exchange.scalars(dict(count=count))["count"]
        scale = group / (count or 1.0)
        adam.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for offset in range(0, group, microbatch):
            take = group_indices[offset : offset + microbatch]
            rows = (take % horizon, take // horizon)

            def tensor(array):
                return torch.as_tensor(array[rows], device=device)

            obs = {key: tensor(array) for key, array in batch.obs.items()}
            obs["_deck_context_index"] = tensor(contexts)
            value = loss(
                core,
                obs,
                tensor(batch.masks),
                tensor(batch.actions),
                tensor(batch.logp),
                tensor(advantages),
                tensor(batch.returns),
                tensor(batch.searched),
                tensor(batch.targets),
                clip=state["clip_range"]["value"],
                value_coef=state["vf_coef"],
                entropy_coef=state["ent_coef"],
                search_coef=state["deck_search_config"]["coefficient"],
                teacher_scale=scale,
            )
            if not torch.isfinite(value):
                raise FloatingPointError("nonfinite PPO objective")
            weighted = value * (len(take) / group)
            weighted.backward()
            batch_loss += float(weighted.detach())
        if exchange:
            exchange.gradients(core)
        torch.nn.utils.clip_grad_norm_(
            core.parameters(), state["max_grad_norm"], error_if_nonfinite=True
        )
        adam.step()
        history.append(batch_loss)
    return history
