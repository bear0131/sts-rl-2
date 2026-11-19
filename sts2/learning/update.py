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


def context_widths(obs):
    """Match the encoder's last occupied slots and its non-padding token count."""
    shape = obs["phase"].shape[:2]
    widths = np.empty((*shape, 3), dtype=np.int32)
    for start in range(0, shape[0], 32):
        rows = slice(start, start + 32)
        deck = obs["deck_ids"][rows] != 0
        relic = obs["relics"][rows] != 0
        rooms = (obs["map_full_rooms"][rows] != 0) | obs["map_full_features"][rows].any(-1)
        for column, used in enumerate((deck, relic)):
            # Interior padding does not move any card or relic to a new slot.
            last = used.shape[-1] - used[..., ::-1].argmax(-1)
            widths[rows, :, column] = np.where(used.any(-1), last, 1)
        widths[rows, :, 2] = 1 + deck.sum(-1) + relic.sum(-1) + rooms.sum(-1)
    return widths


def context_chunks(ids, widths, microbatch, device):
    # One upload holds both maps for every physical chunk in the optimizer group.
    maps = np.zeros((2, len(ids)), np.int64)
    chunks = []
    for start in range(0, len(ids), microbatch):
        rows = slice(start, min(start + microbatch, len(ids)))
        _, first, inverse = np.unique(ids[rows], return_index=True, return_inverse=True)
        representatives = slice(start, start + len(first))
        maps[0, representatives] = first
        maps[1, rows] = inverse
        chunks.append((rows, representatives, tuple(map(int, widths[rows].max(0)))))
    indices = torch.from_numpy(maps).to(device, non_blocking=True)
    for rows, representatives, shape in chunks:
        yield rows, (indices[0, representatives], indices[1, rows], shape)


def update(core, adam, batch, state, *, group, microbatch, exchange=None):
    horizon, slots = batch.values.shape
    total = horizon * slots
    if total < 1 or not 1 <= microbatch <= group:
        raise ValueError("expected positive rollout rows and a microbatch within the optimizer group")
    moments = rollout_advantage_moments(
        batch.advantages,
        average=None if exchange is None else exchange.scalars,
        world_size=1 if exchange is None else exchange.world_size,
    )
    advantages = (batch.advantages - moments["mean"]) / (moments["std"] + 1e-8)
    contexts = context_ids(batch.obs, core.context.keys)
    widths = context_widths(batch.obs)
    permutation = np.random.permutation(total)
    device = next(core.parameters()).device
    core.train()
    history = []
    for start in range(0, total, group):
        group_indices = permutation[start : start + group]
        group_rows = len(group_indices)
        # SB3 flattens environment-major when it shuffles the rollout.
        indices = (group_indices % horizon, group_indices // horizon)
        # Both optimizer group membership and its denominator survive phase packing.
        order = np.lexsort((contexts[indices], batch.obs["phase"][indices][:, 0]))
        count = float(batch.searched[indices].sum())
        if exchange:
            count = exchange.scalars(dict(count=count))["count"]
        scale = group_rows / (count or 1.0)
        adam.zero_grad(set_to_none=True)
        batch_loss = 0.0
        rows = tuple(index[order] for index in indices)

        def upload(array):
            return torch.from_numpy(array[rows]).to(device, non_blocking=True)

        observations = {k: upload(v) for k, v in batch.obs.items()}
        if getattr(core, "_context_gradient_batch", None) is not None:
            observations["_deck_context_index"] = upload(contexts)
        labels = tuple(upload(v) for v in (
            batch.masks, batch.actions, batch.logp, advantages, batch.returns,
            batch.searched, batch.targets,
        ))
        for part, plan in context_chunks(contexts[rows], widths[rows], microbatch, device):
            obs = {k: v[part] for k, v in observations.items()}
            value = loss(
                core,
                obs,
                *(v[part] for v in labels),
                context_plan=plan,
                clip=state["clip_range"]["value"],
                value_coef=state["vf_coef"],
                entropy_coef=state["ent_coef"],
                search_coef=state["deck_search_config"]["coefficient"],
                teacher_scale=scale,
                upper_temperature=state.get("training_upper_temperature", 1.0),
            )
            if not torch.isfinite(value):
                raise FloatingPointError("nonfinite PPO objective")
            weighted = value * ((part.stop - part.start) / group_rows)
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
