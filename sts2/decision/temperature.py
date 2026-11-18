"""Uniform temperature for the masked policy at noncombat decisions."""

import math

import torch

from sts2.game.vocab import PHASE_VOCAB_INDEX


def training_temperature(model, requested):
    value = model.get("training_upper_temperature", 1.0) if requested is None else requested
    if not math.isfinite(value) or value <= 0:
        raise ValueError("upper training temperature must be finite and positive")
    return float(value)


def upper_policy_logits(logits, phases, masks, temperature):
    if temperature == 1.0:
        return logits
    upper = torch.as_tensor(phases, device=logits.device).reshape(-1, 1) != PHASE_VOCAB_INDEX["combat"]
    legal = masks.bool().reshape_as(logits)
    scores = logits.masked_fill(~legal, -torch.inf)
    scores = scores - scores.amax(dim=-1, keepdim=True)
    # Center on a legal action before scaling. An illegal high logit cannot flatten the legal odds.
    limits = torch.finfo(logits.dtype)
    if temperature < limits.tiny or temperature > limits.max:
        scores = scores.double()
    scaled = (scores / temperature).clamp_min(-1e8).to(logits.dtype)
    return torch.where(upper, scaled, logits)
