import numpy as np
import torch as th

from sts2.decision.temperature import upper_policy_logits


def masked_categorical_statistics(logits, actions, masks, *, return_logits=False):
    """SB3 masked categorical log probability and entropy on the learner device."""
    original = logits - logits.logsumexp(dim=-1, keepdim=True)
    allowed = masks.bool().reshape_as(logits)
    masked = th.where(allowed, original, -1e8)
    log_probs = masked - masked.logsumexp(dim=-1, keepdim=True)
    indices = actions.long().reshape(-1, 1)
    selected = log_probs.gather(1, indices.clamp(0, logits.shape[1] - 1)).flatten()
    entropy = -th.where(allowed, log_probs * log_probs.softmax(dim=-1), 0.0).sum(dim=-1)
    # SB3 validates the original distribution before applying the mask. Carry
    # invalid rows to the packed learner's collective finite vote before Adam.
    valid = (
        ~original.isnan().any()
        & ~log_probs.isnan().any()
        & (indices >= 0).all()
        & (indices < logits.shape[1]).all()
    )
    result = selected, entropy, valid
    return (*result, log_probs) if return_logits else result


def rollout_advantage_moments(advantages, *, average=None, world_size=1):
    """Two-pass, count-weighted global sample variance; no trajectory reweighting.

    Local accumulation is float64. The supplied collective may use float32
    transport, so center before the second pass instead of subtracting E[x]^2.
    Every rank participates even if a rank contains invalid samples.
    """
    if world_size < 1 or (world_size > 1 and average is None):
        raise ValueError("global rollout normalization requires a collective")
    average = average or (lambda values: values)
    values = np.asarray(advantages, dtype=np.float64).reshape(-1)
    finite = np.isfinite(values)
    first = average(
        dict(
            count=float(values.size),
            invalid=float((~finite).sum()),
            total=float(np.where(finite, values, 0).sum()),
        )
    )
    count = first["count"] * world_size
    if first["invalid"] or count < 2:
        raise ValueError("rollout advantages must contain at least two finite samples")
    mean = first["total"] / first["count"]
    second = average(dict(centered_sum=float(np.square(values - mean).sum())))
    variance = second["centered_sum"] / (first["count"] - 1 / world_size)
    if not np.isfinite(mean) or not np.isfinite(variance) or variance < 0:
        raise ValueError("invalid global advantage moments")
    return dict(count=int(round(count)), mean=float(mean), std=float(np.sqrt(variance)))


def teacher_logits(prior, values, legal, worlds, scale):
    if not bool(legal.any(-1).all()) or not bool((worlds > 0).all()):
        raise ValueError("a teacher requires visited legal actions")
    with th.no_grad():
        old = prior.float().masked_fill(~legal, -th.inf).log_softmax(-1)
        q = values.float().masked_fill(~legal, 0)
        baseline = (old.exp() * q).sum(-1, keepdim=True)
        worlds = worlds.float().reshape(-1, 1)
        shrink = worlds / (worlds + 4)
        delta = shrink * ((q - baseline) / max(0.02, 0.25 * scale)).clamp(-2, 2)
        return (old + delta).log_softmax(-1)


def loss(
    core,
    obs,
    masks,
    actions,
    behavior_logp,
    advantages,
    returns,
    searched,
    targets,
    *,
    clip,
    value_coef,
    entropy_coef,
    search_coef,
    teacher_scale,
    context_plan=None,
    upper_temperature=1.0,
):
    logits, values = (core.actor_critic(obs) if context_plan is None
                      else core.actor_critic(obs, context_plan=context_plan))
    log_prob, entropy, valid, distribution = masked_categorical_statistics(
        upper_policy_logits(logits.float(), obs["phase"], masks, upper_temperature),
        actions, masks, return_logits=True
    )
    if not bool(valid):
        raise ValueError("invalid actor distribution")
    actor = ~searched
    ratio = th.where(actor, log_prob - behavior_logp, 0.0).exp()
    policy = -th.where(
        actor,
        th.minimum(advantages * ratio, advantages * ratio.clamp(1 - clip, 1 + clip)),
        0.0,
    ).mean()
    value_loss = (returns - values.flatten()).square().mean()
    total = (
        policy
        + value_coef * value_loss
        - entropy_coef * th.where(actor, entropy, 0.0).mean()
    )
    if searched.any():
        legal = masks[searched].bool()
        current = (
            distribution[searched].float().masked_fill(~legal, -th.inf).log_softmax(-1)
        )
        difference = current.masked_fill(~legal, 0.0) - targets[searched].masked_fill(
            ~legal, 0.0
        )
        total += (
            search_coef
            * teacher_scale
            * (current.exp() * difference).sum()
            / len(actions)
        )
    return total
