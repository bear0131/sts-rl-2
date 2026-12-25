"""Frozen no-search diagnostic for action-to-action attention in the dense evaluator."""
from __future__ import annotations

import torch


def ablate_edges(allow, slots, mode):
    """Keep legal choices and state edges intact. Only change the action/key submatrix."""
    if (allow.ndim != 4 or allow.shape[1] != 1 or allow.dtype != torch.bool
            or slots < 1 or slots+1 >= allow.shape[2] or allow.shape[2] > allow.shape[3]):
        raise ValueError("Unexpected dense action mask")
    if mode not in {"none", "others", "self", "all"}:
        raise ValueError("Unknown edge set")
    copy = allow.clone()
    queries = copy[:, :, -slots-1:-1]
    if queries[..., -1].any() or not queries[..., :-slots-1].any(-1).all():
        raise ValueError("Unexpected value or no visible state for an action")
    sub = queries[..., -slots-1:-1]
    identity = torch.eye(slots, dtype=torch.bool, device=allow.device)
    if mode == "all":
        sub.zero_()
    elif mode == "others":
        sub.logical_and_(identity)
    elif mode == "self":
        sub.logical_and_(~identity)
    return copy


@torch.no_grad()
def readout(model, prefix, obs, actions, layers=(), mode="none"):
    """Do not touch the prefix, action selector or policy weights."""
    if model.training:
        raise ValueError("Frozen models only")
    slots = obs["legal_verb"].shape[1]
    if len(set(layers)) != len(layers) or any(i not in range(len(model.blocks)) for i in layers):
        raise ValueError("Invalid layer set")
    handles, called, pre = [], [], []

    def intervention(module, args, kwargs):
        called.append(module)
        return args, {**kwargs, "attn_mask": ablate_edges(kwargs["attn_mask"], slots, mode)}

    def capture(module, args, result):
        pre.append(result)

    try:
        for layer in layers:
            handles.append(model.blocks[layer].register_forward_pre_hook(intervention, with_kwargs=True))
        handles.append(model.blocks[-1].register_forward_hook(capture))
        out = model.forward_combat_prior(prefix, obs)
    finally:
        for handle in handles:
            handle.remove()
    if (len(pre) != 1 or len(called) != len(layers)
            or set(called) != {model.blocks[i] for i in layers}):
        raise ValueError("Missing or repeated intervention")
    ids = torch.arange(len(actions), device=actions.device)
    if ((actions < 0).any() or (actions >= slots).any()
            or not out["legal_mask"][ids, actions].all()):
        raise ValueError("Illegal action")
    result = dict(policy=out["prior_logits"].float().softmax(-1), value=out["value_logits"])
    if hasattr(model, "pred91_head"):
        result["pred"] = model.pred91_head(pre[0][ids, pre[0].shape[1]-slots-1+actions])
    if not all(torch.isfinite(t).all() for t in result.values()):
        raise ValueError("Non-finite readout")
    return result


def changes(base, test, multi, truth, valid, moving, *, single_invariant):
    """Return one row per action. Keep outcomes on unchanged labels separate."""
    if (base.keys() != test.keys() or not torch.equal(base["value"], test["value"])
            or multi.dtype != torch.bool or multi.shape != (len(base["policy"]),)):
        raise ValueError("Control outcomes or selection drifted")
    if single_invariant and any(not torch.equal(base[k][~multi], test[k][~multi]) for k in base):
        raise ValueError("Removing other actions changed a singleton")
    policy, alt = base["policy"], test["policy"]
    result = dict(multi=multi.long(), top_change=multi & (policy.argmax(1) != alt.argmax(1)),
                  tv=multi * .5 * (policy-alt).abs().sum(1))
    if "pred" in base:
        if (not valid.dtype == moving.dtype == torch.bool or (moving & ~valid).any()
                or any(z.shape != truth.shape for z in (valid, moving, base["pred"], test["pred"]))):
            raise ValueError("Wrong validity or label layout")
        a, b = base["pred"], test["pred"]
        for key, mask in (("changed", moving), ("unchanged", valid & ~moving)):
            selected = mask & multi[:, None]
            result[key+"_n"] = selected.sum(1)
            result[key+"_base"] = ((a.round() == truth.round()) & selected).sum(1)
            result[key+"_new"] = ((b.round() == truth.round()) & selected).sum(1)
            result[key+"_abs_diff"] = ((a-b).abs()*selected).sum(1)
    return result
