"""CPU diagnostics for trained tensors and real action attention. No optimizer changes."""
from __future__ import annotations

import math

import torch


def spectrum(weight):
    """Entropy rank uses singular values, stable rank uses squared singular values."""
    if (weight.ndim != 2 or min(weight.shape) < 1 or not weight.is_floating_point()
            or not torch.isfinite(weight).all()):
        raise ValueError("Expected a finite floating point matrix")
    w = weight.detach().double()
    s = torch.linalg.svdvals(w)
    if s[0] == 0:
        return dict(leading=0., effective=0., stable=0., rms=0.)
    p = s[s > 0] / s.sum()
    return dict(leading=s[0].item(), effective=torch.exp(-(p*p.log()).sum()).item(),
                stable=(s/s[0]).square().sum().item(), rms=w.square().mean().sqrt().item())


def embedding_geometry(weight, padding_idx=None):
    """Count nonzero rows, omitting an explicit padding index when supplied."""
    if padding_idx is not None and not 0 <= padding_idx < weight.shape[0]:
        raise ValueError("Invalid padding row")
    x = weight.detach().double()
    nz = x.norm(dim=1) > 0
    if padding_idx is not None:
        nz[padding_idx] = False
    x = x[nz]
    result = dict(active_rows=len(x))
    if len(x) >= 2:
        unit = x / x.norm(dim=1, keepdim=True)
        cosine = (unit.sum(0).square().sum()-len(x)) / (len(x)*(len(x)-1))
        result.update(mean_cosine=cosine.item(), centered=spectrum(x-x.mean(0)))
    return result


def movement(start, end):
    """Relative net movement and cosine. Do not interpret as accumulated travel."""
    if end.shape != start.shape or not torch.isfinite(end).all() or not torch.isfinite(start).all():
        raise ValueError("Unaligned or non-finite tensors")
    a, b = [x.detach().double().reshape(-1) for x in (start, end)]
    mag, final = a.norm().item(), b.norm().item()
    delta = (b-a).norm().item()
    return dict(norm=mag, end_norm=final, delta=delta,
                relative=delta/mag if mag else None, cosine=a.dot(b).item()/(mag*final) if mag*final else None)


@torch.no_grad()
def action_attention(block, x, prefix_kv, mask, chosen, slots, expected):
    """Reconstruct the chosen query exactly, including the Stage 2 static-prefix keys."""
    batch, length, width = x.shape
    heads, head_size = block.n_heads, block.head_dim
    idx = torch.arange(batch, device=x.device)
    board = length-slots-1
    prefix_k, prefix_v = prefix_kv
    n_prefix = prefix_k.shape[2]
    src = n_prefix + board
    if (board < 1 or chosen.shape != (batch,) or (chosen < 0).any() or (chosen >= slots).any()
            or mask.shape != (batch, 1, length, length+n_prefix) or mask.dtype != torch.bool
            or expected.shape != (batch, width)):
        raise ValueError("Unexpected dense combat layout")
    row = board + chosen
    allow = mask[idx, 0, row]
    if not allow[idx, n_prefix+row].all() or not allow[:, n_prefix].all() or allow[:, -1].any():
        raise ValueError("Invalid chosen query, player or value mask")
    q, k, v = [t.view(batch, length, heads, head_size) for t in block.qkv(block.norm1(x)).chunk(3, -1)]
    q = block.q_norm(q)[idx, row]
    k = torch.cat((prefix_k, block.k_norm(k).transpose(1, 2)), dim=2)
    v = torch.cat((prefix_v, v.transpose(1, 2)), dim=2)
    logits = (q.unsqueeze(2) * k).sum(-1) / math.sqrt(head_size)
    p = torch.softmax(logits.masked_fill(~allow[:, None], float("-inf")), -1)
    result = (p.unsqueeze(-1)*v).sum(2).reshape(batch, width)
    torch.testing.assert_close(result, expected, rtol=2e-5, atol=2e-5)
    entropy = -torch.special.xlogy(p, p).sum(-1) / allow.sum(-1).float().log()[:, None]
    return dict(entropy=entropy, prefix=p[:, :, :n_prefix].sum(-1), player=p[:, :, n_prefix],
                other_state=p[:, :, n_prefix+1:src].sum(-1), actions=p[:, :, src:-1].sum(-1),
                own_action=p[idx, :, src+chosen])

@torch.no_grad()
def matrices(model, reference=None):
    """All rank-2 named parameters, with independent treatment of embedding padding."""
    rows = {}
    layers = dict(model.named_modules())
    for name, p in model.named_parameters():
        if p.ndim != 2 or not p.numel():
            continue
        item = rows[name] = dict(shape=list(p.shape), spectrum=spectrum(p))
        layer = layers[name.rpartition(".")[0]]
        if isinstance(layer, torch.nn.Embedding):
            item["embedding"] = embedding_geometry(p, layer.padding_idx)
        if reference is not None:
            item["movement"] = movement(reference[name], p)
    return rows


def probe_batch(net, static, obs, actions, targets=None):
    """Frozen evaluation. Local derivatives describe individual outputs, not loss contributions."""
    if net.training or any(x.device.type != "cpu" for x in static.values()):
        raise ValueError("Supply a frozen CPU evaluation model and CPU observations")
    batch = len(actions)
    samples = torch.arange(batch)
    slots = obs["legal_verb"].shape[1]
    flags = ("player_flt", "hand_flt", "enemy_flt")
    obs = dict(obs)
    for k in flags:
        obs[k] = obs[k].detach().float().requires_grad_(True)
    with torch.no_grad():
        prefix = net.encode_prefix(static, need_hidden=False)
    layers = []
    probs = []
    handles = []
    before_proj = []

    def save_proj(module, args):
        before_proj.append(args[0].detach())

    def save_block(block, args, kwargs, out):
        x, = args
        k = x.shape[1]-slots-1
        if not layers:
            layers.append(x)
        if layers[-1] is not x:
            raise ValueError("Unexpected non-contiguous residual path")
        layers.append(out)
        expected = before_proj.pop()[samples, k+actions]
        probs.append(action_attention(block, x, kwargs["prefix_kv"], kwargs["attn_mask"],
                                      actions, slots, expected))

    for block in net.blocks:
        handles.append(block.proj.register_forward_pre_hook(save_proj))
        handles.append(block.register_forward_hook(save_block, with_kwargs=True))
    try:
        out = net.forward_combat_prior(prefix, obs)
    finally:
        for h in handles:
            h.remove()
    if (len(layers) != len(net.blocks)+1 or before_proj
            or not out["legal_mask"][samples, actions].all()):
        raise ValueError("Incomplete capture or illegal action")
    pos = layers[0].shape[1]-slots-1+actions
    chosen = layers[-1][samples, pos]
    logits = out["prior_logits"].log_softmax(-1)
    # Units differ across outputs. The gradients are kept separate.
    probes = {"log_prob": logits[samples, actions], "value": out["value"].reshape(batch)}
    if targets:
        pred = net.pred91_head(chosen)
        for name, index in targets.items():
            probes[name] = pred[:, index]
    results = {"value_edge": out["value_probs"][:, [0, -1]].detach(),
               "n_legal": obs["n_legal"].detach(), "value": probes["value"].detach(),
               "top1": logits.detach().max(dim=-1).values.exp()}
    for k in probs[0]:
        results["attention_"+k] = torch.stack([row[k] for row in probs], dim=1)
    for name, positions in (("player", torch.zeros_like(pos)), ("action", pos)):
        stream = torch.stack([x.detach()[samples, positions] for x in layers], dim=1)
        results[name+"_rms"] = stream.square().mean(-1).sqrt()
        results[name+"_relative"] = stream.diff(dim=1).norm(dim=-1) / stream[:, :-1].norm(dim=-1).clamp_min(1e-10)
    for i, (name, val) in enumerate(probes.items()):
        if val.shape != (batch,):
            raise ValueError("Each probe must have one scalar per row")
        grads = torch.autograd.grad(val.sum(), layers+[obs[k] for k in flags],
                                    retain_graph=i+1 < len(probes))
        results[name+"_layer_norm"] = torch.stack([
            g.flatten(1).norm(dim=-1) for g in grads[:len(layers)]
        ], dim=1)
        results[name+"_input_norm"] = torch.stack([
            g.flatten(1).norm(dim=-1) for g in grads[len(layers):]
        ], dim=1)
    if not all(torch.isfinite(v).all() for v in results.values()):
        raise ValueError("Non-finite activations or derivatives")
    return results
