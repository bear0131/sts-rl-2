"""Signed per-field projections into a joint prediction gradient.

Inputs are the public current and next labels of one disjoint observation
batch and its L8 chosen-action features. This diagnostic makes no update.
The two spaces are the readout input and one of its parameter matrices.
Neither projection is a fraction of PPO or of the optimizer update.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def projection(output, variables, cotangent, masks):
    """Measure <g_field, g_total> / ||g_total||^2 without 91 backwards.

    Apply the transpose Jacobian to a dummy output gradient, then transpose
    the resulting linear map once more along the actual total gradient. The
    result is J g_total. Multiplication by the loss derivative attributes each
    scalar's signed projection. Opposing contributions are allowed.
    """
    if not variables or output.ndim != 2 or output.shape != cotangent.shape:
        raise ValueError("Expected output / cotangent matrices and variables")
    if any(m.shape != output.shape or m.dtype != torch.bool for m in masks):
        raise ValueError("Component masks must be Boolean and match output")
    if not torch.isfinite(cotangent).all() or not torch.isfinite(output).all():
        raise ValueError("Non-finite output or loss derivative")
    variables = tuple(variables)
    v = cotangent.detach()
    grads = torch.autograd.grad(output, variables, grad_outputs=v, retain_graph=True)
    probe = torch.zeros_like(v, requires_grad=True)
    linear = torch.autograd.grad(output, variables, grad_outputs=probe,
                                 retain_graph=True, create_graph=True)
    pieces = [torch.autograd.grad(output, variables, grad_outputs=v * m,
                                  retain_graph=True) for m in masks]
    result = []
    for i, (g, q) in enumerate(zip(grads, linear)):
        denom = g.double().square().sum()
        if denom.item() <= 0:
            raise ValueError("Projection undefined for zero total gradient")
        slope, = torch.autograd.grad(q, probe, grad_outputs=g, retain_graph=True)
        credit = slope.double() * v.double() / denom
        if not torch.isfinite(credit).all() or abs(float(credit.sum()) - 1) > 5e-5:
            raise ValueError("Gradient attribution did not close")
        vectors = torch.stack([r[i].flatten() for r in pieces]).double() if pieces else None
        result.append((float(denom.sqrt()), credit, None if vectors is None else vectors @ vectors.T))
    return result


def alignment(gram):
    """Three component directions compared with the same lengths at right angles."""
    if gram.shape != (3, 3) or not torch.isfinite(gram).all():
        raise ValueError("Expected three components")
    d = gram.diagonal()
    if (d <= 0).any():
        return None
    cs = gram / torch.sqrt(d[:, None] * d[None, :])
    return dict(cos=cs[[0, 1, 2], [1, 2, 0]].tolist(),
                norm_over_orthogonal=float((gram.sum().clamp_min(0) / d.sum()).sqrt()))


def masks_for_health(x, y, valid, names):
    """Only compare three physically identical HP labels in single-enemy states."""
    ids = torch.tensor([names.index(f"e{i}_hp") for i in range(5)], device=x.device)
    sums, target = names.index("sum_enemy_hp"), names.index("target_hp")
    enemy = torch.zeros_like(x, dtype=torch.bool)
    enemy[:, ids] = True
    enemy[:, [sums, target]] = True
    high = x[:, sums] >= 200
    one = ((x[:, ids] > 0).sum(1) == 1) & (x[:, names.index("n_alive_enemies")] == 1)
    slots = ids[x[:, ids].argmax(1)]
    a = torch.arange(len(x), device=x.device)
    take = one & valid[:, target] & valid[:, sums] & valid[a, slots]
    for obs in (x, y):
        take &= (obs[:, sums] == obs[:, target]) & (obs[:, sums] == obs[a, slots])
    trio = []
    for j in (sums, target, slots):
        m = torch.zeros_like(enemy)
        m[a, j] = take
        trio.append(m)
    triple = torch.stack(trio).any(0)
    return dict(enemy=enemy, triple=triple, high=enemy & high[:, None],
                triplehigh=triple & high[:, None]), [m & high[:, None] for m in trio]


def measure(head, features, x, y, mask, columns, objective):
    h = features.detach().requires_grad_(True)
    pred = head(h)
    if (pred.shape != x.shape or x.shape != y.shape or y.shape != mask.shape
            or len(columns) != pred.shape[1] or len(set(columns)) != len(columns)):
        raise ValueError("Mismatched field layout")
    cot, = torch.autograd.grad(objective(pred), pred, retain_graph=True)
    groups, masks = masks_for_health(x, y, mask.bool(), columns)
    if len(masks) != 3 or (cot[~mask.bool()] != 0).any():
        raise ValueError("Unexpected derivative on an invalid field")
    contributions = projection(pred, [h, head.res_fc13.weight], cot, masks)
    result = dict(rows=len(x), high_single_targeted=int(masks[0].sum()))
    for key, (norm, shares, gram) in zip(("representation", "fc13"), contributions):
        result[key] = dict(gradient=norm, fields=dict(zip(columns, shares.sum(0).tolist())),
                           alignment=alignment(gram), **{k: float(shares[m].sum()) for k, m in groups.items()})
    return result


def joint_loss(pa, scale, x, y, valid):
    """Active combo settings, both arms in one batch, equal weights."""
    change = ((x.round() != y.round()).float() * valid).sum(0)
    boost = torch.where(change > .5, (valid.sum(0) - change).clamp_min(0) / change.clamp_min(1),
                        torch.ones_like(change)).clamp(1, 20)[None, :]

    def criterion(p):
        summed, weight = pa.compute_pred91_loss_sum(p, y, x, valid, scale, boost, cliff_weight=4.)
        return .034 * summed / weight.clamp_min(1.)
    return criterion


def collect_features(pa, teacher, panel, device):
    from prediction_panel import select, unpack_panel

    hidden, current, targets, masks = [], [], [], []
    def capture(_, args):
        hidden.append(args[0].detach().float().cpu().clone())

    handle = teacher.pred91_head.register_forward_pre_hook(capture)
    try:
        for arm in ("ex", "cf"):
            ds = unpack_panel(panel, arm)
            n = ds["n_rows"]
            if n < 8:
                raise ValueError("Too few examples for diagnostic")
            ix = np.sort(np.random.default_rng(756321).choice(n, n // 8, replace=False))
            data = select(ds, ix)
            del ds
            pa.predict_all_91_teacher(teacher, data, None, device, use_bf16=False, batch_size=64)
            with np.load(panel, allow_pickle=False) as z:
                for dest, suffix in ((current, "cur"), (targets, "nxt"), (masks, "mask")):
                    dest.append(torch.as_tensor(z[arm+"_"+suffix][ix]).float())
    finally:
        handle.remove()
    return tuple(torch.cat(items) for items in (hidden, current, targets, masks))


if __name__ == "__main__":
    from prediction_panel import digest, load, read_raw
    from sts2.v2 import pred91_addon as pa
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("panel", type=Path)
    ap.add_argument("scale", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    device = torch.device(args.device)
    teacher = load(read_raw(args.checkpoint), "raw", device)
    feats, cur, nxt, valid = collect_features(pa, teacher, args.panel, device)
    scale = torch.load(args.scale, weights_only=True, map_location="cpu").float().view(1, -1)
    stats = measure(teacher.pred91_head.cpu(), feats, cur, nxt, valid, list(pa.TARGET_NAMES_91),
                    joint_loss(pa, scale, cur, nxt, valid))
    stats["sha256"] = {k: digest(getattr(args, k)) for k in ("checkpoint", "panel", "scale")}
    with args.output.open("x") as f:
        json.dump(stats, f, indent=2, allow_nan=False)
