"""One disposable rollout, several optimizer trajectories, no checkpoints.

For the exact 8bd1f41f learner only. Each scan runs inside its native group
loop. The optimizer only runs for real visits. All loss and slice sums are
measured across ranks. Probe visits may backpropagate, never change moments.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist

TERMS = ("policy", "value", "executed", "cf")
SLICES = ("block", "dex_frail", "hp", "target", "sum", "high", "high_static")
ARMS = (1., .5, .25)
GRID = (-.25, 0., .125, .25, .5, .75, 1., 1.5, 2.)


def visits(scale, ep, i, n):
    """Each real update is followed by replay of its observed parameter delta."""
    yield i, "real", 0., "all"
    for which, j in (("same", i), ("next", i+1)):
        if which == "next" and (ep or j >= n):
            continue
        grid = GRID if scale == 1 else (0., .5, 1., 2., 4.)
        for a in grid:
            yield j, which, a, "all"
        if (scale == 1 and (not ep or i in (0, 3, 7))) or (scale != 1 and i in (1, 5) and not ep):
            for mask in ("head", "rest", "fc13", "blocks", "block_muon", "block_adam"):
                yield j, which, 1., mask
            for term in TERMS:
                yield j, which, 0., term
    # The same last group of epoch 0, for all 16 updates; trained at update 8.
    if i == 0 and ep == 0:
        yield n-1, "panel", 0., "all"
    yield n-1, "panel", 1., "all"


def flat(tensors):
    return torch.cat([x.detach().reshape(-1) for x in tensors])


def average(x):
    if dist.is_initialized():
        dist.all_reduce(x)
        x.div_(dist.get_world_size())
    return x


def part(name, muon):
    if name == "pred91_head.res_fc13.weight":
        return "fc13"
    if name == "pred91_head.weight":
        return "out"
    if name == "pred91_head.res_fc2.weight":
        return "out_res"
    if name.startswith("pred91_head."):
        return "pred_other"
    if name.startswith("blocks."):
        return "block_muon" if muon else "block_adam"
    if name.startswith(("value_head.", "combat_prior_head.", "upper_policy_head.")):
        return "rl_heads"
    return "other"


def pick(group, mask):
    if mask == "head":
        return group in ("fc13", "out", "out_res", "pred_other")
    if mask == "rest":
        return not pick(group, "head")
    if mask == "blocks":
        return group.startswith("block_")
    return mask == "all" or mask == group


def capture_rng(rng):
    return (copy.deepcopy(rng.bit_generator.state), torch.get_rng_state(),
            torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            random.getstate(), np.random.get_state())


def restore_rng(rng, s):
    rng.bit_generator.state = s[0]
    torch.set_rng_state(s[1])
    if s[2] is not None:
        torch.cuda.set_rng_state(s[2])
    random.setstate(s[3])
    np.random.set_state(s[4])


class StepScan:
    def __init__(self, teacher, adam, muon, rng, destination, indices):
        self.opts = [adam, muon]
        self.rng = rng
        self.dest = Path(destination)
        self.ix = indices
        self.main = not dist.is_initialized() or dist.get_rank() == 0
        ms = {id(x) for g in muon.param_groups for x in g["params"]}
        items = sorted((part(k, id(x) in ms), k, x) for k, x in teacher.named_parameters() if x.requires_grad)
        self.groups, self.names, self.ps = zip(*items)
        self.device = self.ps[0].device
        if not all(x.dtype == torch.float32 for x in self.ps):
            raise ValueError("Probe requires FP32 master weights")
        self.sizes = [x.numel() for x in self.ps]
        self.regions = {}
        pos = 0
        for g in dict.fromkeys(self.groups):
            size = sum(n for n, z in zip(self.sizes, self.groups) if g == z)
            self.regions[g] = slice(pos, pos + size)
            pos += size
        if not {"fc13", "out", "block_muon", "block_adam"} <= set(self.groups):
            raise ValueError("unexpected layout")
        self.buffers = list(teacher.buffers())
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.cache = {}
        self.reference = {}
        self.hashes = {}

    def emit(self, rec):
        if self.main:
            with self.dest.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")

    @torch.no_grad()
    def assign(self, vals, mask="all"):
        vals = vals.split(self.sizes)
        dest, src = [], []
        for p, v, g in zip(self.ps, vals, self.groups):
            dest.append(p)
            src.append(v.view_as(p) if pick(g, mask) else self.old_views[len(src)].view_as(p))
        torch._foreach_copy_(dest, src)

    def epochs(self, epochs):
        if epochs != 2:
            raise ValueError("Requires the two-epoch joint recipe")
        init = flat(self.ps)
        states = [copy.deepcopy(opt.state_dict()) for opt in self.opts]
        seed = capture_rng(self.rng)
        buf = [x.detach().clone() for x in self.buffers]
        self.base_rng = seed
        for arm_idx, self.scale in enumerate((ARMS[0],) + ARMS):
            self.baseline = arm_idx == 0
            if not self.baseline:
                self.assign(init)
                for o, sd in zip(self.opts, states):
                    o.load_state_dict(copy.deepcopy(sd))
                    for pg in o.param_groups:
                        pg["lr"] *= self.scale
                if not torch.equal(init, flat(self.ps)):
                    raise RuntimeError("Initial weight restore failed")
                restore_rng(self.rng, seed)
            self.prev = None
            self.origin = init
            self.emit(dict(kind="control_init" if self.baseline else "init", scale=self.scale,
                           rates=[[float(g["lr"]) for g in o.param_groups] for o in self.opts],
                           sizes={k: ix.stop-ix.start for k, ix in self.regions.items()}))
            for self.ep in range(epochs):
                yield self.ep
            if any(not torch.equal(a, b) for a, b in zip(buf, self.buffers)):
                raise RuntimeError("Model buffers changed")
            if self.main:
                print("[step-scan] completed", self.scale, flush=True)
        self.emit(dict(kind="done", scales=ARMS, epochs=epochs))

    def groups_for(self, splits):
        h = hashlib.sha256()
        for j in range(3):
            seen = set()
            for sp in splits:
                rows = sp[j]
                h.update(np.asarray([len(rows), *rows], dtype="<i8").tobytes())
                if seen.intersection(rows) or len(set(rows)) != len(rows):
                    raise RuntimeError("Duplicate row in PPO split")
                seen.update(rows)
        digest = h.hexdigest()
        if self.hashes.setdefault(self.ep, digest) != digest:
            raise RuntimeError("Branches do not use identical splits")
        self.emit(dict(kind="control_split" if self.baseline else "split", scale=self.scale, epoch=self.ep, rank0_hash=digest, groups=len(splits)))
        if not self.ep:
            self.panel = splits[-1]
        for self.i in range(len(splits)):
            for j, self.mode, self.alpha, self.mask in visits(self.scale, self.ep, self.i, len(splits)):
                if self.baseline and self.mode != "real":
                    continue
                self.j = j
                self.real = self.mode == "real"
                self.regrad = self.mask in TERMS
                self.values = torch.zeros(5, device=self.device, dtype=torch.float64)
                self.diag = torch.zeros((2, len(SLICES), 4), device=self.device, dtype=torch.float64)
                if self.real:
                    self.old = flat(self.ps)
                    self.old_views = self.old.split(self.sizes)
                    self.start_rng = capture_rng(self.rng)
                else:
                    restore_rng(self.rng, self.base_rng if self.mode == "panel" else self.start_rng)
                    if self.mode == "panel":
                        self.indiv = [[], []]
                    if self.alpha == 0:
                        self.assign(self.old)
                    elif self.alpha == 1:
                        self.assign(self.after, self.mask)
                    else:
                        self.assign(torch.lerp(self.old, self.after, self.alpha))
                yield j, self.panel if self.mode == "panel" else splits[j]
            if not self.baseline:
                self.assign(self.after)
            if not torch.equal(self.after, flat(self.ps)):
                raise RuntimeError("Step was not restored")
            restore_rng(self.rng, self.end_rng)
            self.prev = self.delta
            if self.main:
                print("[step-scan] update", self.scale, self.ep, self.i, flush=True)

    def denoms(self, g, n, *values):
        if self.ep == 0 and g == n-1 and self.mode == "panel":
            self.panel_denoms = values
        return self.panel_denoms if self.mode == "panel" else values

    def statevec(self):
        # Deterministic stride per tensor to check optimizer evolution against
        # the native branch without retaining 16 full optimizer checkpoints.
        return flat([v.reshape(-1)[::101].float() for o in self.opts for pg in o.param_groups
                     for p in pg["params"] for v in o.state[p].values() if torch.is_tensor(v)
                     and v.device == self.device and v.numel() > 1])

    @torch.no_grad()
    def observe(self, side, pred, nxt, cur, mk):
        ix = self.ix
        c = cur.round()
        n = nxt.round()
        ok = (mk > .5) & (n != c)
        blk, hp = ix["p_block"], ix["p_hp"]
        enemy, tar = ix["sum_enemy_hp"], ix["target_hp"]
        slots = [ix[f"e{i}_hp"] for i in range(5) if f"e{i}_hp" in ix]
        high = (c[:, enemy] >= 200) & ((c[:, slots] > 0).sum(1) == 1)
        df = (c[:, ix["p_dex"]] != 0) | (c[:, ix["p_frail"]] > 0)
        idx = [blk, blk, hp, tar, enemy, enemy, enemy]
        sel = torch.stack((ok[:, blk], ok[:, blk] & df, ok[:, hp], ok[:, tar], ok[:, enemy],
                           ok[:, enemy] & high, (mk[:, enemy] > .5) & (n[:, enemy] == c[:, enemy]) & high), 1)
        err = pred[:, idx].float() - nxt[:, idx].float()
        hits = (pred[:, idx].round() == n[:, idx]) & sel
        if self.mode == "panel":
            self.indiv[side].append(torch.stack((sel.float(), c[:, idx].float(), n[:, idx].float(), err), 2))
        self.diag[side] += torch.stack((sel.float(), hits.float(), err*sel, err.abs()*sel), 2).sum(0)

    def loss(self, total, policy=None, value=None, executed=None, cf=None):
        selected = total
        for i, item in enumerate((policy, value, executed, cf, total)):
            if item is not None:
                self.values[i] += item.detach().double()
        if self.regrad:
            term = (policy, value, executed, cf)[TERMS.index(self.mask)]
            selected = total * 0.
            if term is not None:
                selected = selected + term
        if selected.requires_grad:
            selected.backward()

    def grads(self):
        return flat([p.grad if p.grad is not None else torch.zeros_like(p) for p in self.ps])

    @torch.no_grad()
    def before_clip(self):
        self.native_grad = self.grads()

    def measures(self, g, d):
        return {k: [torch.dot(g[ix], g[ix]), torch.dot(g[ix], d[ix]),
                    torch.dot(self.native_grad[ix], g[ix])] for k, ix in self.regions.items()}

    @torch.no_grad()
    def finish(self, grad_norm=None):
        rec = dict(kind="control" if self.baseline else self.mode, scale=self.scale, epoch=self.ep, i=self.i, j=self.j,
                   alpha=self.alpha, mask=self.mask)
        if self.real:
            self.end_rng = capture_rng(self.rng)
            self.after = flat(self.ps)
            self.delta = self.after - self.old
            d = self.delta
            x = self.after - self.origin
            prev = self.prev if self.prev is not None else torch.zeros_like(d)
            geo = {k: [torch.dot(d[ix], d[ix]), torch.dot(d[ix], prev[ix]),
                       torch.dot(x[ix], x[ix]), torch.dot(self.native_grad[ix], d[ix]),
                       torch.dot(self.native_grad[ix], self.native_grad[ix])]
                   for k, ix in self.regions.items()}
            rec["geometry"] = amounts(geo)
            rec["gn"] = float(grad_norm)
            if self.scale == 1:
                key = (self.ep, self.i)
                opt = self.statevec()
                if self.baseline:
                    self.reference[key] = (x, opt)
                else:
                    def rel(a, b):
                        return float(torch.linalg.vector_norm(a-b) / torch.linalg.vector_norm(b).clamp_min(1e-9))
                    xr, or_ = self.reference.pop(key)
                    rec["control_check"] = [rel(x, xr), rel(opt, or_)]
        if self.mode == "panel" and any(self.indiv):
            tick = 8*self.ep + self.i + int(self.alpha)
            payload = {}
            for side, pieces in enumerate(self.indiv):
                if pieces:
                    a = torch.cat(pieces).cpu().numpy()
                    if not np.array_equal(self.cache.setdefault(side, a[:, :, :3].copy()), a[:, :, :3]):
                        raise ValueError("Panel labels or row order changed")
                    payload[f"err{side}"] = a[:, :, 3]
                    if not tick:
                        payload[f"mask{side}"] = a[:, :, 0].astype(np.bool_)
            name = f"panel_{round(self.scale*100)}_{tick}_{self.rank}.npz"
            with (self.dest.parent / name).open("xb") as f:
                np.savez(f, **payload)
        if self.regrad:
            g = average(self.grads())
            rec["grad"] = amounts(self.measures(g, self.delta))
            if self.mask == TERMS[0]:
                self.gsum = torch.zeros_like(g)
                self.parts = {}
            self.gsum.add_(g)
            for name, prev in self.parts.items():
                rec.setdefault("cross", {})[name] = amounts({
                    k: [torch.dot(prev[ix], g[ix])] for k, ix in self.regions.items()})
            self.parts[self.mask] = g
            if self.mask == TERMS[-1]:
                if self.mode == "same":
                    rec["relative_reconstruction_error"] = float(
                        torch.linalg.vector_norm(self.native_grad-self.gsum) /
                        torch.linalg.vector_norm(self.native_grad).clamp_min(1e-9))
                self.parts.clear()
        rec["loss"] = average(self.values).tolist()
        if abs(sum(rec["loss"][:4])-rec["loss"][4]) > 2e-6:
            raise RuntimeError("Objective terms do not reconstruct native loss")
        if dist.is_initialized():
            dist.all_reduce(self.diag)
        rec["slice"] = self.diag.tolist()
        self.emit(rec)


def amounts(rows):
    return dict(zip(rows, torch.stack([torch.stack(v) for v in rows.values()]).cpu().tolist()))
