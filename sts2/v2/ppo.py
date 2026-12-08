"""Dual-GAE PPO + Scalar Value + Universal Log-Floor + Self-Distillation + SearchNet trainer."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import math
import time
from typing import Any
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

import sts_v2_native as C
from .config import TrainConfig
from .model import AgentV2, FastRMSNorm, PrefixCache
from .rollout import RolloutBatch


class PureFloat32Muon(torch.optim.Optimizer):
    """Standalone FP32 Newton-Schulz Muon optimizer (zero torch.optim._muon dependency)."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 1e-4,
        ns_steps: int = 5,
        eps: float = 1e-7,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            eps=eps,
            chunks=1,
            ns_coefficients=(3.4445, -4.7750, 2.0315),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            wd = float(group["weight_decay"])
            ns_steps = int(group["ns_steps"])
            eps = float(group["eps"])
            chunks = int(group.get("chunks", 1))
            if chunks < 1:
                raise ValueError(f"PureFloat32Muon chunks must be >= 1, got {chunks}")
            a, b, c = group["ns_coefficients"]

            # Collect active 2D parameters (optionally split along dim 0 into independent logical
            # sub-matrices such as Q/K/V or SwiGLU gate/up) grouped by normalized NS shape.
            shape_buckets: dict[
                tuple[torch.device, int, int],
                list[tuple[torch.nn.Parameter, int, int, torch.Tensor, bool]],
            ] = {}
            decayed_params: list[torch.nn.Parameter] = []
            has_cuda = False
            for param in group["params"]:
                grad = param.grad
                if grad is None:
                    continue
                g = grad.float()
                if g.ndim != 2 or g.is_sparse:
                    raise ValueError("PureFloat32Muon requires dense 2D matrix gradients")
                if chunks > 1 and (g.size(0) % chunks != 0):
                    raise ValueError(
                        f"PureFloat32Muon param rows {g.size(0)} not divisible by chunks={chunks}"
                    )
                if g.device.type == "cuda":
                    has_cuda = True
                state = self.state[param]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - beta)
                direction = g.lerp(buf, beta) if nesterov else buf
                decayed_params.append(param)
                row_step = g.size(0) // chunks
                for ci in range(chunks):
                    r0 = ci * row_step
                    r1 = r0 + row_step
                    sub = direction[r0:r1]
                    transposed = sub.size(0) > sub.size(1)
                    x = sub.T if transposed else sub
                    key = (x.device, int(x.size(0)), int(x.size(1)))
                    shape_buckets.setdefault(key, []).append((param, r0, r1, x, transposed))

            if not shape_buckets:
                continue

            if wd > 0.0:
                for param in decayed_params:
                    param.mul_(1.0 - lr * wd)

            prev_prec = torch.get_float32_matmul_precision()
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            try:
                if has_cuda:
                    torch.set_float32_matmul_precision("highest")
                    torch.backends.cuda.matmul.allow_tf32 = False
                for (_dev, m, n), items in shape_buckets.items():
                    if len(items) == 1:
                        _param, _r0, _r1, x, transposed = items[0]
                        x = x / x.norm().clamp_min(eps)
                        for _ in range(ns_steps):
                            gram = x @ x.T
                            poly = torch.addmm(gram, gram, gram, beta=b, alpha=c)
                            x = torch.addmm(x, poly, x, beta=a)
                        updates = [x.T if transposed else x]
                    else:
                        xs = torch.stack([it[3] for it in items], dim=0)  # [K, m, n]
                        norms = xs.flatten(1).norm(dim=1).clamp_min(eps).view(-1, 1, 1)
                        xs = xs / norms
                        for _ in range(ns_steps):
                            gram = torch.bmm(xs, xs.transpose(1, 2))
                            poly = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                            xs = torch.baddbmm(xs, poly, xs, beta=a)
                        updates = [xs[i].T if items[i][4] else xs[i] for i in range(len(items))]

                    # Moonlight / PyTorch match_rms_adamw scaling per logical sub-matrix
                    adj_lr = lr * 0.2 * math.sqrt(float(max(m, n)))
                    for (param, r0, r1, _x, _tr), upd in zip(items, updates):
                        param[r0:r1].add_(upd.to(param.dtype), alpha=-adj_lr)
            finally:
                if has_cuda:
                    torch.set_float32_matmul_precision(prev_prec)
                    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        return loss


class LocalExchange:
    """Single-GPU drop-in compatible with sts2.learning.cluster.Cluster."""

    rank = 0
    world_size = 1

    def scalars(self, values: dict[str, float]) -> dict[str, float]:
        return {k: float(v) for k, v in values.items()}

    def gradients(self, core: nn.Module) -> None:
        return None

    def close(self) -> None:
        return None


def compute_dual_gae(
    batch: RolloutBatch,
    combat_lambda: float,
    outer_lambda: float,
    *,
    outer_value_lambda: float | None = None,
    skip_trivial_upper_lambda: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute dual-clock GAE returns & advantages (gamma=1.0).

    - Live combat rows (`PHASE_COMBAT`) use `combat_lambda`, cutting cleanly at
      the next upper map/reward transition or next fight, while treating
      `PHASE_EXIT_ANCHOR` as transparent.
    - Upper (`PHASE_UPPER`) and Exit Anchor (`PHASE_EXIT_ANCHOR`) rows use
      `outer_value_lambda` (defaults to `outer_lambda`) for Critic value targets
      and `outer_lambda` for Actor advantages, stepping only on upper rows
      (or only on `K >= 2` upper decision rows when `skip_trivial_upper_lambda=True`).
    - Truncated episodes (`truncs == 1`) bootstrap at their own value and break
      the backward chain cleanly across auto-reset boundaries.
    """
    H, N = batch.phases.shape
    targets = np.zeros((H, N), dtype=np.float32)
    advantages = np.zeros((H, N), dtype=np.float32)
    ov_lam = outer_lambda if outer_value_lambda is None else float(outer_value_lambda)
    use_multi_clock = bool(skip_trivial_upper_lambda and batch.upper_multi is not None)

    next_val = batch.tail_values.astype(np.float64, copy=True)
    next_ph = np.full(N, C.PHASE_UPPER, dtype=np.int8)
    micro_tail = next_val.copy()
    macro_v_tail = next_val.copy()
    macro_a_tail = next_val.copy()

    for t in range(H - 1, -1, -1):
        ph = batch.phases[t]
        rew = batch.rewards[t].astype(np.float64)
        val = batch.values[t].astype(np.float64)
        done = batch.dones[t] != 0
        trunc = batch.truncs[t] != 0

        is_combat = ph == C.PHASE_COMBAT
        is_exit = ph == C.PHASE_EXIT_ANCHOR
        is_upper = ph == C.PHASE_UPPER
        step_macro = (is_upper & (batch.upper_multi[t] != 0)) if use_multi_clock else is_upper

        # Combat micro clock: cuts when exiting a combat into upper rewards/map or entering a new combat (e.g. A20 Boss 2)
        next_is_combat = next_ph == C.PHASE_COMBAT
        cut = (is_exit & (next_ph == C.PHASE_UPPER)) | (next_is_combat & ~is_combat)
        next_micro = np.where(done, 0.0, np.where(cut, next_val, micro_tail))
        micro_ret = np.where(trunc, val, rew + next_micro)

        # Macro clock: upper & exit anchor (intervening combat, exit, and optional K==1 rows are transparent!)
        next_macro_v = np.where(done, 0.0, macro_v_tail)
        macro_v_ret = np.where(trunc, val, rew + next_macro_v)
        next_macro_a = np.where(done, 0.0, macro_a_tail)
        macro_a_ret = np.where(trunc, val, rew + next_macro_a)

        tgt = np.where(is_combat, micro_ret, macro_v_ret)
        adv_ret = np.where(is_combat, micro_ret, macro_a_ret)
        targets[t] = tgt.astype(np.float32)
        advantages[t] = np.where(is_exit | trunc, 0.0, adv_ret - val).astype(np.float32)

        # Advance clocks backward (exit anchors are transparent to both clocks, carrying rew[t]!)
        new_micro = np.where(is_exit, micro_ret, val + combat_lambda * (micro_ret - val))
        micro_tail = np.where(trunc, val, new_micro)

        if ov_lam >= 1.0 - 1e-7:
            new_macro_v = macro_v_ret
        else:
            new_macro_v = np.where(step_macro, val + ov_lam * (macro_v_ret - val), macro_v_ret)
        macro_v_tail = np.where(trunc, val, new_macro_v)

        if outer_lambda >= 1.0 - 1e-7:
            new_macro_a = macro_a_ret
        else:
            new_macro_a = np.where(step_macro, val + outer_lambda * (macro_a_ret - val), macro_a_ret)
        macro_a_tail = np.where(trunc, val, new_macro_a)

        next_val = val
        next_ph = ph

    return targets, advantages


def universal_log_floor_loss(
    log_probs: torch.Tensor,
    legal_mask: torch.Tensor,
    eps: float,
    weight: float,
) -> torch.Tensor:
    """Location-agnostic thresholded log-probability floor penalty.

    Applied IDENTICALLY to every multi-choice decision (combat AND upper).
    Applies ZERO pull when every legal action stays above `eps / K`, and a smooth
    non-vanishing restoring gradient whenever any legal action collapses below `eps / K`.
    """
    if weight <= 0.0 or eps <= 0.0:
        return log_probs.new_zeros(log_probs.shape[0])
    K = legal_mask.sum(dim=-1).float()
    multi = K >= 2.0
    target_lp = (math.log(eps) - torch.log(K.clamp_min(2.0))).unsqueeze(-1)
    deficit = F.relu(target_lp - log_probs.float()) * legal_mask.float()
    per_row = (deficit * deficit).sum(dim=-1) / K.clamp_min(1.0)
    return weight * per_row * multi.float()


def masked_entropy(log_probs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    lp = log_probs.float().masked_fill(~legal_mask, 0.0)
    probs = log_probs.float().exp() * legal_mask.float()
    return -(probs * lp).sum(dim=-1)


_PPO_PREFETCH_POOL: ThreadPoolExecutor | None = None


def _get_ppo_prefetch_pool() -> ThreadPoolExecutor:
    global _PPO_PREFETCH_POOL
    if _PPO_PREFETCH_POOL is None:
        _PPO_PREFETCH_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ppo_collate")
    return _PPO_PREFETCH_POOL


def _h2d(arr: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(arr).to(device=device)


_OBS_TRIM_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("n_deck", ("deck_id", "deck_flt")),
    ("n_relics", ("relic_id",)),
    ("n_rcounters", ("rcounter_id", "rcounter_flt")),
    ("n_potions", ("potion_set_id",)),
    ("n_obj", ("obj_kind", "obj_ent1", "obj_ent2", "obj_flt", "obj_action_id")),
    ("n_legal", ("legal_action_id", "legal_obj_idx", "legal_verb", "legal_src", "legal_tgt", "legal_act_flt")),
    ("n_hand", ("hand_id", "hand_flt")),
    ("n_enemies", ("enemy_int", "enemy_flt")),
    ("n_known_top", ("known_top_id", "known_top_flt")),
    ("n_stasis", ("stasis_id", "stasis_flt")),
    ("n_pile_entries", ("pile_zone", "pile_card_id", "pile_flt")),
    ("n_select", ("select_id", "select_flt")),
)
_KEY_TO_COUNT_KEY: dict[str, str] = {
    ak: ck for ck, aks in _OBS_TRIM_GROUPS for ak in aks
}


def _flatten_obs_dicts(dicts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Pre-concatenate a round's per-step obs dicts ONCE into contiguous flat arrays
    so every PPO microbatch can slice-gather in O(B) instead of grouping across 384 steps."""
    if not dicts:
        return {}
    first = dicts[0]
    first_key = next(iter(first))
    total_rows = sum(int(d[first_key].shape[0]) for d in dicts)
    out: dict[str, np.ndarray] = {}
    for k, sample in first.items():
        ndim = sample.ndim
        dtype = sample.dtype
        if ndim == 1:
            arr = np.empty((total_rows,), dtype=dtype)
            off = 0
            for d in dicts:
                src = d[k]
                b = src.shape[0]
                arr[off : off + b] = src
                off += b
        elif ndim == 2:
            max_d1 = max(int(d[k].shape[1]) for d in dicts)
            arr = np.zeros((total_rows, max_d1), dtype=dtype)
            off = 0
            for d in dicts:
                src = d[k]
                b, w = src.shape
                arr[off : off + b, :w] = src
                off += b
        elif ndim == 3:
            max_d1 = max(int(d[k].shape[1]) for d in dicts)
            d2 = sample.shape[2]
            arr = np.zeros((total_rows, max_d1, d2), dtype=dtype)
            off = 0
            for d in dicts:
                src = d[k]
                b, w, _ = src.shape
                arr[off : off + b, :w, :] = src
                off += b
        else:
            raise ValueError(f"unexpected ndim {ndim} for {k}")
        out[k] = arr
    return out


def _gather_flat_obs_np(
    flat: dict[str, np.ndarray],
    idx: np.ndarray,
) -> dict[str, np.ndarray]:
    """Gather a microbatch from a flattened obs table with exact count-based dim-1 trimming
    (only reads and allocates up to the microbatch's actual max count per variable key)."""
    out: dict[str, np.ndarray] = {}
    trim_widths: dict[str, int] = {}
    for ck, _ in _OBS_TRIM_GROUPS:
        if ck in flat:
            c_sub = flat[ck][idx]
            out[ck] = c_sub
            trim_widths[ck] = max(1, int(c_sub.max())) if c_sub.size > 0 else 1
    for k, arr in flat.items():
        if k in out:
            continue
        ck = _KEY_TO_COUNT_KEY.get(k)
        if ck is not None and ck in trim_widths and arr.ndim >= 2:
            w = min(arr.shape[1], trim_widths[ck])
            out[k] = arr[idx, :w] if w < arr.shape[1] else arr[idx]
        else:
            out[k] = arr[idx]
    return out


def _collate_padded_dicts_np(
    items: list[tuple[dict[str, np.ndarray], int]],
) -> dict[str, np.ndarray]:
    """Vectorized pure-NumPy collation of `(record_obs_dict, row_idx)` grouped by source record."""
    B = len(items)
    by_rec: dict[int, tuple[dict[str, np.ndarray], list[int], list[int]]] = {}
    for dst_i, (d, r) in enumerate(items):
        did = id(d)
        entry = by_rec.get(did)
        if entry is None:
            by_rec[did] = (d, [dst_i], [r])
        else:
            entry[1].append(dst_i)
            entry[2].append(r)
    groups = [
        (d, np.asarray(dst_l, dtype=np.intp), np.asarray(src_l, dtype=np.intp))
        for d, dst_l, src_l in by_rec.values()
    ]
    keys = list(items[0][0].keys())
    out: dict[str, np.ndarray] = {}
    for k in keys:
        sample = items[0][0][k]
        ndim = sample.ndim
        dtype = sample.dtype
        if ndim == 1:
            arr = np.empty((B,), dtype=dtype)
            for d, dst_idx, src_idx in groups:
                arr[dst_idx] = d[k][src_idx]
        elif ndim == 2:
            max_d1 = max(d[k].shape[1] for d, _, _ in groups)
            arr = np.zeros((B, max_d1), dtype=dtype)
            for d, dst_idx, src_idx in groups:
                src_a = d[k]
                w = src_a.shape[1]
                arr[dst_idx, :w] = src_a[src_idx]
        elif ndim == 3:
            max_d1 = max(d[k].shape[1] for d, _, _ in groups)
            d2 = sample.shape[2]
            arr = np.zeros((B, max_d1, d2), dtype=dtype)
            for d, dst_idx, src_idx in groups:
                src_a = d[k]
                w = src_a.shape[1]
                arr[dst_idx, :w, :] = src_a[src_idx]
        else:
            raise ValueError(f"unexpected ndim {ndim} for {k}")
        out[k] = arr
    return out


def _collate_padded_dicts(
    items: list[tuple[dict[str, np.ndarray], int]],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    return {k: _h2d(v, device) for k, v in _collate_padded_dicts_np(items).items()}


def _collate_prefixes_np(
    all_prefixes: list[dict[str, np.ndarray]],
    pref_refs: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, int]:
    """Pure-NumPy deduplication of unique room prefixes in a microbatch."""
    uniq_refs, inv = np.unique(pref_refs, return_inverse=True)
    U = len(uniq_refs)
    first = all_prefixes[int(uniq_refs[0])]
    pref_batch: dict[str, np.ndarray] = {}
    map_max_len = 1
    for k, sample in first.items():
        ndim = sample.ndim
        dtype = sample.dtype
        if ndim == 1:
            arr = np.empty((U,), dtype=dtype)
            for i, ref in enumerate(uniq_refs):
                arr[i] = all_prefixes[int(ref)][k][0]
        elif ndim == 2:
            max_d1 = max(all_prefixes[int(ref)][k].shape[1] for ref in uniq_refs)
            arr = np.zeros((U, max_d1), dtype=dtype)
            for i, ref in enumerate(uniq_refs):
                a = all_prefixes[int(ref)][k]
                arr[i, : a.shape[1]] = a[0]
            if k == "map_room":
                map_max_len = max(1, int((arr > 0).sum(axis=1).max()))
        elif ndim == 3:
            max_d1 = max(all_prefixes[int(ref)][k].shape[1] for ref in uniq_refs)
            d2 = sample.shape[2]
            arr = np.zeros((U, max_d1, d2), dtype=dtype)
            for i, ref in enumerate(uniq_refs):
                a = all_prefixes[int(ref)][k]
                arr[i, : a.shape[1], :] = a[0]
        else:
            raise ValueError(f"unexpected ndim {ndim} for prefix key {k}")
        pref_batch[k] = arr
    return pref_batch, inv.astype(np.int64), map_max_len


def _collate_prefixes(
    all_prefixes: list[dict[str, np.ndarray]],
    pref_refs: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
    """Deduplicate unique room prefixes in a microbatch so `encode_prefix` runs ONCE per room!"""
    pref_np, inv_np, map_max_len = _collate_prefixes_np(all_prefixes, pref_refs)
    return {k: _h2d(v, device) for k, v in pref_np.items()}, _h2d(inv_np, device), map_max_len


def build_optimizers(agent: AgentV2, cfg: TrainConfig) -> tuple[torch.optim.AdamW, PureFloat32Muon]:
    t_muon, s_muon, t_adam, s_adam = agent.split_param_groups()
    no_decay_ids: set[int] = set()
    norm_types: tuple[type[nn.Module], ...] = (nn.Embedding, nn.LayerNorm, FastRMSNorm)
    if hasattr(nn, "RMSNorm"):
        norm_types = (*norm_types, nn.RMSNorm)
    for mod in agent.modules():
        if isinstance(mod, norm_types):
            for p in mod.parameters(recurse=False):
                no_decay_ids.add(id(p))
    for name, p in agent.named_parameters():
        if p.ndim <= 1 or name.endswith(".bias") or name.endswith("value_token"):
            no_decay_ids.add(id(p))
    t_dec = [p for p in t_adam if id(p) not in no_decay_ids]
    t_nod = [p for p in t_adam if id(p) in no_decay_ids]
    s_dec = [p for p in s_adam if id(p) not in no_decay_ids]
    s_nod = [p for p in s_adam if id(p) in no_decay_ids]
    adam_groups = [
        {"params": t_dec, "lr": cfg.lr, "lr_mult": 1.0, "weight_decay": cfg.weight_decay},
        {"params": t_nod, "lr": cfg.lr, "lr_mult": 1.0, "weight_decay": 0.0},
        {"params": s_dec, "lr": cfg.lr * cfg.student_lr_mult, "lr_mult": cfg.student_lr_mult, "weight_decay": cfg.weight_decay},
        {"params": s_nod, "lr": cfg.lr * cfg.student_lr_mult, "lr_mult": cfg.student_lr_mult, "weight_decay": 0.0},
    ]
    adam = torch.optim.AdamW(
        adam_groups,
        betas=(0.9, 0.95),
        eps=cfg.adam_eps,
        weight_decay=cfg.weight_decay,
    )
    muon = PureFloat32Muon(
        [
            {"params": t_muon, "lr": cfg.muon_lr, "lr_mult": 1.0},
            {"params": s_muon, "lr": cfg.muon_lr * cfg.student_lr_mult, "lr_mult": cfg.student_lr_mult},
        ],
        momentum=0.95,
        nesterov=True,
        weight_decay=0.0,
    )
    return adam, muon


def scheduled_lr_scale(round_idx: int, cfg: TrainConfig) -> float:
    if round_idx <= cfg.warmup_rounds:
        return max(0.05, float(round_idx) / max(1, cfg.warmup_rounds))
    prog = min(1.0, float(round_idx - cfg.warmup_rounds) / max(1, cfg.decay_rounds))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine


def scheduled_entropy(round_idx: int, cfg: TrainConfig) -> float:
    prog = min(1.0, float(max(0, round_idx - 1)) / max(1, cfg.entropy_decay_rounds))
    return cfg.entropy_start + (cfg.entropy_end - cfg.entropy_start) * prog


def weights_sha256(agent: AgentV2) -> str:
    h = hashlib.sha256()
    for name, param in sorted(agent.state_dict().items()):
        h.update(name.encode())
        h.update(param.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _normalize_advantages_distributed(
    adv: np.ndarray,
    phases: np.ndarray,
    exchange: Any,
) -> np.ndarray:
    """Globally normalize combat and upper advantages separately across all ranks."""
    normed = np.zeros_like(adv, dtype=np.float32)
    c_mask = phases == C.PHASE_COMBAT
    u_mask = phases == C.PHASE_UPPER

    c_vals = adv[c_mask].astype(np.float64)
    u_vals = adv[u_mask].astype(np.float64)
    stats = exchange.scalars({
        "c_n": float(c_vals.size),
        "c_sum": float(c_vals.sum()) if c_vals.size else 0.0,
        "c_sq": float((c_vals * c_vals).sum()) if c_vals.size else 0.0,
        "u_n": float(u_vals.size),
        "u_sum": float(u_vals.sum()) if u_vals.size else 0.0,
        "u_sq": float((u_vals * u_vals).sum()) if u_vals.size else 0.0,
    })
    for mask, pfx in ((c_mask, "c"), (u_mask, "u")):
        n = stats[f"{pfx}_n"]
        if n * exchange.world_size > 1.0:
            mean = stats[f"{pfx}_sum"] / n
            var = max(0.0, stats[f"{pfx}_sq"] / n - mean * mean)
            std = math.sqrt(var) + 1e-6
            normed[mask] = ((adv[mask] - mean) / std).astype(np.float32)
    return normed


def _explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    if pred.size < 2:
        return 0.0
    var_y = float(np.var(target))
    if var_y < 1e-10:
        return 0.0
    return float(1.0 - np.var(target - pred) / var_y)


def _build_room_grouped_splits(
    upper_n: int,
    combat_pref_arr: list[int],
    exit_pref_arr: list[int],
    n_groups: int,
    rng: np.random.Generator,
) -> list[tuple[list[int], list[int], list[int]]]:
    """Randomly partition upper rows and intact combat rooms (grouped by prefix_ref,
    keeping each room's combat rows + exit anchor together) into `n_groups` balanced
    optimizer groups.

    Eliminates cross-group prefix fragmentation (~4.4-6.4x fewer redundant
    Teacher.encode_prefix() calls) while keeping every transition's marginal group
    inclusion uniform across `n_groups` and preserving thousands of independent random
    rooms per global update.
    """
    groups_u: list[list[int]] = [[] for _ in range(n_groups)]
    groups_c: list[list[int]] = [[] for _ in range(n_groups)]
    groups_e: list[list[int]] = [[] for _ in range(n_groups)]
    sizes = [0] * n_groups

    if upper_n > 0:
        u_perm = rng.permutation(upper_n)
        for idx, u_row in enumerate(u_perm):
            g = idx % n_groups
            groups_u[g].append(int(u_row))
            sizes[g] += 1

    rooms: dict[int, tuple[list[int], list[int]]] = {}
    for i, pref in enumerate(combat_pref_arr):
        entry = rooms.get(pref)
        if entry is None:
            rooms[pref] = ([i], [])
        else:
            entry[0].append(i)
    for i, pref in enumerate(exit_pref_arr):
        entry = rooms.get(pref)
        if entry is None:
            rooms[pref] = ([], [i])
        else:
            entry[1].append(i)

    if rooms:
        room_keys = list(rooms.keys())
        room_order = rng.permutation(len(room_keys))
        for rk_i in room_order:
            c_rows, e_rows = rooms[room_keys[int(rk_i)]]
            g_min = min(range(n_groups), key=sizes.__getitem__)
            if c_rows:
                groups_c[g_min].extend(c_rows)
            if e_rows:
                groups_e[g_min].extend(e_rows)
            sizes[g_min] += len(c_rows) + len(e_rows)

    return [(groups_u[g], groups_c[g], groups_e[g]) for g in range(n_groups)]


def _chunk_upper_indices(
    g_upper: list[int],
    upper_seq_lens: list[int],
    mb_size: int,
) -> list[list[int]]:
    """Split sequence-length-sorted upper indices into microbatches with an automatic
    Act 3/4 VRAM guardrail: short screens (`T <= 115`) can batch up to `min(mb_size, 1024)`,
    while long Shop/Act 3-4 screens (`T > 115`) stay capped at `min(mb_size, 512)`."""
    if not g_upper:
        return []
    if mb_size <= 512:
        return [g_upper[s0 : s0 + mb_size] for s0 in range(0, len(g_upper), mb_size)]

    max_short = min(mb_size, 1024)
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_max_t = 0
    for row_i in g_upper:
        t_len = upper_seq_lens[row_i]
        next_t = t_len if t_len > cur_max_t else cur_max_t
        eff_cap = 512 if next_t > 115 else max_short
        if cur and len(cur) >= eff_cap:
            chunks.append(cur)
            cur = [row_i]
            cur_max_t = t_len
        else:
            cur.append(row_i)
            cur_max_t = next_t
    if cur:
        chunks.append(cur)
    return chunks


def _chunk_combat_indices(
    g_combat: list[int],
    combat_pref_arr: list[int],
    prefix_s_lens: list[int],
    mb_size: int,
) -> list[list[int]]:
    """Split prefix-sorted combat indices into microbatches with an automatic Act 3/4
    VRAM guardrail when `mb_size > 768` (mathematically identical gradient sum!).
    """
    if not g_combat:
        return []
    if mb_size <= 768:
        return [g_combat[s0 : s0 + mb_size] for s0 in range(0, len(g_combat), mb_size)]

    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_u = 0
    last_pref = -1
    cur_max_s = 0
    for row_i in g_combat:
        pref = combat_pref_arr[row_i]
        s_len = prefix_s_lens[pref] if 0 <= pref < len(prefix_s_lens) else 0
        next_u = cur_u + (1 if pref != last_pref else 0)
        next_s = s_len if s_len > cur_max_s else cur_max_s
        eff_cap = 640 if next_s > 125 else (768 if (next_s > 105 or next_u > 220) else mb_size)
        if cur and len(cur) >= eff_cap:
            chunks.append(cur)
            cur = [row_i]
            cur_u = 1
            last_pref = pref
            cur_max_s = s_len
        else:
            cur.append(row_i)
            cur_u = next_u
            last_pref = pref
            cur_max_s = next_s
    if cur:
        chunks.append(cur)
    return chunks


def update_agent(
    agent: AgentV2,
    adam: torch.optim.AdamW,
    muon: PureFloat32Muon,
    batch: RolloutBatch,
    cfg: TrainConfig,
    round_idx: int,
    exchange: Any,
    rng: np.random.Generator,
    device: torch.device,
) -> dict[str, Any]:
    """Run synchronized Dual-GAE PPO + HL-Gauss + Universal Log-Floor + Distillation updates."""
    t_start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    agent.train()
    use_bf16 = cfg.use_bf16 and device.type == "cuda"

    # Update scheduled LRs & entropy (preserving per-group lr_mult for fast Student tracking!)
    lr_scale = scheduled_lr_scale(round_idx, cfg)
    for pg in adam.param_groups:
        pg["lr"] = cfg.lr * lr_scale * float(pg.get("lr_mult", 1.0))
    for pg in muon.param_groups:
        pg["lr"] = cfg.muon_lr * lr_scale * float(pg.get("lr_mult", 1.0))
    ent_coef = scheduled_entropy(round_idx, cfg)

    targets, raw_adv = compute_dual_gae(
        batch,
        cfg.combat_lambda,
        cfg.outer_lambda,
        outer_value_lambda=cfg.outer_value_lambda,
        skip_trivial_upper_lambda=cfg.skip_trivial_upper_lambda,
    )
    adv_norm = _normalize_advantages_distributed(raw_adv, batch.phases, exchange)

    # Pre-update value quality telemetry
    c_mask = batch.phases == C.PHASE_COMBAT
    u_mask = batch.phases == C.PHASE_UPPER
    e_mask = batch.phases == C.PHASE_EXIT_ANCHOR
    ev_all = _explained_variance(batch.values.ravel(), targets.ravel())
    ev_combat = _explained_variance(batch.values[c_mask], targets[c_mask])
    ev_upper = _explained_variance(batch.values[u_mask], targets[u_mask])
    ev_exit = _explained_variance(batch.values[e_mask], targets[e_mask])
    val_mae = float(np.mean(np.abs(batch.values - targets)))
    val_bias = float(np.mean(batch.values - targets))

    # Pre-flatten per-phase obs & auxiliary arrays ONCE per round so microbatch collation
    # is O(B) vectorized slice-gather instead of grouping across up to 384 time-step records.
    upper_n = sum(len(rec["slots"]) for rec in batch.upper_records)
    combat_n = sum(len(rec["slots"]) for rec in batch.combat_records)
    exit_n = sum(len(rec["slots"]) for rec in batch.exit_records)

    flat_pref_obs = _flatten_obs_dicts(batch.prefixes)
    if flat_pref_obs:
        flat_pref_map_lens = (flat_pref_obs["map_room"] > 0).sum(axis=1).astype(np.int32)
        prefix_s_lens = (
            1 + flat_pref_obs["n_deck"] + flat_pref_obs["n_relics"] + flat_pref_map_lens
        ).astype(np.int32).tolist()
    else:
        flat_pref_map_lens = np.empty(0, dtype=np.int32)
        prefix_s_lens = []

    flat_has_ula: np.ndarray | None = None
    flat_ula_tgt: np.ndarray | None = None
    if upper_n > 0:
        flat_upper_obs = _flatten_obs_dicts([rec["obs"] for rec in batch.upper_records])
        flat_upper_chosen = np.concatenate([rec["chosen_idx"].astype(np.int64, copy=False) for rec in batch.upper_records])
        flat_upper_old_lp = np.concatenate([rec["old_logp"].astype(np.float32, copy=False) for rec in batch.upper_records])
        flat_upper_t = np.concatenate([np.full(len(rec["slots"]), rec["t"], dtype=np.intp) for rec in batch.upper_records])
        flat_upper_s = np.concatenate([rec["slots"].astype(np.intp, copy=False) for rec in batch.upper_records])
        flat_upper_tgt = targets[flat_upper_t, flat_upper_s].astype(np.float32, copy=False)
        flat_upper_adv = adv_norm[flat_upper_t, flat_upper_s].astype(np.float32, copy=False)
        flat_upper_map_lens = (flat_upper_obs["map_room"] > 0).sum(axis=1).astype(np.int32)
        upper_seq_lens = (
            5
            + flat_upper_obs["n_deck"]
            + flat_upper_obs["n_relics"]
            + flat_upper_map_lens
            + flat_upper_obs["n_rcounters"]
            + flat_upper_obs["n_potions"]
            + flat_upper_obs["n_obj"]
            + flat_upper_obs["n_legal"]
        ).astype(np.int32).tolist()
        if cfg.upper_lookahead_distill_weight > 0.0 and any("has_lookahead" in rec for rec in batch.upper_records):
            max_leg_u_all = max(
                int(flat_upper_obs["legal_action_id"].shape[1]),
                max(int(rec["lookahead_target"].shape[1]) for rec in batch.upper_records if "has_lookahead" in rec),
            )
            flat_has_ula = np.zeros(upper_n, dtype=np.bool_)
            flat_ula_tgt = np.zeros((upper_n, max_leg_u_all), dtype=np.float16)
            off = 0
            for rec in batch.upper_records:
                b = len(rec["slots"])
                if "has_lookahead" in rec:
                    flat_has_ula[off : off + b] = rec["has_lookahead"]
                    w = rec["lookahead_target"].shape[1]
                    flat_ula_tgt[off : off + b, :w] = rec["lookahead_target"]
                off += b
    else:
        flat_upper_obs = {}
        flat_upper_chosen = np.empty(0, dtype=np.int64)
        flat_upper_old_lp = np.empty(0, dtype=np.float32)
        flat_upper_tgt = np.empty(0, dtype=np.float32)
        flat_upper_adv = np.empty(0, dtype=np.float32)
        flat_upper_map_lens = np.empty(0, dtype=np.int32)
        upper_seq_lens = []

    if combat_n > 0:
        flat_combat_obs = _flatten_obs_dicts([rec["obs"] for rec in batch.combat_records])
        flat_combat_pref = np.concatenate([rec["prefix_refs"].astype(np.int32, copy=False) for rec in batch.combat_records])
        flat_combat_chosen = np.concatenate([rec["chosen_idx"].astype(np.int64, copy=False) for rec in batch.combat_records])
        flat_combat_old_lp = np.concatenate([rec["old_logp"].astype(np.float32, copy=False) for rec in batch.combat_records])
        flat_combat_btgt = np.concatenate([rec["budget_target"].astype(np.int64, copy=False) for rec in batch.combat_records])
        flat_combat_t = np.concatenate([np.full(len(rec["slots"]), rec["t"], dtype=np.intp) for rec in batch.combat_records])
        flat_combat_s = np.concatenate([rec["slots"].astype(np.intp, copy=False) for rec in batch.combat_records])
        flat_combat_tgt = targets[flat_combat_t, flat_combat_s].astype(np.float32, copy=False)
        flat_combat_adv = adv_norm[flat_combat_t, flat_combat_s].astype(np.float32, copy=False)
        max_leg_c_all = max(
            int(flat_combat_obs["legal_action_id"].shape[1]),
            max(int(rec["search_feats"].shape[1]) for rec in batch.combat_records),
        )
        flat_combat_sf = np.zeros((combat_n, max_leg_c_all, C.SEARCH_FEAT_DIM), dtype=np.float32)
        flat_combat_beh = np.zeros((combat_n, max_leg_c_all), dtype=np.float32)
        off = 0
        for rec in batch.combat_records:
            b = len(rec["slots"])
            w = rec["search_feats"].shape[1]
            flat_combat_sf[off : off + b, :w, :] = rec["search_feats"]
            flat_combat_beh[off : off + b, :w] = rec["behavior_probs"]
            off += b
        combat_pref_arr = flat_combat_pref.tolist()
        room_has_sel = np.zeros(len(batch.prefixes), dtype=np.int32)
        sel_prefs = flat_combat_pref[flat_combat_obs["n_select"] > 0]
        if sel_prefs.size > 0:
            room_has_sel[sel_prefs] = 1
        room_has_sel_list = room_has_sel.tolist()
        combat_sort_key = [
            (room_has_sel_list[p] << 40) | (min(prefix_s_lens[p], 4095) << 28) | p
            for p in combat_pref_arr
        ]
    else:
        flat_combat_obs = {}
        flat_combat_pref = np.empty(0, dtype=np.int32)
        flat_combat_chosen = np.empty(0, dtype=np.int64)
        flat_combat_old_lp = np.empty(0, dtype=np.float32)
        flat_combat_btgt = np.empty(0, dtype=np.int64)
        flat_combat_tgt = np.empty(0, dtype=np.float32)
        flat_combat_adv = np.empty(0, dtype=np.float32)
        flat_combat_sf = np.empty((0, 1, C.SEARCH_FEAT_DIM), dtype=np.float32)
        flat_combat_beh = np.empty((0, 1), dtype=np.float32)
        combat_pref_arr = []
        combat_sort_key = []

    if exit_n > 0:
        flat_exit_obs = _flatten_obs_dicts([rec["obs"] for rec in batch.exit_records])
        flat_exit_pref = np.concatenate([rec["prefix_refs"].astype(np.int32, copy=False) for rec in batch.exit_records])
        flat_exit_t = np.concatenate([np.full(len(rec["slots"]), rec["t"], dtype=np.intp) for rec in batch.exit_records])
        flat_exit_s = np.concatenate([rec["slots"].astype(np.intp, copy=False) for rec in batch.exit_records])
        flat_exit_tgt = targets[flat_exit_t, flat_exit_s].astype(np.float32, copy=False)
        exit_pref_arr = flat_exit_pref.tolist()
        exit_sort_key = [
            (min(prefix_s_lens[p], 4095) << 28) | p
            for p in exit_pref_arr
        ]
    else:
        flat_exit_obs = {}
        flat_exit_pref = np.empty(0, dtype=np.int32)
        flat_exit_tgt = np.empty(0, dtype=np.float32)
        exit_pref_arr = []
        exit_sort_key = []

    # Unified global row list: (kind: 0=upper, 1=combat, 2=exit, local_idx)
    all_items: list[tuple[int, int]] = (
        [(0, i) for i in range(upper_n)]
        + [(1, i) for i in range(combat_n)]
        + [(2, i) for i in range(exit_n)]
    )
    local_rows = len(all_items)
    local_group = max(1, cfg.global_batch_size // max(1, exchange.world_size))
    mb_size = cfg.microbatch_size

    # Accumulators for metrics (keep GPU scalars on-device until end of round to eliminate ~2000 .item() syncs!)
    _gpu_keys = (
        "policy_loss", "value_loss", "entropy", "entropy_upper", "entropy_combat",
        "log_floor_loss", "prior_distill_loss", "upper_lookahead_loss",
        "student_policy_loss", "student_value_loss", "student_value_mae",
        "student_exit_vmae", "budget_loss", "approx_kl", "clip_frac",
        "n_policy_rows", "n_upper_multi", "n_upper_lookahead",
        "n_combat_multi", "n_searched", "n_budget",
    )
    m_gpu = {k: torch.zeros((), dtype=torch.float64, device=device) for k in _gpu_keys}
    m = {k: 0.0 for k in _gpu_keys}
    m["n_student_val"] = 0.0
    m["n_student_exit"] = 0.0
    m["n_total"] = 0.0
    m["updates"] = 0
    m["sync_sec"] = 0.0
    teacher_grad_norms: list[torch.Tensor] = []
    student_grad_norms: list[torch.Tensor] = []
    t_combat_params, t_rest_params = agent.teacher.split_combat_only_parameters()
    s_all_params = [p for p in agent.student.parameters() if p.requires_grad]

    for _epoch in range(cfg.ppo_epochs):
        n_groups = max(1, (local_rows + local_group - 1) // local_group)
        if cfg.group_by_prefix:
            group_splits = _build_room_grouped_splits(
                upper_n, combat_pref_arr, exit_pref_arr, n_groups, rng,
            )
        else:
            perm = rng.permutation(local_rows)
            group_splits = []
            for g_idx in range(n_groups):
                grp = perm[g_idx * local_group : (g_idx + 1) * local_group]
                group_splits.append((
                    [all_items[idx][1] for idx in grp if all_items[idx][0] == 0],
                    [all_items[idx][1] for idx in grp if all_items[idx][0] == 1],
                    [all_items[idx][1] for idx in grp if all_items[idx][0] == 2],
                ))

        mean_exit_counts = None
        if cfg.student_exit_independent_norm and exchange.world_size > 1:
            # Gradients are averaged across ranks. Divide local sums by the mean row
            # count to give every exit anchor equal weight, including on sparse ranks.
            counts = [len(g_e) for _, _, g_e in group_splits]
            mean_exit_counts = exchange.scalars({str(i): float(n) for i, n in enumerate(counts)})

        for g_idx, (g_upper, g_combat, g_exit) in enumerate(group_splits):
            denom = float(max(1, len(g_upper) + len(g_combat) + len(g_exit)))
            adam.zero_grad(set_to_none=True)
            muon.zero_grad(set_to_none=True)

            # Sort within the SAME optimizer group to minimize sequence padding & keep intact rooms
            # contiguous! Gradient over the group is the exact sum across microbatches -> 100% equivalent.
            if len(g_upper) > 1:
                g_upper.sort(key=upper_seq_lens.__getitem__)
            if len(g_combat) > 1:
                g_combat.sort(key=combat_sort_key.__getitem__)
            if len(g_exit) > 1:
                g_exit.sort(key=exit_sort_key.__getitem__)

            overlap_grad_sync = (
                exchange.world_size > 1
                and hasattr(exchange, "start_gradients")
                and hasattr(exchange, "finish_gradients")
            )
            deferred_stu_combat: list[tuple | None] = []
            deferred_stu_exit: list[tuple | None] = []

            # ---- Upper microbatches helper (called before combat when serial, or overlapped with
            #      combat-only Teacher WAN AllReduce when `overlap_grad_sync=True`!) ----
            def _run_upper_chunks() -> None:
                def _prep_upper_chunk(chunk: list[int]):
                    idx_arr = np.asarray(chunk, dtype=np.intp)
                    B_loc = len(chunk)
                    obs_np = _gather_flat_obs_np(flat_upper_obs, idx_arr)
                    u_map_max_loc = max(1, int(flat_upper_map_lens[idx_arr].max()))
                    chosen_np = flat_upper_chosen[idx_arr]
                    old_lp_np = flat_upper_old_lp[idx_arr]
                    tgt_v_np = flat_upper_tgt[idx_arr]
                    adv_np = flat_upper_adv[idx_arr]
                    has_ula_np = None
                    ula_tgt_np = None
                    if flat_has_ula is not None and flat_ula_tgt is not None:
                        hu = flat_has_ula[idx_arr]
                        if hu.any():
                            max_leg_u = obs_np["legal_action_id"].shape[1]
                            has_ula_np = hu.astype(np.float32)
                            ula_tgt_np = flat_ula_tgt[idx_arr, :max_leg_u].astype(np.float32)
                    return B_loc, u_map_max_loc, obs_np, chosen_np, old_lp_np, tgt_v_np, adv_np, has_ula_np, ula_tgt_np

                upper_chunks = _chunk_upper_indices(g_upper, upper_seq_lens, mb_size)
                use_up_prefetch = (device.type == "cuda" and len(upper_chunks) > 1)
                up_pool = _get_ppo_prefetch_pool() if use_up_prefetch else None
                up_fut = up_pool.submit(_prep_upper_chunk, upper_chunks[0]) if up_pool is not None else None

                for u_i, chunk in enumerate(upper_chunks):
                    if up_fut is not None:
                        prepped_u = up_fut.result()
                        up_fut = (
                            up_pool.submit(_prep_upper_chunk, upper_chunks[u_i + 1])
                            if (up_pool is not None and u_i + 1 < len(upper_chunks))
                            else None
                        )
                    else:
                        prepped_u = _prep_upper_chunk(chunk)

                    B, u_map_max, obs_np, chosen_np, old_lp_np, tgt_v_np, adv_np, has_ula_np, ula_tgt_np = prepped_u
                    obs_t = {k: _h2d(v, device) for k, v in obs_np.items()}
                    chosen = _h2d(chosen_np, device)
                    old_lp = _h2d(old_lp_np, device)
                    tgt_v = _h2d(tgt_v_np, device)
                    adv_t = _h2d(adv_np, device)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        out = agent.teacher.forward_upper(obs_t, map_max_len=u_map_max)

                    logits = out["logits"]
                    lmask = out["legal_mask"]
                    logp_all = F.log_softmax(logits, dim=-1)
                    new_lp = logp_all.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
                    multi = (lmask.sum(dim=-1) >= 2).float()

                    ratio = torch.exp((new_lp - old_lp).clamp(-20.0, 20.0))
                    surr1 = adv_t * ratio
                    surr2 = adv_t * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                    p_loss = -torch.minimum(surr1, surr2) * multi

                    v_loss = agent.teacher.value_head.loss(out["value_logits"], tgt_v) * cfg.value_weight
                    ent = masked_entropy(logp_all, lmask) * multi
                    fl_loss = universal_log_floor_loss(logp_all, lmask, cfg.log_floor_eps, cfg.log_floor_weight) * multi

                    # Optional universal 1-step Upper Lookahead KL distillation (Wish 3)
                    ula_loss = p_loss.new_zeros(B)
                    n_ula_t = None
                    kl_ula_sum_t = None
                    if has_ula_np is not None and ula_tgt_np is not None:
                        has_ula_t = _h2d(has_ula_np, device) * multi
                        ula_t = _h2d(ula_tgt_np, device) * lmask.float()
                        ula_clamped = ula_t.clamp_min(1e-8) * lmask.float()
                        ula_norm = ula_clamped / ula_clamped.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        kl_ula = (ula_norm * (torch.log(ula_norm.clamp_min(1e-8)) - logp_all.clamp_min(-50.0)) * lmask.float()).sum(dim=-1)
                        ula_loss = cfg.upper_lookahead_distill_weight * kl_ula * has_ula_t
                        n_ula_t = has_ula_t.sum()
                        kl_ula_sum_t = (kl_ula * has_ula_t).sum()

                    actor_loss = (p_loss - ent_coef * ent + fl_loss) * cfg.upper_policy_weight
                    total = (actor_loss + v_loss + ula_loss).sum() / denom
                    total.backward()

                    with torch.no_grad():
                        m_gpu["policy_loss"] += (p_loss * cfg.upper_policy_weight).sum()
                        m_gpu["value_loss"] += v_loss.sum()
                        ent_sum = ent.sum()
                        m_gpu["entropy"] += ent_sum
                        m_gpu["entropy_upper"] += ent_sum
                        m_gpu["log_floor_loss"] += fl_loss.sum()
                        if kl_ula_sum_t is not None and n_ula_t is not None:
                            m_gpu["upper_lookahead_loss"] += kl_ula_sum_t
                            m_gpu["n_upper_lookahead"] += n_ula_t
                        m_gpu["approx_kl"] += ((old_lp - new_lp) * multi).sum()
                        m_gpu["clip_frac"] += (((ratio - 1.0).abs() > cfg.clip_eps).float() * multi).sum()
                        m_sum = multi.sum()
                        m_gpu["n_policy_rows"] += m_sum
                        m_gpu["n_upper_multi"] += m_sum
                        m["n_total"] += float(B)

            if not overlap_grad_sync:
                _run_upper_chunks()

            def _run_student_combat_phase(
                B_loc: int,
                has_sel_loc: bool,
                stu_pref_det_loc: PrefixCache,
                inv_t_loc: torch.Tensor,
                obs_t_loc: dict[str, torch.Tensor],
                beh_norm_loc: torch.Tensor,
                lmask_loc: torch.Tensor,
                multi_loc: torch.Tensor,
                t_v_mean_det_loc: torch.Tensor,
                t_v_logits_det_loc: torch.Tensor,
                tgt_v_loc: torch.Tensor,
            ) -> None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    s_uniq_pref = agent.student.project_static_kv(stu_pref_det_loc)
                    s_row_pref = s_uniq_pref.gather(inv_t_loc)
                    s_out = agent.student(s_row_pref, obs_t_loc, has_sel=has_sel_loc)

                logp_stu = F.log_softmax(s_out["logits"], dim=-1)
                kl_stu_pol = (
                    beh_norm_loc
                    * (torch.log(beh_norm_loc.clamp_min(1e-8)) - logp_stu.clamp_min(-50.0))
                    * lmask_loc.float()
                ).sum(dim=-1)
                stu_pol_loss = cfg.student_policy_weight * kl_stu_pol * multi_loc

                if agent.student.value_head.schema_id != agent.teacher.value_head.schema_id:
                    raise RuntimeError(
                        f"Student/Teacher HL-Gauss schema mismatch: "
                        f"{agent.student.value_head.schema_id} != {agent.teacher.value_head.schema_id}"
                    )
                stu_val_t = agent.student.value_head.kl_to_teacher(s_out["value_logits"], t_v_logits_det_loc)
                stu_val_r = agent.student.value_head.loss(s_out["value_logits"], tgt_v_loc)
                mix = cfg.student_value_teacher_mix
                stu_val_loss = cfg.student_value_weight * (mix * stu_val_t + (1.0 - mix) * stu_val_r)
                if cfg.student_value_mean_weight > 0.0:
                    stu_val_loss = stu_val_loss + cfg.student_value_mean_weight * F.smooth_l1_loss(
                        s_out["value"], t_v_mean_det_loc, beta=0.01, reduction="none"
                    )

                ((stu_pol_loss + stu_val_loss).sum() / denom).backward()

                with torch.no_grad():
                    m_gpu["student_policy_loss"] += (kl_stu_pol * multi_loc).sum()
                    m_gpu["student_value_loss"] += stu_val_loss.sum()
                    m_gpu["student_value_mae"] += (s_out["value"] - t_v_mean_det_loc).abs().sum()
                    m["n_student_val"] += float(B_loc)
                    m["n_total"] += float(B_loc)

            def _run_student_exit_phase(
                B_loc: int,
                stu_pref_det_loc: PrefixCache,
                inv_t_loc: torch.Tensor,
                obs_t_loc: dict[str, torch.Tensor],
                ex_v_mean_det_loc: torch.Tensor,
                ex_v_logits_det_loc: torch.Tensor,
                tgt_v_loc: torch.Tensor,
            ) -> None:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    s_uniq_pref = agent.student.project_static_kv(stu_pref_det_loc)
                    s_ex_mean, s_ex_logits = agent.student.forward_exit(
                        s_uniq_pref.gather(inv_t_loc), obs_t_loc, return_logits=True
                    )

                if agent.student.exit_value_head.schema_id != agent.teacher.value_head.schema_id:
                    raise RuntimeError(
                        f"Student exit / Teacher HL-Gauss schema mismatch: "
                        f"{agent.student.exit_value_head.schema_id} != {agent.teacher.value_head.schema_id}"
                    )
                s_ex_t = agent.student.exit_value_head.kl_to_teacher(s_ex_logits, ex_v_logits_det_loc)
                s_ex_r = agent.student.exit_value_head.loss(s_ex_logits, tgt_v_loc)
                mix = cfg.student_value_teacher_mix
                s_ex_base = mix * s_ex_t + (1.0 - mix) * s_ex_r
                if cfg.student_exit_independent_norm:
                    s_ex_loss = cfg.student_exit_value_weight * s_ex_base
                    if cfg.student_value_mean_weight > 0.0:
                        s_ex_loss = s_ex_loss + cfg.student_value_mean_weight * F.smooth_l1_loss(
                            s_ex_mean, ex_v_mean_det_loc, beta=0.01, reduction="none"
                        )
                    exit_denom = mean_exit_counts[str(g_idx)] if mean_exit_counts is not None else len(g_exit)
                    (s_ex_loss.sum() / exit_denom).backward()
                else:
                    s_ex_loss = cfg.student_value_weight * s_ex_base
                    if cfg.student_value_mean_weight > 0.0:
                        s_ex_loss = s_ex_loss + cfg.student_value_mean_weight * F.smooth_l1_loss(
                            s_ex_mean, ex_v_mean_det_loc, beta=0.01, reduction="none"
                        )
                    (s_ex_loss.sum() / denom).backward()

                with torch.no_grad():
                    m_gpu["student_exit_vmae"] += (s_ex_mean - ex_v_mean_det_loc).abs().sum()
                    m["n_student_exit"] += float(B_loc)
                    m["n_total"] += float(B_loc)

            # ---- Combat microbatches (Teacher Prior + Fusion + Budget + SearchNet, with 1-slot CPU collate prefetch!) ----
            def _prep_combat_chunk(chunk: list[int]):
                idx_arr = np.asarray(chunk, dtype=np.intp)
                B_loc = len(chunk)
                obs_np = _gather_flat_obs_np(flat_combat_obs, idx_arr)
                has_sel_loc = bool((obs_np["n_select"] > 0).any())
                pref_refs = flat_combat_pref[idx_arr]
                uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                inv_np = inv_raw.astype(np.int64, copy=False)
                pref_np = _gather_flat_obs_np(flat_pref_obs, uniq_refs)
                p_map_max_loc = max(1, int(flat_pref_map_lens[uniq_refs].max()))
                max_leg = obs_np["legal_action_id"].shape[1]
                sf_np = flat_combat_sf[idx_arr, :max_leg]
                beh_np = flat_combat_beh[idx_arr, :max_leg]
                chosen_np = flat_combat_chosen[idx_arr]
                old_lp_np = flat_combat_old_lp[idx_arr]
                b_tgt_np = flat_combat_btgt[idx_arr]
                tgt_v_np = flat_combat_tgt[idx_arr]
                adv_np = flat_combat_adv[idx_arr]
                has_any_btgt_loc = bool((b_tgt_np >= 0).any())
                return (
                    B_loc, has_sel_loc, obs_np, pref_np, inv_np, p_map_max_loc,
                    sf_np, beh_np, chosen_np, old_lp_np, b_tgt_np, tgt_v_np, adv_np, has_any_btgt_loc,
                )

            combat_chunks = _chunk_combat_indices(g_combat, combat_pref_arr, prefix_s_lens, mb_size)
            use_prefetch = (device.type == "cuda" and len(combat_chunks) > 1)
            pf_pool = _get_ppo_prefetch_pool() if use_prefetch else None
            next_fut = pf_pool.submit(_prep_combat_chunk, combat_chunks[0]) if pf_pool is not None else None

            for c_i, chunk in enumerate(combat_chunks):
                if next_fut is not None:
                    prepped = next_fut.result()
                    next_fut = (
                        pf_pool.submit(_prep_combat_chunk, combat_chunks[c_i + 1])
                        if (pf_pool is not None and c_i + 1 < len(combat_chunks))
                        else None
                    )
                else:
                    prepped = _prep_combat_chunk(chunk)

                (
                    B, has_sel, obs_np, pref_np, inv_np, p_map_max,
                    sf_np, beh_np, chosen_np, old_lp_np, b_tgt_np, tgt_v_np, adv_np, has_any_btgt,
                ) = prepped
                obs_t = {k: _h2d(v, device) for k, v in obs_np.items()}
                pref_t = {k: _h2d(v, device) for k, v in pref_np.items()}
                inv_t = _h2d(inv_np, device)
                sf_t = _h2d(sf_np, device)
                beh_t = _h2d(beh_np, device)
                chosen = _h2d(chosen_np, device)
                old_lp = _h2d(old_lp_np, device)
                b_tgt = _h2d(b_tgt_np, device)
                tgt_v = _h2d(tgt_v_np, device)
                adv_t = _h2d(adv_np, device)

                # Phase A: Teacher forward + backward FIRST (frees ~20-25 GB Teacher autograd graph
                # BEFORE SearchNet runs! Strictly bit-exact because SearchNet is 100% detached from Teacher.)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    uniq_pref = agent.teacher.encode_prefix(pref_t, map_max_len=p_map_max)
                    row_pref = uniq_pref.gather(inv_t)
                    prior_out = agent.teacher.forward_combat_prior(row_pref, obs_t)
                    post_logits = agent.teacher.forward_combat_fusion(
                        prior_out["action_hidden"],
                        prior_out["prior_logits"],
                        prior_out["root_summary"],
                        sf_t,
                        prior_out["legal_mask"],
                    )

                lmask = prior_out["legal_mask"]
                multi = (lmask.sum(dim=-1) >= 2).float()
                any_seen = (sf_t[..., 7].amax(dim=-1) > 0.5).float() * multi

                logp_post = F.log_softmax(post_logits, dim=-1)
                new_lp = logp_post.gather(1, chosen.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((new_lp - old_lp).clamp(-20.0, 20.0))
                surr1 = adv_t * ratio
                surr2 = adv_t * ratio.clamp(1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
                p_loss = -torch.minimum(surr1, surr2) * multi

                v_loss = agent.teacher.value_head.loss(prior_out["value_logits"], tgt_v) * cfg.value_weight
                ent = masked_entropy(logp_post, lmask) * multi
                fl_loss = universal_log_floor_loss(logp_post, lmask, cfg.log_floor_eps, cfg.log_floor_weight)

                # Self-distillation: teach Teacher's no-search prior to match searched behavior!
                logp_prior = F.log_softmax(prior_out["prior_logits"], dim=-1)
                beh_clamped = beh_t.clamp_min(1e-8) * lmask.float()
                beh_norm = beh_clamped / beh_clamped.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                kl_prior = (beh_norm * (torch.log(beh_norm.clamp_min(1e-8)) - logp_prior.clamp_min(-50.0)) * lmask.float()).sum(dim=-1)
                prior_distill = cfg.prior_distill_weight * kl_prior * any_seen
                # Also apply universal log-floor to prior_logits so no-search prior never collapses!
                prior_fl = universal_log_floor_loss(logp_prior, lmask, cfg.log_floor_eps, cfg.log_floor_weight * 0.5)

                # Adaptive Search-Budget Controller VoI loss (detached from game trunk!)
                if has_any_btgt:
                    has_btgt = b_tgt >= 0
                    is_boss = obs_t["player_flt"][:, 18] > 0.5
                    is_elite = obs_t["player_flt"][:, 19] > 0.5
                    b_logits = agent.teacher.forward_budget(
                        prior_out["root_summary"],
                        prior_out["prior_logits"],
                        lmask,
                        prior_out["value"],
                        is_boss,
                        is_elite,
                    )
                    b_loss = F.cross_entropy(b_logits[has_btgt], b_tgt[has_btgt], reduction="sum") * cfg.budget_head_weight
                    n_b_t = has_btgt.sum()
                else:
                    b_loss = post_logits.new_tensor(0.0)
                    n_b_t = None

                # Keep ONLY tiny detached tensors needed for SearchNet distillation
                stu_pref_det = PrefixCache(
                    s_hidden=uniq_pref.s_hidden.detach(),
                    k_layers=[],
                    v_layers=[],
                    s_valid=uniq_pref.s_valid,
                )
                t_v_mean_det = prior_out["value"].detach()
                t_v_logits_det = prior_out["value_logits"].detach()

                teacher_total = (
                    (p_loss + v_loss - ent_coef * ent + fl_loss + prior_distill + prior_fl).sum()
                    + b_loss
                ) / denom
                teacher_total.backward()

                with torch.no_grad():
                    m_gpu["policy_loss"] += p_loss.sum()
                    m_gpu["value_loss"] += v_loss.sum()
                    ent_sum = ent.sum()
                    m_gpu["entropy"] += ent_sum
                    m_gpu["entropy_combat"] += ent_sum
                    m_gpu["log_floor_loss"] += fl_loss.sum()
                    m_gpu["prior_distill_loss"] += (kl_prior * any_seen).sum()
                    m_gpu["budget_loss"] += b_loss
                    m_gpu["approx_kl"] += ((old_lp - new_lp) * multi).sum()
                    m_gpu["clip_frac"] += (((ratio - 1.0).abs() > cfg.clip_eps).float() * multi).sum()
                    m_sum = multi.sum()
                    m_gpu["n_policy_rows"] += m_sum
                    m_gpu["n_combat_multi"] += m_sum
                    m_gpu["n_searched"] += any_seen.sum()
                    if n_b_t is not None:
                        m_gpu["n_budget"] += n_b_t

                del uniq_pref, row_pref, prior_out, post_logits, logp_post, logp_prior
                del p_loss, v_loss, ent, fl_loss, kl_prior, prior_distill, prior_fl, b_loss, teacher_total

                # Phase B: SearchNet forward + backward on freed GPU memory.
                # On multi-rank clusters (`overlap_grad_sync=True`), defer detached Phase B so
                # ALL SearchNet backward runs concurrently with Teacher's background WAN AllReduce!
                if overlap_grad_sync:
                    deferred_stu_combat.append((
                        B, has_sel, stu_pref_det, inv_t, obs_t,
                        beh_norm.detach(), lmask.detach(), multi.detach(),
                        t_v_mean_det, t_v_logits_det, tgt_v,
                    ))
                    del pref_t, sf_t, beh_t, chosen, old_lp, b_tgt, adv_t
                else:
                    _run_student_combat_phase(
                        B, has_sel, stu_pref_det, inv_t, obs_t,
                        beh_norm, lmask, multi, t_v_mean_det, t_v_logits_det, tgt_v,
                    )
                    del stu_pref_det

            # Stage 1 pipelined WAN launch: combat-only Teacher params (~3.74M on d=384, ~23% of Teacher)
            # are 100% final! Launch their AllReduce while GPU runs Upper + Exit Teacher backward!
            t_combat_handle = None
            if overlap_grad_sync:
                t_sync = time.perf_counter()
                t_combat_handle = exchange.start_gradients(t_combat_params)
                m["sync_sec"] += time.perf_counter() - t_sync
                _run_upper_chunks()

            # ---- Combat Exit Anchor microbatches ----
            for s0 in range(0, len(g_exit), mb_size):
                chunk = g_exit[s0 : s0 + mb_size]
                B = len(chunk)
                idx_arr = np.asarray(chunk, dtype=np.intp)
                obs_np = _gather_flat_obs_np(flat_exit_obs, idx_arr)
                obs_t = {k: _h2d(v, device) for k, v in obs_np.items()}
                pref_refs = flat_exit_pref[idx_arr]
                uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                pref_np = _gather_flat_obs_np(flat_pref_obs, uniq_refs)
                pref_t = {k: _h2d(v, device) for k, v in pref_np.items()}
                inv_t = _h2d(inv_raw.astype(np.int64, copy=False), device)
                p_map_max = max(1, int(flat_pref_map_lens[uniq_refs].max()))
                tgt_v = _h2d(flat_exit_tgt[idx_arr], device)

                # Phase A: Teacher exit forward + backward
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    uniq_pref = agent.teacher.encode_prefix(pref_t, map_max_len=p_map_max)
                    row_pref = uniq_pref.gather(inv_t)
                    ex_v_mean, ex_v_logits = agent.teacher.forward_exit(row_pref, obs_t, return_logits=True)

                v_loss = agent.teacher.value_head.loss(ex_v_logits, tgt_v) * cfg.value_weight
                stu_pref_det = PrefixCache(
                    s_hidden=uniq_pref.s_hidden.detach(),
                    k_layers=[],
                    v_layers=[],
                    s_valid=uniq_pref.s_valid,
                )
                ex_v_mean_det = ex_v_mean.detach()
                ex_v_logits_det = ex_v_logits.detach()
                (v_loss.sum() / denom).backward()

                with torch.no_grad():
                    m_gpu["value_loss"] += v_loss.sum()

                del uniq_pref, row_pref, ex_v_mean, ex_v_logits, v_loss

                # Phase B: SearchNet exit forward + backward (detached from Teacher!)
                if overlap_grad_sync:
                    deferred_stu_exit.append((
                        B, stu_pref_det, inv_t, obs_t, ex_v_mean_det, ex_v_logits_det, tgt_v,
                    ))
                    del pref_t
                else:
                    _run_student_exit_phase(
                        B, stu_pref_det, inv_t, obs_t, ex_v_mean_det, ex_v_logits_det, tgt_v,
                    )
                    del stu_pref_det

            # Synchronize gradients across cluster ranks
            if overlap_grad_sync:
                # Stage 2 pipelined WAN launch: remaining Teacher params (~12.37M on d=384) are 100% final!
                # Queue right behind Stage 1 on `_grad_pool` while GPU runs detached Student backward
                # directly on the already-resident GPU `obs_t` (~57 MB/group — zero duplicate CPU gather/H2D!).
                t_sync = time.perf_counter()
                t_rest_handle = exchange.start_gradients(t_rest_params)
                m["sync_sec"] += time.perf_counter() - t_sync

                for sc_i in range(len(deferred_stu_combat)):
                    (
                        sc_B, sc_has_sel, sc_pref, sc_inv, sc_obs_t,
                        sc_beh, sc_lmask, sc_multi, sc_tvm, sc_tvl, sc_tgt,
                    ) = deferred_stu_combat[sc_i]
                    deferred_stu_combat[sc_i] = None  # release GPU refs immediately after this chunk
                    _run_student_combat_phase(
                        sc_B, sc_has_sel, sc_pref, sc_inv, sc_obs_t,
                        sc_beh, sc_lmask, sc_multi, sc_tvm, sc_tvl, sc_tgt,
                    )
                deferred_stu_combat.clear()

                for se_i in range(len(deferred_stu_exit)):
                    (se_B, se_pref, se_inv, se_obs_t, se_evm, se_evl, se_tgt) = deferred_stu_exit[se_i]
                    deferred_stu_exit[se_i] = None
                    _run_student_exit_phase(se_B, se_pref, se_inv, se_obs_t, se_evm, se_evl, se_tgt)
                deferred_stu_exit.clear()

                # Stage 3 pipelined WAN launch: queue Student (2.6M), join Teacher buckets, clip Teacher while Student syncs!
                t_sync = time.perf_counter()
                stu_handle = exchange.start_gradients(s_all_params)
                exchange.finish_gradients(t_combat_handle)
                exchange.finish_gradients(t_rest_handle)
                m["sync_sec"] += time.perf_counter() - t_sync

                teacher_grad_norms.append(nn.utils.clip_grad_norm_(agent.teacher.parameters(), cfg.max_grad_norm).detach())

                t_sync = time.perf_counter()
                exchange.finish_gradients(stu_handle)
                m["sync_sec"] += time.perf_counter() - t_sync
                student_grad_norms.append(nn.utils.clip_grad_norm_(agent.student.parameters(), cfg.max_grad_norm).detach())
            else:
                t_sync = time.perf_counter()
                exchange.gradients(agent)
                m["sync_sec"] += time.perf_counter() - t_sync

                # Separate gradient clipping for Teacher and SearchNet!
                teacher_grad_norms.append(nn.utils.clip_grad_norm_(agent.teacher.parameters(), cfg.max_grad_norm).detach())
                student_grad_norms.append(nn.utils.clip_grad_norm_(agent.student.parameters(), cfg.max_grad_norm).detach())

            adam.step()
            muon.step()
            m["updates"] += 1

    # Single host readback for all accumulated scalar metrics
    for k, v in m_gpu.items():
        m[k] = float(v.item())
    t_gn_vals = [float(x.item()) for x in teacher_grad_norms]
    s_gn_vals = [float(x.item()) for x in student_grad_norms]
    if device.type == "cuda":
        torch.cuda.empty_cache()

    update_sec = time.perf_counter() - t_start
    n_tot = max(1.0, m["n_total"])
    n_pol = max(1.0, m["n_policy_rows"])
    return {
        "update_sec": update_sec,
        "sync_sec": m["sync_sec"],
        "updates": m["updates"],
        "lr": cfg.lr * lr_scale,
        "muon_lr": cfg.muon_lr * lr_scale,
        "ent_coef": ent_coef,
        "policy_loss": m["policy_loss"] / n_pol,
        "value_loss": m["value_loss"] / n_tot,
        "entropy": m["entropy"] / n_pol,
        "entropy_upper": m["entropy_upper"] / max(1.0, m["n_upper_multi"]),
        "entropy_combat": m["entropy_combat"] / max(1.0, m["n_combat_multi"]),
        "log_floor_loss": m["log_floor_loss"] / n_pol,
        "prior_distill_kl": m["prior_distill_loss"] / max(1.0, m["n_searched"]),
        "upper_lookahead_kl": m["upper_lookahead_loss"] / max(1.0, m["n_upper_lookahead"]),
        "n_upper_lookahead": m["n_upper_lookahead"],
        "student_policy_kl": m["student_policy_loss"] / max(1.0, m["n_combat_multi"]),
        "student_value_loss": m["student_value_loss"] / max(1.0, m["n_student_val"]),
        "student_value_mae_vs_teacher": m["student_value_mae"] / max(1.0, m["n_student_val"]),
        "student_exit_vmae_vs_teacher": m["student_exit_vmae"] / max(1.0, m["n_student_exit"]),
        "budget_loss": m["budget_loss"] / max(1.0, m["n_budget"]),
        "approx_kl": m["approx_kl"] / n_pol,
        "clip_frac": m["clip_frac"] / n_pol,
        "ev_all": ev_all,
        "ev_combat": ev_combat,
        "ev_upper": ev_upper,
        "ev_exit": ev_exit,
        "val_mae": val_mae,
        "val_bias": val_bias,
        "teacher_grad_norm_mean": float(np.mean(t_gn_vals)) if t_gn_vals else 0.0,
        "student_grad_norm_mean": float(np.mean(s_gn_vals)) if s_gn_vals else 0.0,
    }
