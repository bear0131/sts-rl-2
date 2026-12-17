"""Stage 2 From-Scratch End-to-End Unified Backbone + Wave-WMT v2.4 Training & Evaluation.

Eliminates:
  - Separate SearchNetV2 (Student) network and student distillation lag
  - MCTS / PUCT / 8-dim handcrafted combat search features (`forward_combat_fusion`)

Jointly trains from scratch (zero pretrained weights) on untouched original whole-game return (GAE lambda=0.985):
  1. Unified `TeacherV2` backbone (SplitTokenProj + MapDAG + CardSelTask + UpperSlotInvariant):
       - Upper decisions (`PHASE_UPPER`): standard PPO + Scalar Value
       - Post-combat exit anchors (`PHASE_EXIT_ANCHOR`): Scalar Value (`forward_exit`)
       - Combat roots (`PHASE_COMBAT`): Scalar Value + zero-search `prior_logits` (PPO on no-search roots +
         posterior self-distillation from Wave-WMT COMMIT distribution on searched roots)
  2. Autonomous `WaveWMTController` (v2.4 `kl_prior` multi-ply backup + optional `1468bf8` `--global-memory-readout`):
       - Reads `TeacherV2` node encodings (`root_summary`, `action_hidden`, `forward_exit(return_hidden=True)`)
       - Learns STOP/THINK gate, Plackett-Luce Top-K frontier expansion, and precision ΔQ(M_w, a) readout
       - Full-suffix real-outcome PPO (`lambda_think = 1.0`) + stall-free dual compute price `eta`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes
import gc
import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

import sts_v2_native as C
from .config import (
    REWARD_PRESETS,
    ModelConfig,
    RewardSettings,
    build_native_reward_config,
    get_reward_preset,
    is_static_reward_preset,
)
from .evaluate import _make_vec_env
from .model import (
    FastRMSNorm,
    PrefixCache,
    TeacherV2,
    _make_safe_key_mask,
    _pack_active_tokens,
    _pad_dim1_min2,
    _to_autocast_dtype,
)
from .ppo import PureFloat32Muon
from .rollout import _to_device_dict
from .wmt import (
    NODE_LOSS,
    NODE_MID_COMBAT,
    NODE_ROOT,
    NODE_WIN_EXIT,
    WMTConfig,
    plackett_luce_logprob,
    plackett_luce_sample,
    update_budget_dual,
)
from .wmt_stage1 import (
    RootSearchRecord,
    WaveStepRecord,
    WaveWMTController,
    ppo_update_wmt,
    run_causal_intervention_check,
)


def _init_ddp() -> tuple[int, int, int]:
    """Initialize torch.distributed when launched via torchrun; no-op for single process."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return 0, 1, 0
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    dist.init_process_group(backend=backend)
    return rank, world_size, local_rank


@torch.no_grad()
def _broadcast_module(mod: nn.Module, src: int = 0) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    for p in mod.parameters():
        dist.broadcast(p.data, src=src)
    for b in mod.buffers():
        dist.broadcast(b.data, src=src)


@torch.no_grad()
def _sync_modules_grads(mods: list[nn.Module], device: torch.device, world_size: int) -> None:
    """Coalesced FP32 gradient averaging across DDP ranks for one or more modules in a single collective."""
    if world_size <= 1 or not mods:
        return
    params = [p for mod in mods for p in mod.parameters() if p.requires_grad]
    if not params:
        return
    present = torch.tensor([1 if p.grad is not None else 0 for p in params], device=device, dtype=torch.int32)
    dist.all_reduce(present, op=dist.ReduceOp.MAX)
    present_np = present.cpu().numpy()
    active: list[torch.nn.Parameter] = []
    for p, has_g in zip(params, present_np):
        if has_g:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            active.append(p)
    if not active:
        return
    grads_fp32 = [p.grad.detach().float() for p in active]
    flat = torch._utils._flatten_dense_tensors(grads_fp32)
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    unflat = torch._utils._unflatten_dense_tensors(flat, grads_fp32)
    if all(p.grad.dtype == torch.float32 for p in active):
        torch._foreach_copy_([p.grad for p in active], unflat)
    else:
        for p, g_avg in zip(active, unflat):
            p.grad.copy_(g_avg.to(dtype=p.grad.dtype))


def _sync_module_grads(mod: nn.Module, device: torch.device, world_size: int) -> None:
    """Coalesced FP32 gradient averaging across DDP ranks (safe for partially-unused params)."""
    _sync_modules_grads([mod], device, world_size)


def _global_mean_l1_l2(
    vals: np.ndarray,
    device: torch.device,
    world_size: int,
) -> tuple[float, float, float, int]:
    """Compute exact global (mean, L1-equivalent scale + 1e-6, L2 std + 1e-6, count) across DDP ranks.

    L1-equivalent scale = sqrt(pi/2) * E[|x - mean|], which equals exact std for Gaussian
    distributions while resisting <1% heavy-tailed terminal reward outliers (e.g. static 25:1 Heart wins).
    """
    arr = vals.astype(np.float64)
    s1 = float(arr.sum()) if arr.size > 0 else 0.0
    s2 = float((arr * arr).sum()) if arr.size > 0 else 0.0
    cnt = float(arr.size)
    if world_size > 1:
        t = torch.tensor([s1, s2, cnt], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        s1, s2, cnt = float(t[0].item()), float(t[1].item()), float(t[2].item())
    if cnt <= 0.0:
        return 0.0, 1.0, 1.0, 0
    mean = s1 / cnt
    var = max(0.0, (s2 / cnt) - mean * mean)
    l2_std = math.sqrt(var) + 1e-6
    abs_sum = float(np.abs(arr - mean).sum()) if arr.size > 0 else 0.0
    if world_size > 1:
        ta = torch.tensor([abs_sum], dtype=torch.float64, device=device)
        dist.all_reduce(ta, op=dist.ReduceOp.SUM)
        abs_sum = float(ta[0].item())
    l1_scale = math.sqrt(math.pi * 0.5) * (abs_sum / cnt) + 1e-6
    return mean, l1_scale, l2_std, int(round(cnt))


def _global_mean_std(vals: np.ndarray, device: torch.device, world_size: int) -> tuple[float, float]:
    """Compute exact global (mean, std + 1e-6) across DDP ranks."""
    mean, _l1_scale, l2_std, _cnt = _global_mean_l1_l2(vals, device, world_size)
    return mean, l2_std


ADV_NORM_VERSION = "zscore_v1"
ADV_VSTD_ALPHA = 0.0
CRITIC_TARGET_VERSION = "gmac_sr_v1"
ENTROPY_BONUS_VERSION = "tsallis_q2_v1"


def _compute_val_probs_std(
    val_probs: np.ndarray | torch.Tensor,
    centers: np.ndarray | torch.Tensor,
    *,
    chunk: int = 8192,
) -> np.ndarray:
    """Compute per-state distributional Critic std sigma_theta(s) in raw return units.

    Processes rows in bounded chunks to avoid allocating a rollout-sized float64 tensor.
    Rows with malformed probabilities (NaN/inf, negative, or non-positive sum) yield NaN
    so downstream PG-eligibility scaling strictly rejects invalid eligible rows.
    """
    if val_probs.ndim < 2:
        raise ValueError(f"val_probs must have shape (..., n_bins), got {tuple(val_probs.shape)}")
    if isinstance(val_probs, torch.Tensor):
        dev = val_probs.device
        c64_t = (
            centers.detach().to(device=dev, dtype=torch.float64).reshape(-1)
            if isinstance(centers, torch.Tensor)
            else torch.as_tensor(centers, device=dev, dtype=torch.float64).reshape(-1)
        )
        n_bins = int(c64_t.numel())
        if int(val_probs.shape[-1]) != n_bins:
            raise ValueError(f"val_probs last dim {val_probs.shape[-1]} != len(centers) {n_bins}")
        lead_shape = tuple(val_probs.shape[:-1])
        flat_t = val_probs.reshape(-1, n_bins)
        n_rows = int(flat_t.shape[0])
        out_t = torch.full((n_rows,), float("nan"), dtype=torch.float32, device=dev)
        step = max(1, int(chunk))
        with torch.no_grad():
            for i in range(0, n_rows, step):
                p = flat_t[i : i + step].to(dtype=torch.float64)
                s = p.sum(dim=1)
                ok = torch.isfinite(p).all(dim=1) & (p >= 0.0).all(dim=1) & torch.isfinite(s) & (s > 0.0)
                s_safe = torch.where(ok, s, torch.ones_like(s))
                pn = p / s_safe.unsqueeze(1)
                m = (pn * c64_t.unsqueeze(0)).sum(dim=1)
                var = (pn * (c64_t.unsqueeze(0) - m.unsqueeze(1)).square()).sum(dim=1).clamp_min(0.0)
                std_sub = torch.sqrt(var).to(dtype=torch.float32)
                out_t[i : i + step] = torch.where(ok, std_sub, out_t[i : i + step])
        return out_t.view(lead_shape).cpu().numpy()
    c64 = np.asarray(centers.detach().cpu().numpy() if isinstance(centers, torch.Tensor) else centers, dtype=np.float64).reshape(-1)
    n_bins = int(c64.size)
    if int(val_probs.shape[-1]) != n_bins:
        raise ValueError(f"val_probs last dim {val_probs.shape[-1]} != len(centers) {n_bins}")
    lead_shape = val_probs.shape[:-1]
    flat = val_probs.reshape(-1, n_bins)
    n_rows = int(flat.shape[0])
    out = np.full(n_rows, np.nan, dtype=np.float32)
    step = max(1, int(chunk))
    for i in range(0, n_rows, step):
        p = np.asarray(flat[i : i + step], dtype=np.float64)
        s = p.sum(axis=1)
        ok = np.all(np.isfinite(p), axis=1) & np.all(p >= 0.0, axis=1) & np.isfinite(s) & (s > 0.0)
        if np.any(ok):
            pn = p[ok] / s[ok, None]
            m = pn @ c64
            var = np.maximum(0.0, (pn * (c64[None, :] - m[:, None]) ** 2).sum(axis=1))
            sub = np.full(p.shape[0], np.nan, dtype=np.float32)
            sub[ok] = np.sqrt(var).astype(np.float32, copy=False)
            out[i : i + step] = sub
    return out.reshape(lead_shape)


def _apply_damped_vstd_scaling(
    adv_raw: np.ndarray,
    val_std: np.ndarray | None,
    valid_mask: np.ndarray,
    *,
    alpha: float,
    device: torch.device,
    world_size: int,
) -> tuple[np.ndarray, float, float]:
    """Scale PG-eligible advantages by dimensionless state-conditional Critic spread.

    For eligible rows i in pool h:
      b_h = global_mean(sigma_i)
      w_i = sqrt(1 + alpha^2) / sqrt((sigma_i / b_h)^2 + alpha^2)
      x_i = w_i * A_raw_i

    Preserves within-state action ordering (w_i depends strictly on detached state s_i),
    collapses identically to w_i = 1 when spread is constant/zero or val_std is absent,
    and keeps every DDP rank aligned on collectives even with zero local eligible rows.
    """
    if val_std is None:
        return adv_raw.astype(np.float32, copy=True), 0.0, 0.0
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {alpha}")
    vs_local = np.asarray(val_std[valid_mask], dtype=np.float64)
    if vs_local.size > 0 and (not np.all(np.isfinite(vs_local)) or np.any(vs_local < 0.0)):
        raise ValueError("Malformed non-finite or negative Critic val_std on PG-eligible rows")
    loc_sum = float(vs_local.sum()) if vs_local.size > 0 else 0.0
    loc_cnt = float(vs_local.size)
    if world_size > 1:
        t = torch.tensor([loc_sum, loc_cnt], dtype=torch.float64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        tot_sum, tot_cnt = float(t[0].item()), float(t[1].item())
    else:
        tot_sum, tot_cnt = loc_sum, loc_cnt
    b_h = (tot_sum / tot_cnt) if tot_cnt > 0.0 else 0.0
    med_local = float(np.median(vs_local)) if vs_local.size > 0 else 0.0
    scaled = np.asarray(adv_raw, dtype=np.float32).copy()
    if tot_cnt > 0.0 and b_h > 0.0 and vs_local.size > 0:
        a2 = float(alpha) * float(alpha)
        ratio = vs_local / b_h
        w = math.sqrt(1.0 + a2) / np.sqrt(ratio * ratio + a2)
        scaled[valid_mask] = (np.asarray(adv_raw[valid_mask], dtype=np.float64) * w).astype(np.float32, copy=False)
    return scaled, float(b_h), med_local


class AdvantageScaleEMA:
    """DreamerV3-inspired bias-corrected EMA over global L1 advantage scales.

    Dividing centered advantages by a single positive scalar EMA preserves exact linear
    expectation (zero risk-aversion bias against rare high-value Heart wins) while keeping
    bulk |A_norm| and the PG-to-entropy gradient ratio invariant across sparse-reward regimes.
    Supports explicit one-time head rescaling when migrating from l1_ema_v1 -> l1_ema_vstd_v1.
    """

    def __init__(self, decay: float = 0.80, eps: float = 1e-6):
        if not math.isfinite(float(decay)) or not (0.0 <= float(decay) < 1.0):
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        if not math.isfinite(float(eps)) or float(eps) <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.decay = float(decay)
        self.eps = float(eps)
        self.raw: dict[str, float] = {}
        self.steps: dict[str, int] = {}
        self.pending_migration: set[str] = set()

    def mark_pending_migration(self, keys: Any = None) -> None:
        src = self.raw.keys() if keys is None else keys
        self.pending_migration = {str(k) for k in src if str(k) in self.raw}

    def migrate_head(self, key: str, raw_l1: float, loc_l1: float) -> float | None:
        if key not in self.pending_migration:
            return None
        self.pending_migration.discard(key)
        if (
            key in self.raw
            and math.isfinite(float(raw_l1))
            and math.isfinite(float(loc_l1))
            and float(raw_l1) > 0.0
            and float(loc_l1) > 0.0
        ):
            ratio = float(loc_l1) / float(raw_l1)
            self.raw[key] = max(self.raw[key] * ratio, self.eps)
            return ratio
        return None

    def update(self, key: str, batch_scale: float) -> float:
        val = max(float(batch_scale), self.eps)
        if not math.isfinite(val):
            return self.value(key)
        n = self.steps.get(key, 0) + 1
        prev = self.raw.get(key, 0.0)
        raw = self.decay * prev + (1.0 - self.decay) * val
        self.raw[key] = raw
        self.steps[key] = n
        denom = 1.0 - (self.decay ** n) if self.decay > 0.0 else 1.0
        return max(raw / max(denom, 1e-12), self.eps)

    def value(self, key: str, default: float = 1.0) -> float:
        n = self.steps.get(key, 0)
        if n <= 0:
            return max(float(default), self.eps)
        denom = 1.0 - (self.decay ** n) if self.decay > 0.0 else 1.0
        return max(self.raw.get(key, 0.0) / max(denom, 1e-12), self.eps)

    def state_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "decay": self.decay,
            "eps": self.eps,
            "raw": dict(self.raw),
            "steps": dict(self.steps),
        }
        if self.pending_migration:
            out["pending_migration"] = sorted(self.pending_migration)
        return out

    @staticmethod
    def validate_state_dict(state: Any) -> bool:
        if not isinstance(state, dict):
            return False
        d_in = state.get("decay")
        e_in = state.get("eps")
        if type(d_in) not in (int, float) or not math.isfinite(float(d_in)) or not (0.0 <= float(d_in) < 1.0):
            return False
        if type(e_in) not in (int, float) or not math.isfinite(float(e_in)) or float(e_in) <= 0.0:
            return False
        raw_in = state.get("raw")
        steps_in = state.get("steps")
        if not isinstance(raw_in, dict) or not isinstance(steps_in, dict):
            return False
        if set(raw_in.keys()) != set(steps_in.keys()):
            return False
        for k in raw_in:
            if type(k) is not str or k not in ("upper", "combat"):
                return False
            rv = raw_in[k]
            sv = steps_in[k]
            if type(rv) not in (int, float) or not math.isfinite(float(rv)) or float(rv) <= 0.0:
                return False
            if type(sv) is not int or sv <= 0:
                return False
        pm = state.get("pending_migration")
        if pm is not None:
            if not isinstance(pm, list) or not all(type(k) is str and k in ("upper", "combat") and k in raw_in for k in pm):
                return False
        return True

    def load_state_dict(self, state: dict[str, Any] | None, *, strict: bool = False) -> None:
        if state is None:
            if strict:
                raise ValueError("Missing adv_scale_ema state_dict")
            return
        if not self.validate_state_dict(state):
            raise ValueError(f"Malformed adv_scale_ema state_dict: {state!r}")
        self.decay = float(state["decay"])
        self.eps = float(state["eps"])
        self.raw = {str(k): float(v) for k, v in state["raw"].items()}
        self.steps = {str(k): int(v) for k, v in state["steps"].items()}
        pm = state.get("pending_migration")
        self.pending_migration = set(pm) if pm is not None else set()


def _masked_entropy(log_probs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    lp = log_probs.float().masked_fill(~legal_mask, 0.0)
    probs = log_probs.float().exp() * legal_mask.float()
    return -(probs * lp).sum(dim=-1)


def _masked_tsallis_q2_entropy(log_probs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Exact legal-masked Tsallis q=2 (Gini) sparse entropy: 1 - sum_{a in legal} pi(a)^2.

    Returns 0.0 for all-illegal rows and attenuates dominated-action gradients as O(pi(a))
    instead of Shannon's diverging -log(pi(a)).
    """
    probs = log_probs.float().exp() * legal_mask.float()
    has_legal = legal_mask.any(dim=-1)
    gini = (1.0 - (probs * probs).sum(dim=-1)).clamp_min(0.0)
    return torch.where(has_legal, gini, probs.new_zeros(probs.shape[:-1]))


def _extract_exit_aux_outcomes(
    slots: np.ndarray,
    obs: dict[str, np.ndarray],
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract and validate (won, hp_frac) from native PHASE_EXIT_ANCHOR observations."""
    n = int(len(slots))
    hp_cur = np.asarray(obs["hp_cur_flt"], dtype=np.float64)
    res_flt = np.asarray(obs["res_flt"], dtype=np.float64)
    if hp_cur.ndim != 2 or hp_cur.shape[0] != n or hp_cur.shape[1] < 3:
        raise ValueError(f"{context}: malformed hp_cur_flt shape {tuple(hp_cur.shape)} for {n} slots")
    if res_flt.ndim != 2 or res_flt.shape[0] != n or res_flt.shape[1] < 7:
        raise ValueError(f"{context}: malformed res_flt shape {tuple(res_flt.shape)} for {n} slots")
    hp_ratio = hp_cur[:, 2]
    is_vic = res_flt[:, 5] > 0.5
    is_esc = res_flt[:, 6] > 0.5
    if not np.all(np.isfinite(hp_ratio)):
        raise ValueError(f"{context}: non-finite hp_cur_flt[:, 2] in PHASE_EXIT_ANCHOR obs")
    if not np.all(is_vic ^ is_esc):
        bad = np.nonzero(~(is_vic ^ is_esc))[0].tolist()
        raise ValueError(
            f"{context}: expected exactly one of isExitVictory/isExitEscape bits set on exit anchor, bad rows={bad}"
        )
    won = is_vic.astype(np.float32)
    hp = np.clip(hp_ratio, 0.0, 1.0).astype(np.float32)
    return won, hp


def compute_combat_aux_targets(
    phases_buf: np.ndarray,
    term_buf: np.ndarray,
    trunc_buf: np.ndarray,
    exit_records: list[dict[str, Any]],
    *,
    phases_end: np.ndarray | None = None,
    e_end_slots: np.ndarray | None = None,
    e_end_obs: dict[str, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Reverse-scan rollout trajectories to label each completed combat step with (won, post_hp_frac).

    Rules per slot s scanning backward from t = H-1 .. 0 (carry initialized at t = H from e_end):
      - PHASE_EXIT_ANCHOR at t: replaces carry with (won, hp, valid=True) even if outgoing transition
        terminated/truncated (e.g. Heart win or truncation on anchor); anchor itself has aux_valid=False.
      - PHASE_COMBAT with trunc_buf[t, s]: invalidates carry before labeling (t, s).
      - PHASE_COMBAT with term_buf[t, s] (and not trunc): sets carry=(0.0, 0.0, True) before labeling (t, s).
      - Ordinary PHASE_COMBAT: inherits current carry (valid=False if combat is unfinished at horizon H).
      - PHASE_UPPER (or other non-combat): clears carry and leaves aux_valid=False.
    """
    H, B = phases_buf.shape
    if term_buf.shape != (H, B) or trunc_buf.shape != (H, B):
        raise ValueError(
            f"Shape mismatch: phases_buf={phases_buf.shape}, term_buf={term_buf.shape}, trunc_buf={trunc_buf.shape}"
        )
    aux_won = np.zeros((H, B), dtype=np.float32)
    aux_hp = np.zeros((H, B), dtype=np.float32)
    aux_valid = np.zeros((H, B), dtype=np.bool_)

    exit_by_t: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for rec in exit_records:
        t_rec = int(rec["t"])
        if not (0 <= t_rec < H):
            raise ValueError(f"exit_record step t={t_rec} out of bounds [0, {H})")
        slots_arr = np.asarray(rec["slots"], dtype=np.intp)
        if slots_arr.size == 0:
            continue
        won_arr, hp_arr = _extract_exit_aux_outcomes(slots_arr, rec["obs"], context=f"exit_records[t={t_rec}]")
        if t_rec in exit_by_t:
            prev_s, prev_w, prev_h = exit_by_t[t_rec]
            exit_by_t[t_rec] = (
                np.concatenate([prev_s, slots_arr]),
                np.concatenate([prev_w, won_arr]),
                np.concatenate([prev_h, hp_arr]),
            )
        else:
            exit_by_t[t_rec] = (slots_arr, won_arr, hp_arr)

    carry_valid = np.zeros(B, dtype=np.bool_)
    carry_won = np.zeros(B, dtype=np.float32)
    carry_hp = np.zeros(B, dtype=np.float32)

    if phases_end is not None:
        exp_end = np.nonzero(phases_end == C.PHASE_EXIT_ANCHOR)[0].astype(np.intp)
        got_end = np.asarray(e_end_slots, dtype=np.intp) if e_end_slots is not None else np.empty(0, dtype=np.intp)
        if set(exp_end.tolist()) != set(got_end.tolist()):
            raise ValueError(
                f"Bootstrap exit anchor slots mismatch: phases_end has {exp_end.tolist()}, got e_end_slots={got_end.tolist()}"
            )
    n_victories = 0
    n_escapes = 0
    n_deaths = 0
    if e_end_slots is not None and len(e_end_slots) > 0:
        if e_end_obs is None:
            raise ValueError("e_end_obs must be provided when e_end_slots is non-empty")
        end_s = np.asarray(e_end_slots, dtype=np.intp)
        end_w, end_h = _extract_exit_aux_outcomes(end_s, e_end_obs, context="e_end_obs")
        carry_valid[end_s] = True
        carry_won[end_s] = end_w
        carry_hp[end_s] = end_h
        n_victories += int((end_w > 0.5).sum())
        n_escapes += int((end_w <= 0.5).sum())

    ph_combat = int(C.PHASE_COMBAT)
    ph_exit = int(C.PHASE_EXIT_ANCHOR)
    for t in range(H - 1, -1, -1):
        ph = phases_buf[t]
        is_exit = ph == ph_exit
        is_combat = ph == ph_combat
        is_other = ~(is_exit | is_combat)
        term = term_buf[t].astype(np.bool_, copy=False)
        trunc = trunc_buf[t].astype(np.bool_, copy=False)

        if np.any(is_other):
            carry_valid[is_other] = False
            carry_won[is_other] = 0.0
            carry_hp[is_other] = 0.0

        if np.any(is_exit):
            if t not in exit_by_t:
                raise ValueError(f"Missing exit_records entry for PHASE_EXIT_ANCHOR at t={t}")
            e_s, e_w, e_h = exit_by_t[t]
            exp_s = np.nonzero(is_exit)[0].astype(np.intp)
            if set(e_s.tolist()) != set(exp_s.tolist()):
                raise ValueError(
                    f"exit_records slots mismatch at t={t}: phases_buf has {exp_s.tolist()}, records have {e_s.tolist()}"
                )
            carry_valid[e_s] = True
            carry_won[e_s] = e_w
            carry_hp[e_s] = e_h
            n_victories += int((e_w > 0.5).sum())
            n_escapes += int((e_w <= 0.5).sum())

        if np.any(is_combat):
            c_trunc = is_combat & trunc
            if np.any(c_trunc):
                carry_valid[c_trunc] = False
                carry_won[c_trunc] = 0.0
                carry_hp[c_trunc] = 0.0
            c_death = is_combat & term & (~trunc)
            if np.any(c_death):
                carry_valid[c_death] = True
                carry_won[c_death] = 0.0
                carry_hp[c_death] = 0.0
                n_deaths += int(c_death.sum())
            c_lab = is_combat & carry_valid
            if np.any(c_lab):
                aux_valid[t, c_lab] = True
                aux_won[t, c_lab] = carry_won[c_lab]
                aux_hp[t, c_lab] = carry_hp[c_lab]

    return aux_won, aux_hp, aux_valid, {
        "victories": n_victories,
        "escapes": n_escapes,
        "deaths": n_deaths,
    }


def _state_dict_sha256(sd: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        t = sd[k]
        if isinstance(t, torch.Tensor):
            h.update(k.encode("utf-8"))
            h.update(str(tuple(t.shape)).encode("utf-8"))
            h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _masked_forward_kl(
    ref_log_probs: torch.Tensor,
    log_probs: torch.Tensor,
    legal_mask: torch.Tensor,
) -> torch.Tensor:
    """Exact legal-masked forward KL D_KL(pi_ref || pi_cur) in FP32 with zero -inf*0 NaN risk."""
    ref_lp = ref_log_probs.float()
    cur_lp = log_probs.float()
    safe_ref_lp = torch.where(legal_mask, ref_lp, torch.zeros_like(ref_lp))
    safe_cur_lp = torch.where(legal_mask, cur_lp, torch.zeros_like(cur_lp))
    ref_p = torch.where(legal_mask, safe_ref_lp.exp(), torch.zeros_like(ref_lp))
    ref_p = ref_p / ref_p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return (ref_p * (safe_ref_lp - safe_cur_lp)).sum(dim=-1).clamp_min(0.0)


@torch.no_grad()
def _ref_upper_log_probs(
    ref_teacher: TeacherV2,
    obs_t: dict[str, torch.Tensor],
    *,
    map_max_len: int | None,
    use_bf16: bool,
) -> torch.Tensor:
    """Compute detached FP32 reference upper log-probs in an isolated scope before learner forward."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        ref_out = ref_teacher.forward_upper(obs_t, map_max_len=map_max_len)
    return F.log_softmax(ref_out["logits"].float(), dim=-1)


@torch.no_grad()
def _ref_combat_log_probs(
    ref_teacher: TeacherV2,
    pref_t: dict[str, torch.Tensor],
    inv_t: torch.Tensor,
    obs_t: dict[str, torch.Tensor],
    *,
    map_max_len: int | None,
    use_bf16: bool,
) -> torch.Tensor:
    """Compute detached FP32 reference combat log-probs in an isolated scope before learner forward."""
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        ref_uniq_pref = ref_teacher.encode_prefix(pref_t, map_max_len=map_max_len, need_hidden=False)
        ref_row_pref = ref_uniq_pref.gather(inv_t)
        ref_out = ref_teacher.forward_combat_prior(ref_row_pref, obs_t)
    return F.log_softmax(ref_out["prior_logits"].float(), dim=-1)


def scheduled_ref_kl_coef(
    round_idx: int,
    *,
    recalib_until_round: int,
    recalib_kl_coef: float,
    ref_kl_coef: float,
    ref_kl_end: float | None,
    total_rounds: int,
) -> tuple[bool, float, float]:
    """Return (in_critic_recalib, pg_weight, cur_ref_kl) using absolute round boundaries (resume-invariant)."""
    if recalib_until_round > 0 and round_idx <= recalib_until_round:
        return True, 0.0, float(recalib_kl_coef)
    start_r = max(1, int(recalib_until_round) + 1)
    end_val = float(ref_kl_coef) if ref_kl_end is None else float(ref_kl_end)
    if total_rounds <= start_r:
        prog = 0.0
    else:
        prog = min(1.0, max(0.0, float(round_idx - start_r) / float(total_rounds - start_r)))
    cur = float(ref_kl_coef) + (end_val - float(ref_kl_coef)) * prog
    return False, 1.0, cur


def _ev_moments(pred: np.ndarray, target: np.ndarray, symlog_scale: float = 0.0) -> tuple[float, float, float, float, float]:
    """Return additive FP64 moments (cnt, sum_y, sum_y2, sum_err, sum_err2) for exact DDP-pooled EV."""
    if pred.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    p64 = pred.astype(np.float64, copy=False)
    t64 = target.astype(np.float64, copy=False)
    sc = float(symlog_scale)
    if sc > 0.0:
        p64 = np.sign(p64) * np.log1p(np.abs(p64) / sc)
        t64 = np.sign(t64) * np.log1p(np.abs(t64) / sc)
    err = t64 - p64
    return (
        float(t64.size),
        float(t64.sum()),
        float((t64 * t64).sum()),
        float(err.sum()),
        float((err * err).sum()),
    )


def _ev_from_moments(cnt: float, sum_y: float, sum_y2: float, sum_err: float, sum_err2: float) -> float:
    """Compute exact pooled explained variance 1 - Var(y - y_hat) / Var(y) from global moments."""
    if cnt < 2.0:
        return 0.0
    mean_y = sum_y / cnt
    var_y = max(0.0, (sum_y2 / cnt) - mean_y * mean_y)
    if var_y < 1e-10:
        return 0.0
    mean_e = sum_err / cnt
    var_e = max(0.0, (sum_err2 / cnt) - mean_e * mean_e)
    return float(1.0 - var_e / var_y)


def _explained_variance(pred: np.ndarray, target: np.ndarray) -> float:
    return _ev_from_moments(*_ev_moments(pred, target, symlog_scale=0.0))


def _explained_variance_symlog(pred: np.ndarray, target: np.ndarray, symlog_scale: float) -> float:
    """Explained variance in the value head's symlog space (matches raw EV when symlog_scale <= 0)."""
    return _ev_from_moments(*_ev_moments(pred, target, symlog_scale=symlog_scale))


def _map_max_len_np(obs: dict[str, np.ndarray]) -> int:
    return max(1, int((obs["map_room"] > 0).sum(axis=1).max()))


_LIBC_MALLOC_TRIM: Any | None = None
_LIBC_MALLOC_TRIM_PROBED = False


def _release_host_memory() -> None:
    """Reclaim Python cyclic refs and ask glibc to return freed [heap] holes to the OS."""
    global _LIBC_MALLOC_TRIM, _LIBC_MALLOC_TRIM_PROBED
    gc.collect()
    if not _LIBC_MALLOC_TRIM_PROBED:
        _LIBC_MALLOC_TRIM_PROBED = True
        try:
            libc = ctypes.CDLL("libc.so.6")
            fn = getattr(libc, "malloc_trim", None)
            if fn is not None:
                fn.argtypes = [ctypes.c_size_t]
                fn.restype = ctypes.c_int
                _LIBC_MALLOC_TRIM = fn
        except OSError:
            _LIBC_MALLOC_TRIM = None
    if _LIBC_MALLOC_TRIM is not None:
        try:
            _LIBC_MALLOC_TRIM(0)
        except Exception:
            pass


_STAGE2_PREFETCH_POOL: ThreadPoolExecutor | None = None


def _get_stage2_prefetch_pool() -> ThreadPoolExecutor:
    global _STAGE2_PREFETCH_POOL
    if _STAGE2_PREFETCH_POOL is None:
        _STAGE2_PREFETCH_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="s2_collate")
    return _STAGE2_PREFETCH_POOL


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
    """Pre-concatenate a round's per-step batch obs dicts ONCE into contiguous flat arrays."""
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
            if off != total_rows:
                raise ValueError(f"Row count mismatch while flattening key {k!r}: copied {off} != {total_rows}")
        elif ndim == 2:
            ws = [int(d[k].shape[1]) for d in dicts]
            max_d1 = max(ws)
            arr = (
                np.empty((total_rows, max_d1), dtype=dtype)
                if min(ws) == max_d1
                else np.zeros((total_rows, max_d1), dtype=dtype)
            )
            off = 0
            for d in dicts:
                src = d[k]
                b, w = src.shape
                arr[off : off + b, :w] = src
                off += b
            if off != total_rows:
                raise ValueError(f"Row count mismatch while flattening key {k!r}: copied {off} != {total_rows}")
        elif ndim == 3:
            ws = [int(d[k].shape[1]) for d in dicts]
            max_d1 = max(ws)
            d2 = sample.shape[2]
            arr = (
                np.empty((total_rows, max_d1, d2), dtype=dtype)
                if min(ws) == max_d1
                else np.zeros((total_rows, max_d1, d2), dtype=dtype)
            )
            off = 0
            for d in dicts:
                src = d[k]
                b, w, _ = src.shape
                arr[off : off + b, :w, :] = src
                off += b
            if off != total_rows:
                raise ValueError(f"Row count mismatch while flattening key {k!r}: copied {off} != {total_rows}")
        else:
            raise ValueError(f"unexpected ndim {ndim} for {k}")
        out[k] = arr
    return out


def _gather_flat_obs_np(flat: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    """Gather a microbatch from a flattened obs table with exact count-based dim-1 trimming."""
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


def _upload_flat_obs_gpu(flat: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    """Upload a round's flattened obs tables to GPU once (eliminates per-microbatch CPU gather + H2D)."""
    if not flat:
        return {}
    return {k: torch.from_numpy(v).to(device=device, non_blocking=True) for k, v in flat.items()}


def _gather_flat_obs_gpu(
    flat_gpu: dict[str, torch.Tensor],
    flat_np: dict[str, np.ndarray],
    idx_arr: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Gather a microbatch directly on GPU with exact CPU-computed count-based dim-1 trimming."""
    trim_widths: dict[str, int] = {}
    for ck, _ in _OBS_TRIM_GROUPS:
        if ck in flat_np:
            c_sub = flat_np[ck][idx_arr]
            trim_widths[ck] = max(1, int(c_sub.max())) if c_sub.size > 0 else 1
    idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).to(device=device, non_blocking=True)
    out: dict[str, torch.Tensor] = {}
    for k, arr in flat_gpu.items():
        ck = _KEY_TO_COUNT_KEY.get(k)
        if ck is not None and ck in trim_widths and arr.ndim >= 2:
            w = min(int(arr.shape[1]), trim_widths[ck])
            src = arr[:, :w] if w < int(arr.shape[1]) else arr
            out[k] = src.index_select(0, idx_t)
        else:
            out[k] = arr.index_select(0, idx_t)
    return out


def _static_s_max_len_idx(flat_np: dict[str, np.ndarray], idx_arr: np.ndarray, *, compact_map: bool) -> int | None:
    if not compact_map or len(idx_arr) == 0:
        return None if not compact_map else 2
    d_cap = max(2, int(flat_np["deck_id"].shape[1]))
    r_cap = max(2, int(flat_np["relic_id"].shape[1]))
    n_d = np.clip(np.asarray(flat_np["n_deck"][idx_arr], dtype=np.int64), 0, d_cap)
    n_r = np.clip(np.asarray(flat_np["n_relics"][idx_arr], dtype=np.int64), 0, r_cap)
    return max(2, int((3 + n_d + n_r).max()))


def _resource_r_max_len_idx(flat_np: dict[str, np.ndarray], idx_arr: np.ndarray) -> int:
    if len(idx_arr) == 0:
        return 3
    rc_cap = max(2, int(flat_np["rcounter_id"].shape[1]))
    pot_cap = max(2, int(flat_np["potion_set_id"].shape[1]))
    n_rc = np.clip(np.asarray(flat_np["n_rcounters"][idx_arr], dtype=np.int64), 0, rc_cap)
    n_pot = np.clip(np.asarray(flat_np["n_potions"][idx_arr], dtype=np.int64), 0, pot_cap)
    return max(3, int((3 + n_rc + n_pot).max()))


def _combat_br_max_len_idx(flat_np: dict[str, np.ndarray], idx_arr: np.ndarray) -> int:
    if len(idx_arr) == 0:
        return 4
    tot = (
        4
        + np.clip(np.asarray(flat_np["n_hand"][idx_arr], dtype=np.int64), 0, max(2, int(flat_np["hand_id"].shape[1])))
        + np.clip(np.asarray(flat_np["n_enemies"][idx_arr], dtype=np.int64), 0, max(2, int(flat_np["enemy_int"].shape[1])))
        + np.clip(np.asarray(flat_np["n_known_top"][idx_arr], dtype=np.int64), 0, max(2, int(flat_np["known_top_id"].shape[1])))
        + np.clip(np.asarray(flat_np["n_stasis"][idx_arr], dtype=np.int64), 0, max(2, int(flat_np["stasis_id"].shape[1])))
        + np.clip(np.asarray(flat_np["n_pile_entries"][idx_arr], dtype=np.int64), 0, max(2, int(flat_np["pile_card_id"].shape[1])))
        + np.clip(np.asarray(flat_np["n_select"][idx_arr], dtype=np.int64), 0, max(2, int(flat_np["select_id"].shape[1])))
        + np.clip(np.asarray(flat_np["n_rcounters"][idx_arr], dtype=np.int64), 0, max(2, int(flat_np["rcounter_id"].shape[1])))
        + np.clip(np.asarray(flat_np["n_potions"][idx_arr], dtype=np.int64), 0, max(2, int(flat_np["potion_set_id"].shape[1])))
    )
    return max(4, int(tot.max()))


def _build_room_grouped_splits(
    upper_n: int,
    combat_pref_arr: list[int],
    exit_pref_arr: list[int],
    n_groups: int,
    rng: np.random.Generator,
) -> list[tuple[list[int], list[int], list[int]]]:
    """Randomly partition upper rows and intact combat rooms (by prefix_ref) into balanced groups."""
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


def _build_slot_grouped_splits(
    upper_slots: np.ndarray,
    combat_slots: np.ndarray,
    exit_slots: np.ndarray,
    combat_pref_arr: list[int],
    exit_pref_arr: list[int],
    n_groups: int,
    rng: np.random.Generator,
) -> list[tuple[list[int], list[int], list[int]]]:
    """Partition all transitions strictly by env_slot into n_groups disjoint macrobatches.

    Every env_slot's upper, combat, and exit rows live in ONE single group:
      1. Eliminates intra-round episode-prefix memorization (no episode is seen across
         sequential optimizer steps inside an epoch).
      2. Preserves 100% intact combat rooms (same slot => same prefix_ref KV sharing).
      3. Guarantees exact balanced macrobatch sizes whenever each slot runs H steps.
    Falls back to `_build_room_grouped_splits` only for tiny synthetic batches with fewer
    unique slots than `n_groups`.
    """
    slot_arrays = [a for a in (upper_slots, combat_slots, exit_slots) if len(a) > 0]
    if not slot_arrays or n_groups <= 1:
        return [(list(range(len(upper_slots))), list(range(len(combat_slots))), list(range(len(exit_slots))))]

    all_slots = np.concatenate(slot_arrays)
    uniq_slots, counts = np.unique(all_slots, return_counts=True)
    if len(uniq_slots) < n_groups:
        return _build_room_grouped_splits(len(upper_slots), combat_pref_arr, exit_pref_arr, n_groups, rng)

    order = rng.permutation(len(uniq_slots))
    sizes = [0] * n_groups
    slot_to_group: dict[int, int] = {}
    for oi in order:
        s = int(uniq_slots[int(oi)])
        c = int(counts[int(oi)])
        g_min = min(range(n_groups), key=sizes.__getitem__)
        slot_to_group[s] = g_min
        sizes[g_min] += c

    max_slot = int(uniq_slots.max())
    slot_grp_lut = np.empty(max_slot + 1, dtype=np.int32)
    for s, g in slot_to_group.items():
        slot_grp_lut[s] = g

    u_grp = slot_grp_lut[upper_slots] if len(upper_slots) > 0 else np.empty(0, dtype=np.int32)
    c_grp = slot_grp_lut[combat_slots] if len(combat_slots) > 0 else np.empty(0, dtype=np.int32)
    e_grp = slot_grp_lut[exit_slots] if len(exit_slots) > 0 else np.empty(0, dtype=np.int32)
    return [
        (
            np.nonzero(u_grp == g)[0].tolist() if len(u_grp) > 0 else [],
            np.nonzero(c_grp == g)[0].tolist() if len(c_grp) > 0 else [],
            np.nonzero(e_grp == g)[0].tolist() if len(e_grp) > 0 else [],
        )
        for g in range(n_groups)
    ]


_VARLEN_32G_Q_TOKEN_CAP = 212992
_VARLEN_32G_S_TOKEN_CAP = 131072


def _chunk_upper_indices(
    g_upper: list[int],
    upper_seq_lens: list[int],
    mb_size: int,
    *,
    respect_32g_caps: bool = True,
    varlen: bool = False,
) -> list[list[int]]:
    if not g_upper:
        return []
    if (not respect_32g_caps) or mb_size <= 512:
        return [g_upper[s0 : s0 + mb_size] for s0 in range(0, len(g_upper), mb_size)]
    if varlen:
        # 1D ragged varlen uses O(sum_q_tokens) linear activation memory (no O(B*Q^2) dense masks):
        # strictly respects caller's mb_size row cap while bounding total active tokens to keep
        # peak alloc well under 32 GiB even on extreme endless decks.
        eff_row_cap = mb_size
        chunks: list[list[int]] = []
        cur: list[int] = []
        cur_tok = 0
        for row_i in g_upper:
            t_len = upper_seq_lens[row_i]
            if cur and (len(cur) >= eff_row_cap or cur_tok + t_len > _VARLEN_32G_Q_TOKEN_CAP):
                chunks.append(cur)
                cur = [row_i]
                cur_tok = t_len
            else:
                cur.append(row_i)
                cur_tok += t_len
        if cur:
            chunks.append(cur)
        return chunks
    max_mid = min(mb_size, 1024)
    max_short = min(mb_size, 1536)
    chunks = []
    cur = []
    cur_max_t = 0
    for row_i in g_upper:
        t_len = upper_seq_lens[row_i]
        next_t = t_len if t_len > cur_max_t else cur_max_t
        eff_cap = 512 if next_t > 115 else (max_mid if next_t > 75 else max_short)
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


_COMBAT_Q_COUNT_KEYS: tuple[str, ...] = (
    "n_hand",
    "n_enemies",
    "n_known_top",
    "n_stasis",
    "n_pile_entries",
    "n_select",
    "n_rcounters",
    "n_potions",
    "n_legal",
)
# Hard 32 GiB GPU token caps for forward_combat_prior (B, Q, 2*ffn) activations and B*(Q+S) KV/mask buffers.
# Normal Act 1-4 combat chunks (Q~120-150) still pack ~950-1200 rows at full throughput, while rare late-game
# infinite/status/exhaust-select outliers (Q~350-800) split automatically instead of triggering OOM.
_COMBAT_32G_Q_TOKEN_CAP = 147456
_COMBAT_32G_TOT_TOKEN_CAP = 229376


def _combat_q_fields_from_obs(flat_obs: dict[str, np.ndarray], n_rows: int) -> tuple[list[int], ...] | None:
    """Extract per-row combat dynamic count lists matching forward_combat_prior's exact query length Q."""
    if n_rows <= 0 or not flat_obs:
        return None
    if not any(k in flat_obs for k in _COMBAT_Q_COUNT_KEYS):
        return None
    zeros: list[int] | None = None
    fields: list[list[int]] = []
    for k in _COMBAT_Q_COUNT_KEYS:
        arr = flat_obs.get(k)
        if arr is not None:
            fields.append(np.asarray(arr, dtype=np.int32).tolist())
        else:
            if zeros is None:
                zeros = [0] * n_rows
            fields.append(zeros)
    return tuple(fields)


def _prefix_s_fields_from_obs(
    flat_pref_obs: dict[str, np.ndarray],
    eff_pref_map_lens: np.ndarray,
) -> tuple[list[int], list[int], list[int]] | None:
    """Extract per-prefix component counts matching encode_prefix's independent batch-max padding."""
    if not flat_pref_obs or "n_deck" not in flat_pref_obs or "n_relics" not in flat_pref_obs:
        return None
    return (
        np.asarray(flat_pref_obs["n_deck"], dtype=np.int32).tolist(),
        np.asarray(flat_pref_obs["n_relics"], dtype=np.int32).tolist(),
        np.asarray(eff_pref_map_lens, dtype=np.int32).tolist(),
    )


def _chunk_combat_indices(
    g_combat: list[int],
    combat_pref_arr: list[int],
    prefix_s_lens: list[int],
    mb_size: int,
    combat_micro_batch: int | None = None,
    *,
    respect_32g_caps: bool = True,
    combat_q_fields: tuple[list[int], ...] | None = None,
    prefix_s_fields: tuple[list[int], list[int], list[int]] | None = None,
    varlen: bool = False,
) -> list[list[int]]:
    if combat_micro_batch is not None and combat_micro_batch < 1:
        raise ValueError("combat_micro_batch must be positive")
    row_cap = mb_size if combat_micro_batch is None else min(mb_size, combat_micro_batch)
    if not g_combat:
        return []
    if not respect_32g_caps:
        return [g_combat[s0 : s0 + row_cap] for s0 in range(0, len(g_combat), row_cap)]
    if varlen:
        # 1D ragged varlen with zero-copy prefix indexing: memory scales strictly linearly in
        # sum(active Q tokens) + sum(unique prefix S tokens) with zero dense 4D mask or KV gather.
        # Strictly respects caller's row_cap while bounding total active Q and unique prefix S tokens.
        eff_row_cap = row_cap
        if combat_q_fields is not None:
            if len(combat_q_fields) != 9:
                raise ValueError(f"combat_q_fields must have 9 count lists, got {len(combat_q_fields)}")
            f0, f1, f2, f3, f4, f5, f6, f7, f8 = combat_q_fields
        n_ps = len(prefix_s_lens)
        chunks_v: list[list[int]] = []
        cur_v: list[int] = []
        cur_q_tok = 0
        cur_s_tok = 0
        seen_prefs: set[int] = set()
        for row_i in g_combat:
            pref = combat_pref_arr[row_i]
            add_s = (prefix_s_lens[pref] if 0 <= pref < n_ps else 32) if pref not in seen_prefs else 0
            if combat_q_fields is not None:
                row_q = 5 + f0[row_i] + f1[row_i] + f2[row_i] + f3[row_i] + f4[row_i] + f5[row_i] + f6[row_i] + f7[row_i] + f8[row_i]
            else:
                row_q = 16
            if cur_v and (
                len(cur_v) >= eff_row_cap
                or cur_q_tok + row_q > _VARLEN_32G_Q_TOKEN_CAP
                or cur_s_tok + add_s > _VARLEN_32G_S_TOKEN_CAP
            ):
                chunks_v.append(cur_v)
                cur_v = [row_i]
                cur_q_tok = row_q
                cur_s_tok = prefix_s_lens[pref] if 0 <= pref < n_ps else 32
                seen_prefs = {pref}
            else:
                cur_v.append(row_i)
                cur_q_tok += row_q
                cur_s_tok += add_s
                seen_prefs.add(pref)
        if cur_v:
            chunks_v.append(cur_v)
        return chunks_v
    apply_prefix_caps = mb_size > 768 and row_cap > 640
    if combat_q_fields is None and not apply_prefix_caps:
        return [g_combat[s0 : s0 + row_cap] for s0 in range(0, len(g_combat), row_cap)]
    if combat_q_fields is not None:
        if len(combat_q_fields) != 9:
            raise ValueError(f"combat_q_fields must have 9 count lists, got {len(combat_q_fields)}")
        f0, f1, f2, f3, f4, f5, f6, f7, f8 = combat_q_fields
    if prefix_s_fields is not None:
        if len(prefix_s_fields) != 3:
            raise ValueError(f"prefix_s_fields must have 3 count lists, got {len(prefix_s_fields)}")
        pd_arr, pr_arr, pm_arr = prefix_s_fields
        n_ps = len(pd_arr)
    else:
        n_ps = 0
    chunks: list[list[int]] = []
    cur: list[int] = []
    cur_u = 0
    last_pref = -1
    cur_max_s = 0
    md = mr = mm = 0
    m0 = m1 = m2 = m3 = m4 = m5 = m6 = m7 = m8 = 0
    for row_i in g_combat:
        pref = combat_pref_arr[row_i]
        next_u = cur_u + (1 if pref != last_pref else 0)
        if prefix_s_fields is not None:
            if 0 <= pref < n_ps:
                vd = pd_arr[pref]; rd = 2 if vd < 2 else vd
                vr = pr_arr[pref]; rr = 2 if vr < 2 else vr
                vm = pm_arr[pref]; rm = 1 if vm < 1 else vm
            else:
                rd, rr, rm = 2, 2, 1
            nmd = rd if rd > md else md
            nmr = rr if rr > mr else mr
            nmm = rm if rm > mm else mm
            s_len = 1 + rd + rr + rm
            next_s = 1 + nmd + nmr + nmm
        else:
            s_len = prefix_s_lens[pref] if 0 <= pref < len(prefix_s_lens) else 0
            next_s = s_len if s_len > cur_max_s else cur_max_s
        if apply_prefix_caps:
            if next_s > 155:
                eff_cap = 512
            elif next_s > 125:
                eff_cap = 640
            elif next_s > 105:
                eff_cap = 768
            else:
                s_eff = 32 if next_s < 32 else next_s
                eff_cap = min(mb_size, 1536, max(768, 102400 // s_eff))
            # Also bound total unique-prefix encode_prefix tokens (next_u * s_eff <= 53,248)
            # so Act 1/2 batches run 1024-1536 rows for high MFU while Act 2/3/4 long decks
            # stay comfortably under ~21 GiB on 32 GiB GPUs with DecoupledCritic.
            uniq_over = (next_u * (32 if next_s < 32 else next_s)) > 53248
        else:
            eff_cap = row_cap
            uniq_over = False
        if combat_q_fields is not None:
            v0 = f0[row_i]; r0 = 2 if v0 < 2 else v0
            v1 = f1[row_i]; r1 = 2 if v1 < 2 else v1
            v2 = f2[row_i]; r2 = 2 if v2 < 2 else v2
            v3 = f3[row_i]; r3 = 2 if v3 < 2 else v3
            v4 = f4[row_i]; r4 = 2 if v4 < 2 else v4
            v5 = f5[row_i]; r5 = 2 if v5 < 2 else v5
            v6 = f6[row_i]; r6 = 2 if v6 < 2 else v6
            v7 = f7[row_i]; r7 = 2 if v7 < 2 else v7
            v8 = f8[row_i]; r8 = 1 if v8 < 1 else v8
            nm0 = r0 if r0 > m0 else m0
            nm1 = r1 if r1 > m1 else m1
            nm2 = r2 if r2 > m2 else m2
            nm3 = r3 if r3 > m3 else m3
            nm4 = r4 if r4 > m4 else m4
            nm5 = r5 if r5 > m5 else m5
            nm6 = r6 if r6 > m6 else m6
            nm7 = r7 if r7 > m7 else m7
            nm8 = r8 if r8 > m8 else m8
            next_q = 5 + nm0 + nm1 + nm2 + nm3 + nm4 + nm5 + nm6 + nm7 + nm8
            next_b = len(cur) + 1
            q_over = (
                (next_b * next_q > _COMBAT_32G_Q_TOKEN_CAP)
                or (next_b * (next_q + next_s) > _COMBAT_32G_TOT_TOKEN_CAP)
            )
        else:
            q_over = False
        if cur and (len(cur) >= min(eff_cap, row_cap) or uniq_over or q_over):
            chunks.append(cur)
            cur = [row_i]
            cur_u = 1
            last_pref = pref
            cur_max_s = s_len
            if prefix_s_fields is not None:
                md, mr, mm = rd, rr, rm
            if combat_q_fields is not None:
                m0, m1, m2, m3, m4, m5, m6, m7, m8 = r0, r1, r2, r3, r4, r5, r6, r7, r8
        else:
            cur.append(row_i)
            cur_u = next_u
            last_pref = pref
            cur_max_s = next_s
            if prefix_s_fields is not None:
                md, mr, mm = nmd, nmr, nmm
            if combat_q_fields is not None:
                m0, m1, m2, m3, m4, m5, m6, m7, m8 = nm0, nm1, nm2, nm3, nm4, nm5, nm6, nm7, nm8
    if cur:
        chunks.append(cur)
    return chunks


def scheduled_stage2_lr_scale(
    round_idx: int,
    warmup_rounds: int = 0,
    decay_rounds: int = 0,
    min_lr_ratio: float = 0.15,
    decay_start_round: int = 0,
) -> float:
    """Linear warmup + optional constant plateau + cosine decay LR multiplier."""
    if warmup_rounds > 0 and round_idx <= warmup_rounds:
        return max(0.05, float(round_idx) / float(warmup_rounds))
    if decay_rounds <= 0:
        return 1.0
    start = max(int(warmup_rounds), int(decay_start_round))
    if round_idx <= start:
        return 1.0
    prog = min(1.0, float(max(0, round_idx - start)) / float(decay_rounds))
    cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
    return float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * cosine


def _collate_obs_dicts(dicts: list[dict[str, np.ndarray]], device: torch.device) -> dict[str, torch.Tensor]:
    """Collate variable-length per-sample numpy observation dicts into padded GPU tensors."""
    B = len(dicts)
    out: dict[str, torch.Tensor] = {}
    for k in dicts[0].keys():
        arr0 = np.asarray(dicts[0][k])
        if arr0.ndim == 0:
            stacked = np.stack([dicts[i][k] for i in range(B)], axis=0)
            out[k] = torch.from_numpy(stacked).to(device)
        else:
            max_shape = [max(np.asarray(dicts[i][k]).shape[d] for i in range(B)) for d in range(arr0.ndim)]
            buf = np.zeros((B, *max_shape), dtype=arr0.dtype)
            for i in range(B):
                a = np.asarray(dicts[i][k])
                slices = tuple(slice(0, s) for s in a.shape)
                buf[(i, *slices)] = a
            out[k] = torch.from_numpy(buf).to(device)
    return out


def _prefix_true_lens_np(
    pref_np: dict[str, np.ndarray],
    map_max_len: int | None,
    *,
    compact_map_prefix: bool = False,
) -> np.ndarray:
    """Compute exact last-valid-token + 1 prefix lengths on CPU (matches packed TeacherV2.encode_prefix)."""
    d_cap = int(pref_np["deck_id"].shape[1])
    r_cap = int(pref_np["relic_id"].shape[1])
    n_deck = np.clip(np.asarray(pref_np["n_deck"], dtype=np.int64), 0, d_cap)
    n_rel = np.clip(np.asarray(pref_np["n_relics"], dtype=np.int64), 0, r_cap)
    if compact_map_prefix:
        T = 1 + d_cap + r_cap + 2
        if len(n_deck) == 0:
            return np.empty(0, dtype=np.int32)
        # Compact-map encode_prefix passes s_max_len = max(2, max(3 + n_deck + n_rel));
        # if s_max < T, every row's active tokens are stably packed within [:3 + n_deck + n_rel].
        row_bound = 3 + n_deck + n_rel
        s_max = max(2, int(row_bound.max()))
        if T > 2 and s_max < T:
            return row_bound.astype(np.int32)
        return np.full(len(n_deck), T, dtype=np.int32)
    m_arr = np.asarray(pref_np["map_room"]) > 0
    m_width = int(m_arr.shape[1])
    m_cap = max(1, min(m_width, int(map_max_len))) if map_max_len is not None else max(1, m_width)
    n_map = np.clip(m_arr.sum(axis=1, dtype=np.int64), 0, m_cap)
    T = 1 + d_cap + r_cap + m_cap
    if len(n_deck) == 0:
        return np.empty(0, dtype=np.int32)
    valid_cnt = 1 + n_deck + n_rel + n_map
    s_max = max(2, int(valid_cnt.max()))
    if T > 2 and s_max < T:
        return valid_cnt.astype(np.int32)
    # Full-width shortcut (no outer s_tok packing): also respect inner _pack_active_tokens shortcut when m_cap >= m_width.
    if m_cap >= m_width:
        pos = np.arange(1, m_width + 1, dtype=np.int64)[None, :]
        map_last = (m_arr.astype(np.int64) * pos).max(axis=1)
    else:
        map_last = n_map
    return np.where(
        map_last > 0,
        1 + d_cap + r_cap + map_last,
        np.where(n_rel > 0, 1 + d_cap + n_rel, np.where(n_deck > 0, 1 + n_deck, 1)),
    ).astype(np.int32)


def _static_s_max_len_np(obs_np: dict[str, np.ndarray], *, compact_map: bool) -> int | None:
    """CPU upper bound on active static prefix tokens (avoids GPU->CPU .item() sync during packing)."""
    if not compact_map:
        return None
    n_deck_arr = np.asarray(obs_np["n_deck"], dtype=np.int64)
    if len(n_deck_arr) == 0:
        return 2
    d_cap = max(2, int(obs_np["deck_id"].shape[1]))
    r_cap = max(2, int(obs_np["relic_id"].shape[1]))
    n_d = np.clip(n_deck_arr, 0, d_cap)
    n_r = np.clip(np.asarray(obs_np["n_relics"], dtype=np.int64), 0, r_cap)
    return max(2, int((3 + n_d + n_r).max()))


def _resource_r_max_len_np(obs_np: dict[str, np.ndarray]) -> int:
    """CPU exact max active resource tokens (3 base + rcounter + potion) for zero-sync packing."""
    n_rc_arr = np.asarray(obs_np["n_rcounters"], dtype=np.int64)
    if len(n_rc_arr) == 0:
        return 3
    rc_cap = max(2, int(obs_np["rcounter_id"].shape[1]))
    pot_cap = max(2, int(obs_np["potion_set_id"].shape[1]))
    n_rc = np.clip(n_rc_arr, 0, rc_cap)
    n_pot = np.clip(np.asarray(obs_np["n_potions"], dtype=np.int64), 0, pot_cap)
    return max(3, int((3 + n_rc + n_pot).max()))


def _combat_br_max_len_np(obs_np: dict[str, np.ndarray]) -> int:
    """CPU exact max active [b_tok, r_tok] tokens (4 base + 8 variable fields) for zero-sync packing."""
    n_hand_arr = np.asarray(obs_np["n_hand"], dtype=np.int64)
    if len(n_hand_arr) == 0:
        return 4
    tot = (
        4
        + np.clip(n_hand_arr, 0, max(2, int(obs_np["hand_id"].shape[1])))
        + np.clip(np.asarray(obs_np["n_enemies"], dtype=np.int64), 0, max(2, int(obs_np["enemy_int"].shape[1])))
        + np.clip(np.asarray(obs_np["n_known_top"], dtype=np.int64), 0, max(2, int(obs_np["known_top_id"].shape[1])))
        + np.clip(np.asarray(obs_np["n_stasis"], dtype=np.int64), 0, max(2, int(obs_np["stasis_id"].shape[1])))
        + np.clip(np.asarray(obs_np["n_pile_entries"], dtype=np.int64), 0, max(2, int(obs_np["pile_card_id"].shape[1])))
        + np.clip(np.asarray(obs_np["n_select"], dtype=np.int64), 0, max(2, int(obs_np["select_id"].shape[1])))
        + np.clip(np.asarray(obs_np["n_rcounters"], dtype=np.int64), 0, max(2, int(obs_np["rcounter_id"].shape[1])))
        + np.clip(np.asarray(obs_np["n_potions"], dtype=np.int64), 0, max(2, int(obs_np["potion_set_id"].shape[1])))
    )
    return max(4, int(tot.max()))


@torch.no_grad()
def _eval_deferred_exit_records(
    teacher: TeacherV2,
    round_prefixes: list[dict[str, np.ndarray]],
    exit_records: list[dict[str, Any]],
    val_buf: np.ndarray,
    *,
    device: torch.device,
    use_bf16: bool,
    micro_batch: int = 1024,
    combat_micro_batch: int | None = None,
    respect_32g_caps: bool = True,
    val_probs_buf: np.ndarray | torch.Tensor | None = None,
) -> None:
    """Batch-evaluate all rollout PHASE_EXIT_ANCHOR rows once per round instead of syncing every step."""
    if not exit_records:
        return
    flat_obs = _flatten_obs_dicts([rec["obs"] for rec in exit_records])
    flat_pref_obs = _flatten_obs_dicts(round_prefixes) if round_prefixes else {}
    pref_refs = np.concatenate([np.asarray(rec["pref_refs"], dtype=np.int32) for rec in exit_records], axis=0)
    slots_all = np.concatenate([np.asarray(rec["slots"], dtype=np.int32) for rec in exit_records], axis=0)
    ts_all = np.concatenate(
        [np.full(len(rec["slots"]), int(rec["t"]), dtype=np.int32) for rec in exit_records],
        axis=0,
    )
    compact_map = bool(getattr(teacher, "compact_map_prefix", False))
    if flat_pref_obs:
        n_prefixes = int(next(iter(flat_pref_obs.values())).shape[0])
        flat_pref_map = (
            np.full(n_prefixes, 2, dtype=np.int32)
            if compact_map
            else (flat_pref_obs["map_room"] > 0).sum(axis=1).astype(np.int32)
        )
        pref_s_lens = (1 + flat_pref_obs["n_deck"] + flat_pref_obs["n_relics"] + flat_pref_map).astype(np.int32).tolist()
        pref_s_fields = _prefix_s_fields_from_obs(flat_pref_obs, flat_pref_map)
    else:
        pref_s_lens = []
        pref_s_fields = None
    pref_arr_list = pref_refs.tolist()
    order_e = sorted(
        range(len(pref_arr_list)),
        key=lambda i: ((min(pref_s_lens[pref_arr_list[i]], 4095) if pref_s_lens else 0) << 20) | pref_arr_list[i],
    )
    chunk_sz = max(1, int(micro_batch))
    eff_c_mb = min(chunk_sz, int(combat_micro_batch)) if combat_micro_batch is not None else chunk_sz
    for chunk in _chunk_combat_indices(
        order_e, pref_arr_list, pref_s_lens, chunk_sz, eff_c_mb,
        respect_32g_caps=respect_32g_caps, prefix_s_fields=pref_s_fields,
        varlen=(device.type == "cuda"),
    ):
        idx = np.asarray(chunk, dtype=np.intp)
        obs_np = _gather_flat_obs_np(flat_obs, idx)
        sub_refs = pref_refs[idx]
        uniq_refs, inv_raw = np.unique(sub_refs, return_inverse=True)
        pref_np = _gather_flat_obs_np(flat_pref_obs, uniq_refs)
        p_map_max = None if compact_map else _map_max_len_np(pref_np)
        p_s_max = _static_s_max_len_np(pref_np, compact_map=compact_map)
        obs_t = _to_device_dict(obs_np, device)
        pref_t = _to_device_dict(pref_np, device)
        inv_t = torch.from_numpy(inv_raw.astype(np.int64, copy=False)).to(device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            if device.type == "cuda":
                uniq_pref = teacher.encode_prefix_varlen(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                if val_probs_buf is not None:
                    e_v, e_logits = teacher.forward_exit_varlen(uniq_pref, inv_t, obs_t, return_logits=True)
                else:
                    e_v = teacher.forward_exit_varlen(uniq_pref, inv_t, obs_t)
                    e_logits = None
            else:
                uniq_pref = teacher.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                row_pref = uniq_pref.gather(inv_t)
                if val_probs_buf is not None:
                    e_v, e_logits = teacher.forward_exit(row_pref, obs_t, return_logits=True)
                else:
                    e_v = teacher.forward_exit(row_pref, obs_t)
                    e_logits = None
        val_buf[ts_all[idx], slots_all[idx]] = e_v.float().cpu().numpy().astype(np.float32, copy=False)
        if val_probs_buf is not None and e_logits is not None:
            e_probs_gpu = F.softmax(e_logits.float(), dim=-1)
            if isinstance(val_probs_buf, torch.Tensor):
                t_idx_g = torch.from_numpy(ts_all[idx].astype(np.int64, copy=False)).to(device=val_probs_buf.device, non_blocking=True)
                s_idx_g = torch.from_numpy(slots_all[idx].astype(np.int64, copy=False)).to(device=val_probs_buf.device, non_blocking=True)
                val_probs_buf[t_idx_g, s_idx_g] = e_probs_gpu.to(device=val_probs_buf.device, dtype=val_probs_buf.dtype)
            else:
                val_probs_buf[ts_all[idx], slots_all[idx]] = (
                    e_probs_gpu.cpu().numpy().astype(np.float32, copy=False)
                )


@torch.no_grad()
def _eval_deferred_critic_rollout(
    critic: TeacherV2,
    round_prefixes: list[dict[str, np.ndarray]],
    upper_records: list[dict[str, Any]],
    combat_records: list[dict[str, Any]],
    exit_records: list[dict[str, Any]],
    val_buf: np.ndarray,
    *,
    device: torch.device,
    use_bf16: bool,
    micro_batch: int = 1024,
    combat_micro_batch: int | None = None,
    respect_32g_caps: bool = True,
    val_probs_buf: np.ndarray | torch.Tensor | None = None,
) -> None:
    """Batch-evaluate all rollout rows with the decoupled Critic once per round (zero step-by-step syncs)."""
    chunk_u = max(1, int(micro_batch))
    eff_combat_mb = min(chunk_u, int(combat_micro_batch)) if combat_micro_batch is not None else None
    if upper_records:
        flat_u = _flatten_obs_dicts([rec["obs"] for rec in upper_records])
        slots_u = np.concatenate([np.asarray(rec["slots"], dtype=np.int32) for rec in upper_records], axis=0)
        ts_u = np.concatenate([np.full(len(rec["slots"]), int(rec["t"]), dtype=np.int32) for rec in upper_records], axis=0)
        if getattr(critic, "compact_map_prefix", False):
            u_map_lens = np.full(len(slots_u), 2, dtype=np.int32)
        else:
            u_map_lens = (flat_u["map_room"] > 0).sum(axis=1).astype(np.int32)
        u_lens = (
            5 + flat_u["n_deck"] + flat_u["n_relics"] + u_map_lens
            + flat_u["n_rcounters"] + flat_u["n_potions"] + flat_u["n_obj"] + flat_u["n_legal"]
        ).astype(np.int32).tolist()
        order_u = sorted(range(len(u_lens)), key=u_lens.__getitem__)
        for chunk in _chunk_upper_indices(order_u, u_lens, chunk_u, respect_32g_caps=respect_32g_caps):
            idx = np.asarray(chunk, dtype=np.intp)
            obs_np = _gather_flat_obs_np(flat_u, idx)
            u_map_max = max(1, int(u_map_lens[idx].max()))
            obs_t = _to_device_dict(obs_np, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out_u = critic.forward_upper(obs_t, map_max_len=u_map_max)
            val_buf[ts_u[idx], slots_u[idx]] = out_u["value"].float().cpu().numpy().astype(np.float32, copy=False)
            if val_probs_buf is not None:
                u_probs_gpu = F.softmax(out_u["value_logits"].float(), dim=-1)
                if isinstance(val_probs_buf, torch.Tensor):
                    t_idx_g = torch.from_numpy(ts_u[idx].astype(np.int64, copy=False)).to(device=val_probs_buf.device, non_blocking=True)
                    s_idx_g = torch.from_numpy(slots_u[idx].astype(np.int64, copy=False)).to(device=val_probs_buf.device, non_blocking=True)
                    val_probs_buf[t_idx_g, s_idx_g] = u_probs_gpu.to(device=val_probs_buf.device, dtype=val_probs_buf.dtype)
                else:
                    val_probs_buf[ts_u[idx], slots_u[idx]] = u_probs_gpu.cpu().numpy().astype(np.float32, copy=False)

    if combat_records:
        flat_c = _flatten_obs_dicts([rec["obs"] for rec in combat_records])
        pref_refs = np.concatenate([np.asarray(rec["pref_refs"], dtype=np.int32) for rec in combat_records], axis=0)
        slots_c = np.concatenate([np.asarray(rec["slots"], dtype=np.int32) for rec in combat_records], axis=0)
        ts_c = np.concatenate([np.full(len(rec["slots"]), int(rec["t"]), dtype=np.int32) for rec in combat_records], axis=0)
        flat_pref_obs = _flatten_obs_dicts(round_prefixes) if round_prefixes else {}
        if flat_pref_obs:
            n_prefixes = int(next(iter(flat_pref_obs.values())).shape[0])
            flat_pref_map = (
                np.full(n_prefixes, 2, dtype=np.int32)
                if getattr(critic, "compact_map_prefix", False)
                else (flat_pref_obs["map_room"] > 0).sum(axis=1).astype(np.int32)
            )
        else:
            flat_pref_map = np.empty(0, dtype=np.int32)
        pref_s_lens = (
            (1 + flat_pref_obs["n_deck"] + flat_pref_obs["n_relics"] + flat_pref_map).astype(np.int32).tolist()
            if flat_pref_obs
            else []
        )
        pref_s_fields = _prefix_s_fields_from_obs(flat_pref_obs, flat_pref_map) if flat_pref_obs else None
        pref_arr_list = pref_refs.tolist()
        c_q_fields = _combat_q_fields_from_obs(flat_c, len(pref_arr_list))
        order_c = sorted(
            range(len(pref_arr_list)),
            key=lambda i: (min(pref_s_lens[pref_arr_list[i]], 4095) << 20) | pref_arr_list[i],
        )
        for chunk in _chunk_combat_indices(
            order_c, pref_arr_list, pref_s_lens, chunk_u, eff_combat_mb,
            respect_32g_caps=respect_32g_caps, combat_q_fields=c_q_fields, prefix_s_fields=pref_s_fields,
        ):
            idx = np.asarray(chunk, dtype=np.intp)
            obs_np = _gather_flat_obs_np(flat_c, idx)
            sub_refs = pref_refs[idx]
            uniq_refs, inv_raw = np.unique(sub_refs, return_inverse=True)
            pref_np = _gather_flat_obs_np(flat_pref_obs, uniq_refs)
            p_map_max = max(1, int(flat_pref_map[uniq_refs].max()))
            obs_t = _to_device_dict(obs_np, device)
            pref_t = _to_device_dict(pref_np, device)
            inv_t = torch.from_numpy(inv_raw.astype(np.int64, copy=False)).to(device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                uniq_pref = critic.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False)
                row_pref = uniq_pref.gather(inv_t)
                out_c = critic.forward_combat_prior(row_pref, obs_t)
            val_buf[ts_c[idx], slots_c[idx]] = out_c["value"].float().cpu().numpy().astype(np.float32, copy=False)
            if val_probs_buf is not None:
                c_probs_gpu = F.softmax(out_c["value_logits"].float(), dim=-1)
                if isinstance(val_probs_buf, torch.Tensor):
                    t_idx_g = torch.from_numpy(ts_c[idx].astype(np.int64, copy=False)).to(device=val_probs_buf.device, non_blocking=True)
                    s_idx_g = torch.from_numpy(slots_c[idx].astype(np.int64, copy=False)).to(device=val_probs_buf.device, non_blocking=True)
                    val_probs_buf[t_idx_g, s_idx_g] = c_probs_gpu.to(device=val_probs_buf.device, dtype=val_probs_buf.dtype)
                else:
                    val_probs_buf[ts_c[idx], slots_c[idx]] = c_probs_gpu.cpu().numpy().astype(np.float32, copy=False)

    if exit_records:
        _eval_deferred_exit_records(
            critic,
            round_prefixes,
            exit_records,
            val_buf,
            device=device,
            use_bf16=use_bf16,
            micro_batch=chunk_u,
            combat_micro_batch=eff_combat_mb,
            respect_32g_caps=respect_32g_caps,
            val_probs_buf=val_probs_buf,
        )


class TeacherPrefixBank:
    """Lightweight Teacher-only Static-KV RoomPrefixBank (zero Student / s_hidden overhead)."""

    def __init__(self, num_envs: int, device: torch.device):
        self.num_envs = num_envs
        self.device = device
        self.versions = np.zeros(num_envs, dtype=np.int64)
        self.prefix_ref = np.full(num_envs, -1, dtype=np.int32)
        self.slot_s_len = np.ones(num_envs, dtype=np.int32)
        self.round_prefixes: list[dict[str, np.ndarray]] = []
        self._prefix_count = 0
        self.s_cap = 0
        self.t_layers = 0
        self.t_kv: torch.Tensor | None = None
        self.s_valid: torch.Tensor | None = None

    def reset_round_store(self) -> None:
        self.round_prefixes = []
        self._prefix_count = 0
        self.prefix_ref.fill(-1)
        self.versions.fill(0)

    def release_gpu_cache(self) -> None:
        self.t_kv = None
        self.s_valid = None
        self.s_cap = 0
        self.versions.fill(0)
        self.prefix_ref.fill(-1)
        self.slot_s_len.fill(1)

    def _ensure_capacity(self, new_s: int, t_cache: PrefixCache) -> None:
        if self.t_kv is not None and new_s <= self.s_cap:
            return
        cap = max(new_s, 192, self.s_cap * 2 if self.s_cap > 0 else 192)
        N = self.num_envs
        dev = self.device
        Lt = len(t_cache.k_layers)
        self.t_layers = Lt
        tk0 = t_cache.k_layers[0]

        new_kv = torch.zeros((N, 2 * Lt, tk0.shape[1], cap, tk0.shape[3]), dtype=tk0.dtype, device=dev)
        new_val = torch.zeros((N, cap), dtype=torch.bool, device=dev)
        if self.t_kv is not None and self.s_valid is not None:
            new_kv[:, :, :, : self.s_cap] = self.t_kv
            new_val[:, : self.s_cap] = self.s_valid
        self.t_kv = new_kv
        self.s_valid = new_val
        self.s_cap = cap

    @torch.no_grad()
    def sync_slots(
        self,
        env: C.VecStsEnv,
        teacher: TeacherV2,
        slots: np.ndarray,
        versions: np.ndarray,
        use_bf16: bool,
        store_cpu: bool = True,
    ) -> None:
        if len(slots) == 0:
            return
        if self.t_kv is None:
            stale_arr = np.asarray(slots, dtype=np.int32)
        else:
            mask = versions[slots] != self.versions[slots]
            if store_cpu:
                mask = mask | (self.prefix_ref[slots] < 0)
            if not mask.any():
                return
            stale_arr = np.asarray(slots[mask], dtype=np.int32)
        if len(stale_arr) == 0:
            return
        pref_np = env.encode_static_prefixes(stale_arr)
        compact_map = bool(getattr(teacher, "compact_map_prefix", False))
        p_map_max = None if compact_map else _map_max_len_np(pref_np)
        true_lens_np = _prefix_true_lens_np(
            pref_np, p_map_max, compact_map_prefix=compact_map
        )
        pref_t = _to_device_dict(pref_np, self.device)
        p_s_max = _static_s_max_len_np(pref_np, compact_map=compact_map)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            t_cache = teacher.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
        new_s = t_cache.s_valid.shape[1]
        self._ensure_capacity(new_s, t_cache)

        idx = torch.as_tensor(stale_arr, dtype=torch.long, device=self.device)
        self.s_valid[idx, :] = False
        self.s_valid[idx, :new_s] = t_cache.s_valid
        kv_stack = torch.stack([*t_cache.k_layers, *t_cache.v_layers], dim=1)
        self.t_kv[idx, :, :, :new_s] = kv_stack
        self.slot_s_len[stale_arr] = np.minimum(true_lens_np, new_s)

        self.versions[stale_arr] = versions[stale_arr]
        if store_cpu:
            base_ref = self._prefix_count
            n_st = len(stale_arr)
            self.prefix_ref[stale_arr] = np.arange(base_ref, base_ref + n_st, dtype=np.int32)
            self._prefix_count = base_ref + n_st
            self.round_prefixes.append(pref_np)

    def gather_teacher(self, slots: np.ndarray) -> PrefixCache:
        idx = torch.as_tensor(slots, dtype=torch.long, device=self.device)
        max_s = max(1, int(self.slot_s_len[slots].max()))
        sv = self.s_valid[idx, :max_s]
        kv = self.t_kv[idx, :, :, :max_s]
        Lt = self.t_layers
        return PrefixCache(
            s_hidden=None,
            k_layers=[kv[:, i] for i in range(Lt)],
            v_layers=[kv[:, Lt + i] for i in range(Lt)],
            s_valid=sv,
        )


class _Stage2FusedRolloutRunners:
    """Single-graph compiled rollout inference runners (prefix, upper, combat_tok + combat_head)
    with B==1 pad-2/slice-1 to eliminate eager fallbacks and Python kernel-launch overhead.

    Mathematically identical to TeacherV2.encode_prefix / forward_upper / forward_combat_prior
    for compact_map_prefix=True models.
    """

    def __init__(self, teacher: TeacherV2, *, compile_graphs: bool = True):
        self.teacher = teacher
        self._warmed: set[str] = set()
        self._compiled = bool(compile_graphs)

        def _infer_prefix_full(
            run_int: torch.Tensor, run_flt: torch.Tensor,
            deck_id: torch.Tensor, deck_flt: torch.Tensor, n_deck: torch.Tensor,
            relic_id: torch.Tensor, n_relics: torch.Tensor,
            map_room: torch.Tensor, map_flt: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            s_tok, s_valid, _ = teacher._build_static_tokens_compact_core(
                run_int, run_flt, deck_id, deck_flt, n_deck, relic_id, n_relics, map_room, map_flt
            )
            x = _to_autocast_dtype(s_tok)
            allow = _make_safe_key_mask(s_valid)
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            for blk in teacher.blocks:
                x, k, v = blk(x, attn_mask=allow, return_kv=True)
                ks.append(k)
                vs.append(v)
            return torch.stack([*ks, *vs], dim=1), s_valid

        def _infer_upper_full(
            run_int: torch.Tensor, run_flt: torch.Tensor,
            deck_id: torch.Tensor, deck_flt: torch.Tensor, n_deck: torch.Tensor,
            relic_id: torch.Tensor, n_relics: torch.Tensor,
            map_room: torch.Tensor, map_flt: torch.Tensor,
            hp_cur_flt: torch.Tensor, hp_max_flt: torch.Tensor, res_flt: torch.Tensor,
            rcounter_id: torch.Tensor, rcounter_flt: torch.Tensor, n_rcounters: torch.Tensor,
            potion_set_id: torch.Tensor, n_potions: torch.Tensor,
            obj_kind: torch.Tensor, obj_ent1: torch.Tensor, obj_ent2: torch.Tensor, obj_flt: torch.Tensor, n_obj: torch.Tensor,
            legal_action_id: torch.Tensor, legal_obj_idx: torch.Tensor, n_legal: torch.Tensor,
        ) -> torch.Tensor:
            with torch.amp.autocast(device_type=run_int.device.type, enabled=False):
                s_tok, s_valid, map_tok_full = teacher._build_static_tokens_compact_core(
                    run_int, run_flt, deck_id, deck_flt, n_deck, relic_id, n_relics, map_room, map_flt
                )
                r_tok, r_valid, o_tok, o_valid, a_tok, a_valid = teacher._build_upper_dyn_core(
                    map_tok_full, run_int, hp_cur_flt, hp_max_flt, res_flt,
                    rcounter_id, rcounter_flt, n_rcounters, potion_set_id, n_potions,
                    obj_kind, obj_ent1, obj_ent2, obj_flt, n_obj, legal_action_id, legal_obj_idx, n_legal,
                )
            B, S, D = s_tok.shape
            R, O, K = r_tok.shape[1], o_tok.shape[1], a_tok.shape[1]
            dev = s_tok.device
            v_tok = teacher.value_token.expand(B, 1, D)
            v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)
            x = _to_autocast_dtype(torch.cat([s_tok, r_tok, o_tok, a_tok, v_tok], dim=1))
            all_valid = torch.cat([s_valid, r_valid, o_valid, a_valid, v_valid], dim=1)
            T = S + R + O + K + 1
            idx_t = torch.arange(T, device=dev)
            blk_id = (
                (idx_t >= S).long()
                + (idx_t >= S + R).long()
                + (idx_t >= S + R + O).long()
                + (idx_t >= S + R + O + K).long()
            )
            causal = (blk_id.unsqueeze(1) >= blk_id.unsqueeze(0)) & ~(
                (blk_id.unsqueeze(1) == 4) & (blk_id.unsqueeze(0) == 3)
            )
            allow = (causal[None, None, :, :] & all_valid[:, None, None, :]) | (idx_t == 0)[None, None, None, :]
            for blk in teacher.blocks:
                x = blk(x, attn_mask=allow)
            x = teacher._final_norm_fp32(x)
            h_act = x[:, S + R + O : S + R + O + K]
            h_val = x[:, -1]
            logits = teacher._run_fp32_head(teacher.upper_policy_head, h_act).squeeze(-1).masked_fill(~a_valid, -1e9)
            v_logits = teacher.value_head.forward_logits(h_val)
            v_pred, _, v_probs = teacher.value_head.expectation_std_and_probs(v_logits)
            lp_all = F.log_softmax(logits, dim=-1)
            u_ch = _sample_categorical_gumbel(lp_all, a_valid)
            u_lp = torch.where(
                a_valid.any(dim=-1),
                lp_all.gather(1, u_ch.unsqueeze(-1)).squeeze(-1),
                lp_all.new_zeros(B),
            )
            return torch.cat([torch.stack([v_pred.float(), u_lp, u_ch.float()], dim=0), v_probs.T], dim=0)

        def _infer_combat_blocks_head(
            t_kv: torch.Tensor,
            s_valid: torch.Tensor,
            br_tok: torch.Tensor,
            br_valid: torch.Tensor,
            a_tok: torch.Tensor,
            a_valid: torch.Tensor,
        ) -> torch.Tensor:
            B, NBR, D = br_tok.shape
            K = a_tok.shape[1]
            S = s_valid.shape[1]
            dev = br_tok.device
            v_tok = teacher.value_token.expand(B, 1, D)
            v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)
            x = _to_autocast_dtype(torch.cat([br_tok, a_tok, v_tok], dim=1))
            Q = NBR + K + 1
            key_valid = torch.cat([s_valid, br_valid, a_valid, v_valid], dim=1)
            q_idx = torch.arange(Q, device=dev)
            k_idx = torch.arange(S + Q, device=dev)
            q_blk = 1 + (q_idx >= NBR).long() + (q_idx >= NBR + K).long()
            k_blk = (k_idx >= S).long() + (k_idx >= S + NBR).long() + (k_idx >= S + NBR + K).long()
            causal = (q_blk.unsqueeze(1) >= k_blk.unsqueeze(0)) & ~(
                (q_blk.unsqueeze(1) == 3) & (k_blk.unsqueeze(0) == 2)
            )
            allow = (causal[None, None, :, :] & key_valid[:, None, None, :]) | (k_idx == 0)[None, None, None, :]
            n_layers = len(teacher.blocks)
            for i, blk in enumerate(teacher.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(t_kv[:, i], t_kv[:, n_layers + i]))
            x = teacher._final_norm_fp32(x)
            h_act = x[:, NBR : NBR + K]
            h_val = x[:, -1]
            logits = teacher._run_fp32_head(teacher.combat_prior_head, h_act).squeeze(-1).masked_fill(~a_valid, -1e9)
            v_logits = teacher.value_head.forward_logits(h_val)
            v_pred, _, v_probs = teacher.value_head.expectation_std_and_probs(v_logits)
            lp_all = F.log_softmax(logits, dim=-1)
            c_ch = _sample_categorical_gumbel(lp_all, a_valid)
            c_lp = torch.where(
                a_valid.any(dim=-1),
                lp_all.gather(1, c_ch.unsqueeze(-1)).squeeze(-1),
                lp_all.new_zeros(B),
            )
            return torch.cat([torch.stack([v_pred.float(), c_lp, c_ch.float()], dim=0), v_probs.T], dim=0)

        if compile_graphs:
            import torch._dynamo as _dynamo
            import torch._inductor.config as _inductor_cfg

            _dynamo.config.cache_size_limit = max(128, int(_dynamo.config.cache_size_limit))
            if hasattr(_inductor_cfg.triton, "coalesce_tiling_analysis"):
                _inductor_cfg.triton.coalesce_tiling_analysis = False
            comp_opts: dict[str, object] = {"shape_padding": False}
            if any(p.is_cuda for p in teacher.parameters()) and hasattr(_inductor_cfg, "cpp_wrapper"):
                comp_opts["cpp_wrapper"] = True
            self._pref_fn = torch.compile(_infer_prefix_full, dynamic=True, options=comp_opts)
            self._upper_fn = torch.compile(_infer_upper_full, dynamic=True, options=comp_opts)
            self._ctok_fn = teacher.__dict__.get("_compiled_combat_tok") or torch.compile(
                teacher._build_combat_dyn_core, dynamic=True, options=comp_opts
            )
            self._chead_fn = torch.compile(_infer_combat_blocks_head, dynamic=True, options=comp_opts)
        else:
            self._pref_fn = _infer_prefix_full
            self._upper_fn = _infer_upper_full
            self._ctok_fn = teacher._build_combat_dyn_core
            self._chead_fn = _infer_combat_blocks_head

    @torch.no_grad()
    def sync_prefix(
        self,
        pbank: TeacherPrefixBank,
        env: C.VecStsEnv,
        slots: np.ndarray,
        versions: np.ndarray,
        *,
        use_bf16: bool,
        store_cpu: bool = True,
    ) -> None:
        if len(slots) == 0:
            return
        if pbank.t_kv is None:
            stale_arr = np.asarray(slots, dtype=np.int32)
        else:
            mask = versions[slots] != pbank.versions[slots]
            if store_cpu:
                mask = mask | (pbank.prefix_ref[slots] < 0)
            if not mask.any():
                return
            stale_arr = np.asarray(slots[mask], dtype=np.int32)
        if len(stale_arr) == 0:
            return
        pref_np = env.encode_static_prefixes(stale_arr)
        if pref_np["deck_id"].shape[1] < 1 or pref_np["relic_id"].shape[1] < 1:
            pbank.sync_slots(env, self.teacher, stale_arr, versions, use_bf16=use_bf16, store_cpu=store_cpu)
            return
        pt = _to_device_dict(pref_np, pbank.device)
        b_st = len(stale_arr)
        pt_in = {k: torch.cat([v, v], dim=0) for k, v in pt.items()} if b_st == 1 else pt
        args = (
            pt_in["run_int"], pt_in["run_flt"],
            _pad_dim1_min2(pt_in["deck_id"]), _pad_dim1_min2(pt_in["deck_flt"]), pt_in["n_deck"],
            _pad_dim1_min2(pt_in["relic_id"]), pt_in["n_relics"],
            pt_in["map_room"], pt_in["map_flt"],
        )
        if self._compiled and "p" not in self._warmed:
            import torch._dynamo as _dynamo
            for x in args:
                _dynamo.mark_dynamic(x, 0)
            _dynamo.mark_dynamic(args[2], 1)
            _dynamo.mark_dynamic(args[3], 1)
            _dynamo.mark_dynamic(args[5], 1)
            self._warmed.add("p")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and pbank.device.type == "cuda"):
            kv_st, sv_st = self._pref_fn(*args)
        if b_st == 1:
            kv_st = kv_st[:1]
            sv_st = sv_st[:1]
        new_s = int(sv_st.shape[1])
        if pbank.t_kv is None or new_s > pbank.s_cap:
            cap = max(new_s, 192, pbank.s_cap * 2 if pbank.s_cap > 0 else 192)
            n_layers = len(self.teacher.blocks)
            pbank.t_layers = n_layers
            old_kv, old_sv, old_cap = pbank.t_kv, pbank.s_valid, pbank.s_cap
            pbank.t_kv = torch.zeros(
                (pbank.num_envs, 2 * n_layers, kv_st.shape[2], cap, kv_st.shape[4]),
                dtype=kv_st.dtype,
                device=pbank.device,
            )
            pbank.s_valid = torch.zeros((pbank.num_envs, cap), dtype=torch.bool, device=pbank.device)
            if old_kv is not None and old_sv is not None:
                pbank.t_kv[:, :, :, :old_cap] = old_kv
                pbank.s_valid[:, :old_cap] = old_sv
            pbank.s_cap = cap
        idx = torch.as_tensor(stale_arr, dtype=torch.long, device=pbank.device)
        pbank.s_valid[idx, :] = False
        pbank.s_valid[idx, :new_s] = sv_st
        pbank.t_kv[idx, :, :, :new_s] = kv_st
        # Unpacked static tokens keep the 2 compact map tokens at the tail [new_s-2 : new_s].
        pbank.slot_s_len[stale_arr] = new_s
        pbank.versions[stale_arr] = versions[stale_arr]
        if store_cpu:
            base_ref = pbank._prefix_count
            pbank.prefix_ref[stale_arr] = np.arange(base_ref, base_ref + b_st, dtype=np.int32)
            pbank._prefix_count = base_ref + b_st
            pbank.round_prefixes.append(pref_np)

    @torch.no_grad()
    def upper_step(
        self,
        uo: dict[str, np.ndarray],
        device: torch.device,
        *,
        use_bf16: bool,
        return_val_probs: bool,
    ) -> torch.Tensor | None:
        if (
            uo["deck_id"].shape[1] < 1
            or uo["relic_id"].shape[1] < 1
            or uo["rcounter_id"].shape[1] < 1
            or uo["potion_set_id"].shape[1] < 1
            or uo["obj_kind"].shape[1] < 1
            or uo["legal_action_id"].shape[1] < 1
        ):
            return None
        ut = _to_device_dict(uo, device)
        bu = int(ut["run_int"].shape[0])
        ut_in = {k: torch.cat([v, v], dim=0) for k, v in ut.items()} if bu == 1 else ut
        u_args = (
            ut_in["run_int"], ut_in["run_flt"],
            _pad_dim1_min2(ut_in["deck_id"]), _pad_dim1_min2(ut_in["deck_flt"]), ut_in["n_deck"],
            _pad_dim1_min2(ut_in["relic_id"]), ut_in["n_relics"], ut_in["map_room"], ut_in["map_flt"],
            ut_in["hp_cur_flt"], ut_in["hp_max_flt"], ut_in["res_flt"],
            _pad_dim1_min2(ut_in["rcounter_id"]), _pad_dim1_min2(ut_in["rcounter_flt"]), ut_in["n_rcounters"],
            _pad_dim1_min2(ut_in["potion_set_id"]), ut_in["n_potions"],
            _pad_dim1_min2(ut_in["obj_kind"]), _pad_dim1_min2(ut_in["obj_ent1"]), _pad_dim1_min2(ut_in["obj_ent2"]), _pad_dim1_min2(ut_in["obj_flt"]), ut_in["n_obj"],
            _pad_dim1_min2(ut_in["legal_action_id"]), _pad_dim1_min2(ut_in["legal_obj_idx"]), ut_in["n_legal"],
        )
        if self._compiled and "u" not in self._warmed:
            import torch._dynamo as _dynamo
            for x in u_args:
                _dynamo.mark_dynamic(x, 0)
            for ii in (2, 3, 5, 12, 13, 15, 17, 18, 19, 20, 22, 23):
                _dynamo.mark_dynamic(u_args[ii], 1)
            self._warmed.add("u")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            u_pg = self._upper_fn(*u_args)
        if bu == 1:
            u_pg = u_pg[:, :1]
        return u_pg if return_val_probs else u_pg[:3]

    @torch.no_grad()
    def combat_step(
        self,
        pbank: TeacherPrefixBank,
        c_slots: np.ndarray,
        co: dict[str, np.ndarray],
        device: torch.device,
        *,
        use_bf16: bool,
        return_val_probs: bool,
    ) -> torch.Tensor | None:
        if (
            pbank.t_kv is None
            or pbank.s_valid is None
            or co["hand_id"].shape[1] < 1
            or co["enemy_int"].shape[1] < 1
            or co["known_top_id"].shape[1] < 1
            or co["stasis_id"].shape[1] < 1
            or co["pile_card_id"].shape[1] < 1
            or co["select_id"].shape[1] < 1
            or co["rcounter_id"].shape[1] < 1
            or co["potion_set_id"].shape[1] < 1
            or co["legal_verb"].shape[1] < 1
        ):
            return None
        ct = _to_device_dict(co, device)
        bc = len(c_slots)
        idx_c = torch.as_tensor(c_slots, dtype=torch.long, device=device)
        max_s = max(2, int(pbank.slot_s_len[c_slots].max()))
        kv_c = pbank.t_kv[idx_c, :, :, :max_s]
        sv_c = pbank.s_valid[idx_c, :max_s]
        if bc == 1:
            ct_in = {k: torch.cat([v, v], dim=0) for k, v in ct.items()}
            kv_c = torch.cat([kv_c, kv_c], dim=0)
            sv_c = torch.cat([sv_c, sv_c], dim=0)
        else:
            ct_in = ct
        sel_z = ct_in.get("select_zone")
        if sel_z is None:
            sel_z = torch.zeros(ct_in["player_flt"].shape[0], dtype=torch.long, device=device)
        ct_args = (
            ct_in["player_flt"], ct_in["pile_totals"], ct_in["select_task"], sel_z,
            _pad_dim1_min2(ct_in["hand_id"]), _pad_dim1_min2(ct_in["hand_flt"]), ct_in["n_hand"],
            _pad_dim1_min2(ct_in["enemy_int"]), _pad_dim1_min2(ct_in["enemy_flt"]), ct_in["n_enemies"],
            _pad_dim1_min2(ct_in["known_top_id"]), _pad_dim1_min2(ct_in["known_top_flt"]), ct_in["n_known_top"],
            _pad_dim1_min2(ct_in["stasis_id"]), _pad_dim1_min2(ct_in["stasis_flt"]), ct_in["n_stasis"],
            _pad_dim1_min2(ct_in["pile_card_id"]), _pad_dim1_min2(ct_in["pile_zone"]), _pad_dim1_min2(ct_in["pile_flt"]), ct_in["n_pile_entries"],
            _pad_dim1_min2(ct_in["select_id"]), _pad_dim1_min2(ct_in["select_flt"]), ct_in["n_select"],
            ct_in["hp_cur_flt"], ct_in["hp_max_flt"], ct_in["res_flt"],
            _pad_dim1_min2(ct_in["rcounter_id"]), _pad_dim1_min2(ct_in["rcounter_flt"]), ct_in["n_rcounters"],
            _pad_dim1_min2(ct_in["potion_set_id"]), ct_in["n_potions"],
            _pad_dim1_min2(ct_in["legal_verb"]), _pad_dim1_min2(ct_in["legal_src"]), _pad_dim1_min2(ct_in["legal_tgt"]), ct_in["n_legal"],
            ct_in["pot_phys_id"], _pad_dim1_min2(ct_in["legal_act_flt"]),
        )
        if self._compiled and "ct" not in self._warmed:
            warmed_m = self.teacher.__dict__.get("_compiled_warmed")
            if warmed_m is None or "_compiled_combat_tok" not in warmed_m:
                import torch._dynamo as _dynamo
                for x in ct_args:
                    _dynamo.mark_dynamic(x, 0)
                for ii in (4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 18, 20, 21, 26, 27, 29, 31, 32, 33, 36):
                    _dynamo.mark_dynamic(ct_args[ii], 1)
                if warmed_m is not None:
                    warmed_m.add("_compiled_combat_tok")
            self._warmed.add("ct")
        c_br_max = _combat_br_max_len_np(co)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            b_tok, b_valid, r_tok, r_valid, a_tok, a_valid = self._ctok_fn(*ct_args)
            br_tok = torch.cat([b_tok, r_tok], dim=1)
            br_valid = torch.cat([b_valid, r_valid], dim=1)
            if c_br_max < br_tok.shape[1]:
                br_tok, br_valid = _pack_active_tokens(br_tok, br_valid, max_len=c_br_max)
            if self._compiled and "ch" not in self._warmed:
                import torch._dynamo as _dynamo
                for x in (kv_c, sv_c, br_tok, br_valid, a_tok, a_valid):
                    _dynamo.mark_dynamic(x, 0)
                _dynamo.mark_dynamic(kv_c, 3)
                _dynamo.mark_dynamic(sv_c, 1)
                _dynamo.mark_dynamic(br_tok, 1)
                _dynamo.mark_dynamic(br_valid, 1)
                _dynamo.mark_dynamic(a_tok, 1)
                _dynamo.mark_dynamic(a_valid, 1)
                self._warmed.add("ch")
            c_pg = self._chead_fn(kv_c, sv_c, br_tok, br_valid, a_tok, a_valid)
        if bc == 1:
            c_pg = c_pg[:, :1]
        return c_pg if return_val_probs else c_pg[:3]


def _universal_log_floor_loss(
    logp_all: torch.Tensor,
    lmask: torch.Tensor,
    eps: float = 0.02,
    weight: float = 0.002,
) -> torch.Tensor:
    """Location-agnostic smooth quadratic floor penalty at eps/K for every K>=2 legal choice."""
    if weight <= 0.0 or eps <= 0.0:
        return logp_all.new_zeros(logp_all.shape[0])
    k = lmask.sum(dim=-1).float()
    multi = (k >= 2.0).float()
    floor_lp = (math.log(eps) - torch.log(k.clamp_min(2.0))).unsqueeze(-1)
    deficit = F.relu(floor_lp - logp_all.float()) * lmask.float()
    per_row = (deficit * deficit).sum(dim=-1) / k.clamp_min(1.0)
    return weight * per_row * multi


def _solve_power_ema_gamma(sigma_rel: float) -> float:
    """Invert EDM2 relative-width relation sigma_rel^2 = (g+1)/((g+2)^2*(g+3)) for gamma >= 0."""
    sr = float(sigma_rel)
    if not math.isfinite(sr) or not (0.0 < sr < 0.28):
        raise ValueError(f"Power-EMA sigma_rel must be finite and in (0, 0.28), got {sigma_rel}")
    target = sr * sr
    lo, hi = 0.0, 1.0
    while (hi + 1.0) / (((hi + 2.0) ** 2) * (hi + 3.0)) > target:
        hi *= 2.0
    for _ in range(96):
        mid = 0.5 * (lo + hi)
        val = (mid + 1.0) / (((mid + 2.0) ** 2) * (mid + 3.0))
        if val > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class TeacherEMA:
    """Lightweight fp32 EMA of TeacherV2 parameters supporting EDM2 Power-Function EMA
    (sigma_rel > 0: d(u) = (1 - 1/u)^(gamma + 1), zero early lag + proportional late window)
    and legacy fixed-decay EMA (sigma_rel == 0.0).

    Updates in-place per optimizer step and swaps shadow tensors in-place during frozen eval
    so torch.compile inference graphs stay valid with zero recompilation overhead.
    """

    def __init__(self, model: nn.Module, decay: float = 0.998, *, sigma_rel: float = 0.0) -> None:
        self.sigma_rel = float(sigma_rel)
        if self.sigma_rel > 0.0:
            self.gamma = _solve_power_ema_gamma(self.sigma_rel)
            self.decay = 0.0
        else:
            if not math.isfinite(float(decay)) or not (0.0 < float(decay) < 1.0):
                raise ValueError(f"TeacherEMA decay must be finite and in (0, 1), got {decay}")
            self.decay = float(decay)
            self.gamma = 0.0
        self.updates = 0
        self.shadow: dict[str, torch.Tensor] = {
            name: p.detach().float().clone()
            for name, p in model.named_parameters()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        self.updates += 1
        if self.sigma_rel > 0.0:
            d_eff = 0.0 if self.updates <= 1 else (1.0 - 1.0 / float(self.updates)) ** (self.gamma + 1.0)
        else:
            d_eff = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        alpha = 1.0 - d_eff
        shadows: list[torch.Tensor] = []
        targets: list[torch.Tensor] = []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            shadows.append(self.shadow[name])
            targets.append(p.detach().float())
        if shadows:
            torch._foreach_lerp_(shadows, targets, alpha)
        return d_eff

    @contextmanager
    def apply_to(self, model: nn.Module):
        backups: dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    backups[name] = p.detach().clone()
                for name, p in model.named_parameters():
                    p.data.copy_(self.shadow[name].to(device=p.device, dtype=p.dtype))
            yield model
        finally:
            if backups:
                with torch.no_grad():
                    for name, p in model.named_parameters():
                        if name in backups:
                            p.data.copy_(backups[name])

    def broadcast(self, src: int = 0) -> None:
        for name in sorted(self.shadow):
            dist.broadcast(self.shadow[name], src=src)
        meta_t = torch.tensor(
            [float(self.updates), float(self.decay), float(self.sigma_rel), float(self.gamma)],
            dtype=torch.float64,
            device=next(iter(self.shadow.values())).device,
        )
        dist.broadcast(meta_t, src=src)
        self.updates = int(round(float(meta_t[0].item())))
        self.decay = float(meta_t[1].item())
        self.sigma_rel = float(meta_t[2].item())
        self.gamma = float(meta_t[3].item())

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "sigma_rel": self.sigma_rel,
            "gamma": self.gamma,
            "updates": self.updates,
            "shadow": {name: t.detach().cpu() for name, t in self.shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any], *, preserve_schedule: bool = False) -> None:
        sh = state.get("shadow")
        if not isinstance(sh, dict):
            raise ValueError("Invalid TeacherEMA state_dict: missing 'shadow' dict")
        if set(sh.keys()) != set(self.shadow.keys()):
            raise ValueError(
                f"TeacherEMA key mismatch: missing={sorted(set(self.shadow) - set(sh))}, "
                f"unexpected={sorted(set(sh) - set(self.shadow))}"
            )
        for name, cur in self.shadow.items():
            src_t = sh[name]
            if tuple(src_t.shape) != tuple(cur.shape):
                raise ValueError(f"TeacherEMA shape mismatch for {name}: got {tuple(src_t.shape)}, expected {tuple(cur.shape)}")
            cur.copy_(src_t.to(device=cur.device, dtype=torch.float32))
        self.updates = int(state.get("updates", 0))
        if not preserve_schedule:
            saved_sr = float(state.get("sigma_rel", 0.0) or 0.0)
            if saved_sr > 0.0:
                self.sigma_rel = saved_sr
                self.gamma = float(state.get("gamma") or _solve_power_ema_gamma(self.sigma_rel))
                self.decay = 0.0
            elif self.sigma_rel > 0.0 and "decay" in state and float(state["decay"]) > 0.0:
                # Loading a legacy fixed-decay EMA state into a Power-EMA instance
                self.sigma_rel = 0.0
                self.gamma = 0.0
                self.decay = float(state["decay"])


def _load_adamw_state_preserve_fused(opt: torch.optim.Optimizer, saved_state: dict[str, Any]) -> None:
    """Load an AdamW state_dict while preserving current `fused` and `lr_mult` flags."""
    saved_groups = saved_state.get("param_groups")
    if isinstance(saved_groups, list) and len(saved_groups) == len(opt.param_groups):
        patched_groups = []
        for cur_g, old_g in zip(opt.param_groups, saved_groups):
            ng = dict(old_g)
            if "fused" in cur_g:
                ng["fused"] = cur_g["fused"]
            if "lr_mult" in cur_g:
                ng["lr_mult"] = cur_g["lr_mult"]
            patched_groups.append(ng)
        patched = dict(saved_state)
        patched["param_groups"] = patched_groups
        opt.load_state_dict(patched)
    else:
        opt.load_state_dict(saved_state)


def _build_teacher_adam_and_muon(
    net: TeacherV2,
    *,
    lr_adam: float,
    muon_lr: float,
    weight_decay: float,
    muon_weight_decay: float,
    use_muon: bool,
    value_lr_mult: float = 1.0,
) -> tuple[torch.optim.AdamW, PureFloat32Muon | None]:
    """Build split-chunk PureFloat32Muon (Q/K/V=3 chunks, SwiGLU w13=2 chunks) + exact no-decay AdamW."""
    qkv_params: list[torch.nn.Parameter] = []
    w13_params: list[torch.nn.Parameter] = []
    other_muon_params: list[torch.nn.Parameter] = []
    muon_ids: set[int] = set()
    if use_muon:
        for blk in net.blocks:
            if blk.qkv.weight.requires_grad:
                muon_ids.add(id(blk.qkv.weight))
                qkv_params.append(blk.qkv.weight)
            if blk.w13.weight.requires_grad:
                muon_ids.add(id(blk.w13.weight))
                w13_params.append(blk.w13.weight)
            for p in (blk.proj.weight, blk.w2.weight):
                if p.requires_grad:
                    muon_ids.add(id(p))
                    other_muon_params.append(p)

    # Exact module-type no-decay detection (never substring-match "emb", which breaks SplitTokenProj.emb_proj!)
    no_decay_ids: set[int] = set()
    norm_types: tuple[type[nn.Module], ...] = (nn.Embedding, nn.LayerNorm, FastRMSNorm)
    if hasattr(nn, "RMSNorm"):
        norm_types = (*norm_types, nn.RMSNorm)
    for mod in net.modules():
        if isinstance(mod, norm_types):
            for p in mod.parameters(recurse=False):
                no_decay_ids.add(id(p))
    for name, p in net.named_parameters():
        if p.ndim <= 1 or name.endswith(".bias") or name.endswith("value_token"):
            no_decay_ids.add(id(p))

    decay_p, no_decay_p = [], []
    val_decay_p, val_no_decay_p = [], []
    use_val_mult = abs(float(value_lr_mult) - 1.0) > 1e-6
    for name, p in net.named_parameters():
        if not p.requires_grad or id(p) in muon_ids:
            continue
        is_val = use_val_mult and (name.startswith("value_head.") or name == "value_token")
        if id(p) in no_decay_ids:
            (val_no_decay_p if is_val else no_decay_p).append(p)
        else:
            (val_decay_p if is_val else decay_p).append(p)

    adam_groups: list[dict[str, Any]] = []
    if decay_p:
        adam_groups.append({"params": decay_p, "lr": lr_adam, "weight_decay": weight_decay, "lr_mult": 1.0})
    if no_decay_p:
        adam_groups.append({"params": no_decay_p, "lr": lr_adam, "weight_decay": 0.0, "lr_mult": 1.0})
    if val_decay_p or val_no_decay_p:
        vm = float(value_lr_mult)
        if val_decay_p:
            adam_groups.append({"params": val_decay_p, "lr": lr_adam * vm, "weight_decay": weight_decay, "lr_mult": vm})
        if val_no_decay_p:
            adam_groups.append({"params": val_no_decay_p, "lr": lr_adam * vm, "weight_decay": 0.0, "lr_mult": vm})

    adam_params_all = decay_p + no_decay_p + val_decay_p + val_no_decay_p
    adam_fused = bool(adam_params_all) and all(p.is_cuda for p in adam_params_all)
    opt_adam = torch.optim.AdamW(
        adam_groups,
        betas=(0.9, 0.95),
        eps=1e-5,
        fused=adam_fused,
    )
    muon_groups: list[dict[str, Any]] = []
    if qkv_params:
        muon_groups.append({"params": qkv_params, "chunks": 3})
    if w13_params:
        muon_groups.append({"params": w13_params, "chunks": 2})
    if other_muon_params:
        muon_groups.append({"params": other_muon_params, "chunks": 1})
    opt_muon = (
        PureFloat32Muon(muon_groups, lr=muon_lr, momentum=0.95, nesterov=True, weight_decay=muon_weight_decay)
        if muon_groups
        else None
    )
    return opt_adam, opt_muon


def build_stage2_optimizers(
    teacher: TeacherV2,
    ctrl: WaveWMTController,
    *,
    lr_teacher: float = 2.5e-4,
    muon_lr: float = 1.0e-3,
    lr_wmt: float = 3e-4,
    weight_decay: float = 1e-4,
    muon_weight_decay: float = 0.0,
    use_muon: bool = True,
    value_lr_mult: float = 1.0,
) -> tuple[torch.optim.AdamW, PureFloat32Muon | None, torch.optim.AdamW]:
    """Build TeacherV2 optimizers (split-chunk PureFloat32Muon + exact no_decay AdamW) + WMT AdamW."""
    opt_adam, opt_muon = _build_teacher_adam_and_muon(
        teacher,
        lr_adam=lr_teacher,
        muon_lr=muon_lr,
        weight_decay=weight_decay,
        muon_weight_decay=muon_weight_decay,
        use_muon=use_muon,
        value_lr_mult=value_lr_mult,
    )
    scale_p = [ctrl.head.q_gain_scale]
    wmt_no_decay_ids: set[int] = {id(ctrl.head.q_gain_scale)}
    wmt_norm_types: tuple[type[nn.Module], ...] = (nn.Embedding, nn.LayerNorm, FastRMSNorm)
    if hasattr(nn, "RMSNorm"):
        wmt_norm_types = (*wmt_norm_types, nn.RMSNorm)
    for mod in ctrl.modules():
        if isinstance(mod, wmt_norm_types):
            for p in mod.parameters(recurse=False):
                wmt_no_decay_ids.add(id(p))
    wmt_decay: list[torch.nn.Parameter] = []
    wmt_no_decay: list[torch.nn.Parameter] = []
    for name, p in ctrl.named_parameters():
        if not p.requires_grad or p is ctrl.head.q_gain_scale:
            continue
        if id(p) in wmt_no_decay_ids or p.ndim <= 1 or name.endswith(".bias"):
            wmt_no_decay.append(p)
        else:
            wmt_decay.append(p)
    wmt_groups: list[dict[str, Any]] = []
    if wmt_decay:
        wmt_groups.append({"params": wmt_decay, "lr": lr_wmt, "weight_decay": 1e-4})
    if wmt_no_decay:
        wmt_groups.append({"params": wmt_no_decay, "lr": lr_wmt, "weight_decay": 0.0})
    wmt_groups.append({"params": scale_p, "lr": lr_wmt * 10.0, "weight_decay": 0.0})
    wmt_params_all = wmt_decay + wmt_no_decay + scale_p
    wmt_fused = bool(wmt_params_all) and all(p.is_cuda for p in wmt_params_all)
    opt_wmt = torch.optim.AdamW(
        wmt_groups,
        eps=1e-6,
        fused=wmt_fused,
    )
    return opt_adam, opt_muon, opt_wmt


def build_critic_optimizers(
    critic: TeacherV2,
    *,
    lr_critic: float = 3.0e-4,
    muon_lr_critic: float = 1.0e-3,
    weight_decay: float = 1e-4,
    muon_weight_decay: float = 0.01,
    use_muon: bool = True,
) -> tuple[torch.optim.AdamW, PureFloat32Muon | None]:
    """Build independent optimizers for a decoupled Critic backbone."""
    return _build_teacher_adam_and_muon(
        critic,
        lr_adam=lr_critic,
        muon_lr=muon_lr_critic,
        weight_decay=weight_decay,
        muon_weight_decay=muon_weight_decay,
        use_muon=use_muon,
        value_lr_mult=1.0,
    )


def _sample_categorical_gumbel(log_probs: torch.Tensor, legal_mask: torch.Tensor) -> torch.Tensor:
    """Exact Gumbel-max categorical sampling from row-normalized log_probs (max legal <= 0)."""
    g = -torch.empty_like(log_probs).exponential_().clamp_min_(1e-20).log_()
    scores = (log_probs + g).masked_fill(~legal_mask, float("-inf"))
    has_legal = legal_mask.any(dim=-1)
    choice = scores.argmax(dim=-1)
    return torch.where(has_legal, choice, torch.zeros_like(choice))


@torch.no_grad()
def run_stage2_combat_batch(
    env: C.VecStsEnv,
    pool: C.CombatSearchPool | None,
    prefix_bank: TeacherPrefixBank,
    teacher: TeacherV2,
    ctrl: WaveWMTController,
    slot_ids: np.ndarray,
    *,
    w_max: int,
    k_wave: int,
    eta: float,
    nonce_counter: list[int],
    device: torch.device,
    use_bf16: bool,
    deterministic: bool = False,
    w_min_arr: np.ndarray | None = None,
    record_traces: bool = False,
    step_t: int = 0,
    eval_stats: dict[str, Any] | None = None,
    return_val_probs: bool = False,
) -> dict[str, Any]:
    """Unified Stage-2 combat batch using ONLY TeacherV2.forward_combat_prior + Wave-WMT (no Student/fusion!)."""
    B = len(slot_ids)
    D_enc = teacher.cfg.d_model
    chosen_action_ids = np.zeros(B, dtype=np.int32)
    chosen_action_slots = np.zeros(B, dtype=np.int32)
    prior_action_logps = np.zeros(B, dtype=np.float32)
    behavior_action_logps = np.zeros(B, dtype=np.float32)
    searched_flags = np.zeros(B, dtype=bool)
    records: list[RootSearchRecord] = []

    if w_max <= 0:
        # Pure no-search fast-path: encode directly from VecStsEnv without touching CombatSearchPool!
        root_obs_np = env.encode_combat_batch(slot_ids)
        root_n_legal = root_obs_np["n_legal"].astype(np.int32)
        root_legal_ids = root_obs_np["legal_action_id"].astype(np.int32)
        prefix_t = prefix_bank.gather_teacher(slot_ids)
        root_obs_t = _to_device_dict(root_obs_np, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            t_out = teacher.forward_combat_prior(prefix_t, root_obs_t)
        root_prior_all = t_out["prior_logits"].float()
        prior_lp_all = F.log_softmax(root_prior_all, dim=-1)
        if deterministic:
            a_slots = root_prior_all.argmax(dim=-1)
        else:
            a_slots = _sample_categorical_gumbel(prior_lp_all, t_out["legal_mask"])
        lp_sel = prior_lp_all.gather(1, a_slots.unsqueeze(-1)).squeeze(-1)
        # Single coalesced D2H transfer for (value, logp, action_slot[, value_probs]) instead of separate syncs
        if return_val_probs:
            packed = torch.cat(
                [
                    torch.stack([t_out["value"].float(), lp_sel, a_slots.float()], dim=0),
                    F.softmax(t_out["value_logits"].float(), dim=-1).T,
                ],
                dim=0,
            ).cpu().numpy()
            root_v_probs_np: np.ndarray | None = packed[3:].T.astype(np.float32, copy=False)
        else:
            packed = torch.stack([t_out["value"].float(), lp_sel, a_slots.float()], dim=0).cpu().numpy()
            root_v_probs_np = None
        root_v_np = packed[0].astype(np.float32, copy=False)
        prior_action_logps = packed[1].astype(np.float32, copy=False)
        chosen_action_slots = packed[2].astype(np.int32, copy=False)
        behavior_action_logps = prior_action_logps.copy()
        row_arange = np.arange(B)
        chosen_action_ids = np.where(
            root_n_legal > 0,
            root_legal_ids[row_arange, np.clip(chosen_action_slots, 0, root_legal_ids.shape[1] - 1)],
            0,
        ).astype(np.int32)
        return {
            "root_obs_np": root_obs_np,
            "chosen_action_ids": chosen_action_ids,
            "chosen_action_slots": chosen_action_slots,
            "prior_action_logps": prior_action_logps,
            "behavior_action_logps": behavior_action_logps,
            "root_v_np": root_v_np,
            "root_v_probs_np": root_v_probs_np,
            "commit_probs_all": None,
            "searched_flags": searched_flags,
            "records": records,
        }

    assert pool is not None, "CombatSearchPool is required when w_max > 0"
    n_max = pool.max_nodes
    base_n = nonce_counter[0]
    nonce_counter[0] += B + 1
    mask64 = (1 << 64) - 1
    w0_nonces = np.array(
        [((base_n + i) * 6364136223846793005 + 1442695040888963407) & mask64 for i in range(B)],
        dtype=np.uint64,
    )

    root_obs_np = pool.reset_roots(env, slot_ids, w0_nonces)
    root_n_legal = root_obs_np["n_legal"].astype(np.int32)
    root_legal_ids = root_obs_np["legal_action_id"].astype(np.int32)

    prefix_t = prefix_bank.gather_teacher(slot_ids)
    root_obs_t = _to_device_dict(root_obs_np, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        t_out = teacher.forward_combat_prior(prefix_t, root_obs_t)

    work_dtype = torch.bfloat16 if use_bf16 else torch.float32
    root_h_all = t_out["root_summary"].to(dtype=work_dtype)
    root_act_all = t_out["action_hidden"].to(dtype=work_dtype)
    root_prior_all = t_out["prior_logits"].float()
    root_v_all = t_out["value"].float()
    root_v_np = root_v_all.cpu().numpy()
    root_v_probs_np = (
        F.softmax(t_out["value_logits"].float(), dim=-1).cpu().numpy().astype(np.float32, copy=False)
        if return_val_probs
        else None
    )
    A_max = root_act_all.shape[1]
    prior_lp_all = F.log_softmax(root_prior_all, dim=-1)
    commit_probs_all = prior_lp_all.exp().cpu().numpy()

    multi_mask = root_n_legal >= 2
    for b in range(B):
        if not multi_mask[b]:
            chosen_action_slots[b] = 0
            chosen_action_ids[b] = int(root_legal_ids[b, 0]) if root_n_legal[b] > 0 else 0
            prior_action_logps[b] = 0.0

    if not multi_mask.any():
        return {
            "root_obs_np": root_obs_np,
            "chosen_action_ids": chosen_action_ids,
            "chosen_action_slots": chosen_action_slots,
            "prior_action_logps": prior_action_logps,
            "behavior_action_logps": behavior_action_logps,
            "root_v_np": root_v_np,
            "root_v_probs_np": root_v_probs_np,
            "commit_probs_all": commit_probs_all,
            "searched_flags": searched_flags,
            "records": records,
        }

    multi_idx = np.nonzero(multi_mask)[0]
    Bm = len(multi_idx)
    node_h = torch.zeros((Bm, n_max, D_enc), dtype=work_dtype, device=device)
    in_edge = torch.zeros((Bm, n_max, D_enc), dtype=work_dtype, device=device)
    node_type = torch.zeros((Bm, n_max), dtype=torch.long, device=device)
    depth = torch.zeros((Bm, n_max), dtype=torch.long, device=device)
    birth_wave = torch.zeros((Bm, n_max), dtype=torch.long, device=device)
    meta_flt = torch.zeros((Bm, n_max, 4), dtype=work_dtype, device=device)
    parent_id = torch.full((Bm, n_max), -1, dtype=torch.long, device=device)
    root_act_id = torch.full((Bm, n_max), -1, dtype=torch.long, device=device)
    world_id = torch.full((Bm, n_max), -1, dtype=torch.long, device=device)
    in_prior_prob = np.ones((Bm, n_max), dtype=np.float32)

    mi_t = torch.from_numpy(multi_idx).to(device=device, dtype=torch.long)
    node_h[:, 0] = root_h_all[mi_t]
    node_type[:, 0] = NODE_ROOT
    meta_flt[:, 0, 0] = root_v_all[mi_t].to(dtype=work_dtype)

    root_act_m = root_act_all[mi_t]
    root_prior_m = root_prior_all[mi_t]
    root_n_legal_m = root_n_legal[multi_idx]
    root_legal_ids_m = root_legal_ids[multi_idx]
    root_legal_mask_m = (
        torch.arange(A_max, device=device).unsqueeze(0)
        < torch.from_numpy(root_n_legal_m).to(device=device).unsqueeze(1)
    )
    slot_ids_m = slot_ids[multi_idx]

    root_lp_m = prior_lp_all[mi_t].cpu().numpy()
    node_act_embs: list[list[torch.Tensor | None]] = [
        [root_act_m[m, : int(root_n_legal_m[m])].clone()] for m in range(Bm)
    ]
    node_act_lps: list[list[np.ndarray | None]] = [
        [root_lp_m[m, : int(root_n_legal_m[m])].copy()] for m in range(Bm)
    ]
    root_v_m_np = root_v_all[mi_t].cpu().numpy()
    node_counts = np.ones(Bm, dtype=np.int32)
    world_max = np.zeros(Bm, dtype=np.int32)
    done_m = np.zeros(Bm, dtype=bool)
    waves_taken = np.zeros(Bm, dtype=np.int32)
    nodes_expanded = np.zeros(Bm, dtype=np.int32)
    committed_slot_m = np.full(Bm, -1, dtype=np.int32)
    wave_records_m: list[list[WaveStepRecord]] = [[] for _ in range(Bm)] if record_traces else []
    log_eta_val = math.log(max(eta, 1e-6))

    for w in range(w_max + 1):
        act_m = np.nonzero(~done_m)[0]
        if len(act_m) == 0:
            break
        Ba = len(act_m)
        act_t = torch.from_numpy(act_m).to(device=device, dtype=torch.long)
        n_cur = int(node_counts[act_m].max())
        nc_t = torch.from_numpy(node_counts[act_m]).to(device=device)
        nmask = torch.arange(n_cur, device=device).unsqueeze(0) < nc_t.unsqueeze(1)

        act_slots = slot_ids_m[act_m]
        avail = pool.get_available_edges(act_slots, allow_new_world=True)
        e_slot_pos = avail["slot_pos"]
        e_node_idx = avail["node_idx"]
        e_legal_idx = avail["legal_idx"]
        e_world_id = avail["world_id"]
        e_is_nw = avail["is_new_world"]

        edge_counts = np.bincount(e_slot_pos, minlength=Ba) if len(e_slot_pos) > 0 else np.zeros(Ba, dtype=np.int64)
        can_think_np = (w < w_max) & (edge_counts > 0) & (node_counts[act_m] < n_max)
        can_think_t = torch.from_numpy(can_think_np).to(device=device, dtype=torch.bool)

        bctx = torch.empty((Ba, 3), dtype=torch.float32, device=device)
        bctx[:, 0] = float(w) / max(float(w_max), 1.0)
        bctx[:, 1] = nc_t.float() / float(n_max)
        bctx[:, 2] = log_eta_val

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            z = ctrl.wmt(
                node_h[act_t, :n_cur], in_edge[act_t, :n_cur], node_type[act_t, :n_cur],
                depth[act_t, :n_cur], birth_wave[act_t, :n_cur], meta_flt[act_t, :n_cur],
                parent_id[act_t, :n_cur], root_act_id[act_t, :n_cur], world_id[act_t, :n_cur], nmask,
            )
            gate_logits, val_scalar = ctrl.head.forward_stop_and_value(z, bctx.to(dtype=work_dtype), can_think_t)
            delta_commit = ctrl.head.forward_commit_logits(
                z, nmask, root_act_id[act_t, :n_cur], root_act_m[act_t], root_legal_mask_m[act_t]
            )
        gate_logits_f = gate_logits.float()
        commit_logits_f = (root_prior_m[act_t] + delta_commit.float()).masked_fill(~root_legal_mask_m[act_t], -1e9)
        val_np = val_scalar.float().cpu().numpy()

        gate_logp_all = F.log_softmax(gate_logits_f, dim=-1)
        gate_forced_np = np.zeros(Ba, dtype=bool)
        if deterministic:
            chose_think_t = (gate_logits_f[:, 1] > gate_logits_f[:, 0]) & can_think_t
        else:
            gate_probs = F.softmax(gate_logits_f, dim=-1)
            chose_think_t = (torch.rand(Ba, device=device) < gate_probs[:, 1]) & can_think_t
        chose_think_np = chose_think_t.cpu().numpy()
        if w_min_arr is not None and not deterministic:
            wmin_a = w_min_arr[multi_idx[act_m]]
            force_t = can_think_np & (w < wmin_a)
            chose_think_np = np.where(force_t, True, chose_think_np)
            gate_forced_np = force_t

        # 1. STOP slots
        stop_local = np.nonzero(~chose_think_np)[0]
        if len(stop_local) > 0:
            sl_t = torch.from_numpy(stop_local).to(device=device, dtype=torch.long)
            cl_stop = commit_logits_f[sl_t]
            c_logp_all = F.log_softmax(cl_stop, dim=-1)
            c_prob_all = c_logp_all.exp().cpu().numpy()
            if deterministic:
                act_choice = cl_stop.argmax(dim=-1)
            else:
                act_choice = torch.distributions.Categorical(logits=cl_stop).sample()
            lp_c = c_logp_all[torch.arange(len(stop_local), device=device), act_choice]
            lp_g_stop = torch.where(
                can_think_t[sl_t] & (~torch.from_numpy(gate_forced_np[stop_local]).to(device=device)),
                gate_logp_all[sl_t, 0],
                torch.zeros_like(lp_c),
            )
            joint_lp_stop = (lp_g_stop + lp_c).cpu().numpy()
            lp_c_np = lp_c.cpu().numpy()
            act_choice_np = act_choice.cpu().numpy()

            for k_i, loc_i in enumerate(stop_local):
                m_i = int(act_m[loc_i])
                b_i = int(multi_idx[m_i])
                a_slot = int(act_choice_np[k_i])
                committed_slot_m[m_i] = a_slot
                chosen_action_slots[b_i] = a_slot
                chosen_action_ids[b_i] = int(root_legal_ids_m[m_i, a_slot])
                prior_action_logps[b_i] = float(root_lp_m[m_i, a_slot])
                behavior_action_logps[b_i] = float(lp_c_np[k_i])
                commit_probs_all[b_i] = c_prob_all[k_i]
                searched_flags[b_i] = (w > 0)
                done_m[m_i] = True
                waves_taken[m_i] = w
                if record_traces:
                    wave_records_m[m_i].append(
                        WaveStepRecord(
                            n_nodes=int(node_counts[m_i]),
                            budget_ctx=bctx[loc_i].cpu().numpy(),
                            can_think=bool(can_think_np[loc_i]),
                            gate_forced=bool(gate_forced_np[loc_i]),
                            chose_think=False,
                            v_old=float(val_np[loc_i]),
                            old_logp=float(joint_lp_stop[k_i]),
                            wave_cost=0.0,
                            chosen_root_act_slot=a_slot,
                        )
                    )

        # 2. THINK slots
        think_local = np.nonzero(chose_think_np)[0]
        if len(think_local) == 0:
            break

        Bt = len(think_local)
        loc_to_t = np.full(Ba, -1, dtype=np.int32)
        loc_to_t[think_local] = np.arange(Bt, dtype=np.int32)
        keep_e = loc_to_t[e_slot_pos] >= 0
        ke_idx = np.nonzero(keep_e)[0]
        if len(ke_idx) == 0:
            break

        ke_tpos = loc_to_t[e_slot_pos[ke_idx]]
        ke_loc = e_slot_pos[ke_idx]
        ke_node = e_node_idx[ke_idx]
        ke_leg = e_legal_idx[ke_idx]
        ke_wid = e_world_id[ke_idx]
        ke_nw = e_is_nw[ke_idx]
        E_t = len(ke_idx)

        edge_act_emb_t = torch.stack(
            [node_act_embs[int(act_m[ke_loc[j]])][int(ke_node[j])][int(ke_leg[j])] for j in range(E_t)], dim=0
        )
        edge_prior_lp_np = np.array(
            [
                float(node_act_lps[int(act_m[ke_loc[j]])][int(ke_node[j])][int(ke_leg[j])])
                - (0.6 if int(ke_nw[j]) == 1 else 0.0)
                for j in range(E_t)
            ],
            dtype=np.float32,
        )
        edge_prior_lp_t = torch.from_numpy(edge_prior_lp_np).to(device=device)

        eb_t = torch.from_numpy(ke_loc).to(device=device, dtype=torch.long)
        en_t = torch.from_numpy(ke_node).to(device=device, dtype=torch.long)
        enw_t = torch.from_numpy(ke_nw).to(device=device, dtype=torch.long)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            delta_e = ctrl.head.forward_ragged_edge_logits(z, eb_t, en_t, edge_act_emb_t, enw_t).float()
        edge_logits_flat = edge_prior_lp_t + delta_e

        counts_t = np.bincount(ke_tpos, minlength=Bt)
        offsets_t = np.zeros(Bt + 1, dtype=np.int64)
        np.cumsum(counts_t, out=offsets_t[1:])
        M_max = int(counts_t.max())

        e_logits_pad = torch.full((Bt, M_max), -1e30, dtype=torch.float32, device=device)
        e_valid_pad = torch.zeros((Bt, M_max), dtype=torch.bool, device=device)
        col_idx = np.arange(E_t, dtype=np.int64) - offsets_t[ke_tpos]
        tpos_t = torch.from_numpy(ke_tpos).to(device=device, dtype=torch.long)
        col_t = torch.from_numpy(col_idx).to(device=device, dtype=torch.long)
        e_logits_pad[tpos_t, col_t] = edge_logits_flat
        e_valid_pad[tpos_t, col_t] = True

        if deterministic:
            k_eff = min(k_wave, M_max)
            _, topk_idx = torch.topk(e_logits_pad, k=k_eff, dim=-1, sorted=True)
            pos = torch.arange(k_eff, device=device).unsqueeze(0)
            valid_cnt = e_valid_pad.sum(dim=-1, keepdim=True)
            chosen_valid = pos < valid_cnt
            chosen_pos = torch.where(chosen_valid, topk_idx, torch.full_like(topk_idx, -1))
            if k_eff < k_wave:
                chosen_pos = torch.cat([chosen_pos, torch.full((Bt, k_wave - k_eff), -1, dtype=torch.long, device=device)], dim=-1)
                chosen_valid = torch.cat([chosen_valid, torch.zeros((Bt, k_wave - k_eff), dtype=torch.bool, device=device)], dim=-1)
        else:
            chosen_pos, chosen_valid, _ = plackett_luce_sample(e_logits_pad, e_valid_pad, k_wave)

        room_t = torch.from_numpy(n_max - node_counts[act_m[think_local]]).to(device=device).unsqueeze(1)
        pos_k = torch.arange(k_wave, device=device).unsqueeze(0)
        chosen_valid = chosen_valid & (pos_k < room_t)
        chosen_pos = torch.where(chosen_valid, chosen_pos, torch.full_like(chosen_pos, -1))
        lp_edges = plackett_luce_logprob(e_logits_pad, e_valid_pad, chosen_pos, chosen_valid)

        tl_t = torch.from_numpy(think_local).to(device=device, dtype=torch.long)
        lp_g_think = torch.where(
            ~torch.from_numpy(gate_forced_np[think_local]).to(device=device),
            gate_logp_all[tl_t, 1],
            torch.zeros_like(lp_edges),
        )
        joint_lp_think = (lp_g_think + lp_edges).cpu().numpy()
        chosen_pos_np = chosen_pos.cpu().numpy()
        chosen_valid_np = chosen_valid.cpu().numpy()

        q_slots, q_m_idx, q_parents, q_legals, q_wids, q_nws, q_nonces, q_in_embs, q_in_probs = [], [], [], [], [], [], [], [], []
        for ti in range(Bt):
            loc_i = int(think_local[ti])
            m_i = int(act_m[loc_i])
            sid = int(slot_ids_m[m_i])
            off = int(offsets_t[ti])
            wave_nw_nonce: int | None = None
            for j in range(k_wave):
                if not chosen_valid_np[ti, j]:
                    continue
                g_e = off + int(chosen_pos_np[ti, j])
                q_slots.append(sid)
                q_m_idx.append(m_i)
                p_ni = int(ke_node[g_e])
                l_li = int(ke_leg[g_e])
                q_parents.append(p_ni)
                q_legals.append(l_li)
                q_wids.append(int(ke_wid[g_e]))
                is_nw = int(ke_nw[g_e])
                q_nws.append(is_nw)
                if is_nw:
                    if wave_nw_nonce is None:
                        nc_val = nonce_counter[0]
                        nonce_counter[0] += 1
                        wave_nw_nonce = ((nc_val * 6364136223846793005 + 1442695040888963407) & mask64)
                    q_nonces.append(wave_nw_nonce)
                else:
                    q_nonces.append(0)
                q_in_embs.append(node_act_embs[m_i][p_ni][l_li])
                q_in_probs.append(math.exp(float(node_act_lps[m_i][p_ni][l_li])))

        Q = len(q_slots)
        if Q == 0:
            break

        exp_res = pool.expand_batch(
            env,
            slot_ids=np.array(q_slots, dtype=np.int32),
            parent_nodes=np.array(q_parents, dtype=np.int32),
            legal_indices=np.array(q_legals, dtype=np.int32),
            world_ids=np.array(q_wids, dtype=np.int32),
            open_new_world=np.array(q_nws, dtype=np.int8),
            world_nonces=np.array(q_nonces, dtype=np.uint64),
            wave_idx=w + 1,
        )

        mid_q_idx = exp_res["mid_query_idx"]
        mid_h_map: dict[int, tuple[torch.Tensor, torch.Tensor, np.ndarray, float]] = {}
        if len(mid_q_idx) > 0:
            mid_pref = prefix_bank.gather_teacher(exp_res["mid_slots"])
            mid_obs_t = _to_device_dict(exp_res["mid_obs"], device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                m_out = teacher.forward_combat_prior(mid_pref, mid_obs_t)
            m_sum = m_out["root_summary"].to(dtype=work_dtype)
            m_act = m_out["action_hidden"].to(dtype=work_dtype)
            m_lp = F.log_softmax(m_out["prior_logits"].float(), dim=-1).cpu().numpy()
            m_val = m_out["value"].float().cpu().numpy()
            m_nleg = exp_res["mid_obs"]["n_legal"]
            for idx_k, q_i in enumerate(mid_q_idx):
                nl = int(m_nleg[idx_k])
                mid_h_map[int(q_i)] = (m_sum[idx_k], m_act[idx_k, :nl].clone(), m_lp[idx_k, :nl].copy(), float(m_val[idx_k]))

        exit_q_idx = exp_res["exit_query_idx"]
        exit_h_map: dict[int, tuple[torch.Tensor, float]] = {}
        if len(exit_q_idx) > 0:
            exit_pref = prefix_bank.gather_teacher(exp_res["exit_slots"])
            exit_obs_t = _to_device_dict(exp_res["exit_obs"], device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                e_vmean, e_hval = teacher.forward_exit(exit_pref, exit_obs_t, return_hidden=True)
            e_hval_bf = e_hval.to(dtype=work_dtype)
            e_v_np = e_vmean.float().cpu().numpy()
            for idx_k, q_i in enumerate(exit_q_idx):
                exit_h_map[int(q_i)] = (e_hval_bf[idx_k], float(e_v_np[idx_k]))

        new_nids = exp_res["new_node_ids"]
        new_types = exp_res["node_types"]
        new_pids = exp_res["parent_nodes"]
        new_wids = exp_res["world_ids"]
        new_rslots = exp_res["root_action_slots"]
        new_depths = exp_res["depths"]
        new_asteps = exp_res["atomic_steps"]

        actual_added_m = np.zeros(Bm, dtype=np.int32)
        for q_i in range(Q):
            nid = int(new_nids[q_i])
            if nid < 0 or nid >= n_max:
                continue
            m_i = q_m_idx[q_i]
            nt = int(new_types[q_i])
            in_edge[m_i, nid] = q_in_embs[q_i]
            node_type[m_i, nid] = nt
            depth[m_i, nid] = int(new_depths[q_i])
            birth_wave[m_i, nid] = w + 1
            parent_id[m_i, nid] = int(new_pids[q_i])
            root_act_id[m_i, nid] = int(new_rslots[q_i])
            world_id[m_i, nid] = int(new_wids[q_i])
            in_prior_prob[m_i, nid] = q_in_probs[q_i]
            world_max[m_i] = max(world_max[m_i], int(new_wids[q_i]) + 1)
            astep_norm = min(float(new_asteps[q_i]) / 8.0, 2.0)
            v_root_i = float(root_v_m_np[m_i])

            while len(node_act_embs[m_i]) <= nid:
                node_act_embs[m_i].append(None)
                node_act_lps[m_i].append(None)
            if nt == NODE_MID_COMBAT and q_i in mid_h_map:
                h_v, act_v, lp_v, v_est = mid_h_map[q_i]
                node_h[m_i, nid] = h_v
                meta_flt[m_i, nid, 0] = v_est
                meta_flt[m_i, nid, 1] = v_est - v_root_i
                meta_flt[m_i, nid, 2] = 0.0
                meta_flt[m_i, nid, 3] = astep_norm
                node_act_embs[m_i][nid] = act_v
                node_act_lps[m_i][nid] = lp_v
            elif nt == NODE_WIN_EXIT and q_i in exit_h_map:
                h_v, v_est = exit_h_map[q_i]
                node_h[m_i, nid] = h_v
                meta_flt[m_i, nid, 0] = v_est
                meta_flt[m_i, nid, 1] = v_est - v_root_i
                meta_flt[m_i, nid, 2] = 1.0
                meta_flt[m_i, nid, 3] = astep_norm
            else:
                node_h[m_i, nid] = 0.0
                meta_flt[m_i, nid, 0] = 0.0
                meta_flt[m_i, nid, 1] = -v_root_i
                meta_flt[m_i, nid, 2] = 1.0
                meta_flt[m_i, nid, 3] = astep_norm

            node_counts[m_i] = max(node_counts[m_i], nid + 1)
            actual_added_m[m_i] += 1
            nodes_expanded[m_i] += 1

        if record_traces:
            for ti in range(Bt):
                loc_i = int(think_local[ti])
                m_i = int(act_m[loc_i])
                off = int(offsets_t[ti])
                cnt_e = int(counts_t[ti])
                wave_records_m[m_i].append(
                    WaveStepRecord(
                        n_nodes=int(node_counts[m_i] - actual_added_m[m_i]),
                        budget_ctx=bctx[loc_i].cpu().numpy(),
                        can_think=True,
                        gate_forced=bool(gate_forced_np[loc_i]),
                        chose_think=True,
                        v_old=float(val_np[loc_i]),
                        old_logp=float(joint_lp_think[ti]),
                        wave_cost=float(actual_added_m[m_i]),
                        edge_node_idx=ke_node[off : off + cnt_e].astype(np.int16).copy(),
                        edge_legal_idx=ke_leg[off : off + cnt_e].astype(np.int16).copy(),
                        edge_is_new_world=ke_nw[off : off + cnt_e].astype(np.int8).copy(),
                        edge_prior_lp=edge_prior_lp_np[off : off + cnt_e].copy(),
                        chosen_edge_pos=chosen_pos_np[ti].astype(np.int32).copy(),
                        chosen_edge_valid=chosen_valid_np[ti].copy(),
                    )
                )

    if eval_stats is not None:
        prior_arg = root_prior_m.argmax(dim=-1).cpu().numpy()
        eval_stats["multi_roots"] += Bm
        eval_stats["zero_search_roots"] += int((waves_taken == 0).sum())
        eval_stats["total_waves"] += int(waves_taken.sum())
        eval_stats["total_sim_nodes"] += int(nodes_expanded.sum())
        eval_stats["total_worlds"] += int(np.maximum(world_max, 1).sum())
        searched = waves_taken > 0
        eval_stats["searched_roots"] += int(searched.sum())
        if searched.any():
            eval_stats["commit_flips_on_searched"] += int((committed_slot_m[searched] != prior_arg[searched]).sum())

    if record_traces:
        node_h_cpu = node_h.cpu()
        in_edge_cpu = in_edge.cpu()
        ntype_cpu = node_type.cpu().numpy()
        depth_cpu = depth.cpu().numpy()
        bwave_cpu = birth_wave.cpu().numpy()
        mflt_cpu = meta_flt.float().cpu().numpy()
        pid_cpu = parent_id.cpu().numpy()
        rid_cpu = root_act_id.cpu().numpy()
        wid_cpu = world_id.cpu().numpy()
        ract_cpu = root_act_m.cpu()
        rprior_cpu = root_prior_m.cpu().numpy()
        for m_i in range(Bm):
            nn_i = int(node_counts[m_i])
            nl_i = int(root_n_legal_m[m_i])
            records.append(
                RootSearchRecord(
                    step_t=step_t,
                    slot_id=int(slot_ids_m[m_i]),
                    n_nodes=nn_i,
                    n_root_legal=nl_i,
                    node_h=node_h_cpu[m_i, :nn_i].clone(),
                    in_edge_emb=in_edge_cpu[m_i, :nn_i].clone(),
                    node_type=ntype_cpu[m_i, :nn_i].astype(np.int8).copy(),
                    depth=depth_cpu[m_i, :nn_i].astype(np.int8).copy(),
                    birth_wave=bwave_cpu[m_i, :nn_i].astype(np.int8).copy(),
                    meta_flt=mflt_cpu[m_i, :nn_i].copy(),
                    parent_id=pid_cpu[m_i, :nn_i].astype(np.int16).copy(),
                    root_act_id=rid_cpu[m_i, :nn_i].astype(np.int16).copy(),
                    world_id=wid_cpu[m_i, :nn_i].astype(np.int8).copy(),
                    in_prior_prob=in_prior_prob[m_i, :nn_i].copy(),
                    root_act_emb=ract_cpu[m_i, :nl_i].clone(),
                    root_prior_logits=rprior_cpu[m_i, :nl_i].copy(),
                    node_act_embs=[(t.cpu() if t is not None else None) for t in node_act_embs[m_i][:nn_i]],
                    waves=wave_records_m[m_i],
                )
            )

    return {
        "root_obs_np": root_obs_np,
        "chosen_action_ids": chosen_action_ids,
        "chosen_action_slots": chosen_action_slots,
        "prior_action_logps": prior_action_logps,
        "behavior_action_logps": behavior_action_logps,
        "root_v_np": root_v_np,
        "root_v_probs_np": root_v_probs_np,
        "commit_probs_all": commit_probs_all,
        "searched_flags": searched_flags,
        "records": records,
    }


def _bounded_is_ppo_loss(
    new_lp: torch.Tensor,
    beh_lp: torch.Tensor,
    adv: torch.Tensor,
    clip_eps: float = 0.2,
    is_ratio_cap: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bounded importance-sampled PPO loss (caps off-policy IS weight on negative advantages)."""
    ratio = (new_lp - beh_lp).clamp(-10.0, 10.0).exp()
    r_cap = ratio.clamp(max=is_ratio_cap)
    surr1 = r_cap * adv
    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv
    return -torch.minimum(surr1, surr2), ratio


def ppo_update_teacher_stage2(
    teacher: TeacherV2,
    opt_adam: torch.optim.Optimizer,
    opt_muon: torch.optim.Optimizer | None,
    *,
    round_prefixes: list[dict[str, np.ndarray]],
    upper_records: list[dict[str, Any]],
    combat_records: list[dict[str, Any]],
    exit_records: list[dict[str, Any]],
    targets: np.ndarray,
    advantages: np.ndarray,
    targets_dist: np.ndarray | torch.Tensor | None = None,
    trunc_buf: np.ndarray | None = None,
    device: torch.device,
    use_bf16: bool,
    epochs: int = 1,
    macro_batch: int = 4096,
    micro_batch: int = 512,
    combat_micro_batch: int | None = None,
    respect_32g_caps: bool = True,
    clip_eps: float = 0.2,
    value_coef: float = 1.0,
    combat_value_weight: float = 1.0,
    max_grad_norm: float = 5.0,
    upper_policy_weight: float = 1.5,
    ent_coef: float = 0.012,
    combat_ent_coef: float | None = None,
    prior_distill_coef: float = 0.25,
    is_ppo_on_searched: bool = False,
    is_ratio_cap: float = 2.0,
    group_by_prefix: bool = True,
    rng_seed: int = 2026,
    world_size: int = 1,
    teacher_ema: TeacherEMA | None = None,
    critic: TeacherV2 | None = None,
    opt_critic_adam: torch.optim.Optimizer | None = None,
    opt_critic_muon: PureFloat32Muon | None = None,
    log_floor_weight: float = 0.002,
    ref_teacher: TeacherV2 | None = None,
    pg_weight: float = 1.0,
    ref_kl_coef: float = 0.0,
    adv_scale_ema: AdvantageScaleEMA | None = None,
    val_std_buf: np.ndarray | None = None,
    adv_vstd_alpha: float = ADV_VSTD_ALPHA,
    target_kl: float = 0.0,
    combat_aux_won: np.ndarray | None = None,
    combat_aux_hp: np.ndarray | None = None,
    combat_aux_valid: np.ndarray | None = None,
    combat_aux_coef: float = 0.0,
    combat_aux_hp_weight: float = 4.0,
) -> dict[str, float]:
    """Fast unified macro-batch PPO + Scalar Value + optional Wave-WMT Posterior KL Self-Distillation.

    - Pre-flattens step-batch obs dicts once per round and uses count-trimmed O(B) slice-gather
      with 1-slot CPU prefetch overlap;
    - Deduplicates unique combat room prefixes per microbatch (`uniq_refs, inv = np.unique(...)`)
      and supports intact room-grouped macro-batch splits (`group_by_prefix=True`);
    - Sorts within each optimizer group to eliminate sequence-padding waste (mathematically identical
      gradient sum across microbatches);
    - Globally normalizes upper/combat advantages and globally reduces all logged metrics across DDP ranks.
    """
    t_flat0 = time.perf_counter()
    eff_pg_weight = float(pg_weight)
    eff_ref_kl = float(ref_kl_coef)
    if not math.isfinite(eff_pg_weight) or eff_pg_weight < 0.0:
        raise ValueError(f"pg_weight must be finite and >= 0, got {pg_weight}")
    if not math.isfinite(eff_ref_kl) or eff_ref_kl < 0.0:
        raise ValueError(f"ref_kl_coef must be finite and >= 0, got {ref_kl_coef}")
    eff_target_kl = float(target_kl)
    if not math.isfinite(eff_target_kl) or eff_target_kl < 0.0:
        raise ValueError(f"target_kl must be finite and >= 0, got {target_kl}")
    eff_caux_coef = float(combat_aux_coef)
    eff_caux_hp_w = float(combat_aux_hp_weight)
    if not math.isfinite(eff_caux_coef) or eff_caux_coef < 0.0:
        raise ValueError(f"combat_aux_coef must be finite and >= 0, got {combat_aux_coef}")
    if not math.isfinite(eff_caux_hp_w) or eff_caux_hp_w < 0.0:
        raise ValueError(f"combat_aux_hp_weight must be finite and >= 0, got {combat_aux_hp_weight}")
    use_combat_aux = eff_caux_coef > 0.0
    if use_combat_aux:
        if critic is not None and critic is not teacher:
            raise ValueError("combat_aux_coef > 0 is unsupported with decoupled critic")
        if getattr(teacher, "combat_aux_head", None) is None:
            raise ValueError("combat_aux_coef > 0 requires teacher built with combat_aux_head=True")
        if combat_aux_won is None or combat_aux_hp is None or combat_aux_valid is None:
            raise ValueError("combat_aux_coef > 0 requires combat_aux_won, combat_aux_hp, and combat_aux_valid")
        if (
            combat_aux_won.shape != targets.shape
            or combat_aux_hp.shape != targets.shape
            or combat_aux_valid.shape != targets.shape
        ):
            raise ValueError(
                f"combat_aux target shapes {combat_aux_won.shape}/{combat_aux_hp.shape}/{combat_aux_valid.shape} "
                f"incompatible with targets {targets.shape}"
            )
    use_ref_kl = (ref_teacher is not None) and (eff_ref_kl > 0.0)
    if use_ref_kl:
        assert ref_teacher is not None
        ref_teacher.eval()
    eff_combat_ent = float(ent_coef) if combat_ent_coef is None else float(combat_ent_coef)
    if device.type == "cuda":
        total_vram = int(torch.cuda.get_device_properties(device).total_memory)
        if total_vram > 0 and torch.cuda.memory_reserved(device) > int(0.72 * total_vram):
            torch.cuda.empty_cache()
    use_dist_targets = targets_dist is not None
    targets_dist_gpu: torch.Tensor | None = None
    targets_dist_np: np.ndarray | None = None
    if use_dist_targets:
        assert targets_dist is not None
        val_head_ref = critic.value_head if (critic is not None and critic is not teacher) else teacher.value_head
        if targets_dist.ndim != 3 or tuple(targets_dist.shape[:2]) != tuple(targets.shape) or int(targets_dist.shape[2]) != int(val_head_ref.n_bins):
            raise ValueError(
                f"targets_dist shape {tuple(targets_dist.shape)} incompatible with targets {tuple(targets.shape)} "
                f"and value_head.n_bins={int(val_head_ref.n_bins)}"
            )
        if isinstance(targets_dist, torch.Tensor):
            targets_dist_gpu = targets_dist.to(device=device, dtype=torch.float32) if device.type == "cuda" else None
            if targets_dist_gpu is None:
                targets_dist_np = targets_dist.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            targets_dist_np = targets_dist
    upper_n = sum(len(rec["slots"]) for rec in upper_records)
    combat_n = sum(len(rec["slots"]) for rec in combat_records)
    exit_n = sum(len(rec["slots"]) for rec in exit_records)

    all_compact_map = (
        bool(getattr(teacher, "compact_map_prefix", False))
        and (critic is None or critic is teacher or bool(getattr(critic, "compact_map_prefix", False)))
        and (ref_teacher is None or bool(getattr(ref_teacher, "compact_map_prefix", False)))
    )
    flat_pref_obs = _flatten_obs_dicts(round_prefixes) if round_prefixes else {}
    n_prefixes = int(next(iter(flat_pref_obs.values())).shape[0]) if flat_pref_obs else 0
    if flat_pref_obs:
        if all_compact_map:
            flat_pref_map_lens = np.full(n_prefixes, 2, dtype=np.int32)
            eff_pref_map_lens = flat_pref_map_lens
        else:
            flat_pref_map_lens = (flat_pref_obs["map_room"] > 0).sum(axis=1).astype(np.int32)
            eff_pref_map_lens = flat_pref_map_lens
        prefix_s_lens = (
            1 + flat_pref_obs["n_deck"] + flat_pref_obs["n_relics"] + eff_pref_map_lens
        ).astype(np.int32).tolist()
        prefix_s_fields = _prefix_s_fields_from_obs(flat_pref_obs, eff_pref_map_lens)
    else:
        flat_pref_map_lens = np.empty(0, dtype=np.int32)
        prefix_s_lens = []
        prefix_s_fields = None

    if upper_n > 0:
        flat_upper_obs = _flatten_obs_dicts([rec["obs"] for rec in upper_records])
        flat_upper_act = np.concatenate([rec["act"].astype(np.int64, copy=False) for rec in upper_records])
        flat_upper_old_lp = np.concatenate([rec["old_lp"].astype(np.float32, copy=False) for rec in upper_records])
        flat_upper_t = np.concatenate([np.full(len(rec["slots"]), rec["t"], dtype=np.intp) for rec in upper_records])
        flat_upper_s = np.concatenate([rec["slots"].astype(np.intp, copy=False) for rec in upper_records])
        flat_upper_ret = targets[flat_upper_t, flat_upper_s].astype(np.float32, copy=False)
        flat_upper_ret_dist = (
            targets_dist_np[flat_upper_t, flat_upper_s].astype(np.float32, copy=False)
            if (use_dist_targets and targets_dist_np is not None)
            else None
        )
        flat_upper_adv_raw = advantages[flat_upper_t, flat_upper_s].astype(np.float32, copy=False)
        flat_upper_vstd = (
            val_std_buf[flat_upper_t, flat_upper_s].astype(np.float32, copy=False)
            if val_std_buf is not None
            else None
        )
        flat_upper_trunc = (
            trunc_buf[flat_upper_t, flat_upper_s].astype(np.bool_, copy=False)
            if trunc_buf is not None
            else np.zeros(upper_n, dtype=np.bool_)
        )
        flat_upper_pg_valid = (flat_upper_obs["n_legal"] >= 2) & (~flat_upper_trunc)
        if all_compact_map:
            flat_upper_map_lens = np.full(upper_n, 2, dtype=np.int32)
            eff_upper_map_lens = flat_upper_map_lens
        else:
            flat_upper_map_lens = (flat_upper_obs["map_room"] > 0).sum(axis=1).astype(np.int32)
            eff_upper_map_lens = flat_upper_map_lens
        upper_seq_lens = (
            5
            + flat_upper_obs["n_deck"]
            + flat_upper_obs["n_relics"]
            + eff_upper_map_lens
            + flat_upper_obs["n_rcounters"]
            + flat_upper_obs["n_potions"]
            + flat_upper_obs["n_obj"]
            + flat_upper_obs["n_legal"]
        ).astype(np.int32).tolist()
    else:
        flat_upper_obs = {}
        flat_upper_act = np.empty(0, dtype=np.int64)
        flat_upper_old_lp = np.empty(0, dtype=np.float32)
        flat_upper_s = np.empty(0, dtype=np.intp)
        flat_upper_ret = np.empty(0, dtype=np.float32)
        flat_upper_ret_dist = None
        flat_upper_adv_raw = np.empty(0, dtype=np.float32)
        flat_upper_vstd = np.empty(0, dtype=np.float32) if val_std_buf is not None else None
        flat_upper_trunc = np.empty(0, dtype=np.bool_)
        flat_upper_pg_valid = np.empty(0, dtype=np.bool_)
        flat_upper_map_lens = np.empty(0, dtype=np.int32)
        upper_seq_lens = []

    flat_combat_tprobs: np.ndarray | None = None
    if combat_n > 0:
        flat_combat_obs = _flatten_obs_dicts([rec["obs"] for rec in combat_records])
        flat_combat_pref = np.concatenate([rec["pref_refs"].astype(np.int32, copy=False) for rec in combat_records])
        flat_combat_act = np.concatenate([rec["act"].astype(np.int64, copy=False) for rec in combat_records])
        flat_combat_old_lp = np.concatenate([rec["old_lp"].astype(np.float32, copy=False) for rec in combat_records])
        flat_combat_beh_lp = np.concatenate([rec["beh_lp"].astype(np.float32, copy=False) for rec in combat_records])
        flat_combat_searched = np.concatenate([rec["searched"].astype(np.bool_, copy=False) for rec in combat_records])
        flat_combat_t = np.concatenate([np.full(len(rec["slots"]), rec["t"], dtype=np.intp) for rec in combat_records])
        flat_combat_s = np.concatenate([rec["slots"].astype(np.intp, copy=False) for rec in combat_records])
        flat_combat_ret = targets[flat_combat_t, flat_combat_s].astype(np.float32, copy=False)
        flat_combat_ret_dist = (
            targets_dist_np[flat_combat_t, flat_combat_s].astype(np.float32, copy=False)
            if (use_dist_targets and targets_dist_np is not None)
            else None
        )
        flat_combat_adv_raw = advantages[flat_combat_t, flat_combat_s].astype(np.float32, copy=False)
        flat_combat_vstd = (
            val_std_buf[flat_combat_t, flat_combat_s].astype(np.float32, copy=False)
            if val_std_buf is not None
            else None
        )
        flat_combat_trunc = (
            trunc_buf[flat_combat_t, flat_combat_s].astype(np.bool_, copy=False)
            if trunc_buf is not None
            else np.zeros(combat_n, dtype=np.bool_)
        )
        flat_combat_pg_valid = (
            (flat_combat_obs["n_legal"] >= 2)
            & (~flat_combat_trunc)
            & (np.ones(combat_n, dtype=np.bool_) if is_ppo_on_searched else (~flat_combat_searched))
        )
        if use_combat_aux:
            assert combat_aux_won is not None and combat_aux_hp is not None and combat_aux_valid is not None
            flat_combat_aux_won = combat_aux_won[flat_combat_t, flat_combat_s].astype(np.float32, copy=False)
            flat_combat_aux_hp = combat_aux_hp[flat_combat_t, flat_combat_s].astype(np.float32, copy=False)
            flat_combat_aux_valid = combat_aux_valid[flat_combat_t, flat_combat_s].astype(np.bool_, copy=False)
        else:
            flat_combat_aux_won = np.zeros(combat_n, dtype=np.float32)
            flat_combat_aux_hp = np.zeros(combat_n, dtype=np.float32)
            flat_combat_aux_valid = np.zeros(combat_n, dtype=np.bool_)
        if flat_combat_searched.any() and prior_distill_coef > 0.0:
            max_leg_c_all = max(
                int(flat_combat_obs["legal_action_id"].shape[1]),
                max((int(rec["target_probs"].shape[1]) for rec in combat_records if rec["target_probs"] is not None), default=1),
            )
            flat_combat_tprobs = np.zeros((combat_n, max_leg_c_all), dtype=np.float32)
            off = 0
            for rec in combat_records:
                b = len(rec["slots"])
                tp = rec["target_probs"]
                if tp is not None:
                    w = tp.shape[1]
                    flat_combat_tprobs[off : off + b, :w] = tp
                off += b
        combat_pref_arr = flat_combat_pref.tolist()
        combat_q_fields = _combat_q_fields_from_obs(flat_combat_obs, combat_n)
        room_has_sel = np.zeros(max(1, n_prefixes), dtype=np.int32)
        sel_prefs = flat_combat_pref[flat_combat_obs["n_select"] > 0]
        if sel_prefs.size > 0:
            room_has_sel[sel_prefs] = 1
        room_has_sel_list = room_has_sel.tolist()
        pref_s_np = np.asarray(prefix_s_lens, dtype=np.int64)
        p_i64 = flat_combat_pref.astype(np.int64, copy=False)
        rhs_i64 = room_has_sel[p_i64].astype(np.int64, copy=False)
        ps_i64 = np.minimum(pref_s_np[p_i64], 4095) if pref_s_np.size > 0 else np.zeros_like(p_i64)
        if respect_32g_caps and combat_q_fields is not None and all(k in flat_combat_obs for k in _COMBAT_Q_COUNT_KEYS):
            q_sum = (
                5
                + np.maximum(2, flat_combat_obs["n_hand"])
                + np.maximum(2, flat_combat_obs["n_enemies"])
                + np.maximum(2, flat_combat_obs["n_known_top"])
                + np.maximum(2, flat_combat_obs["n_stasis"])
                + np.maximum(2, flat_combat_obs["n_pile_entries"])
                + np.maximum(2, flat_combat_obs["n_select"])
                + np.maximum(2, flat_combat_obs["n_rcounters"])
                + np.maximum(2, flat_combat_obs["n_potions"])
                + np.maximum(1, flat_combat_obs["n_legal"])
            ).astype(np.int64, copy=False)
            combat_sort_key = ((rhs_i64 << 45) | (np.minimum(q_sum >> 6, 31) << 40) | (ps_i64 << 28) | p_i64).tolist()
        elif respect_32g_caps and combat_q_fields is not None:
            q0, q1, q2, q3, q4, q5, q6, q7, q8 = combat_q_fields
            combat_sort_key = [
                (room_has_sel_list[p] << 45)
                | (
                    min(
                        (
                            5
                            + (2 if q0[i] < 2 else q0[i])
                            + (2 if q1[i] < 2 else q1[i])
                            + (2 if q2[i] < 2 else q2[i])
                            + (2 if q3[i] < 2 else q3[i])
                            + (2 if q4[i] < 2 else q4[i])
                            + (2 if q5[i] < 2 else q5[i])
                            + (2 if q6[i] < 2 else q6[i])
                            + (2 if q7[i] < 2 else q7[i])
                            + (1 if q8[i] < 1 else q8[i])
                        ) >> 6,
                        31,
                    ) << 40
                )
                | (min(prefix_s_lens[p], 4095) << 28)
                | p
                for i, p in enumerate(combat_pref_arr)
            ]
        else:
            combat_sort_key = ((rhs_i64 << 40) | (ps_i64 << 28) | p_i64).tolist()
    else:
        flat_combat_obs = {}
        flat_combat_pref = np.empty(0, dtype=np.int32)
        flat_combat_act = np.empty(0, dtype=np.int64)
        flat_combat_old_lp = np.empty(0, dtype=np.float32)
        flat_combat_beh_lp = np.empty(0, dtype=np.float32)
        flat_combat_searched = np.empty(0, dtype=np.bool_)
        flat_combat_s = np.empty(0, dtype=np.intp)
        flat_combat_ret = np.empty(0, dtype=np.float32)
        flat_combat_ret_dist = None
        flat_combat_adv_raw = np.empty(0, dtype=np.float32)
        flat_combat_vstd = np.empty(0, dtype=np.float32) if val_std_buf is not None else None
        flat_combat_trunc = np.empty(0, dtype=np.bool_)
        flat_combat_pg_valid = np.empty(0, dtype=np.bool_)
        flat_combat_aux_won = np.empty(0, dtype=np.float32)
        flat_combat_aux_hp = np.empty(0, dtype=np.float32)
        flat_combat_aux_valid = np.empty(0, dtype=np.bool_)
        combat_pref_arr = []
        combat_q_fields = None
        combat_sort_key = []

    if exit_n > 0:
        flat_exit_obs = _flatten_obs_dicts([rec["obs"] for rec in exit_records])
        flat_exit_pref = np.concatenate([rec["pref_refs"].astype(np.int32, copy=False) for rec in exit_records])
        flat_exit_t = np.concatenate([np.full(len(rec["slots"]), rec["t"], dtype=np.intp) for rec in exit_records])
        flat_exit_s = np.concatenate([rec["slots"].astype(np.intp, copy=False) for rec in exit_records])
        flat_exit_ret = targets[flat_exit_t, flat_exit_s].astype(np.float32, copy=False)
        flat_exit_ret_dist = (
            targets_dist_np[flat_exit_t, flat_exit_s].astype(np.float32, copy=False)
            if (use_dist_targets and targets_dist_np is not None)
            else None
        )
        exit_pref_arr = flat_exit_pref.tolist()
        exit_sort_key = [(min(prefix_s_lens[p], 4095) << 28) | p for p in exit_pref_arr]
    else:
        flat_exit_obs = {}
        flat_exit_pref = np.empty(0, dtype=np.int32)
        flat_exit_s = np.empty(0, dtype=np.intp)
        flat_exit_ret = np.empty(0, dtype=np.float32)
        flat_exit_ret_dist = None
        exit_pref_arr = []
        exit_sort_key = []

    # AlphaDefect-style per-group DDP-global Z-score standardization strictly over
    # PG-eligible (K>=2, non-truncated) raw advantages, separately for upper and combat.
    u_mean, u_l1, u_std, u_cnt = _global_mean_l1_l2(flat_upper_adv_raw[flat_upper_pg_valid], device, world_size)
    c_mean, c_l1, c_std, c_cnt = _global_mean_l1_l2(flat_combat_adv_raw[flat_combat_pg_valid], device, world_size)
    u_scale = max(float(u_std), 1e-6)
    c_scale = max(float(c_std), 1e-6)
    flat_upper_adv = np.where(flat_upper_pg_valid, (flat_upper_adv_raw - u_mean) / u_scale, 0.0).astype(np.float32, copy=False)
    flat_combat_adv = np.where(flat_combat_pg_valid, (flat_combat_adv_raw - c_mean) / c_scale, 0.0).astype(np.float32, copy=False)
    u_adv_max = float(np.max(np.abs(flat_upper_adv[flat_upper_pg_valid]))) if np.any(flat_upper_pg_valid) else 0.0
    c_adv_max = float(np.max(np.abs(flat_combat_adv[flat_combat_pg_valid]))) if np.any(flat_combat_pg_valid) else 0.0
    flat_combat_pg_lp = flat_combat_beh_lp if is_ppo_on_searched else flat_combat_old_lp

    total_rows = upper_n + combat_n + exit_n
    n_groups = max(1, (total_rows + macro_batch - 1) // macro_batch) if total_rows > 0 else 0
    if world_size > 1:
        ng_t = torch.tensor([n_groups], dtype=torch.int64, device=device)
        dist.all_reduce(ng_t, op=dist.ReduceOp.MIN)
        n_groups = int(ng_t.item())
    if n_groups == 0:
        return {
            "u_pg": 0.0, "u_vf": 0.0, "c_pg": 0.0, "c_vf": 0.0, "c_dist": 0.0, "e_vf": 0.0,
            "c_aux": 0.0, "c_aux_win": 0.0, "c_aux_hp": 0.0, "c_aux_cov": 0.0,
            "ent_u": 0.0, "ent_c": 0.0, "gini_u": 0.0, "gini_c": 0.0,
            "approx_kl": 0.0, "clip_frac": 0.0,
            "kl_u": 0.0, "kl_c": 0.0, "clip_u": 0.0, "clip_c": 0.0,
            "kl_ref_u": 0.0, "kl_ref_c": 0.0,
            "u_adv_mean": float(u_mean), "u_adv_std": float(u_std),
            "u_adv_l1": float(u_l1), "u_adv_scale": float(u_scale),
            "c_adv_mean": float(c_mean), "c_adv_std": float(c_std),
            "c_adv_l1": float(c_l1), "c_adv_scale": float(c_scale),
            "u_vstd_mean": 0.0, "c_vstd_mean": 0.0,
            "u_vstd_med": 0.0, "c_vstd_med": 0.0,
            "u_vstd_mig_ratio": 1.0, "c_vstd_mig_ratio": 1.0,
            "epochs_ran": 0.0, "kl_early_stop": 0.0,
            "ep_end_kl": 0.0, "ep_end_kl_u": 0.0, "ep_end_kl_c": 0.0,
            "grad_norm": 0.0, "adam_grad_norm": 0.0, "muon_grad_norm": 0.0, "grad_clip_frac": 0.0,
            "max_grad_norm_step": 0.0, "max_adam_grad_norm_step": 0.0, "max_muon_grad_norm_step": 0.0,
            "max_u_adv_norm": float(u_adv_max), "max_c_adv_norm": float(c_adv_max),
            "critic_grad_norm": 0.0,
            "n_steps": 0.0, "flat_s": 0.0, "upper_s": 0.0, "combat_s": 0.0, "exit_s": 0.0, "sync_s": 0.0, "opt_s": 0.0,
        }
    t_flat_s = time.perf_counter() - t_flat0

    decoupled = (critic is not None) and (critic is not teacher)
    if decoupled and opt_critic_adam is None:
        raise ValueError("Decoupled critic requires opt_critic_adam")
    skip_actor_step = decoupled and (eff_pg_weight == 0.0)

    teacher.train()
    if decoupled:
        assert critic is not None
        critic.train()
    rng = np.random.default_rng(rng_seed)
    _mkeys = (
        "u_pg", "u_vf", "c_pg", "c_vf", "c_kl", "e_vf",
        "c_aux", "c_aux_win", "c_aux_hp", "cnt_c_aux",
        "ent_u", "ent_c", "gini_u", "gini_c",
        "kl", "clip", "kl_u", "kl_c", "clip_u", "clip_c",
        "kl_ref_u", "kl_ref_c",
        "cnt_u", "cnt_c", "cnt_c_dist", "cnt_e", "cnt_u_multi", "cnt_c_multi", "cnt_pg_multi",
        "cnt_u_pg", "cnt_c_pg",
    )
    m_gpu = {k: torch.zeros((), dtype=torch.float64, device=device) for k in _mkeys}
    grad_norms: list[torch.Tensor] = []
    adam_grad_norms: list[torch.Tensor] = []
    muon_grad_norms: list[torch.Tensor] = []
    grad_clip_hits: list[torch.Tensor] = []
    critic_grad_norms: list[torch.Tensor] = []
    teacher_adam_params = [p for pg in opt_adam.param_groups for p in pg["params"] if p.requires_grad]
    teacher_muon_params = (
        [p for pg in opt_muon.param_groups for p in pg["params"] if p.requires_grad]
        if opt_muon is not None
        else []
    )
    critic_adam_params = (
        [p for pg in opt_critic_adam.param_groups for p in pg["params"] if p.requires_grad]
        if (decoupled and opt_critic_adam is not None)
        else []
    )
    critic_muon_params = (
        [p for pg in opt_critic_muon.param_groups for p in pg["params"] if p.requires_grad]
        if (decoupled and opt_critic_muon is not None)
        else []
    )
    eff_c_vcoef = float(value_coef) * float(combat_value_weight)
    clip_cap = float(max_grad_norm) if float(max_grad_norm) > 0.0 else float("inf")
    n_steps = 0
    epochs_ran = 0
    kl_early_stop = 0.0
    ep_end_kl = 0.0
    ep_end_kl_u = 0.0
    ep_end_kl_c = 0.0
    t_upper_s = t_combat_s = t_exit_s = t_sync_s = t_opt_s = 0.0

    use_varlen = device.type == "cuda"
    _t_head_dim = int(teacher.cfg.d_model // teacher.cfg.n_heads)
    _c_head_dim = int(critic.cfg.d_model // critic.cfg.n_heads) if (decoupled and critic is not None) else _t_head_dim
    # Only relax dense quadratic 32G caps when every consumer of the chunk uses Triton linear-memory varlen
    # (dense reference KL or unsupported Triton head_dim retain quadratic dense caps for OOM safety).
    use_varlen_caps = (
        use_varlen
        and (not use_ref_kl)
        and (_t_head_dim in (16, 32, 64, 128))
        and (_c_head_dim in (16, 32, 64, 128))
    )
    # Pre-upload flattened obs & scalar tables to GPU once (~490 MB on 262k rollout) when bounded
    # within 2 GiB so both epochs gather via GPU index_select with zero PCIe H2D traffic; oversized
    # rounds gracefully fall back to per-chunk CPU gather + H2D to preserve 32 GiB headroom.
    _flat_obs_bytes = sum(
        int(arr.nbytes)
        for d_obs in (flat_pref_obs, flat_upper_obs, flat_combat_obs, flat_exit_obs)
        for arr in d_obs.values()
    )
    use_gpu_flat_obs = use_varlen and (_flat_obs_bytes <= 2 * 1024 * 1024 * 1024)
    t_up0 = time.perf_counter()
    if use_gpu_flat_obs:
        flat_pref_obs_gpu = _upload_flat_obs_gpu(flat_pref_obs, device)
        flat_upper_obs_gpu = _upload_flat_obs_gpu(flat_upper_obs, device)
        flat_combat_obs_gpu = _upload_flat_obs_gpu(flat_combat_obs, device)
        flat_exit_obs_gpu = _upload_flat_obs_gpu(flat_exit_obs, device)
        flat_upper_act_gpu = torch.from_numpy(flat_upper_act).to(device=device, non_blocking=True) if upper_n > 0 else None
        flat_upper_old_lp_gpu = torch.from_numpy(flat_upper_old_lp).to(device=device, non_blocking=True) if upper_n > 0 else None
        flat_upper_adv_gpu = torch.from_numpy(flat_upper_adv).to(device=device, non_blocking=True) if upper_n > 0 else None
        flat_upper_ret_gpu = torch.from_numpy(flat_upper_ret).to(device=device, non_blocking=True) if upper_n > 0 else None
        flat_upper_ret_dist_gpu = (
            targets_dist_gpu[
                torch.from_numpy(flat_upper_t.astype(np.int64, copy=False)).to(device=device, non_blocking=True),
                torch.from_numpy(flat_upper_s.astype(np.int64, copy=False)).to(device=device, non_blocking=True),
            ]
            if (upper_n > 0 and targets_dist_gpu is not None)
            else (torch.from_numpy(flat_upper_ret_dist).to(device=device, non_blocking=True) if (upper_n > 0 and flat_upper_ret_dist is not None) else None)
        )
        flat_upper_pg_valid_gpu = torch.from_numpy(flat_upper_pg_valid.astype(np.float32, copy=False)).to(device=device, non_blocking=True) if upper_n > 0 else None
        flat_combat_act_gpu = torch.from_numpy(flat_combat_act).to(device=device, non_blocking=True) if combat_n > 0 else None
        flat_combat_pg_lp_gpu = torch.from_numpy(flat_combat_pg_lp).to(device=device, non_blocking=True) if combat_n > 0 else None
        flat_combat_adv_gpu = torch.from_numpy(flat_combat_adv).to(device=device, non_blocking=True) if combat_n > 0 else None
        flat_combat_ret_gpu = torch.from_numpy(flat_combat_ret).to(device=device, non_blocking=True) if combat_n > 0 else None
        flat_combat_ret_dist_gpu = (
            targets_dist_gpu[
                torch.from_numpy(flat_combat_t.astype(np.int64, copy=False)).to(device=device, non_blocking=True),
                torch.from_numpy(flat_combat_s.astype(np.int64, copy=False)).to(device=device, non_blocking=True),
            ]
            if (combat_n > 0 and targets_dist_gpu is not None)
            else (torch.from_numpy(flat_combat_ret_dist).to(device=device, non_blocking=True) if (combat_n > 0 and flat_combat_ret_dist is not None) else None)
        )
        flat_combat_searched_gpu = torch.from_numpy(flat_combat_searched).to(device=device, non_blocking=True) if combat_n > 0 else None
        flat_combat_pg_valid_gpu = torch.from_numpy(flat_combat_pg_valid.astype(np.float32, copy=False)).to(device=device, non_blocking=True) if combat_n > 0 else None
        flat_combat_tprobs_gpu = torch.from_numpy(flat_combat_tprobs).to(device=device, non_blocking=True) if (combat_n > 0 and flat_combat_tprobs is not None) else None
        flat_combat_aux_won_gpu = torch.from_numpy(flat_combat_aux_won).to(device=device, non_blocking=True) if (combat_n > 0 and use_combat_aux) else None
        flat_combat_aux_hp_gpu = torch.from_numpy(flat_combat_aux_hp).to(device=device, non_blocking=True) if (combat_n > 0 and use_combat_aux) else None
        flat_combat_aux_valid_gpu = torch.from_numpy(flat_combat_aux_valid.astype(np.float32, copy=False)).to(device=device, non_blocking=True) if (combat_n > 0 and use_combat_aux) else None
        flat_exit_ret_gpu = torch.from_numpy(flat_exit_ret).to(device=device, non_blocking=True) if exit_n > 0 else None
        flat_exit_ret_dist_gpu = (
            targets_dist_gpu[
                torch.from_numpy(flat_exit_t.astype(np.int64, copy=False)).to(device=device, non_blocking=True),
                torch.from_numpy(flat_exit_s.astype(np.int64, copy=False)).to(device=device, non_blocking=True),
            ]
            if (exit_n > 0 and targets_dist_gpu is not None)
            else (torch.from_numpy(flat_exit_ret_dist).to(device=device, non_blocking=True) if (exit_n > 0 and flat_exit_ret_dist is not None) else None)
        )
    else:
        flat_pref_obs_gpu = flat_upper_obs_gpu = flat_combat_obs_gpu = flat_exit_obs_gpu = {}
        flat_upper_act_gpu = flat_upper_old_lp_gpu = flat_upper_adv_gpu = flat_upper_ret_gpu = flat_upper_ret_dist_gpu = flat_upper_pg_valid_gpu = None
        flat_combat_act_gpu = flat_combat_pg_lp_gpu = flat_combat_adv_gpu = flat_combat_ret_gpu = flat_combat_ret_dist_gpu = None
        flat_combat_searched_gpu = flat_combat_pg_valid_gpu = flat_combat_tprobs_gpu = None
        flat_combat_aux_won_gpu = flat_combat_aux_hp_gpu = flat_combat_aux_valid_gpu = None
        flat_exit_ret_gpu = flat_exit_ret_dist_gpu = None
    t_flat_s += time.perf_counter() - t_up0

    def _partition_grad_l2(params: list[torch.nn.Parameter]) -> torch.Tensor:
        grads = [p.grad.detach().float() for p in params if p.grad is not None]
        if not grads:
            return torch.zeros((), dtype=torch.float32, device=device)
        norms = torch._foreach_norm(grads, 2.0)
        return torch.linalg.vector_norm(torch.stack(norms))

    @torch.no_grad()
    def _measure_endpoint_kl(stride: int = 1) -> tuple[float, float, float, float]:
        """Exact DDP-global end-of-epoch nonnegative Schulman k3 KL (expm1(d) - d) in FP32.

        When `stride > 1`, evaluates a deterministic stratified `1/stride` subset (for fast
        screening); callers automatically re-run with `stride == 1` whenever the probe is
        near the KL early-stop threshold or total sample count is small.
        """
        was_training = teacher.training
        teacher.eval()
        kl_u_sum = torch.zeros((), dtype=torch.float64, device=device)
        cnt_u_sum = torch.zeros((), dtype=torch.float64, device=device)
        kl_c_sum = torch.zeros((), dtype=torch.float64, device=device)
        cnt_c_sum = torch.zeros((), dtype=torch.float64, device=device)
        eff_stride = max(1, int(stride))
        try:
            u_valid_idx = np.nonzero(flat_upper_pg_valid)[0][::eff_stride].tolist()
            if u_valid_idx:
                u_valid_idx.sort(key=lambda i: upper_seq_lens[i])
                uk_chunks = _chunk_upper_indices(
                    u_valid_idx, upper_seq_lens, micro_batch, respect_32g_caps=respect_32g_caps, varlen=use_varlen_caps
                )
                if use_gpu_flat_obs:
                    assert flat_upper_act_gpu is not None and flat_upper_old_lp_gpu is not None
                    for chunk in uk_chunks:
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        B_uk = len(chunk)
                        u_map_max = None if all_compact_map else max(1, int(flat_upper_map_lens[idx_arr].max()))
                        u_s_max = _static_s_max_len_idx(flat_upper_obs, idx_arr, compact_map=all_compact_map)
                        u_r_max = _resource_r_max_len_idx(flat_upper_obs, idx_arr)
                        obs_t = _gather_flat_obs_gpu(flat_upper_obs_gpu, flat_upper_obs, idx_arr, device)
                        idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).to(device=device, non_blocking=True)
                        act_t = flat_upper_act_gpu.index_select(0, idx_t)
                        old_lp = flat_upper_old_lp_gpu.index_select(0, idx_t).float()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = teacher.forward_upper_varlen(obs_t, map_max_len=u_map_max, s_max_len=u_s_max, r_max_len=u_r_max)
                        lp_all = F.log_softmax(out["logits"].float(), dim=-1)
                        new_lp = lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                        d = new_lp - old_lp
                        k3 = torch.expm1(d) - d
                        kl_u_sum += k3.to(torch.float64).sum()
                        cnt_u_sum += float(B_uk)
                else:
                    def _prep_uk(chunk: list[int]):
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        obs_np = _gather_flat_obs_np(flat_upper_obs, idx_arr)
                        u_map_max = None if all_compact_map else max(1, int(flat_upper_map_lens[idx_arr].max()))
                        u_s_max = _static_s_max_len_np(obs_np, compact_map=all_compact_map)
                        u_r_max = _resource_r_max_len_np(obs_np)
                        return (
                            len(chunk), u_map_max, u_s_max, u_r_max,
                            obs_np, flat_upper_act[idx_arr], flat_upper_old_lp[idx_arr],
                        )
                    for chunk in uk_chunks:
                        B_uk, u_map_max, u_s_max, u_r_max, obs_np, act_np, old_lp_np = _prep_uk(chunk)
                        obs_t = _to_device_dict(obs_np, device)
                        act_t = torch.from_numpy(act_np).to(device=device)
                        old_lp = torch.from_numpy(old_lp_np).to(device=device, dtype=torch.float32)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            out = teacher.forward_upper(obs_t, map_max_len=u_map_max, s_max_len=u_s_max, r_max_len=u_r_max)
                        lp_all = F.log_softmax(out["logits"].float(), dim=-1)
                        new_lp = lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                        d = new_lp - old_lp
                        k3 = torch.expm1(d) - d
                        kl_u_sum += k3.to(torch.float64).sum()
                        cnt_u_sum += float(B_uk)

            c_valid_idx = np.nonzero(flat_combat_pg_valid)[0][::eff_stride].tolist()
            if c_valid_idx:
                c_valid_idx.sort(key=lambda i: combat_sort_key[i])
                ck_chunks = _chunk_combat_indices(
                    c_valid_idx, combat_pref_arr, prefix_s_lens, micro_batch, combat_micro_batch,
                    respect_32g_caps=respect_32g_caps, combat_q_fields=combat_q_fields,
                    prefix_s_fields=prefix_s_fields, varlen=use_varlen_caps,
                )
                if use_gpu_flat_obs:
                    assert flat_combat_act_gpu is not None and flat_combat_pg_lp_gpu is not None
                    for chunk in ck_chunks:
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        B_ck = len(chunk)
                        pref_refs = flat_combat_pref[idx_arr]
                        uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                        p_map_max = None if all_compact_map else max(1, int(flat_pref_map_lens[uniq_refs].max()))
                        p_s_max = _static_s_max_len_idx(flat_pref_obs, uniq_refs, compact_map=all_compact_map)
                        c_br_max = _combat_br_max_len_idx(flat_combat_obs, idx_arr)
                        obs_t = _gather_flat_obs_gpu(flat_combat_obs_gpu, flat_combat_obs, idx_arr, device)
                        pref_t = _gather_flat_obs_gpu(flat_pref_obs_gpu, flat_pref_obs, uniq_refs, device)
                        inv_t = torch.from_numpy(inv_raw.astype(np.int64, copy=False)).to(device=device, non_blocking=True)
                        idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).to(device=device, non_blocking=True)
                        act_t = flat_combat_act_gpu.index_select(0, idx_t)
                        old_lp = flat_combat_pg_lp_gpu.index_select(0, idx_t).float()
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            uniq_pref = teacher.encode_prefix_varlen(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                            out = teacher.forward_combat_prior_varlen(uniq_pref, inv_t, obs_t, br_max_len=c_br_max)
                        lp_all = F.log_softmax(out["prior_logits"].float(), dim=-1)
                        new_lp = lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                        d = new_lp - old_lp
                        k3 = torch.expm1(d) - d
                        kl_c_sum += k3.to(torch.float64).sum()
                        cnt_c_sum += float(B_ck)
                else:
                    def _prep_ck(chunk: list[int]):
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        obs_np = _gather_flat_obs_np(flat_combat_obs, idx_arr)
                        pref_refs = flat_combat_pref[idx_arr]
                        uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                        pref_np = _gather_flat_obs_np(flat_pref_obs, uniq_refs)
                        p_map_max = None if all_compact_map else max(1, int(flat_pref_map_lens[uniq_refs].max()))
                        p_s_max = _static_s_max_len_np(pref_np, compact_map=all_compact_map)
                        c_br_max = _combat_br_max_len_np(obs_np)
                        return (
                            len(chunk), obs_np, pref_np, inv_raw.astype(np.int64, copy=False),
                            p_map_max, p_s_max, c_br_max,
                            flat_combat_act[idx_arr], flat_combat_pg_lp[idx_arr],
                        )
                    for chunk in ck_chunks:
                        B_ck, obs_np, pref_np, inv_np, p_map_max, p_s_max, c_br_max, act_np, old_lp_np = _prep_ck(chunk)
                        obs_t = _to_device_dict(obs_np, device)
                        pref_t = _to_device_dict(pref_np, device)
                        inv_t = torch.from_numpy(inv_np).to(device=device)
                        act_t = torch.from_numpy(act_np).to(device=device)
                        old_lp = torch.from_numpy(old_lp_np).to(device=device, dtype=torch.float32)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            uniq_pref = teacher.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                            row_pref = uniq_pref.gather(inv_t)
                            out = teacher.forward_combat_prior(row_pref, obs_t, br_max_len=c_br_max)
                        lp_all = F.log_softmax(out["prior_logits"].float(), dim=-1)
                        new_lp = lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                        d = new_lp - old_lp
                        k3 = torch.expm1(d) - d
                        kl_c_sum += k3.to(torch.float64).sum()
                        cnt_c_sum += float(B_ck)
        finally:
            if was_training:
                teacher.train()

        vec_kl = torch.stack([kl_u_sum, cnt_u_sum, kl_c_sum, cnt_c_sum])
        if world_size > 1:
            dist.all_reduce(vec_kl, op=dist.ReduceOp.SUM)
        g_kl_u = float(vec_kl[0].item())
        g_cnt_u = float(vec_kl[1].item())
        g_kl_c = float(vec_kl[2].item())
        g_cnt_c = float(vec_kl[3].item())
        tot_cnt = g_cnt_u + g_cnt_c
        if tot_cnt <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
        mean_kl = (g_kl_u + g_kl_c) / tot_cnt
        mean_u = g_kl_u / g_cnt_u if g_cnt_u > 0.0 else 0.0
        mean_c = g_kl_c / g_cnt_c if g_cnt_c > 0.0 else 0.0
        if not (math.isfinite(mean_kl) and math.isfinite(mean_u) and math.isfinite(mean_c)):
            raise RuntimeError(
                f"Non-finite end-of-epoch KL detected: total={mean_kl}, upper={mean_u}, combat={mean_c}"
            )
        return mean_kl, mean_u, mean_c, tot_cnt

    for ep_idx in range(epochs):
        epochs_ran += 1
        if group_by_prefix:
            group_splits = _build_slot_grouped_splits(
                flat_upper_s, flat_combat_s, flat_exit_s, combat_pref_arr, exit_pref_arr, n_groups, rng
            )
        else:
            perm = rng.permutation(total_rows)
            b_u = upper_n
            b_uc = upper_n + combat_n
            group_splits = []
            for grp in np.array_split(perm, n_groups):
                g_u = grp[grp < b_u].tolist()
                g_c = (grp[(grp >= b_u) & (grp < b_uc)] - b_u).tolist()
                g_e = (grp[grp >= b_uc] - b_uc).tolist()
                group_splits.append((g_u, g_c, g_e))

        # Separate exact global-mean denominators:
        #   vf_denom = global mean row count per rank (all rows: upper + combat + exit)
        #   pg_denom = global mean PG-eligible row count per rank (exact even for sparse groups: global_sum / world_size)
        #   kl_denom = global mean K>=2 decision row count per rank for reference-teacher KL anchoring
        local_vf_sizes = [float(len(gu) + len(gc) + len(ge)) for gu, gc, ge in group_splits]
        local_pg_sizes = [
            float(
                (int(flat_upper_pg_valid[np.asarray(gu, dtype=np.intp)].sum()) if gu else 0)
                + (int(flat_combat_pg_valid[np.asarray(gc, dtype=np.intp)].sum()) if gc else 0)
            )
            for gu, gc, _ge in group_splits
        ]
        local_kl_sizes = [
            float(
                (int((flat_upper_obs["n_legal"][np.asarray(gu, dtype=np.intp)] >= 2).sum()) if gu else 0)
                + (int((flat_combat_obs["n_legal"][np.asarray(gc, dtype=np.intp)] >= 2).sum()) if gc else 0)
            )
            for gu, gc, _ge in group_splits
        ]
        local_aux_sizes = [
            float(int(flat_combat_aux_valid[np.asarray(gc, dtype=np.intp)].sum()) if (use_combat_aux and gc) else 0)
            for _gu, gc, _ge in group_splits
        ]
        if world_size > 1:
            sz_t = torch.tensor(
                [local_vf_sizes, local_pg_sizes, local_kl_sizes, local_aux_sizes],
                dtype=torch.float64,
                device=device,
            )
            dist.all_reduce(sz_t, op=dist.ReduceOp.SUM)
            sz_cpu = sz_t.cpu().tolist()
            vf_denoms = [max(1.0, float(x)) / float(world_size) for x in sz_cpu[0]]
            pg_denoms = [max(1.0, float(x)) / float(world_size) for x in sz_cpu[1]]
            kl_denoms = [max(1.0, float(x)) / float(world_size) for x in sz_cpu[2]]
            aux_totals = [float(x) for x in sz_cpu[3]]
            aux_denoms = [max(1.0, float(x)) / float(world_size) for x in sz_cpu[3]]
        else:
            vf_denoms = [max(1.0, x) for x in local_vf_sizes]
            pg_denoms = [max(1.0, x) for x in local_pg_sizes]
            kl_denoms = [max(1.0, x) for x in local_kl_sizes]
            aux_totals = list(local_aux_sizes)
            aux_denoms = [max(1.0, x) for x in local_aux_sizes]

        for g_idx, (g_upper, g_combat, g_exit) in enumerate(group_splits):
            vf_denom = vf_denoms[g_idx]
            pg_denom = pg_denoms[g_idx]
            kl_denom = kl_denoms[g_idx]
            aux_total = aux_totals[g_idx]
            aux_denom = aux_denoms[g_idx]
            group_use_aux = use_combat_aux and (aux_total > 0.0)
            if len(g_upper) > 1:
                g_upper.sort(key=upper_seq_lens.__getitem__)
            if len(g_combat) > 1:
                g_combat.sort(key=combat_sort_key.__getitem__)
            if len(g_exit) > 1:
                g_exit.sort(key=exit_sort_key.__getitem__)

            if not skip_actor_step:
                opt_adam.zero_grad(set_to_none=True)
                if opt_muon is not None:
                    opt_muon.zero_grad(set_to_none=True)
            if decoupled:
                assert opt_critic_adam is not None
                opt_critic_adam.zero_grad(set_to_none=True)
                if opt_critic_muon is not None:
                    opt_critic_muon.zero_grad(set_to_none=True)

            # In decoupled mode, Actor skips K==1 / truncated rows and all exit_anchor rows!
            if not decoupled:
                g_upper_actor = g_upper
                g_combat_actor = g_combat
            elif skip_actor_step:
                g_upper_actor = []
                g_combat_actor = []
            else:
                g_upper_actor = [
                    i for i in g_upper
                    if flat_upper_pg_valid[i] or (use_ref_kl and flat_upper_obs["n_legal"][i] >= 2)
                ]
                g_combat_actor = [
                    i for i in g_combat
                    if flat_combat_pg_valid[i]
                    or (prior_distill_coef > 0.0 and flat_combat_searched[i])
                    or (use_ref_kl and flat_combat_obs["n_legal"][i] >= 2)
                ]

            # 1. Upper microbatches (Actor; plus shared Critic when not decoupled)
            t0 = time.perf_counter()
            if g_upper_actor:
                u_chunks = _chunk_upper_indices(
                    g_upper_actor, upper_seq_lens, micro_batch, respect_32g_caps=respect_32g_caps, varlen=use_varlen_caps
                )
                def _prep_upper(chunk: list[int]):
                    idx_arr = np.asarray(chunk, dtype=np.intp)
                    obs_np = _gather_flat_obs_np(flat_upper_obs, idx_arr)
                    u_map_max = None if all_compact_map else max(1, int(flat_upper_map_lens[idx_arr].max()))
                    u_s_max = _static_s_max_len_np(obs_np, compact_map=all_compact_map)
                    u_r_max = _resource_r_max_len_np(obs_np)
                    return (
                        len(chunk), u_map_max, u_s_max, u_r_max,
                        obs_np,
                        flat_upper_act[idx_arr], flat_upper_old_lp[idx_arr],
                        flat_upper_adv[idx_arr], flat_upper_ret[idx_arr],
                        flat_upper_ret_dist[idx_arr] if flat_upper_ret_dist is not None else None,
                        flat_upper_pg_valid[idx_arr].astype(np.float32, copy=False),
                    )
                for chunk in u_chunks:
                    if use_gpu_flat_obs:
                        assert flat_upper_act_gpu is not None and flat_upper_old_lp_gpu is not None
                        assert flat_upper_adv_gpu is not None and flat_upper_ret_gpu is not None and flat_upper_pg_valid_gpu is not None
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        B_u = len(chunk)
                        u_map_max = None if all_compact_map else max(1, int(flat_upper_map_lens[idx_arr].max()))
                        u_s_max = _static_s_max_len_idx(flat_upper_obs, idx_arr, compact_map=all_compact_map)
                        u_r_max = _resource_r_max_len_idx(flat_upper_obs, idx_arr)
                        obs_t = _gather_flat_obs_gpu(flat_upper_obs_gpu, flat_upper_obs, idx_arr, device)
                        idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).to(device=device, non_blocking=True)
                        act_t = flat_upper_act_gpu.index_select(0, idx_t)
                        old_lp = flat_upper_old_lp_gpu.index_select(0, idx_t)
                        adv_t = flat_upper_adv_gpu.index_select(0, idx_t)
                        ret_t = flat_upper_ret_gpu.index_select(0, idx_t)
                        ret_dist_t = flat_upper_ret_dist_gpu.index_select(0, idx_t) if flat_upper_ret_dist_gpu is not None else None
                        pg_mask = flat_upper_pg_valid_gpu.index_select(0, idx_t)
                    else:
                        B_u, u_map_max, u_s_max, u_r_max, obs_np, act_np, old_lp_np, adv_np, ret_np, ret_dist_np, pg_v_np = _prep_upper(chunk)
                        obs_t = _to_device_dict(obs_np, device)
                        act_t = torch.from_numpy(act_np).to(device=device)
                        old_lp = torch.from_numpy(old_lp_np).to(device=device)
                        adv_t = torch.from_numpy(adv_np).to(device=device)
                        ret_t = torch.from_numpy(ret_np).to(device=device)
                        ret_dist_t = torch.from_numpy(ret_dist_np).to(device=device) if ret_dist_np is not None else None
                        pg_mask = torch.from_numpy(pg_v_np).to(device=device)

                    ref_lp_u: torch.Tensor | None = None
                    if use_ref_kl:
                        assert ref_teacher is not None
                        ref_lp_u = _ref_upper_log_probs(ref_teacher, obs_t, map_max_len=u_map_max, use_bf16=use_bf16)

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if use_varlen:
                            out = teacher.forward_upper_varlen(obs_t, map_max_len=u_map_max, s_max_len=u_s_max, r_max_len=u_r_max)
                        else:
                            out = teacher.forward_upper(obs_t, map_max_len=u_map_max, s_max_len=u_s_max, r_max_len=u_r_max)
                    lmask = out["legal_mask"]
                    multi = (lmask.sum(dim=-1) >= 2).float()
                    lp_all = F.log_softmax(out["logits"].float(), dim=-1)
                    new_lp = lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                    ratio = (new_lp - old_lp).clamp(-20.0, 20.0).exp()
                    p_loss = -torch.minimum(ratio * adv_t, ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t) * pg_mask
                    ent_all = _masked_entropy(lp_all, lmask) * multi
                    gini_all = _masked_tsallis_q2_entropy(lp_all, lmask) * multi
                    gini_pg = gini_all * pg_mask
                    fl_loss = _universal_log_floor_loss(lp_all, lmask, weight=log_floor_weight) * pg_mask
                    # Scale the entire upper actor objective uniformly by upper_policy_weight so AdamW
                    # never sees a silently diluted ent_coef / log_floor_weight ratio on upper heads!
                    if eff_pg_weight > 0.0:
                        actor_loss = ((p_loss - ent_coef * gini_pg + fl_loss) * (eff_pg_weight * upper_policy_weight)).sum() / pg_denom
                    else:
                        actor_loss = lp_all.new_zeros(())
                    if ref_lp_u is not None:
                        kl_ref_u = _masked_forward_kl(ref_lp_u, lp_all, lmask) * multi
                        actor_loss = actor_loss + (kl_ref_u * (eff_ref_kl * upper_policy_weight)).sum() / kl_denom
                        with torch.no_grad():
                            m_gpu["kl_ref_u"] += kl_ref_u.sum()
                    total_u_loss = actor_loss
                    if not decoupled:
                        v_loss_raw = (
                            teacher.value_head.loss_probs(out["value_logits"], ret_dist_t)
                            if ret_dist_t is not None
                            else teacher.value_head.loss(out["value_logits"], ret_t)
                        )
                        v_loss = v_loss_raw * value_coef
                        total_u_loss = total_u_loss + v_loss.sum() / vf_denom
                    if total_u_loss.requires_grad:
                        total_u_loss.backward()

                    with torch.no_grad():
                        m_gpu["u_pg"] += (p_loss * (eff_pg_weight * upper_policy_weight)).sum()
                        if not decoupled:
                            m_gpu["u_vf"] += v_loss.sum()
                            m_gpu["cnt_u"] += float(B_u)
                        m_gpu["ent_u"] += ent_all.sum()
                        m_gpu["gini_u"] += gini_all.sum()
                        u_kl_sum = ((old_lp - new_lp) * pg_mask).sum()
                        u_clp_sum = (((ratio - 1.0).abs() > clip_eps).float() * pg_mask).sum()
                        u_pg_cnt = pg_mask.sum()
                        m_gpu["kl"] += u_kl_sum
                        m_gpu["clip"] += u_clp_sum
                        m_gpu["kl_u"] += u_kl_sum
                        m_gpu["clip_u"] += u_clp_sum
                        m_gpu["cnt_u_multi"] += multi.sum()
                        m_gpu["cnt_pg_multi"] += u_pg_cnt
                        m_gpu["cnt_u_pg"] += u_pg_cnt
            t_upper_s += time.perf_counter() - t0

            # 2. Combat microbatches (Actor; plus shared Critic when not decoupled)
            t0 = time.perf_counter()
            if g_combat_actor:
                c_chunks = _chunk_combat_indices(
                    g_combat_actor, combat_pref_arr, prefix_s_lens, micro_batch, combat_micro_batch,
                    respect_32g_caps=respect_32g_caps, combat_q_fields=combat_q_fields,
                    prefix_s_fields=prefix_s_fields, varlen=use_varlen_caps,
                )
                def _prep_combat(chunk: list[int]):
                    idx_arr = np.asarray(chunk, dtype=np.intp)
                    obs_np = _gather_flat_obs_np(flat_combat_obs, idx_arr)
                    pref_refs = flat_combat_pref[idx_arr]
                    uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                    pref_np = _gather_flat_obs_np(flat_pref_obs, uniq_refs)
                    p_map_max = None if all_compact_map else max(1, int(flat_pref_map_lens[uniq_refs].max()))
                    p_s_max = _static_s_max_len_np(pref_np, compact_map=all_compact_map)
                    c_br_max = _combat_br_max_len_np(obs_np)
                    srch_np = flat_combat_searched[idx_arr]
                    tp_np = None
                    if flat_combat_tprobs is not None and srch_np.any():
                        max_leg = obs_np["legal_action_id"].shape[1]
                        tp_np = flat_combat_tprobs[idx_arr, :max_leg]
                    return (
                        len(chunk), obs_np, pref_np, inv_raw.astype(np.int64, copy=False),
                        p_map_max, p_s_max, c_br_max,
                        flat_combat_act[idx_arr], flat_combat_pg_lp[idx_arr],
                        flat_combat_adv[idx_arr], flat_combat_ret[idx_arr],
                        flat_combat_ret_dist[idx_arr] if flat_combat_ret_dist is not None else None,
                        srch_np, flat_combat_pg_valid[idx_arr].astype(np.float32, copy=False), tp_np,
                        flat_combat_aux_won[idx_arr],
                        flat_combat_aux_hp[idx_arr],
                        flat_combat_aux_valid[idx_arr].astype(np.float32, copy=False),
                    )
                for chunk in c_chunks:
                    if use_gpu_flat_obs:
                        assert flat_combat_act_gpu is not None and flat_combat_pg_lp_gpu is not None
                        assert flat_combat_adv_gpu is not None and flat_combat_ret_gpu is not None
                        assert flat_combat_searched_gpu is not None and flat_combat_pg_valid_gpu is not None
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        B_c = len(chunk)
                        pref_refs = flat_combat_pref[idx_arr]
                        uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                        p_map_max = None if all_compact_map else max(1, int(flat_pref_map_lens[uniq_refs].max()))
                        p_s_max = _static_s_max_len_idx(flat_pref_obs, uniq_refs, compact_map=all_compact_map)
                        c_br_max = _combat_br_max_len_idx(flat_combat_obs, idx_arr)
                        obs_t = _gather_flat_obs_gpu(flat_combat_obs_gpu, flat_combat_obs, idx_arr, device)
                        pref_t = _gather_flat_obs_gpu(flat_pref_obs_gpu, flat_pref_obs, uniq_refs, device)
                        inv_t = torch.from_numpy(inv_raw.astype(np.int64, copy=False)).to(device=device, non_blocking=True)
                        idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).to(device=device, non_blocking=True)
                        act_t = flat_combat_act_gpu.index_select(0, idx_t)
                        old_lp = flat_combat_pg_lp_gpu.index_select(0, idx_t)
                        adv_t = flat_combat_adv_gpu.index_select(0, idx_t)
                        ret_t = flat_combat_ret_gpu.index_select(0, idx_t)
                        ret_dist_t = flat_combat_ret_dist_gpu.index_select(0, idx_t) if flat_combat_ret_dist_gpu is not None else None
                        searched_t = flat_combat_searched_gpu.index_select(0, idx_t)
                        pg_mask = flat_combat_pg_valid_gpu.index_select(0, idx_t)
                        tp_np = None
                        if flat_combat_tprobs_gpu is not None and flat_combat_searched[idx_arr].any():
                            max_leg = int(obs_t["legal_action_id"].shape[1])
                            tp_np = flat_combat_tprobs_gpu.index_select(0, idx_t)[:, :max_leg]
                        aux_won_t_pre = flat_combat_aux_won_gpu.index_select(0, idx_t) if (group_use_aux and flat_combat_aux_won_gpu is not None) else None
                        aux_hp_t_pre = flat_combat_aux_hp_gpu.index_select(0, idx_t) if (group_use_aux and flat_combat_aux_hp_gpu is not None) else None
                        aux_mask_t_pre = flat_combat_aux_valid_gpu.index_select(0, idx_t) if (group_use_aux and flat_combat_aux_valid_gpu is not None) else None
                    else:
                        (
                            B_c, obs_np, pref_np, inv_np, p_map_max, p_s_max, c_br_max, act_np, old_lp_np,
                            adv_np, ret_np, ret_dist_np, srch_np, pg_v_np, tp_np,
                            aux_won_np, aux_hp_np, aux_v_np,
                        ) = _prep_combat(chunk)
                        obs_t = _to_device_dict(obs_np, device)
                        pref_t = _to_device_dict(pref_np, device)
                        inv_t = torch.from_numpy(inv_np).to(device=device)
                        act_t = torch.from_numpy(act_np).to(device=device)
                        old_lp = torch.from_numpy(old_lp_np).to(device=device)
                        adv_t = torch.from_numpy(adv_np).to(device=device)
                        ret_t = torch.from_numpy(ret_np).to(device=device)
                        ret_dist_t = torch.from_numpy(ret_dist_np).to(device=device) if ret_dist_np is not None else None
                        searched_t = torch.from_numpy(srch_np).to(device=device)
                        pg_mask = torch.from_numpy(pg_v_np).to(device=device)
                        aux_won_t_pre = aux_hp_t_pre = aux_mask_t_pre = None

                    ref_lp_c: torch.Tensor | None = None
                    if use_ref_kl:
                        assert ref_teacher is not None
                        ref_lp_c = _ref_combat_log_probs(
                            ref_teacher, pref_t, inv_t, obs_t, map_max_len=p_map_max, use_bf16=use_bf16
                        )

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if use_varlen:
                            uniq_pref = teacher.encode_prefix_varlen(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                            out = teacher.forward_combat_prior_varlen(uniq_pref, inv_t, obs_t, return_combat_aux=group_use_aux, br_max_len=c_br_max)
                        else:
                            uniq_pref = teacher.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                            row_pref = uniq_pref.gather(inv_t)
                            out = teacher.forward_combat_prior(row_pref, obs_t, return_combat_aux=group_use_aux, br_max_len=c_br_max)

                    lmask = out["legal_mask"]
                    multi = (lmask.sum(dim=-1) >= 2).float()
                    lp_all = F.log_softmax(out["prior_logits"].float(), dim=-1)
                    ent_all = _masked_entropy(lp_all, lmask) * multi
                    gini_all = _masked_tsallis_q2_entropy(lp_all, lmask) * multi
                    gini_pg = gini_all * pg_mask
                    fl_loss = _universal_log_floor_loss(lp_all, lmask, weight=log_floor_weight) * pg_mask

                    # Fully on-device masked surrogate (zero .any() / nonzero() CUDA host syncs!)
                    new_lp = lp_all.gather(1, act_t.unsqueeze(-1)).squeeze(-1)
                    if is_ppo_on_searched:
                        p_raw, ratio = _bounded_is_ppo_loss(new_lp, old_lp, adv_t, clip_eps=clip_eps, is_ratio_cap=is_ratio_cap)
                    else:
                        ratio = (new_lp - old_lp).clamp(-20.0, 20.0).exp()
                        p_raw = -torch.minimum(
                            ratio * adv_t,
                            ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_t,
                        )
                    p_loss = p_raw * pg_mask
                    with torch.no_grad():
                        c_kl_sum = ((old_lp - new_lp) * pg_mask).sum()
                        c_clp_sum = (((ratio - 1.0).abs() > clip_eps).float() * pg_mask).sum()
                        c_pg_cnt = pg_mask.sum()
                        m_gpu["kl"] += c_kl_sum
                        m_gpu["clip"] += c_clp_sum
                        m_gpu["kl_c"] += c_kl_sum
                        m_gpu["clip_c"] += c_clp_sum
                        m_gpu["cnt_pg_multi"] += c_pg_cnt
                        m_gpu["cnt_c_pg"] += c_pg_cnt

                    dist_loss = lp_all.new_zeros(B_c)
                    if tp_np is not None and prior_distill_coef > 0.0:
                        tgt_p = (tp_np if isinstance(tp_np, torch.Tensor) else torch.from_numpy(tp_np)).to(device=device)
                        smask = lmask.float()
                        tgt_norm = tgt_p * smask
                        tgt_norm = tgt_norm / tgt_norm.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        safe_lp = torch.where(lmask, lp_all, torch.zeros_like(lp_all))
                        kl_s = (tgt_norm * (torch.log(tgt_norm.clamp_min(1e-8)) - safe_lp) * smask).sum(dim=-1)
                        srch_f = searched_t.float()
                        dist_loss = prior_distill_coef * kl_s * srch_f
                        with torch.no_grad():
                            m_gpu["c_kl"] += (kl_s * srch_f).sum()
                            m_gpu["cnt_c_dist"] += srch_f.sum()

                    if eff_pg_weight > 0.0:
                        actor_c_loss = (
                            ((p_loss - eff_combat_ent * gini_pg + fl_loss) * eff_pg_weight).sum() / pg_denom
                            + (dist_loss * eff_pg_weight).sum() / vf_denom
                        )
                    else:
                        actor_c_loss = lp_all.new_zeros(())
                    if ref_lp_c is not None:
                        kl_ref_c = _masked_forward_kl(ref_lp_c, lp_all, lmask) * multi
                        actor_c_loss = actor_c_loss + (kl_ref_c * eff_ref_kl).sum() / kl_denom
                        with torch.no_grad():
                            m_gpu["kl_ref_c"] += kl_ref_c.sum()
                    total_c_loss = actor_c_loss
                    if not decoupled:
                        v_loss_raw = (
                            teacher.value_head.loss_probs(out["value_logits"], ret_dist_t)
                            if ret_dist_t is not None
                            else teacher.value_head.loss(out["value_logits"], ret_t)
                        )
                        v_loss = v_loss_raw * eff_c_vcoef
                        if eff_c_vcoef > 0.0:
                            total_c_loss = total_c_loss + v_loss.sum() / vf_denom
                    aux_loss_t: torch.Tensor | None = None
                    aux_win_t: torch.Tensor | None = None
                    aux_hp_loss_t: torch.Tensor | None = None
                    aux_mask_t: torch.Tensor | None = None
                    if group_use_aux:
                        aux_out = out["combat_aux_out"].float()
                        aux_won_t = aux_won_t_pre if aux_won_t_pre is not None else torch.from_numpy(aux_won_np).to(device=device)
                        aux_hp_t = aux_hp_t_pre if aux_hp_t_pre is not None else torch.from_numpy(aux_hp_np).to(device=device)
                        aux_mask_t = aux_mask_t_pre if aux_mask_t_pre is not None else torch.from_numpy(aux_v_np).to(device=device)
                        aux_win_t = F.binary_cross_entropy_with_logits(aux_out[:, 0], aux_won_t, reduction="none") * aux_mask_t
                        aux_hp_loss_t = (aux_out[:, 1] - aux_hp_t).pow(2) * aux_mask_t
                        aux_loss_t = eff_caux_coef * (aux_win_t + eff_caux_hp_w * aux_hp_loss_t)
                        total_c_loss = total_c_loss + aux_loss_t.sum() / aux_denom
                    if total_c_loss.requires_grad:
                        total_c_loss.backward()

                    with torch.no_grad():
                        m_gpu["c_pg"] += (p_loss * eff_pg_weight).sum()
                        if not decoupled:
                            m_gpu["c_vf"] += v_loss.sum()
                            m_gpu["cnt_c"] += float(B_c)
                        if aux_loss_t is not None:
                            assert aux_win_t is not None and aux_hp_loss_t is not None and aux_mask_t is not None
                            m_gpu["c_aux"] += aux_loss_t.sum()
                            m_gpu["c_aux_win"] += aux_win_t.sum()
                            m_gpu["c_aux_hp"] += aux_hp_loss_t.sum()
                            m_gpu["cnt_c_aux"] += aux_mask_t.sum()
                        m_gpu["ent_c"] += ent_all.sum()
                        m_gpu["gini_c"] += gini_all.sum()
                        m_gpu["cnt_c_multi"] += multi.sum()
            t_combat_s += time.perf_counter() - t0

            # 2b. Decoupled Critic pass (Upper + Combat) after Actor activations are freed -> minimal peak VRAM!
            if decoupled:
                assert critic is not None
                t0 = time.perf_counter()
                if g_upper:
                    def _prep_c_upper(chunk: list[int]):
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        obs_np = _gather_flat_obs_np(flat_upper_obs, idx_arr)
                        u_map_max = None if all_compact_map else max(1, int(flat_upper_map_lens[idx_arr].max()))
                        return (
                            len(chunk), u_map_max, obs_np, flat_upper_ret[idx_arr],
                            flat_upper_ret_dist[idx_arr] if flat_upper_ret_dist is not None else None,
                        )

                    u_c_chunks = _chunk_upper_indices(
                        g_upper, upper_seq_lens, micro_batch, respect_32g_caps=respect_32g_caps, varlen=use_varlen_caps
                    )
                    for chunk in u_c_chunks:
                        if use_gpu_flat_obs:
                            assert flat_upper_ret_gpu is not None
                            idx_arr = np.asarray(chunk, dtype=np.intp)
                            B_cu = len(chunk)
                            u_map_max = None if all_compact_map else max(1, int(flat_upper_map_lens[idx_arr].max()))
                            obs_t = _gather_flat_obs_gpu(flat_upper_obs_gpu, flat_upper_obs, idx_arr, device)
                            idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).to(device=device, non_blocking=True)
                            ret_t = flat_upper_ret_gpu.index_select(0, idx_t)
                            ret_dist_t = flat_upper_ret_dist_gpu.index_select(0, idx_t) if flat_upper_ret_dist_gpu is not None else None
                        else:
                            B_cu, u_map_max, obs_np, ret_np, ret_dist_np = _prep_c_upper(chunk)
                            obs_t = _to_device_dict(obs_np, device)
                            ret_t = torch.from_numpy(ret_np).to(device=device)
                            ret_dist_t = torch.from_numpy(ret_dist_np).to(device=device) if ret_dist_np is not None else None
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            if use_varlen:
                                out_v = critic.forward_upper_varlen(obs_t, map_max_len=u_map_max)
                            else:
                                out_v = critic.forward_upper(obs_t, map_max_len=u_map_max)
                        v_loss_raw = (
                            critic.value_head.loss_probs(out_v["value_logits"], ret_dist_t)
                            if ret_dist_t is not None
                            else critic.value_head.loss(out_v["value_logits"], ret_t)
                        )
                        v_loss = v_loss_raw * value_coef
                        (v_loss.sum() / vf_denom).backward()
                        with torch.no_grad():
                            m_gpu["u_vf"] += v_loss.sum()
                            m_gpu["cnt_u"] += float(B_cu)
                t_upper_s += time.perf_counter() - t0

                t0 = time.perf_counter()
                if g_combat and eff_c_vcoef > 0.0:
                    def _prep_c_combat(chunk: list[int]):
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        obs_np = _gather_flat_obs_np(flat_combat_obs, idx_arr)
                        pref_refs = flat_combat_pref[idx_arr]
                        uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                        pref_np = _gather_flat_obs_np(flat_pref_obs, uniq_refs)
                        p_map_max = None if all_compact_map else max(1, int(flat_pref_map_lens[uniq_refs].max()))
                        return (
                            len(chunk), obs_np, pref_np, inv_raw.astype(np.int64, copy=False), p_map_max,
                            _static_s_max_len_np(pref_np, compact_map=all_compact_map),
                            _combat_br_max_len_np(obs_np),
                            flat_combat_ret[idx_arr],
                            flat_combat_ret_dist[idx_arr] if flat_combat_ret_dist is not None else None,
                        )

                    c_v_chunks = _chunk_combat_indices(
                        g_combat, combat_pref_arr, prefix_s_lens, micro_batch, combat_micro_batch,
                        respect_32g_caps=respect_32g_caps, combat_q_fields=combat_q_fields,
                        prefix_s_fields=prefix_s_fields, varlen=use_varlen_caps,
                    )
                    for chunk in c_v_chunks:
                        if use_gpu_flat_obs:
                            assert flat_combat_ret_gpu is not None
                            idx_arr = np.asarray(chunk, dtype=np.intp)
                            B_cc = len(chunk)
                            pref_refs = flat_combat_pref[idx_arr]
                            uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                            p_map_max = None if all_compact_map else max(1, int(flat_pref_map_lens[uniq_refs].max()))
                            p_s_max = _static_s_max_len_idx(flat_pref_obs, uniq_refs, compact_map=all_compact_map)
                            c_br_max = _combat_br_max_len_idx(flat_combat_obs, idx_arr)
                            obs_t = _gather_flat_obs_gpu(flat_combat_obs_gpu, flat_combat_obs, idx_arr, device)
                            pref_t = _gather_flat_obs_gpu(flat_pref_obs_gpu, flat_pref_obs, uniq_refs, device)
                            inv_t = torch.from_numpy(inv_raw.astype(np.int64, copy=False)).to(device=device, non_blocking=True)
                            idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).to(device=device, non_blocking=True)
                            ret_t = flat_combat_ret_gpu.index_select(0, idx_t)
                            ret_dist_t = flat_combat_ret_dist_gpu.index_select(0, idx_t) if flat_combat_ret_dist_gpu is not None else None
                        else:
                            B_cc, obs_np, pref_np, inv_np, p_map_max, p_s_max, c_br_max, ret_np, ret_dist_np = _prep_c_combat(chunk)
                            obs_t = _to_device_dict(obs_np, device)
                            pref_t = _to_device_dict(pref_np, device)
                            inv_t = torch.from_numpy(inv_np).to(device=device)
                            ret_t = torch.from_numpy(ret_np).to(device=device)
                            ret_dist_t = torch.from_numpy(ret_dist_np).to(device=device) if ret_dist_np is not None else None
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            if use_varlen:
                                uniq_pref = critic.encode_prefix_varlen(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                                out_v = critic.forward_combat_prior_varlen(uniq_pref, inv_t, obs_t, br_max_len=c_br_max)
                            else:
                                uniq_pref = critic.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                                row_pref = uniq_pref.gather(inv_t)
                                out_v = critic.forward_combat_prior(row_pref, obs_t, br_max_len=c_br_max)
                        v_loss_raw = (
                            critic.value_head.loss_probs(out_v["value_logits"], ret_dist_t)
                            if ret_dist_t is not None
                            else critic.value_head.loss(out_v["value_logits"], ret_t)
                        )
                        v_loss = v_loss_raw * eff_c_vcoef
                        (v_loss.sum() / vf_denom).backward()
                        with torch.no_grad():
                            m_gpu["c_vf"] += v_loss.sum()
                            m_gpu["cnt_c"] += float(B_cc)
                t_combat_s += time.perf_counter() - t0

            # 3. Exit Anchor microbatches (Critic only!)
            val_net = critic if decoupled else teacher
            assert val_net is not None
            t0 = time.perf_counter()
            if g_exit:
                def _prep_exit(chunk: list[int]):
                    idx_arr = np.asarray(chunk, dtype=np.intp)
                    obs_np = _gather_flat_obs_np(flat_exit_obs, idx_arr)
                    pref_refs = flat_exit_pref[idx_arr]
                    uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                    pref_np = _gather_flat_obs_np(flat_pref_obs, uniq_refs)
                    p_map_max = None if all_compact_map else max(1, int(flat_pref_map_lens[uniq_refs].max()))
                    p_s_max = _static_s_max_len_np(pref_np, compact_map=all_compact_map)
                    return (
                        len(chunk), obs_np, pref_np, inv_raw.astype(np.int64, copy=False),
                        p_map_max, p_s_max,
                        flat_exit_ret[idx_arr],
                        flat_exit_ret_dist[idx_arr] if flat_exit_ret_dist is not None else None,
                    )

                exit_chunks = _chunk_combat_indices(
                    g_exit, exit_pref_arr, prefix_s_lens, micro_batch, combat_micro_batch,
                    respect_32g_caps=respect_32g_caps, prefix_s_fields=prefix_s_fields, varlen=use_varlen_caps,
                )
                for chunk in exit_chunks:
                    if use_gpu_flat_obs:
                        assert flat_exit_ret_gpu is not None
                        idx_arr = np.asarray(chunk, dtype=np.intp)
                        B_e = len(chunk)
                        pref_refs = flat_exit_pref[idx_arr]
                        uniq_refs, inv_raw = np.unique(pref_refs, return_inverse=True)
                        p_map_max = None if all_compact_map else max(1, int(flat_pref_map_lens[uniq_refs].max()))
                        p_s_max = _static_s_max_len_idx(flat_pref_obs, uniq_refs, compact_map=all_compact_map)
                        obs_t = _gather_flat_obs_gpu(flat_exit_obs_gpu, flat_exit_obs, idx_arr, device)
                        pref_t = _gather_flat_obs_gpu(flat_pref_obs_gpu, flat_pref_obs, uniq_refs, device)
                        inv_t = torch.from_numpy(inv_raw.astype(np.int64, copy=False)).to(device=device, non_blocking=True)
                        idx_t = torch.from_numpy(np.asarray(idx_arr, dtype=np.int64)).to(device=device, non_blocking=True)
                        ret_t = flat_exit_ret_gpu.index_select(0, idx_t)
                        ret_dist_t = flat_exit_ret_dist_gpu.index_select(0, idx_t) if flat_exit_ret_dist_gpu is not None else None
                    else:
                        B_e, obs_np, pref_np, inv_np, p_map_max, p_s_max, ret_np, ret_dist_np = _prep_exit(chunk)
                        obs_t = _to_device_dict(obs_np, device)
                        pref_t = _to_device_dict(pref_np, device)
                        inv_t = torch.from_numpy(inv_np).to(device=device)
                        ret_t = torch.from_numpy(ret_np).to(device=device)
                        ret_dist_t = torch.from_numpy(ret_dist_np).to(device=device) if ret_dist_np is not None else None

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        if use_varlen:
                            uniq_pref = val_net.encode_prefix_varlen(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                            _, v_logits = val_net.forward_exit_varlen(uniq_pref, inv_t, obs_t, return_logits=True)
                        else:
                            uniq_pref = val_net.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                            row_pref = uniq_pref.gather(inv_t)
                            _, v_logits = val_net.forward_exit(row_pref, obs_t, return_logits=True)
                    vf_e_raw = (
                        val_net.value_head.loss_probs(v_logits, ret_dist_t)
                        if ret_dist_t is not None
                        else val_net.value_head.loss(v_logits, ret_t)
                    )
                    vf_e = vf_e_raw * value_coef
                    (vf_e.sum() / vf_denom).backward()

                    with torch.no_grad():
                        m_gpu["e_vf"] += vf_e.sum()
                        m_gpu["cnt_e"] += float(B_e)
            t_exit_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            if world_size > 1:
                sync_mods: list[nn.Module] = []
                if not skip_actor_step:
                    sync_mods.append(teacher)
                if decoupled:
                    assert critic is not None
                    sync_mods.append(critic)
                if sync_mods:
                    _sync_modules_grads(sync_mods, device, world_size)
            t_sync_s += time.perf_counter() - t0

            t0 = time.perf_counter()
            if not skip_actor_step:
                if teacher_muon_params:
                    gn_a = _partition_grad_l2(teacher_adam_params)
                    gn_m = _partition_grad_l2(teacher_muon_params)
                    gn_tot = torch.nn.utils.clip_grad_norm_(
                        teacher_adam_params + teacher_muon_params, clip_cap
                    ).detach().to(device=device, dtype=torch.float32)
                    hit = (gn_tot > clip_cap).float()
                else:
                    gn_a = torch.nn.utils.clip_grad_norm_(
                        teacher_adam_params or list(teacher.parameters()), clip_cap
                    ).detach().to(device=device, dtype=torch.float32)
                    gn_m = torch.zeros((), dtype=torch.float32, device=device)
                    gn_tot = gn_a
                    hit = (gn_a > clip_cap).float()
                grad_norms.append(gn_tot)
                adam_grad_norms.append(gn_a)
                muon_grad_norms.append(gn_m)
                grad_clip_hits.append(hit)
                opt_adam.step()
                if opt_muon is not None:
                    opt_muon.step()
                if teacher_ema is not None:
                    teacher_ema.update(teacher)
            if decoupled:
                assert critic is not None and opt_critic_adam is not None
                if critic_muon_params:
                    c_gn_tot = torch.nn.utils.clip_grad_norm_(
                        critic_adam_params + critic_muon_params, clip_cap
                    ).detach().to(device=device, dtype=torch.float32)
                    critic_grad_norms.append(c_gn_tot)
                else:
                    critic_grad_norms.append(torch.nn.utils.clip_grad_norm_(critic_adam_params or list(critic.parameters()), clip_cap).detach().to(device=device, dtype=torch.float32))
                opt_critic_adam.step()
                if opt_critic_muon is not None:
                    opt_critic_muon.step()
            t_opt_s += time.perf_counter() - t0
            n_steps += 1

        if (
            eff_target_kl > 0.0
            and eff_pg_weight > 0.0
            and not skip_actor_step
            and ep_idx + 1 < epochs
        ):
            # Exact DDP-global end-of-epoch KL over all eligible rows (zero sampling drift).
            ep_end_kl, ep_end_kl_u, ep_end_kl_c, ep_end_cnt = _measure_endpoint_kl(stride=1)
            if ep_end_cnt > 0.0 and ep_end_kl > 1.5 * eff_target_kl:
                kl_early_stop = 1.0
                break

    # Release GPU-resident flat obs tables immediately before returning to rollout/eval
    flat_pref_obs_gpu.clear()
    flat_upper_obs_gpu.clear()
    flat_combat_obs_gpu.clear()
    flat_exit_obs_gpu.clear()
    flat_upper_act_gpu = flat_upper_old_lp_gpu = flat_upper_adv_gpu = flat_upper_ret_gpu = flat_upper_ret_dist_gpu = flat_upper_pg_valid_gpu = None
    flat_combat_act_gpu = flat_combat_pg_lp_gpu = flat_combat_adv_gpu = flat_combat_ret_gpu = flat_combat_ret_dist_gpu = None
    flat_combat_searched_gpu = flat_combat_pg_valid_gpu = flat_combat_tprobs_gpu = None
    flat_combat_aux_won_gpu = flat_combat_aux_hp_gpu = flat_combat_aux_valid_gpu = None
    flat_exit_ret_gpu = flat_exit_ret_dist_gpu = None

    teacher.eval()
    if decoupled:
        assert critic is not None
        critic.eval()
    if device.type == "cuda":
        total_vram = int(torch.cuda.get_device_properties(device).total_memory)
        if total_vram > 0 and torch.cuda.memory_reserved(device) > int(0.72 * total_vram):
            torch.cuda.empty_cache()
    vec = torch.stack([m_gpu[k] for k in _mkeys])
    if world_size > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    vals = {k: float(vec[i].item()) for i, k in enumerate(_mkeys)}
    gn_stack = torch.stack(grad_norms).float() if grad_norms else None
    a_gn_stack = torch.stack(adam_grad_norms).float() if adam_grad_norms else None
    m_gn_stack = torch.stack(muon_grad_norms).float() if muon_grad_norms else None
    gn_mean = float(gn_stack.mean().item()) if gn_stack is not None else 0.0
    a_gn_mean = float(a_gn_stack.mean().item()) if a_gn_stack is not None else 0.0
    m_gn_mean = float(m_gn_stack.mean().item()) if m_gn_stack is not None else 0.0
    gn_max = float(gn_stack.max().item()) if gn_stack is not None else 0.0
    a_gn_max = float(a_gn_stack.max().item()) if a_gn_stack is not None else 0.0
    m_gn_max = float(m_gn_stack.max().item()) if m_gn_stack is not None else 0.0
    gclip_mean = float(torch.stack(grad_clip_hits).float().mean().item()) if grad_clip_hits else 0.0
    c_gn_mean = float(torch.stack(critic_grad_norms).float().mean().item()) if critic_grad_norms else 0.0
    if world_size > 1:
        gn_t = torch.tensor([gn_mean, a_gn_mean, m_gn_mean, gclip_mean, c_gn_mean], dtype=torch.float64, device=device)
        dist.all_reduce(gn_t, op=dist.ReduceOp.AVG)
        gn_mean = float(gn_t[0].item())
        a_gn_mean = float(gn_t[1].item())
        m_gn_mean = float(gn_t[2].item())
        gclip_mean = float(gn_t[3].item())
        c_gn_mean = float(gn_t[4].item())
        mx_t = torch.tensor([gn_max, a_gn_max, m_gn_max, u_adv_max, c_adv_max], dtype=torch.float64, device=device)
        dist.all_reduce(mx_t, op=dist.ReduceOp.MAX)
        gn_max = float(mx_t[0].item())
        a_gn_max = float(mx_t[1].item())
        m_gn_max = float(mx_t[2].item())
        u_adv_max = float(mx_t[3].item())
        c_adv_max = float(mx_t[4].item())

    return {
        "u_pg": vals["u_pg"] / max(vals["cnt_u_pg"], 1.0),
        "u_vf": vals["u_vf"] / max(vals["cnt_u"], 1.0),
        "c_pg": vals["c_pg"] / max(vals["cnt_c_pg"], 1.0),
        "c_vf": vals["c_vf"] / max(vals["cnt_c"], 1.0),
        "c_dist": vals["c_kl"] / max(vals["cnt_c_dist"], 1.0),
        "e_vf": vals["e_vf"] / max(vals["cnt_e"], 1.0),
        "c_aux": vals["c_aux"] / max(vals["cnt_c_aux"], 1.0),
        "c_aux_win": vals["c_aux_win"] / max(vals["cnt_c_aux"], 1.0),
        "c_aux_hp": vals["c_aux_hp"] / max(vals["cnt_c_aux"], 1.0),
        "c_aux_cov": vals["cnt_c_aux"] / max(vals["cnt_c"], 1.0),
        "ent_u": vals["ent_u"] / max(vals["cnt_u_multi"], 1.0),
        "ent_c": vals["ent_c"] / max(vals["cnt_c_multi"], 1.0),
        "gini_u": vals["gini_u"] / max(vals["cnt_u_multi"], 1.0),
        "gini_c": vals["gini_c"] / max(vals["cnt_c_multi"], 1.0),
        "approx_kl": vals["kl"] / max(vals["cnt_pg_multi"], 1.0),
        "clip_frac": vals["clip"] / max(vals["cnt_pg_multi"], 1.0),
        "kl_u": vals["kl_u"] / max(vals["cnt_u_pg"], 1.0),
        "kl_c": vals["kl_c"] / max(vals["cnt_c_pg"], 1.0),
        "clip_u": vals["clip_u"] / max(vals["cnt_u_pg"], 1.0),
        "clip_c": vals["clip_c"] / max(vals["cnt_c_pg"], 1.0),
        "kl_ref_u": vals["kl_ref_u"] / max(vals["cnt_u_multi"], 1.0),
        "kl_ref_c": vals["kl_ref_c"] / max(vals["cnt_c_multi"], 1.0),
        "u_adv_mean": float(u_mean),
        "u_adv_std": float(u_std),
        "u_adv_l1": float(u_l1),
        "u_adv_scale": float(u_scale),
        "c_adv_mean": float(c_mean),
        "c_adv_std": float(c_std),
        "c_adv_l1": float(c_l1),
        "c_adv_scale": float(c_scale),
        "u_vstd_mean": 0.0,
        "c_vstd_mean": 0.0,
        "u_vstd_med": 0.0,
        "c_vstd_med": 0.0,
        "u_vstd_mig_ratio": 1.0,
        "c_vstd_mig_ratio": 1.0,
        "epochs_ran": float(epochs_ran),
        "kl_early_stop": float(kl_early_stop),
        "ep_end_kl": float(ep_end_kl),
        "ep_end_kl_u": float(ep_end_kl_u),
        "ep_end_kl_c": float(ep_end_kl_c),
        "grad_norm": gn_mean,
        "adam_grad_norm": a_gn_mean,
        "muon_grad_norm": m_gn_mean,
        "max_grad_norm_step": gn_max,
        "max_adam_grad_norm_step": a_gn_max,
        "max_muon_grad_norm_step": m_gn_max,
        "max_u_adv_norm": u_adv_max,
        "max_c_adv_norm": c_adv_max,
        "grad_clip_frac": gclip_mean,
        "critic_grad_norm": c_gn_mean,
        "n_steps": float(n_steps),
        "flat_s": t_flat_s,
        "upper_s": t_upper_s,
        "combat_s": t_combat_s,
        "exit_s": t_exit_s,
        "sync_s": t_sync_s,
        "opt_s": t_opt_s,
    }


@torch.no_grad()
def evaluate_stage2_whole_game(
    teacher: TeacherV2,
    ctrl: WaveWMTController,
    *,
    games: int,
    slots: int,
    seed: int,
    w_max: int,
    k_wave: int,
    eta: float,
    device: torch.device,
    use_bf16: bool,
    num_threads: int = 16,
    rank: int = 0,
    world_size: int = 1,
    return_episodes: bool = False,
    reward_settings: RewardSettings | None = None,
) -> dict[str, Any]:
    """Strict vanilla A20 whole-game evaluation (heavenly_punishment=False), sharded cleanly across DDP ranks."""
    t0 = time.perf_counter()
    teacher.eval()
    ctrl.eval()

    base_g = int(games) // world_size
    rem_g = int(games) % world_size
    local_games = base_g + (1 if rank < rem_g else 0)
    local_seed = int(seed) + rank * base_g + min(rank, rem_g)

    done_records: list[dict[str, Any]] = []
    stats = {
        "multi_roots": 0, "zero_search_roots": 0, "searched_roots": 0,
        "total_waves": 0, "total_sim_nodes": 0, "total_worlds": 0,
        "commit_flips_on_searched": 0,
    }
    if local_games > 0:
        eval_rs = reward_settings if reward_settings is not None else RewardSettings()
        rcfg = build_native_reward_config(eval_rs, heavenly_punishment=False)

        local_slots = min(int(slots), local_games)
        env = _make_vec_env(local_slots, ascension=20, base_seed=local_seed, num_threads=num_threads, reward_config=rcfg, character="ironclad")
        for i in range(local_slots):
            env.reset_slot(i, int(local_seed + i))
        pool = C.CombatSearchPool(local_slots, max_nodes=max(4, 1 + w_max * k_wave + 2), max_worlds=6, max_forced_chain=8) if w_max > 0 else None
        pbank = TeacherPrefixBank(local_slots, device)

        next_seed = local_seed + local_slots
        active_mask = np.ones(local_slots, dtype=bool)
        nonce_counter = [987654321 + rank * 1000003]

        while len(done_records) < local_games:
            phases, versions, _, _, _ = env.get_phases_and_versions()
            actions = np.full(local_slots, -1, dtype=np.int32)
            actions[active_mask & (phases == C.PHASE_EXIT_ANCHOR)] = 0

            u_slots = np.nonzero((phases == C.PHASE_UPPER) & active_mask)[0].astype(np.int32)
            c_slots = np.nonzero((phases == C.PHASE_COMBAT) & active_mask)[0].astype(np.int32)

            if len(u_slots) > 0:
                uo = env.encode_upper_batch(u_slots)
                u_map_max = _map_max_len_np(uo)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    uc = teacher.forward_upper(_to_device_dict(uo, device), map_max_len=u_map_max)["logits"].float().argmax(dim=-1).cpu().numpy()
                for k, sid in enumerate(u_slots):
                    actions[sid] = int(uo["legal_action_id"][k, int(uc[k])])

            if len(c_slots) > 0:
                pbank.sync_slots(env, teacher, c_slots, versions, use_bf16, store_cpu=False)
                cres = run_stage2_combat_batch(
                    env, pool, pbank, teacher, ctrl, c_slots,
                    w_max=w_max, k_wave=k_wave, eta=eta,
                    nonce_counter=nonce_counter, device=device, use_bf16=use_bf16,
                    deterministic=True, record_traces=False, eval_stats=stats,
                )
                actions[c_slots] = cres["chosen_action_ids"]

            _, dones, truncs, _, _ = env.step_all(actions, False)
            finished_slots = np.nonzero(((dones != 0) | (truncs != 0)) & active_mask)[0]
            if len(finished_slots) > 0:
                done_records.extend(env.drain_completed())
                for sid in finished_slots:
                    if next_seed < local_seed + local_games:
                        env.reset_slot(int(sid), int(next_seed))
                        next_seed += 1
                    else:
                        active_mask[sid] = False

        done_records = done_records[:local_games]

    local_floors = [float(e["end_floor"]) for e in done_records]
    local_vec = torch.tensor(
        [
            float(len(done_records)),
            float(sum(e["heart_win"] for e in done_records)),
            float(sum(e["act3_clear"] for e in done_records)),
            float(sum(1 for e in done_records if e["end_act"] >= 3)),
            float(sum(1 for e in done_records if e["end_act"] >= 2)),
            float(sum(local_floors)),
            float(sum(float(e["total_reward"]) for e in done_records)),
            float(stats["multi_roots"]),
            float(stats["zero_search_roots"]),
            float(stats["searched_roots"]),
            float(stats["total_sim_nodes"]),
            float(stats["total_worlds"]),
            float(stats["commit_flips_on_searched"]),
        ],
        dtype=torch.float64,
        device=device,
    )
    if world_size > 1:
        dist.all_reduce(local_vec, op=dist.ReduceOp.SUM)
        gathered_floors: list[list[float]] = [None] * world_size  # type: ignore[list-item]
        dist.all_gather_object(gathered_floors, local_floors)
        all_floors = [f for sub in gathered_floors for f in sub]
    else:
        all_floors = local_floors

    g_n = max(int(local_vec[0].item()), 1)
    mr = max(float(local_vec[7].item()), 1.0)
    sr = max(float(local_vec[9].item()), 1.0)
    res: dict[str, Any] = {
        "games": int(local_vec[0].item()),
        "heart_wins": int(local_vec[1].item()),
        "act3_clears": int(local_vec[2].item()),
        "act2_clears": int(local_vec[3].item()),
        "act1_clears": int(local_vec[4].item()),
        "avg_floor": float(local_vec[5].item()) / g_n,
        "floor_p50": float(np.median(np.array(all_floors, dtype=np.float32))) if all_floors else 0.0,
        "avg_reward": float(local_vec[6].item()) / g_n,
        "avg_nodes": float(local_vec[10].item()) / mr if w_max > 0 else 0.0,
        "avg_worlds": float(local_vec[11].item()) / mr if w_max > 0 else 0.0,
        "pct_zero": (100.0 * float(local_vec[8].item()) / mr) if w_max > 0 else 100.0,
        "flip_pct": (100.0 * float(local_vec[12].item()) / sr) if w_max > 0 else 0.0,
        "wall_s": time.perf_counter() - t0,
    }
    if return_episodes:
        local_eps = [
            {
                "seed": int(e["seed"]),
                "end_floor": int(e["end_floor"]),
                "end_act": int(e["end_act"]),
                "act1_clear": int(e["end_act"] >= 2),
                "act2_clear": int(e["end_act"] >= 3),
                "act3_clear": int(e["act3_clear"]),
                "heart_win": int(e["heart_win"]),
                "total_reward": float(e["total_reward"]),
            }
            for e in done_records
        ]
        if world_size > 1:
            gathered_eps: list[list[dict[str, Any]]] = [None] * world_size  # type: ignore[list-item]
            dist.all_gather_object(gathered_eps, local_eps)
            all_eps = [ep for sub in gathered_eps for ep in sub]
        else:
            all_eps = local_eps
        all_eps.sort(key=lambda x: x["seed"])
        res["episodes"] = all_eps
    return res


def compute_whole_game_gae(
    rew_buf: np.ndarray,
    val_buf: np.ndarray,
    v_next: np.ndarray,
    term_buf: np.ndarray,
    trunc_buf: np.ndarray,
    gae_lam: float = 0.985,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute untouched whole-game GAE (gamma=1, lambda=0.985) with neutral truncation breaks."""
    H, B = rew_buf.shape
    g_real_buf = np.zeros((H, B), dtype=np.float32)
    adv_buf = np.zeros((H, B), dtype=np.float32)
    last_gae = np.zeros(B, dtype=np.float32)
    for t in range(H - 1, -1, -1):
        term = term_buf[t]
        trunc = trunc_buf[t]
        not_done = (~(term | trunc)).astype(np.float32)
        nv_t = v_next if t == H - 1 else val_buf[t + 1]
        delta = np.where(trunc, 0.0, rew_buf[t] + not_done * nv_t - val_buf[t]).astype(np.float32)
        last_gae = np.where(trunc, 0.0, delta + gae_lam * not_done * last_gae).astype(np.float32)
        adv_buf[t] = last_gae
        g_real_buf[t] = np.where(trunc, val_buf[t], last_gae + val_buf[t]).astype(np.float32)
    return g_real_buf, adv_buf


def compute_dual_clock_gae(
    phases_buf: np.ndarray,
    rew_buf: np.ndarray,
    val_buf: np.ndarray,
    v_next: np.ndarray,
    term_buf: np.ndarray,
    trunc_buf: np.ndarray,
    *,
    combat_lambda: float = 0.95,
    combat_value_lambda: float | None = None,
    outer_lambda: float = 0.95,
    outer_value_lambda: float | None = 0.985,
    upper_multi_buf: np.ndarray | None = None,
    skip_trivial_upper_lambda: bool = True,
    combat_multi_buf: np.ndarray | None = None,
    skip_trivial_combat_lambda: bool = True,
    next_phases: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute untouched whole-game Dual-Clock GAE (gamma=1.0), matching sts2.v2.ppo.

    - Combat micro-clock (`combat_lambda` for actor, `combat_value_lambda` for critic) runs inside
      each fight, cutting cleanly on exit into upper or next fight while treating `PHASE_EXIT_ANCHOR`
      and optional K==1 forced combat clicks as transparent.
    - Upper/Exit macro-clock (`outer_lambda` for actor, `outer_value_lambda` for critic) treats
      intervening combat actions, exit anchors, and optional K==1 upper clicks as transparent so
      Act 2-4 returns propagate cleanly back to Act 1-3 upper decisions without combat-length decay.
    - Truncations (`trunc_buf == True`) are strictly neutral (`adv=0, ret=val`) across resets.
    """
    H, B = rew_buf.shape
    targets = np.zeros((H, B), dtype=np.float32)
    advantages = np.zeros((H, B), dtype=np.float32)
    cv_lam = combat_lambda if combat_value_lambda is None else float(combat_value_lambda)
    ov_lam = outer_lambda if outer_value_lambda is None else float(outer_value_lambda)
    use_multi_clock = bool(skip_trivial_upper_lambda and upper_multi_buf is not None)
    use_multi_combat = bool(skip_trivial_combat_lambda and combat_multi_buf is not None)

    next_val = v_next.astype(np.float64, copy=True)
    next_ph = (
        next_phases.astype(np.int8, copy=True)
        if next_phases is not None
        else np.full(B, C.PHASE_UPPER, dtype=np.int8)
    )
    micro_v_tail = next_val.copy()
    micro_a_tail = next_val.copy()
    macro_v_tail = next_val.copy()
    macro_a_tail = next_val.copy()

    for t in range(H - 1, -1, -1):
        ph = phases_buf[t]
        rew = rew_buf[t].astype(np.float64)
        val = val_buf[t].astype(np.float64)
        done = term_buf[t].astype(bool)
        trunc = trunc_buf[t].astype(bool)

        is_combat = ph == C.PHASE_COMBAT
        is_exit = ph == C.PHASE_EXIT_ANCHOR
        is_upper = ph == C.PHASE_UPPER
        step_macro = (is_upper & upper_multi_buf[t].astype(bool)) if use_multi_clock else is_upper
        step_micro = (is_combat & combat_multi_buf[t].astype(bool)) if use_multi_combat else is_combat

        next_is_combat = next_ph == C.PHASE_COMBAT
        cut = (is_exit & (next_ph == C.PHASE_UPPER)) | (next_is_combat & ~is_combat)
        next_micro_v = np.where(done, 0.0, np.where(cut, next_val, micro_v_tail))
        micro_v_ret = np.where(trunc, val, rew + next_micro_v)
        next_micro_a = np.where(done, 0.0, np.where(cut, next_val, micro_a_tail))
        micro_a_ret = np.where(trunc, val, rew + next_micro_a)

        next_macro_v = np.where(done, 0.0, macro_v_tail)
        macro_v_ret = np.where(trunc, val, rew + next_macro_v)
        next_macro_a = np.where(done, 0.0, macro_a_tail)
        macro_a_ret = np.where(trunc, val, rew + next_macro_a)

        tgt = np.where(is_combat, micro_v_ret, macro_v_ret)
        adv_ret = np.where(is_combat, micro_a_ret, macro_a_ret)
        targets[t] = tgt.astype(np.float32)
        advantages[t] = np.where(is_exit | trunc, 0.0, adv_ret - val).astype(np.float32)

        if cv_lam >= 1.0 - 1e-7:
            new_micro_v = micro_v_ret
        else:
            new_micro_v = np.where(step_micro, val + cv_lam * (micro_v_ret - val), micro_v_ret)
        micro_v_tail = np.where(trunc, val, new_micro_v)

        if combat_lambda >= 1.0 - 1e-7:
            new_micro_a = micro_a_ret
        else:
            new_micro_a = np.where(step_micro, val + combat_lambda * (micro_a_ret - val), micro_a_ret)
        micro_a_tail = np.where(trunc, val, new_micro_a)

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


def _find_eval_train_seed_overlap(
    train_seed: int,
    eval_seed: int,
    eval_games: int,
    num_envs: int,
    world_size: int,
    max_episodes_per_slot: int = 100000,
) -> tuple[int, int, int] | None:
    """Return `(rank, slot, overlap_count)` if frozen eval seeds `[eval_seed, eval_seed + eval_games)`
    overlap any training rank/slot seed stream (`VecStsEnv`: `base_seed + slot * 1000003 + 1 + ep`)."""
    e_lo = int(eval_seed)
    e_hi = e_lo + max(0, int(eval_games))
    if e_hi <= e_lo:
        return None
    for rk in range(max(1, int(world_size))):
        base_seed = int(train_seed) + rk * 1000000007
        for slot in range(max(1, int(num_envs))):
            t_lo = base_seed + slot * 1000003 + 1
            t_hi = t_lo + max(1, int(max_episodes_per_slot))
            ov = min(e_hi, t_hi) - max(e_lo, t_lo)
            if ov > 0:
                return (rk, slot, int(ov))
    return None


@torch.no_grad()
def _sample_stratified_from_probs(
    probs: torch.Tensor,
    centers: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """Inverse-CDF sample particles from categorical distribution `probs` [B, M]
    at quantile coordinates `u` [B, K] in [0, 1), returning values on `centers` [M]."""
    cdf = torch.cumsum(probs, dim=-1)
    cdf[..., -1] = 1.0
    idx = torch.searchsorted(cdf, u, right=True).clamp_(0, centers.numel() - 1)
    return centers[idx]


@torch.no_grad()
def _project_linear_particles_to_bins(
    particles: torch.Tensor,
    centers: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Mean-preserving piecewise-linear (C51 / two-hot) projection of continuous
    particles `[B, K]` with per-row scalar weight `weights` `[B]` onto `centers` `[M]`."""
    B, K = particles.shape
    M = centers.numel()
    out = torch.zeros((B, M), dtype=torch.float64, device=particles.device)
    if M == 1:
        out[:, 0] = weights
        return out
    z = particles.clamp(centers[0], centers[-1])
    hi = torch.searchsorted(centers, z, right=True).clamp_(1, M - 1)
    lo = hi - 1
    c_lo = centers[lo]
    c_hi = centers[hi]
    denom = (c_hi - c_lo).clamp_min(1e-12)
    alpha = ((z - c_lo) / denom).clamp_(0.0, 1.0)
    w_per = (weights / float(K)).unsqueeze(-1)
    out.scatter_add_(1, lo, w_per * (1.0 - alpha))
    out.scatter_add_(1, hi, w_per * alpha)
    return out


@torch.no_grad()
def compute_dual_clock_gmac_sr_targets(
    phases_buf: np.ndarray,
    rew_buf: np.ndarray,
    val_probs_buf: np.ndarray | torch.Tensor,
    p_next: np.ndarray | torch.Tensor,
    term_buf: np.ndarray,
    trunc_buf: np.ndarray,
    value_head: HLGaussHead,
    *,
    combat_lambda: float = 0.95,
    combat_value_lambda: float | None = None,
    outer_lambda: float = 0.95,
    outer_value_lambda: float | None = 0.985,
    upper_multi_buf: np.ndarray | None = None,
    skip_trivial_upper_lambda: bool = True,
    combat_multi_buf: np.ndarray | None = None,
    skip_trivial_combat_lambda: bool = True,
    next_phases: np.ndarray | None = None,
    dual_clock: bool = True,
    n_particles: int = 64,
    rng_seed: int = 2026,
    device: torch.device | None = None,
    return_tensor: bool = False,
) -> np.ndarray | torch.Tensor:
    """Paper-native GMAC SR(lambda) (Nam et al., ICML 2021 §4.1) distributional lambda-return
    targets adapted to untouched whole-game Dual-Clock (gamma=1.0) without shift dispersion.

    Key properties:
    - Carries `K = n_particles` continuous FP64 bootstrap particles (`z += rew`) plus an exact
      continuous FP64 terminal branch `(tw, tR)` (`tR += rew`), eliminating repeated bin-shift
      broadening even under tiny `floor_reward = 0.0001` steps.
    - Uses exact count-stratified & quantile-stratified particle replacement with conditional
      rate `p_rep = (1 - lam) / (1 - lam * ret_tw)` so marginal mixture weights match
      `(1 - lam) * p_curr + lam * return_dist` with minimal variance and zero bias.
    - Projects the exact terminal return `tR` once via `value_head.target_probs` (preserving
      HL-Gauss ordinal smoothing on Dirac terminal outcomes) and bootstrap particles once via
      mean-preserving piecewise-linear projection onto `value_head.centers`.
    - Matches `compute_dual_clock_gae` phase/clock/cut/done/trunc semantics exactly while
      preserving multimodal (e.g. death vs Heart-win) return distributions.
    - Uses batched-horizon PRNG sampling (statistically identical i.i.d. uniform draws and exact
      FP64 recurrence, deterministic per `rng_seed`, differing only in generator draw order from
      per-step eager sampling).
    """
    H, B = rew_buf.shape
    M = int(value_head.n_bins)
    K = int(n_particles)
    if K < 1:
        raise ValueError(f"n_particles must be >= 1, got {n_particles}")
    if tuple(val_probs_buf.shape) != (H, B, M):
        raise ValueError(f"val_probs_buf shape {tuple(val_probs_buf.shape)} != expected {(H, B, M)}")
    if tuple(p_next.shape) != (B, M):
        raise ValueError(f"p_next shape {tuple(p_next.shape)} != expected {(B, M)}")
    dev = device if device is not None else value_head.centers.device
    if H == 0 or B == 0:
        return (
            torch.zeros((H, B, M), dtype=torch.float32, device=dev)
            if return_tensor
            else np.zeros((H, B, M), dtype=np.float32)
        )

    cv_lam = float(combat_lambda if combat_value_lambda is None else combat_value_lambda)
    ov_lam = float(outer_lambda if outer_value_lambda is None else outer_value_lambda)
    use_multi_clock = bool(dual_clock and skip_trivial_upper_lambda and upper_multi_buf is not None)
    use_multi_combat = bool(dual_clock and skip_trivial_combat_lambda and combat_multi_buf is not None)

    centers_64 = value_head.centers.to(device=dev, dtype=torch.float64)
    gen = torch.Generator(device=dev)
    gen.manual_seed(int(rng_seed) & 0xFFFFFFFFFFFFFFFF)

    def _validate_and_norm_probs(arr: np.ndarray | torch.Tensor, name: str) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            t_raw = arr.to(device=dev, dtype=torch.float32)
        else:
            t_raw = torch.from_numpy(np.asarray(arr, dtype=np.float32)).to(device=dev)
        row_sums = t_raw.sum(dim=-1, dtype=torch.float64)
        bad = (~torch.isfinite(t_raw)).any() | (t_raw < 0.0).any() | (row_sums < 0.95).any() | (row_sums > 1.05).any()
        if bool(bad.item()):
            if not bool(torch.isfinite(t_raw).all().item()):
                raise ValueError(f"{name} contains non-finite values")
            if bool((t_raw < 0.0).any().item()):
                raise ValueError(f"{name} contains negative probabilities (min={float(t_raw.min().item()):.3e})")
            raise ValueError(
                f"{name} contains unwritten or unnormalized probability rows "
                f"(sum range=[{float(row_sums.min().item()):.4f}, {float(row_sums.max().item()):.4f}])"
            )
        return t_raw

    val_probs_t = _validate_and_norm_probs(val_probs_buf, "val_probs_buf")
    p_next_raw = _validate_and_norm_probs(p_next, "p_next")
    if M == 1:
        return (
            torch.ones((H, B, 1), dtype=torch.float32, device=dev)
            if return_tensor
            else np.ones((H, B, 1), dtype=np.float32)
        )

    def _norm_probs_64(p_raw: torch.Tensor) -> torch.Tensor:
        p = p_raw.to(dtype=torch.float64)
        return p / p.sum(dim=-1, keepdim=True)

    # Phase 1: exact FP64 scalar pass for terminal branch (tw, tR) and stratified replacement
    # counts n_rep[H, B] — independent of particle values z, executes in <1 ms on CPU.
    phases_np = np.asarray(phases_buf, dtype=np.int8)
    rew_np = np.asarray(rew_buf, dtype=np.float64)
    done_np = np.asarray(term_buf, dtype=np.bool_)
    trunc_np = np.asarray(trunc_buf, dtype=np.bool_)
    next_ph_end_np = (
        np.asarray(next_phases, dtype=np.int8)
        if next_phases is not None
        else np.full((B,), int(C.PHASE_UPPER), dtype=np.int8)
    )
    need_mi_sr = bool(dual_clock and cv_lam < 1.0 - 1e-7)
    need_ma_sr = bool(ov_lam < 1.0 - 1e-7)
    u_cnt_mi_np = (
        torch.rand((H, B), generator=gen, device=dev, dtype=torch.float64).cpu().numpy()
        if need_mi_sr
        else None
    )
    u_cnt_ma_np = (
        torch.rand((H, B), generator=gen, device=dev, dtype=torch.float64).cpu().numpy()
        if need_ma_sr
        else None
    )

    if dual_clock:
        is_combat_np = phases_np == int(C.PHASE_COMBAT)
        is_exit_np = phases_np == int(C.PHASE_EXIT_ANCHOR)
        is_upper_np = phases_np == int(C.PHASE_UPPER)
        step_macro_np = (
            (is_upper_np & np.asarray(upper_multi_buf, dtype=np.bool_))
            if use_multi_clock
            else is_upper_np
        )
        step_micro_np = (
            (is_combat_np & np.asarray(combat_multi_buf, dtype=np.bool_))
            if use_multi_combat
            else is_combat_np
        )
        next_ph_all_np = np.empty_like(phases_np)
        if H > 1:
            next_ph_all_np[:-1] = phases_np[1:]
        next_ph_all_np[-1] = next_ph_end_np
        cut_np = (is_exit_np & (next_ph_all_np == int(C.PHASE_UPPER))) | (
            (next_ph_all_np == int(C.PHASE_COMBAT)) & (~is_combat_np)
        )
    else:
        is_combat_np = None
        cut_np = None
        step_micro_np = None
        step_macro_np = np.ones((H, B), dtype=np.bool_)

    tgt_tw_all = np.empty((H, B), dtype=np.float64)
    tgt_tR_all = np.empty((H, B), dtype=np.float64)
    n_rep_mi_all = np.zeros((H, B), dtype=np.int64) if need_mi_sr else None
    n_rep_ma_all = np.zeros((H, B), dtype=np.int64) if need_ma_sr else None

    micro_tw_np = np.zeros((B,), dtype=np.float64)
    micro_tR_np = np.zeros((B,), dtype=np.float64)
    macro_tw_np = np.zeros((B,), dtype=np.float64)
    macro_tR_np = np.zeros((B,), dtype=np.float64)

    for t in range(H - 1, -1, -1):
        rew_t_np = rew_np[t]
        done_t_np = done_np[t]
        trunc_t_np = trunc_np[t]
        macro_ret_tw = np.where(trunc_t_np, 0.0, np.where(done_t_np, 1.0, macro_tw_np))
        macro_ret_tR = np.where(
            trunc_t_np,
            0.0,
            np.where(done_t_np, rew_t_np, np.where(macro_tw_np > 0.0, macro_tR_np + rew_t_np, 0.0)),
        )
        if dual_clock:
            assert is_combat_np is not None and cut_np is not None and step_micro_np is not None
            cut_t_np = cut_np[t]
            is_c_t = is_combat_np[t]
            micro_ret_tw = np.where(trunc_t_np, 0.0, np.where(done_t_np, 1.0, np.where(cut_t_np, 0.0, micro_tw_np)))
            micro_ret_tR = np.where(
                trunc_t_np,
                0.0,
                np.where(
                    done_t_np,
                    rew_t_np,
                    np.where(cut_t_np, 0.0, np.where(micro_tw_np > 0.0, micro_tR_np + rew_t_np, 0.0)),
                ),
            )
            tgt_tw_all[t] = np.where(is_c_t, micro_ret_tw, macro_ret_tw)
            tgt_tR_all[t] = np.where(is_c_t, micro_ret_tR, macro_ret_tR)

            if need_mi_sr:
                assert n_rep_mi_all is not None and u_cnt_mi_np is not None
                lam_mi = np.where(step_micro_np[t], cv_lam, 1.0)
                new_mi_tw = lam_mi * micro_ret_tw
                new_mi_tR = np.where(new_mi_tw > 0.0, micro_ret_tR, 0.0)
                denom_mi = np.maximum(1.0 - new_mi_tw, 1e-12)
                p_rep_mi = np.clip(np.where(new_mi_tw >= 1.0 - 1e-12, 0.0, (1.0 - lam_mi) / denom_mi), 0.0, 1.0)
                kf_mi = p_rep_mi * float(K)
                nb_mi = np.floor(kf_mi).astype(np.int64)
                n_rep_mi_all[t] = np.clip(nb_mi + (u_cnt_mi_np[t] < (kf_mi - nb_mi)).astype(np.int64), 0, K)
            else:
                new_mi_tw = micro_ret_tw
                new_mi_tR = np.where(new_mi_tw > 0.0, micro_ret_tR, 0.0)
            micro_tw_np = np.where(trunc_t_np, 0.0, new_mi_tw)
            micro_tR_np = np.where(trunc_t_np, 0.0, new_mi_tR)
        else:
            tgt_tw_all[t] = macro_ret_tw
            tgt_tR_all[t] = macro_ret_tR

        if need_ma_sr:
            assert n_rep_ma_all is not None and u_cnt_ma_np is not None
            lam_ma = np.where(step_macro_np[t], ov_lam, 1.0)
            new_ma_tw = lam_ma * macro_ret_tw
            new_ma_tR = np.where(new_ma_tw > 0.0, macro_ret_tR, 0.0)
            denom_ma = np.maximum(1.0 - new_ma_tw, 1e-12)
            p_rep_ma = np.clip(np.where(new_ma_tw >= 1.0 - 1e-12, 0.0, (1.0 - lam_ma) / denom_ma), 0.0, 1.0)
            kf_ma = p_rep_ma * float(K)
            nb_ma = np.floor(kf_ma).astype(np.int64)
            n_rep_ma_all[t] = np.clip(nb_ma + (u_cnt_ma_np[t] < (kf_ma - nb_ma)).astype(np.int64), 0, K)
        else:
            new_ma_tw = macro_ret_tw
            new_ma_tR = np.where(new_ma_tw > 0.0, macro_ret_tR, 0.0)
        macro_tw_np = np.where(trunc_t_np, 0.0, new_ma_tw)
        macro_tR_np = np.where(trunc_t_np, 0.0, new_ma_tR)

    # Phase 2: single-shot batched CDF & inverse-CDF sampling on GPU (eliminates ~5,000 tiny
    # per-step cumsum/rand/argsort/searchsorted kernel launches).
    val_probs_64 = _norm_probs_64(val_probs_t)
    p_next_64 = _norm_probs_64(p_next_raw)
    cdf_all = torch.cumsum(val_probs_64, dim=-1)
    cdf_all[..., -1] = 1.0
    p_next_cdf = torch.cumsum(p_next_64, dim=-1)
    p_next_cdf[..., -1] = 1.0

    k_grid_2 = torch.arange(K, dtype=torch.float64, device=dev).unsqueeze(0)
    k_grid_3 = k_grid_2.unsqueeze(0)
    u_init = ((k_grid_2 + torch.rand((B, K), generator=gen, device=dev, dtype=torch.float64)) / float(K)).clamp_(0.0, 1.0 - 1e-12)
    z_end = centers_64[torch.searchsorted(p_next_cdf, u_init, right=True).clamp_(0, M - 1)]

    u_curr_all = ((k_grid_3 + torch.rand((H, B, K), generator=gen, device=dev, dtype=torch.float64)) / float(K)).clamp_(0.0, 1.0 - 1e-12)
    z_curr_all = centers_64[torch.searchsorted(cdf_all, u_curr_all, right=True).clamp_(0, M - 1)]
    del u_curr_all

    z_next_all: torch.Tensor | None = None
    if dual_clock:
        next_cdf_all = torch.cat([cdf_all[1:], p_next_cdf.unsqueeze(0)], dim=0)
        u_nxt_all = ((k_grid_3 + torch.rand((H, B, K), generator=gen, device=dev, dtype=torch.float64)) / float(K)).clamp_(0.0, 1.0 - 1e-12)
        z_next_all = centers_64[torch.searchsorted(next_cdf_all, u_nxt_all, right=True).clamp_(0, M - 1)]
        del next_cdf_all, u_nxt_all

    is_rep_mi: torch.Tensor | None = None
    z_fresh_mi: torch.Tensor | None = None
    if need_mi_sr:
        assert n_rep_mi_all is not None
        n_rep_mi_t = torch.from_numpy(n_rep_mi_all).to(device=dev)
        ord_mi = torch.argsort(torch.rand((H, B, K), generator=gen, device=dev, dtype=torch.float32), dim=-1)
        is_rep_mi = ord_mi < n_rep_mi_t.unsqueeze(-1)
        u_jit_mi = torch.rand((H, B, K), generator=gen, device=dev, dtype=torch.float64)
        u_fresh_mi = (
            (ord_mi.to(torch.float64) + u_jit_mi) / n_rep_mi_t.clamp_min(1).to(torch.float64).unsqueeze(-1)
        ).clamp_(0.0, 1.0 - 1e-12)
        z_fresh_mi = centers_64[torch.searchsorted(cdf_all, u_fresh_mi, right=True).clamp_(0, M - 1)]
        del n_rep_mi_t, ord_mi, u_jit_mi, u_fresh_mi

    is_rep_ma: torch.Tensor | None = None
    z_fresh_ma: torch.Tensor | None = None
    if need_ma_sr:
        assert n_rep_ma_all is not None
        n_rep_ma_t = torch.from_numpy(n_rep_ma_all).to(device=dev)
        ord_ma = torch.argsort(torch.rand((H, B, K), generator=gen, device=dev, dtype=torch.float32), dim=-1)
        is_rep_ma = ord_ma < n_rep_ma_t.unsqueeze(-1)
        u_jit_ma = torch.rand((H, B, K), generator=gen, device=dev, dtype=torch.float64)
        u_fresh_ma = (
            (ord_ma.to(torch.float64) + u_jit_ma) / n_rep_ma_t.clamp_min(1).to(torch.float64).unsqueeze(-1)
        ).clamp_(0.0, 1.0 - 1e-12)
        z_fresh_ma = centers_64[torch.searchsorted(cdf_all, u_fresh_ma, right=True).clamp_(0, M - 1)]
        del n_rep_ma_t, ord_ma, u_jit_ma, u_fresh_ma

    del cdf_all, p_next_cdf

    # Phase 3: lightweight elementwise-only particle recurrence [B, K] for t = H-1 .. 0.
    rew_k_all = torch.from_numpy(rew_np).to(device=dev).unsqueeze(-1)
    done_k_all = torch.from_numpy(done_np).to(device=dev).unsqueeze(-1)
    trunc_k_all = torch.from_numpy(trunc_np).to(device=dev).unsqueeze(-1)
    is_combat_k_all = torch.from_numpy(is_combat_np).to(device=dev).unsqueeze(-1) if is_combat_np is not None else None
    cut_k_all = torch.from_numpy(cut_np).to(device=dev).unsqueeze(-1) if cut_np is not None else None

    micro_z = z_end.clone()
    macro_z = z_end.clone()
    zeros_bk = torch.zeros((B, K), dtype=torch.float64, device=dev)
    tgt_z_all = torch.empty((H, B, K), dtype=torch.float64, device=dev)

    for t in range(H - 1, -1, -1):
        z_cs = z_curr_all[t]
        rew_k = rew_k_all[t]
        done_k = done_k_all[t]
        trunc_k = trunc_k_all[t]
        macro_ret_z = torch.where(trunc_k, z_cs, torch.where(done_k, zeros_bk, macro_z + rew_k))
        if dual_clock:
            assert cut_k_all is not None and z_next_all is not None and is_combat_k_all is not None
            micro_ret_z = torch.where(
                trunc_k,
                z_cs,
                torch.where(
                    done_k,
                    zeros_bk,
                    torch.where(cut_k_all[t], z_next_all[t] + rew_k, micro_z + rew_k),
                ),
            )
            tgt_z_all[t] = torch.where(is_combat_k_all[t], micro_ret_z, macro_ret_z)
            micro_z = torch.where(is_rep_mi[t], z_fresh_mi[t], micro_ret_z) if (is_rep_mi is not None and z_fresh_mi is not None) else micro_ret_z
            micro_z = torch.where(trunc_k, z_cs, micro_z)
            macro_z = torch.where(is_rep_ma[t], z_fresh_ma[t], macro_ret_z) if (is_rep_ma is not None and z_fresh_ma is not None) else macro_ret_z
            macro_z = torch.where(trunc_k, z_cs, macro_z)
        else:
            tgt_z_all[t] = macro_ret_z
            macro_z = torch.where(is_rep_ma[t], z_fresh_ma[t], macro_ret_z) if (is_rep_ma is not None and z_fresh_ma is not None) else macro_ret_z
            macro_z = torch.where(trunc_k, z_cs, macro_z)

    del z_curr_all, z_next_all, is_rep_mi, z_fresh_mi, is_rep_ma, z_fresh_ma

    # Phase 4: single batched linear particle projection + HL-Gauss terminal projection.
    tgt_tw_t = torch.from_numpy(tgt_tw_all).to(device=dev)
    tgt_tR_t = torch.from_numpy(tgt_tR_all).to(device=dev)
    p_boot = _project_linear_particles_to_bins(
        tgt_z_all.reshape(H * B, K),
        centers_64,
        (1.0 - tgt_tw_t).clamp_(0.0, 1.0).reshape(H * B),
    ).view(H, B, M)
    del tgt_z_all
    p_term = value_head.target_probs(tgt_tR_t.reshape(H * B).float()).to(dtype=torch.float64).view(H, B, M)
    p_out = p_boot + tgt_tw_t.unsqueeze(-1) * p_term
    p_out = torch.where(trunc_k_all, val_probs_64, p_out)
    p_out = p_out / p_out.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    targets_out = p_out.to(dtype=torch.float32)

    return targets_out if return_tensor else targets_out.cpu().numpy()


def _dist_mass_thresholds(rs: RewardSettings) -> tuple[float, float]:
    """Legacy global Act-1 floor-0 `(hw_threshold, mid_lo)` (kept for legacy reference/tests)."""
    non_heart_cap = (
        57.0 * float(rs.floor_reward)
        + float(rs.act1_bonus)
        + float(rs.act2_bonus)
        + float(rs.act3_bonus)
        + 3.0 * float(rs.key_bonus)
        + float(rs.act4_entry_bonus)
    )
    hb = float(rs.heart_bonus)
    return non_heart_cap + 0.80 * hb, non_heart_cap + 0.11 * hb


def _dist_bin_edges(centers: np.ndarray) -> np.ndarray:
    """Return length-(K+1) continuous bin edges for sorted HL-Gauss bin centers."""
    c = np.asarray(centers, dtype=np.float64).reshape(-1)
    if c.size < 2:
        half = 0.5
        return np.array([c[0] - half, c[0] + half], dtype=np.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    first_edge = c[0] - 0.5 * (c[1] - c[0])
    last_edge = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.concatenate(([first_edge], mids, [last_edge]))


def _state_calibrated_dist_thresholds(
    acts: np.ndarray,
    floors: np.ndarray,
    rs: RewardSettings,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-state `(hw_threshold, mid_lo)` calibrated to act & remaining non-Heart reward.

    From `(act, floor)` under active annealed `RewardSettings`:
    - Any non-Heart death earns at most `rem_cap(act, floor)`.
    - Any Heart win earns at least `rem_min(act, floor) + heart_bonus` (even if all 3 keys are already held).
    Placing `hw_thr = rem_min + 0.80 * heart_bonus` and `mid_lo = min(rem_cap + 0.15 * heart_bonus, hw_thr)`
    prevents Act 3/4 Heart wins from leaking into the middle zone while keeping non-Heart losses below `mid_lo`.
    """
    a = np.asarray(acts, dtype=np.int32)
    fl = np.asarray(floors, dtype=np.int32)
    rem_floors = np.maximum(0, 56 - fl).astype(np.float64)
    rem_min = rem_floors * float(rs.floor_reward)
    rem_min = rem_min + (a <= 1).astype(np.float64) * float(rs.act1_bonus)
    rem_min = rem_min + (a <= 2).astype(np.float64) * float(rs.act2_bonus)
    rem_min = rem_min + (a <= 3).astype(np.float64) * (float(rs.act3_bonus) + float(rs.act4_entry_bonus))
    rem_cap = rem_min + (a <= 3).astype(np.float64) * (3.0 * float(rs.key_bonus))
    hb = float(rs.heart_bonus)
    hw_thr = rem_min + 0.80 * hb
    mid_lo = np.minimum(rem_cap + 0.15 * hb, hw_thr)
    return hw_thr, mid_lo


def _compute_dist_target_metrics(
    val_probs_buf: np.ndarray | torch.Tensor,
    g_dist_buf: np.ndarray | torch.Tensor,
    g_real_buf: np.ndarray,
    centers: np.ndarray | torch.Tensor,
    *,
    hw_threshold: float = 0.85,
    mid_lo: float = 0.15,
    acts_buf: np.ndarray | None = None,
    floors_buf: np.ndarray | None = None,
    reward_settings: RewardSettings | None = None,
) -> dict[str, float]:
    """Compute exact additive distributional health accumulators for DDP SUM reduction.

    When `acts_buf`, `floors_buf`, and active `reward_settings` are provided, computes
    per-state calibrated thresholds with continuous bin-edge linear integration (zero
    whole-bin step jumps) and populates `dist_cal_*` accumulators (schema v2).
    """
    if acts_buf is not None and floors_buf is not None and reward_settings is not None:
        c64 = np.asarray(
            centers.detach().cpu().numpy() if isinstance(centers, torch.Tensor) else centers,
            dtype=np.float64,
        ).reshape(-1)
        edges_np = _dist_bin_edges(c64)
        e_lo_np = edges_np[:-1]
        e_hi_np = edges_np[1:]
        width_np = np.maximum(e_hi_np - e_lo_np, 1e-12)
        hw_thr_np, mid_lo_np = _state_calibrated_dist_thresholds(acts_buf, floors_buf, reward_settings)
        acts_np = np.asarray(acts_buf, dtype=np.int32)
        dist_rows = float(g_real_buf.size)

        if isinstance(val_probs_buf, torch.Tensor) or isinstance(g_dist_buf, torch.Tensor):
            dev = g_dist_buf.device if isinstance(g_dist_buf, torch.Tensor) else val_probs_buf.device
            with torch.no_grad():
                vp_src = val_probs_buf.to(device=dev) if isinstance(val_probs_buf, torch.Tensor) else torch.as_tensor(val_probs_buf, device=dev, dtype=torch.float32)
                gd_src = g_dist_buf.to(device=dev) if isinstance(g_dist_buf, torch.Tensor) else torch.as_tensor(g_dist_buf, device=dev, dtype=torch.float32)
                gr_flat = torch.as_tensor(g_real_buf, device=dev, dtype=torch.float64).reshape(-1)
                c64_t = torch.as_tensor(c64, device=dev, dtype=torch.float64)
                n_bins = int(c64_t.numel())
                vp_flat = vp_src.reshape(-1, n_bins)
                gd_flat = gd_src.reshape(-1, n_bins)
                n_rows = int(gr_flat.numel())

                e_lo_t = torch.as_tensor(e_lo_np, device=dev, dtype=torch.float64).reshape(1, -1)
                e_hi_t = torch.as_tensor(e_hi_np, device=dev, dtype=torch.float64).reshape(1, -1)
                w_inv_t = torch.as_tensor(1.0 / width_np, device=dev, dtype=torch.float64).reshape(1, -1)
                hw_flat = torch.as_tensor(hw_thr_np, device=dev, dtype=torch.float64).reshape(-1, 1)
                ml_flat = torch.as_tensor(mid_lo_np, device=dev, dtype=torch.float64).reshape(-1, 1)

                accum = torch.zeros(10, device=dev, dtype=torch.float64)
                chunk = 8192
                for start in range(0, n_rows, chunk):
                    stop = min(n_rows, start + chunk)
                    gd_64 = gd_flat[start:stop].to(dtype=torch.float64)
                    vp_64 = vp_flat[start:stop].to(dtype=torch.float64)
                    gr_64 = gr_flat[start:stop]
                    hw_c = hw_flat[start:stop]
                    ml_c = ml_flat[start:stop]
                    dist_mean = (gd_64 * c64_t).sum(dim=-1)
                    w_hw = ((e_hi_t - hw_c) * w_inv_t).clamp_(0.0, 1.0)
                    w_mid = ((torch.minimum(e_hi_t, hw_c) - torch.maximum(e_lo_t, ml_c)) * w_inv_t).clamp_(0.0, 1.0)
                    tgt_hw_row = (gd_64 * w_hw).sum(dim=-1)
                    pred_hw_row = (vp_64 * w_hw).sum(dim=-1)
                    tgt_mid_row = (gd_64 * w_mid).sum(dim=-1)
                    pred_mid_row = (vp_64 * w_mid).sum(dim=-1)
                    hw_row_mask_f = (tgt_hw_row >= 0.05).to(dtype=torch.float64)
                    accum[0] += (dist_mean - gr_64).abs().sum()
                    accum[1] += tgt_hw_row.sum()
                    accum[2] += pred_hw_row.sum()
                    accum[3] += tgt_mid_row.sum()
                    accum[4] += pred_mid_row.sum()
                    accum[5] += hw_row_mask_f.sum()
                    accum[6] += (tgt_hw_row * hw_row_mask_f).sum()
                    accum[7] += (pred_hw_row * hw_row_mask_f).sum()
                    accum[8] += (tgt_mid_row * hw_row_mask_f).sum()
                    accum[9] += (pred_mid_row * hw_row_mask_f).sum()
                stats_vec = accum.cpu().tolist()
        else:
            gd_np = np.asarray(g_dist_buf, dtype=np.float64)
            vp_np = np.asarray(val_probs_buf, dtype=np.float64)
            dist_mean = np.tensordot(gd_np, c64, axes=([-1], [0]))
            dist_mean_mae_sum = float(np.abs(dist_mean - np.asarray(g_real_buf, dtype=np.float64)).sum())

            hw_3 = hw_thr_np[..., None]
            ml_3 = mid_lo_np[..., None]
            e_lo_3 = e_lo_np.reshape((1,) * hw_thr_np.ndim + (-1,))
            e_hi_3 = e_hi_np.reshape((1,) * hw_thr_np.ndim + (-1,))
            w_inv_3 = (1.0 / width_np).reshape((1,) * hw_thr_np.ndim + (-1,))

            w_hw = np.clip((e_hi_3 - hw_3) * w_inv_3, 0.0, 1.0)
            w_mid = np.clip((np.minimum(e_hi_3, hw_3) - np.maximum(e_lo_3, ml_3)) * w_inv_3, 0.0, 1.0)

            tgt_hw_row = (gd_np * w_hw).sum(axis=-1)
            pred_hw_row = (vp_np * w_hw).sum(axis=-1)
            tgt_mid_row = (gd_np * w_mid).sum(axis=-1)
            pred_mid_row = (vp_np * w_mid).sum(axis=-1)

            hw_row_mask = tgt_hw_row >= 0.05
            hw_row_cnt = float(np.sum(hw_row_mask))
            stats_vec = [
                dist_mean_mae_sum,
                float(tgt_hw_row.sum()),
                float(pred_hw_row.sum()),
                float(tgt_mid_row.sum()),
                float(pred_mid_row.sum()),
                hw_row_cnt,
                float(tgt_hw_row[hw_row_mask].sum()) if hw_row_cnt > 0.0 else 0.0,
                float(pred_hw_row[hw_row_mask].sum()) if hw_row_cnt > 0.0 else 0.0,
                float(tgt_mid_row[hw_row_mask].sum()) if hw_row_cnt > 0.0 else 0.0,
                float(pred_mid_row[hw_row_mask].sum()) if hw_row_cnt > 0.0 else 0.0,
            ]

        out = {
            "dist_cal_version": 2.0,
            "dist_mean_mae_sum": float(stats_vec[0]),
            "dist_rows": dist_rows,
            "tgt_hw_mass_sum": float(stats_vec[1]),
            "pred_hw_mass_sum": float(stats_vec[2]),
            "tgt_mid_mass_sum": float(stats_vec[3]),
            "pred_mid_mass_sum": float(stats_vec[4]),
            "hw_row_cnt": float(stats_vec[5]),
            "hw_row_tgt_hw_sum": float(stats_vec[6]),
            "hw_row_pred_hw_sum": float(stats_vec[7]),
            "hw_row_tgt_mid_sum": float(stats_vec[8]),
            "hw_row_pred_mid_sum": float(stats_vec[9]),
            "dist_cal_hw_thr_sum": float(hw_thr_np.sum()),
            "dist_cal_mid_lo_sum": float(mid_lo_np.sum()),
        }
        for act_i in (1, 2, 3, 4):
            am = acts_np == act_i
            cnt_i = float(np.sum(am))
            out[f"dist_cal_a{act_i}_rows"] = cnt_i
            out[f"dist_cal_a{act_i}_hw_thr_sum"] = float(hw_thr_np[am].sum()) if cnt_i > 0.0 else 0.0
        return out

    if isinstance(val_probs_buf, torch.Tensor) or isinstance(g_dist_buf, torch.Tensor):
        dev = g_dist_buf.device if isinstance(g_dist_buf, torch.Tensor) else val_probs_buf.device
        with torch.no_grad():
            vp_src = val_probs_buf.to(device=dev) if isinstance(val_probs_buf, torch.Tensor) else torch.as_tensor(val_probs_buf, device=dev, dtype=torch.float32)
            gd_src = g_dist_buf.to(device=dev) if isinstance(g_dist_buf, torch.Tensor) else torch.as_tensor(g_dist_buf, device=dev, dtype=torch.float32)
            gr_flat = torch.as_tensor(g_real_buf, device=dev, dtype=torch.float64).reshape(-1)
            c64_t = centers.detach().to(device=dev, dtype=torch.float64).reshape(-1) if isinstance(centers, torch.Tensor) else torch.as_tensor(centers, device=dev, dtype=torch.float64).reshape(-1)
            n_bins = int(c64_t.numel())
            vp_flat = vp_src.reshape(-1, n_bins)
            gd_flat = gd_src.reshape(-1, n_bins)
            n_rows = int(gr_flat.numel())
            c32_t = c64_t.to(dtype=torch.float32)
            hw_mask_f64 = (c32_t >= float(hw_threshold)).to(dtype=torch.float64)
            mid_mask_f64 = ((c32_t >= float(mid_lo)) & (c32_t < float(hw_threshold))).to(dtype=torch.float64)
            accum = torch.zeros(10, device=dev, dtype=torch.float64)
            chunk = 8192
            for start in range(0, n_rows, chunk):
                stop = min(n_rows, start + chunk)
                gd_64 = gd_flat[start:stop].to(dtype=torch.float64)
                vp_64 = vp_flat[start:stop].to(dtype=torch.float64)
                gr_64 = gr_flat[start:stop]
                dist_mean = (gd_64 * c64_t).sum(dim=-1)
                tgt_hw_row = (gd_64 * hw_mask_f64).sum(dim=-1)
                tgt_mid_row = (gd_64 * mid_mask_f64).sum(dim=-1)
                pred_hw_row = (vp_64 * hw_mask_f64).sum(dim=-1)
                pred_mid_row = (vp_64 * mid_mask_f64).sum(dim=-1)
                hw_row_mask_f = (tgt_hw_row >= 0.05).to(dtype=torch.float64)
                accum[0] += (dist_mean - gr_64).abs().sum()
                accum[1] += tgt_hw_row.sum()
                accum[2] += pred_hw_row.sum()
                accum[3] += tgt_mid_row.sum()
                accum[4] += pred_mid_row.sum()
                accum[5] += hw_row_mask_f.sum()
                accum[6] += (tgt_hw_row * hw_row_mask_f).sum()
                accum[7] += (pred_hw_row * hw_row_mask_f).sum()
                accum[8] += (tgt_mid_row * hw_row_mask_f).sum()
                accum[9] += (pred_mid_row * hw_row_mask_f).sum()
            dist_rows = float(g_real_buf.size)
            stats_vec = accum.cpu().tolist()
        return {
            "dist_mean_mae_sum": float(stats_vec[0]),
            "dist_rows": dist_rows,
            "tgt_hw_mass_sum": float(stats_vec[1]),
            "pred_hw_mass_sum": float(stats_vec[2]),
            "tgt_mid_mass_sum": float(stats_vec[3]),
            "pred_mid_mass_sum": float(stats_vec[4]),
            "hw_row_cnt": float(stats_vec[5]),
            "hw_row_tgt_hw_sum": float(stats_vec[6]),
            "hw_row_pred_hw_sum": float(stats_vec[7]),
            "hw_row_tgt_mid_sum": float(stats_vec[8]),
            "hw_row_pred_mid_sum": float(stats_vec[9]),
        }
    c64 = np.asarray(centers.detach().cpu().numpy() if isinstance(centers, torch.Tensor) else centers, dtype=np.float64).reshape(-1)
    c32 = c64.astype(np.float32)
    dist_mean = (np.asarray(g_dist_buf, dtype=np.float64) * c64).sum(axis=-1)
    dist_mean_mae_sum = float(np.abs(dist_mean - g_real_buf.astype(np.float64, copy=False)).sum())
    dist_rows = float(g_real_buf.size)

    hw_bins = c32 >= float(hw_threshold)
    mid_bins = (c32 >= float(mid_lo)) & (c32 < float(hw_threshold))
    tgt_hw_row = g_dist_buf[..., hw_bins].sum(axis=-1, dtype=np.float64) if np.any(hw_bins) else np.zeros(g_real_buf.shape, dtype=np.float64)
    pred_hw_row = val_probs_buf[..., hw_bins].sum(axis=-1, dtype=np.float64) if np.any(hw_bins) else np.zeros(g_real_buf.shape, dtype=np.float64)
    tgt_mid_row = g_dist_buf[..., mid_bins].sum(axis=-1, dtype=np.float64) if np.any(mid_bins) else np.zeros(g_real_buf.shape, dtype=np.float64)
    pred_mid_row = val_probs_buf[..., mid_bins].sum(axis=-1, dtype=np.float64) if np.any(mid_bins) else np.zeros(g_real_buf.shape, dtype=np.float64)

    hw_row_mask = tgt_hw_row >= 0.05
    hw_row_cnt = float(np.sum(hw_row_mask))
    return {
        "dist_mean_mae_sum": dist_mean_mae_sum,
        "dist_rows": dist_rows,
        "tgt_hw_mass_sum": float(tgt_hw_row.sum()),
        "pred_hw_mass_sum": float(pred_hw_row.sum()),
        "tgt_mid_mass_sum": float(tgt_mid_row.sum()),
        "pred_mid_mass_sum": float(pred_mid_row.sum()),
        "hw_row_cnt": hw_row_cnt,
        "hw_row_tgt_hw_sum": float(tgt_hw_row[hw_row_mask].sum()) if hw_row_cnt > 0.0 else 0.0,
        "hw_row_pred_hw_sum": float(pred_hw_row[hw_row_mask].sum()) if hw_row_cnt > 0.0 else 0.0,
        "hw_row_tgt_mid_sum": float(tgt_mid_row[hw_row_mask].sum()) if hw_row_cnt > 0.0 else 0.0,
        "hw_row_pred_mid_sum": float(pred_mid_row[hw_row_mask].sum()) if hw_row_cnt > 0.0 else 0.0,
    }


class IntermediateRewardAnnealer:
    """Monotonically anneal intermediate shaping rewards in downstream-gated stages
    toward `min_scale` (default 0.0 -> pure terminal Heart Win probability) as each
    downstream milestone proves dense, reliable credit-assignment signal:

    - Stage 1 (`act1_scale` -> `act1_bonus`): gated on smoothed frozen Act 2 clear
      rate (`a2_ema` in `[a2_start, a2_full]`). Once Act 2 clears provide abundant
      downstream signal, Act 1 survival & deck quality are directly rewarded by
      Act 2+ clears, removing Act-1 over-conservatism ("protect Act 1 at Act 2's
      expense").
    - Stage 2 (`act2_scale` -> `act2_bonus`): gated on smoothed frozen Act 3 clear
      rate (`a3_ema` in `[a3_start, a3_full]`).
    - Stage 3 (`act3_scale` -> `act3_bonus`, `act4_entry_bonus`): gated on smoothed
      frozen Heart Win rate (`hw_ema` in `[hw_start, hw_full]`).
    - Cross-act shaping (`floor_reward`, `key_bonus`) scales by the 3-act mean
      `floor_scale = (act1_scale + act2_scale + act3_scale) / 3` so per-floor and
      key shaping taper smoothly across all three acts without zeroing late-act
      key credit before Act 3/Heart wins mature (while `force_last_chance_keys=True`
      preserves Act 4 entry).
    - Cascading invariant: `act1_scale <= act2_scale <= act3_scale`, and each stage
      is monotonically non-increasing with bounded per-eval drop `max_drop` so the
      HL-Gauss value head and Dual-Clock GAE transition smoothly.
    - Frozen evaluation always keeps unscaled original rewards; only training `VecStsEnv`
      updates in-place via `env.set_reward_config(...)` with zero env resets.
    """

    def __init__(
        self,
        *,
        a2_start: float = 0.15,
        a2_full: float = 0.55,
        a3_start: float = 0.08,
        a3_full: float = 0.35,
        hw_start: float = 0.05,
        hw_full: float = 0.25,
        min_scale: float = 0.0,
        max_drop: float = 0.05,
        ema_alpha: float = 0.5,
    ):
        for name, val in (
            ("a2_start", a2_start),
            ("a2_full", a2_full),
            ("a3_start", a3_start),
            ("a3_full", a3_full),
            ("hw_start", hw_start),
            ("hw_full", hw_full),
            ("min_scale", min_scale),
            ("max_drop", max_drop),
            ("ema_alpha", ema_alpha),
        ):
            if not math.isfinite(float(val)):
                raise ValueError(f"{name} must be finite, got {val}")
        if not (0.0 <= a2_start < a2_full <= 1.0):
            raise ValueError(f"Expected 0 <= a2_start < a2_full <= 1, got {a2_start}, {a2_full}")
        if not (0.0 <= a3_start < a3_full <= 1.0):
            raise ValueError(f"Expected 0 <= a3_start < a3_full <= 1, got {a3_start}, {a3_full}")
        if not (0.0 <= hw_start < hw_full <= 1.0):
            raise ValueError(f"Expected 0 <= hw_start < hw_full <= 1, got {hw_start}, {hw_full}")
        if not (0.0 <= min_scale <= 1.0):
            raise ValueError(f"Expected 0 <= min_scale <= 1, got {min_scale}")
        if not (0.0 < max_drop <= 1.0):
            raise ValueError(f"Expected 0 < max_drop <= 1, got {max_drop}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"Expected 0 < ema_alpha <= 1, got {ema_alpha}")
        self.a2_start = float(a2_start)
        self.a2_full = float(a2_full)
        self.a3_start = float(a3_start)
        self.a3_full = float(a3_full)
        self.hw_start = float(hw_start)
        self.hw_full = float(hw_full)
        self.min_scale = float(min_scale)
        self.max_drop = float(max_drop)
        self.ema_alpha = float(ema_alpha)
        self.act1_scale: float = 1.0
        self.act2_scale: float = 1.0
        self.act3_scale: float = 1.0
        self.target_act1_scale: float = 1.0
        self.target_act2_scale: float = 1.0
        self.target_act3_scale: float = 1.0
        self.a2_ema: float | None = None
        self.a3_ema: float | None = None
        self.hw_ema: float | None = None

    @property
    def floor_scale(self) -> float:
        return (self.act1_scale + self.act2_scale + self.act3_scale) / 3.0

    @property
    def key_scale(self) -> float:
        return self.floor_scale

    @property
    def scale(self) -> float:
        return self.floor_scale

    @scale.setter
    def scale(self, value: float) -> None:
        v = float(min(1.0, max(0.0, float(value))))
        self.act1_scale = v
        self.act2_scale = v
        self.act3_scale = v
        self.target_act1_scale = min(self.target_act1_scale, v)
        self.target_act2_scale = min(self.target_act2_scale, v)
        self.target_act3_scale = min(self.target_act3_scale, v)

    def scales_tuple(self) -> tuple[float, float, float]:
        return (self.act1_scale, self.act2_scale, self.act3_scale)

    def reset_scales(self, a1: float, a2: float, a3: float) -> tuple[float, float, float]:
        """Explicitly set (act1, act2, act3) scales and sync targets before recomputing targets."""
        vals = [float(a1), float(a2), float(a3)]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Non-finite init scales: {vals}")
        v1, v2, v3 = vals
        if not (self.min_scale - 1e-12 <= v1 <= v2 + 1e-12 and v2 <= v3 + 1e-12 and v3 <= 1.0 + 1e-12):
            raise ValueError(
                f"Init scales must satisfy min_scale({self.min_scale}) <= a1 <= a2 <= a3 <= 1.0, got {vals}"
            )
        self.act1_scale = float(min(1.0, max(self.min_scale, v1)))
        self.act2_scale = float(min(1.0, max(self.act1_scale, v2)))
        self.act3_scale = float(min(1.0, max(self.act2_scale, v3)))
        self.target_act1_scale = self.act1_scale
        self.target_act2_scale = self.act2_scale
        self.target_act3_scale = self.act3_scale
        return self.scales_tuple()

    def targets_tuple(self) -> tuple[float, float, float]:
        return (self.target_act1_scale, self.target_act2_scale, self.target_act3_scale)

    def _update_ema(self, cur: float | None, raw_rate: float) -> float:
        if not math.isfinite(float(raw_rate)):
            raise ValueError(f"Eval rate must be finite, got {raw_rate}")
        rate = float(min(1.0, max(0.0, float(raw_rate))))
        if cur is None:
            return rate
        return self.ema_alpha * rate + (1.0 - self.ema_alpha) * cur

    def _target_from_ema(self, ema_val: float | None, start: float, full: float) -> float:
        if ema_val is None or ema_val < start:
            return 1.0
        frac = min(1.0, max(0.0, (ema_val - start) / (full - start)))
        return 1.0 - frac * (1.0 - self.min_scale)

    def recompute_targets(self) -> tuple[float, float, float]:
        """Recompute monotonic target scales from current EMAs without jumping current scales."""
        t3 = self._target_from_ema(self.hw_ema, self.hw_start, self.hw_full)
        t2 = min(t3, self._target_from_ema(self.a3_ema, self.a3_start, self.a3_full))
        t1 = min(t2, self._target_from_ema(self.a2_ema, self.a2_start, self.a2_full))
        self.target_act3_scale = min(self.target_act3_scale, self.act3_scale, max(self.min_scale, t3))
        self.target_act2_scale = min(self.target_act2_scale, self.act2_scale, self.target_act3_scale, max(self.min_scale, t2))
        self.target_act1_scale = min(self.target_act1_scale, self.act1_scale, self.target_act2_scale, max(self.min_scale, t1))
        return self.targets_tuple()

    def observe_eval(
        self,
        frozen_hw_rate: float,
        *,
        frozen_a2_rate: float | None = None,
        frozen_a3_rate: float | None = None,
    ) -> tuple[float, float, float]:
        """Update smoothed frozen eval EMAs and monotonic target scales (no sudden scale cliff)."""
        self.hw_ema = self._update_ema(self.hw_ema, frozen_hw_rate)
        if frozen_a2_rate is not None:
            self.a2_ema = self._update_ema(self.a2_ema, frozen_a2_rate)
        if frozen_a3_rate is not None:
            self.a3_ema = self._update_ema(self.a3_ema, frozen_a3_rate)
        return self.recompute_targets()

    def step_round(self, max_step: float) -> float:
        """Continuously advance stage scales toward targets by at most `max_step` this round."""
        if not math.isfinite(float(max_step)) or float(max_step) < 0.0:
            raise ValueError(f"max_step must be finite and >= 0, got {max_step}")
        step = float(max_step)
        self.act3_scale = min(self.act3_scale, max(self.min_scale, self.target_act3_scale, self.act3_scale - step))
        self.act2_scale = min(self.act3_scale, self.act2_scale, max(self.min_scale, self.target_act2_scale, self.act2_scale - step))
        self.act1_scale = min(self.act2_scale, self.act1_scale, max(self.min_scale, self.target_act1_scale, self.act1_scale - step))
        return self.scale

    def update(
        self,
        frozen_hw_rate: float,
        *,
        frozen_a2_rate: float | None = None,
        frozen_a3_rate: float | None = None,
    ) -> float:
        self.observe_eval(frozen_hw_rate, frozen_a2_rate=frozen_a2_rate, frozen_a3_rate=frozen_a3_rate)
        return self.step_round(self.max_drop)

    def build_reward_config(self, base: RewardSettings | None = None) -> C.RewardConfig:
        b = base if base is not None else RewardSettings()
        return build_native_reward_config(
            b,
            heavenly_punishment=True,
            floor_scale=self.floor_scale,
            act1_scale=self.act1_scale,
            act2_scale=self.act2_scale,
            act3_scale=self.act3_scale,
            key_scale=self.key_scale,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "scale": self.scale,
            "act1_scale": self.act1_scale,
            "act2_scale": self.act2_scale,
            "act3_scale": self.act3_scale,
            "target_act1_scale": self.target_act1_scale,
            "target_act2_scale": self.target_act2_scale,
            "target_act3_scale": self.target_act3_scale,
            "floor_scale": self.floor_scale,
            "key_scale": self.key_scale,
            "a2_ema": self.a2_ema,
            "a3_ema": self.a3_ema,
            "hw_ema": self.hw_ema,
            "a2_start": self.a2_start,
            "a2_full": self.a2_full,
            "a3_start": self.a3_start,
            "a3_full": self.a3_full,
            "hw_start": self.hw_start,
            "hw_full": self.hw_full,
            "min_scale": self.min_scale,
            "max_drop": self.max_drop,
            "ema_alpha": self.ema_alpha,
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        if all(k in state and state[k] is not None for k in ("act1_scale", "act2_scale", "act3_scale")):
            raw_vals = [float(state[k]) for k in ("act1_scale", "act2_scale", "act3_scale")]
            if not all(math.isfinite(v) for v in raw_vals):
                raise ValueError(f"Non-finite stage scale in annealer state: {raw_vals}")
            a1, a2, a3 = (float(min(1.0, max(0.0, v))) for v in raw_vals)
            min_saved = min(a1, a2, a3)
            if min_saved < self.min_scale - 1e-9:
                raise ValueError(
                    f"Cannot resume annealer with saved stage scale={min_saved:.4f} < requested min_scale={self.min_scale:.4f}"
                )
            self.act3_scale = a3
            self.act2_scale = min(a3, a2)
            self.act1_scale = min(self.act2_scale, a1)
            self.target_act3_scale = self.act3_scale
            self.target_act2_scale = self.act2_scale
            self.target_act1_scale = self.act1_scale
        elif "scale" in state and state["scale"] is not None:
            raw_s = float(state["scale"])
            if not math.isfinite(raw_s):
                raise ValueError(f"Non-finite scale in annealer state: {raw_s}")
            saved_scale = float(min(1.0, max(0.0, raw_s)))
            if saved_scale < self.min_scale - 1e-9:
                raise ValueError(
                    f"Cannot resume annealer with saved scale={saved_scale:.4f} < requested min_scale={self.min_scale:.4f}"
                )
            self.act1_scale = saved_scale
            self.act2_scale = saved_scale
            self.act3_scale = saved_scale
            self.target_act1_scale = saved_scale
            self.target_act2_scale = saved_scale
            self.target_act3_scale = saved_scale
        if all(k in state and state[k] is not None for k in ("target_act1_scale", "target_act2_scale", "target_act3_scale")):
            raw_t = [float(state[k]) for k in ("target_act1_scale", "target_act2_scale", "target_act3_scale")]
            if not all(math.isfinite(v) for v in raw_t):
                raise ValueError(f"Non-finite target stage scale in annealer state: {raw_t}")
            t1, t2, t3 = (float(min(1.0, max(self.min_scale, v))) for v in raw_t)
            self.target_act3_scale = min(self.act3_scale, t3)
            self.target_act2_scale = min(self.act2_scale, self.target_act3_scale, t2)
            self.target_act1_scale = min(self.act1_scale, self.target_act2_scale, t1)
        for ema_key in ("a2_ema", "a3_ema", "hw_ema"):
            if ema_key in state:
                val = state[ema_key]
                if val is None:
                    setattr(self, ema_key, None)
                else:
                    fval = float(val)
                    if not math.isfinite(fval):
                        raise ValueError(f"Non-finite {ema_key} in annealer state: {fval}")
                    setattr(self, ema_key, float(min(1.0, max(0.0, fval))))


def _collect_checkpoint_inventory_rows(
    env: Any,
    round_notable: list[dict[str, Any]] | None = None,
    *,
    max_notable: int = 64,
) -> list[dict[str, Any]]:
    from tools.stage2_inventories import collect_checkpoint_inventory_rows

    return collect_checkpoint_inventory_rows(env, round_notable, max_notable=max_notable)


def _expand_env_replay_state(
    loaded_env_replay: dict[str, Any],
    env: Any,
) -> dict[str, Any]:
    """Losslessly expand a saved VecStsEnv replay dict from old_n to new_n > old_n slots.

    Preserves every saved in-flight game bit-for-bit in its matching full/mid-start partition,
    preserves 100% of the saved mid-start snapshot pool & RNG state, and populates the
    (new_n - old_n) newly added slots strictly from fresh slots [old_n..new_n-1] so new
    episode seed streams are guaranteed disjoint from all historical slots [0..old_n-1].
    """
    fresh = env.get_replay_state()
    old_n = int(loaded_env_replay["num_envs"])
    new_n = int(fresh["num_envs"])
    if old_n == new_n:
        return loaded_env_replay
    if old_n > new_n:
        raise ValueError(
            f"Cannot shrink env_replay from {old_n} to {new_n} slots; pass --allow-env-reset only if intended."
        )
    if int(loaded_env_replay["ascension"]) != int(fresh["ascension"]):
        raise ValueError(
            f"env_replay ascension mismatch: {loaded_env_replay['ascension']} vs {fresh['ascension']}"
        )
    if "character" in loaded_env_replay and "character" in fresh and loaded_env_replay["character"] != fresh["character"]:
        raise ValueError(
            f"env_replay character mismatch: {loaded_env_replay['character']} vs {fresh['character']}"
        )

    if "mid_start_mask" not in loaded_env_replay:
        raise ValueError(
            "Saved env_replay missing mid_start_mask; cannot losslessly preserve full/mid slot partitions during expansion."
        )
    old_mid = np.asarray(loaded_env_replay["mid_start_mask"], dtype=np.uint8) != 0
    if old_mid.size != old_n:
        raise ValueError(f"Saved mid_start_mask size {old_mid.size} != num_envs {old_n}")
    new_mid = np.asarray(fresh["mid_start_mask"], dtype=np.uint8) != 0 if "mid_start_mask" in fresh else np.zeros(new_n, dtype=bool)

    old_full_idx = np.nonzero(~old_mid)[0].tolist()
    old_mid_idx = np.nonzero(old_mid)[0].tolist()
    new_full_idx = np.nonzero(~new_mid)[0].tolist()
    new_mid_idx = np.nonzero(new_mid)[0].tolist()
    if len(old_full_idx) > len(new_full_idx) or len(old_mid_idx) > len(new_mid_idx):
        raise ValueError(
            f"Cannot fit saved env_replay partition (full={len(old_full_idx)}, mid={len(old_mid_idx)}) "
            f"into target partition (full={len(new_full_idx)}, mid={len(new_mid_idx)})."
        )

    # Map each target slot to either ("old", old_slot) or ("fresh", fresh_slot in [old_n, new_n)).
    slot_src: list[tuple[str, int] | None] = [None] * new_n
    for dst, src in zip(new_full_idx, old_full_idx):
        slot_src[dst] = ("old", src)
    for dst, src in zip(new_mid_idx, old_mid_idx):
        slot_src[dst] = ("old", src)
    fresh_dsts = new_full_idx[len(old_full_idx) :] + new_mid_idx[len(old_mid_idx) :]
    assert len(fresh_dsts) == (new_n - old_n)
    for dst, f_idx in zip(fresh_dsts, range(old_n, new_n)):
        slot_src[dst] = ("fresh", f_idx)

    # Verify new ordinary seed streams [old_n..new_n-1] do not collide with any saved next_seeds.
    old_next_arr = np.asarray(loaded_env_replay["next_seeds"], dtype=np.uint64)
    fresh_ep_new = np.asarray(fresh["episode_seeds"], dtype=np.uint64)[old_n:new_n]
    fresh_nx_new = np.asarray(fresh["next_seeds"], dtype=np.uint64)[old_n:new_n]
    if old_next_arr.size != old_n:
        raise ValueError(f"Saved next_seeds size {old_next_arr.size} != num_envs {old_n}")
    min_fresh_seed = int(min(int(fresh_ep_new.min()), int(fresh_nx_new.min())))
    max_old_next = int(old_next_arr.max())
    if max_old_next >= min_fresh_seed:
        raise ValueError(
            f"Saved next_seeds max ({max_old_next}) overlaps fresh slot seed range starting at {min_fresh_seed}; "
            "cannot guarantee disjoint ordinary seed streams."
        )

    out: dict[str, Any] = dict(fresh)
    slot_keys = (
        "episode_seeds",
        "next_seeds",
        "heavenly_punishment_start_actions",
        "episode_rewards",
        "fork_steps",
        "fork_redet_nonces",
        "fork_prefix_hp_starts",
        "start_acts",
    )
    for k in slot_keys:
        if k not in fresh:
            continue
        if k not in loaded_env_replay:
            raise ValueError(f"Saved env_replay missing required per-slot key {k!r} for lossless expansion.")
        f_arr = np.asarray(fresh[k])
        o_arr = np.asarray(loaded_env_replay[k], dtype=f_arr.dtype)
        if o_arr.size != old_n:
            raise ValueError(f"Saved env_replay[{k!r}] size {o_arr.size} != num_envs {old_n}")
        merged = np.empty_like(f_arr)
        for dst, entry in enumerate(slot_src):
            assert entry is not None
            tag, idx = entry
            merged[dst] = o_arr[idx] if tag == "old" else f_arr[idx]
        out[k] = merged

    old_offs = np.asarray(loaded_env_replay["action_offsets"], dtype=np.int32)
    old_acts = np.asarray(loaded_env_replay["action_history"], dtype=np.int32)
    fresh_offs = np.asarray(fresh["action_offsets"], dtype=np.int32)
    fresh_acts = np.asarray(fresh["action_history"], dtype=np.int32)
    new_offs = np.zeros(new_n + 1, dtype=np.int32)
    act_chunks: list[np.ndarray] = []
    pos = 0
    for dst, entry in enumerate(slot_src):
        assert entry is not None
        tag, idx = entry
        if tag == "old":
            seg = old_acts[int(old_offs[idx]) : int(old_offs[idx + 1])]
        else:
            seg = fresh_acts[int(fresh_offs[idx]) : int(fresh_offs[idx + 1])]
        if seg.size > 0:
            act_chunks.append(seg)
            pos += int(seg.size)
        new_offs[dst + 1] = pos
    out["action_offsets"] = new_offs
    out["action_history"] = np.concatenate(act_chunks, axis=0).astype(np.int32, copy=False) if act_chunks else np.empty(0, dtype=np.int32)

    # Preserve 100% of the saved mid-start snapshot pool & RNG state!
    for pk in (
        "pool_acts",
        "pool_seeds",
        "pool_hp_starts",
        "pool_uses_left",
        "pool_action_offsets",
        "pool_action_history",
        "mid_start_rng_state",
    ):
        if pk in loaded_env_replay:
            out[pk] = loaded_env_replay[pk]
    return out


def select_rank_ckpts_to_prune(
    ckpt_paths: list[Path],
    *,
    keep_last: int,
    milestone_every: int = 0,
    protected_rounds: set[int] | None = None,
    current_round: int | None = None,
) -> list[Path]:
    """Return old per-rank checkpoint files safe to delete while protecting rolling, milestone, and best rounds."""
    if keep_last <= 0 or not ckpt_paths:
        return []
    parsed: list[tuple[int, Path]] = []
    for p in ckpt_paths:
        try:
            rk = int(p.stem.split("_r")[-1])
        except ValueError:
            continue
        parsed.append((rk, p))
    parsed.sort(key=lambda item: item[0])
    rolling_pool = [item for item in parsed if current_round is None or item[0] <= current_round]
    recent_rounds = {rk for rk, _ in rolling_pool[-keep_last:]}
    prot = set(protected_rounds) if protected_rounds else set()
    if current_round is not None:
        prot.add(int(current_round))
    to_delete: list[Path] = []
    for rk, p in parsed:
        if rk in recent_rounds or rk in prot:
            continue
        if milestone_every > 0 and (rk % milestone_every == 0):
            continue
        to_delete.append(p)
    return to_delete


def _eval_rank_score(ev: dict[str, Any] | None) -> tuple[float, int] | None:
    if not isinstance(ev, dict) or ev.get("avg_reward") is None:
        return None
    rew = float(ev["avg_reward"])
    if not math.isfinite(rew):
        return None
    return (rew, int(ev.get("heart_wins", 0)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 From-Scratch Unified TeacherV2 + Wave-WMT v2.4 Trainer")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--search-start-round", type=int, default=6, help="First round to enable Wave-WMT search (0 = immediate)")
    ap.add_argument("--wmt-warmup-rounds", type=int, default=6, help="Rounds after search-start with eta=0 and wave floor")
    ap.add_argument("--num-envs", type=int, default=128)
    ap.add_argument("--horizon", type=int, default=256)
    ap.add_argument("--num-threads", type=int, default=24)
    ap.add_argument("--w-max", type=int, default=4, help="0 = pure no-search from-scratch baseline")
    ap.add_argument("--k-wave", type=int, default=4)
    ap.add_argument("--target-budget", type=float, default=6.0)
    ap.add_argument("--eta-init", type=float, default=0.00015)
    ap.add_argument("--s-adv-init", type=float, default=8.0)
    ap.add_argument("--prior-distill-coef", type=float, default=0.25)
    ap.add_argument("--backup-mode", type=str, default="kl_prior", choices=["kl_prior", "anchored_max"])
    ap.add_argument("--kl-backup-beta", type=float, default=10.0)
    ap.add_argument("--global-memory-readout", action="store_true", default=False)
    ap.add_argument("--is-ppo-on-searched", action="store_true", default=False, help="Run bounded IS-PPO on searched combat roots in addition to KL posterior distill")
    ap.add_argument("--is-ratio-cap", type=float, default=2.0)
    ap.add_argument("--lr-teacher", type=float, default=2.5e-4)
    ap.add_argument("--muon-lr", type=float, default=1.0e-3)
    ap.add_argument("--no-muon", action="store_true", default=False)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--muon-weight-decay", type=float, default=0.0)
    ap.add_argument("--lr-warmup-rounds", type=int, default=0)
    ap.add_argument("--lr-decay-start-round", type=int, default=0, help="Round at which cosine LR decay begins (0 = right after warmup)")
    ap.add_argument("--lr-decay-rounds", type=int, default=0, help="Cosine LR decay horizon (0 = constant LR after warmup)")
    ap.add_argument("--min-lr-ratio", type=float, default=0.15)
    ap.add_argument("--d-model", type=int, default=384)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--ffn-dim", type=int, default=1024)
    ap.add_argument("--compact-map-prefix", action="store_true", default=False, help="Summarize MapDAG into 2 reachable-future tokens in Static Prefix S (removes 55-node run-ID barcode while keeping full MAP action bindings)")
    ap.add_argument("--critic-d-model", type=int, default=256, help="Decoupled Critic d_model (active when --critic-n-layers > 0)")
    ap.add_argument("--critic-n-layers", type=int, default=0, help="Decoupled Critic Transformer layers (0 = share trunk with Actor; e.g. 4 for decoupled v27)")
    ap.add_argument("--critic-n-heads", type=int, default=4)
    ap.add_argument("--critic-ffn-dim", type=int, default=640)
    ap.add_argument("--lr-critic", type=float, default=3.0e-4, help="AdamW LR for decoupled Critic")
    ap.add_argument("--muon-lr-critic", type=float, default=1.0e-3, help="Muon LR for decoupled Critic blocks")
    ap.add_argument("--value-n-bins", type=int, default=64, help="HL-Gauss bin count (e.g. 128 for fine linear Act1..Heart resolution)")
    ap.add_argument("--value-symlog-scale", type=float, default=0.0, help="HL-Gauss symlog scale (0.0 = exact linear support matching linear Actor GAE)")
    ap.add_argument("--value-v-min", type=float, default=-0.05, help="HL-Gauss lower support bound (e.g. -0.002 for symlog_scale=0.010)")
    ap.add_argument("--value-v-max", type=float, default=1.85, help="HL-Gauss upper support bound")
    ap.add_argument("--value-sigma-ratio", type=float, default=0.75, help="HL-Gauss Gaussian smoothing sigma_ratio in bin-width units (e.g. 1.25 to avoid narrow-sigma collapse gradients)")
    ap.add_argument("--reward-preset", type=str, default="legacy_annealed", choices=["legacy_annealed", "static_heart25", "ad_ladder_v1"], help="Versioned reward preset shared across training & frozen eval ('ad_ladder_v1' = AlphaDefect-style progressive ladder; 'static_heart25' = ~25:1 Heart ratio)")
    ap.add_argument("--target-kl", type=float, default=0.0, help="End-of-epoch DDP-global Schulman k3 KL cap (0 = disabled; >0 stops next epoch when KL > 1.5 * target_kl)")
    ap.add_argument("--mid-start-frac", type=float, default=0.0, help="Fraction of training slots respawned from natural on-policy Act 2/3/4 entry pool (0.0 = 100%% Floor-1; e.g. 0.25 = 75%% Floor-1 / 25%% mid-start)")
    ap.add_argument("--mid-start-pool-size", type=int, default=1024, help="Per-rank FIFO capacity per Act bucket (Act 2/3/4) for natural mid-start pool")
    ap.add_argument("--mid-start-min-bucket", type=int, default=16, help="Linear ramp threshold per Act bucket to avoid overfitting sparse early entries")
    ap.add_argument("--mid-start-max-uses", type=int, default=8, help="Max forks per captured Act-entry snapshot before retiring (0 = unlimited)")
    ap.add_argument("--value-coef", type=float, default=1.0, help="Weight on HL-Gauss critic cross-entropy loss (1.0 for decoupled Critic)")
    ap.add_argument("--combat-value-weight", type=float, default=1.0, help="Relative multiplier on combat HL-Gauss v_loss vs upper/exit (e.g. 0.25 to prevent combat_vf trunk hijacking)")
    ap.add_argument("--combat-aux-coef", type=float, default=0.0, help="AlphaDefect-style training-only combat outcome (win BCE + post-combat HP MSE) auxiliary loss weight (0 = disabled)")
    ap.add_argument("--combat-aux-hp-weight", type=float, default=4.0, help="Relative weight on raw post-combat remaining HP MSE inside combat_aux loss")
    ap.add_argument("--max-grad-norm", type=float, default=5.0, help="Independent gradient-norm guardrail for AdamW and Muon parameter groups")
    ap.add_argument("--value-lr-mult", type=float, default=1.0, help="AdamW LR multiplier for value_head/value_token in shared-trunk mode")
    ap.add_argument("--max-total-steps", type=int, default=0, help="Optional hard cap on total env steps across all ranks (0 = disabled)")
    ap.add_argument("--ppo-epochs", type=int, default=1)
    ap.add_argument("--macro-batch", type=int, default=4096)
    ap.add_argument("--micro-batch", type=int, default=512)
    ap.add_argument("--combat-micro-batch", type=int, help="Additional row cap for combat PPO microbatches within each optimizer update")
    ap.add_argument("--no-32g-microbatch-caps", action="store_true", default=False, help="Disable 32GB-tuned 512/768/1024 microbatch auto-caps on high-VRAM GPUs (e.g. H100 80GB)")
    ap.add_argument("--upper-policy-weight", type=float, default=1.5)
    ap.add_argument("--ent-start", type=float, default=0.012)
    ap.add_argument("--ent-end", type=float, default=0.002)
    ap.add_argument("--ent-decay-start-round", type=int, default=1, help="Absolute round where linear entropy decay begins (1 = legacy R1)")
    ap.add_argument("--ent-decay-rounds", type=int, default=0, help="Entropy decay horizon from --ent-decay-start-round (0 = --rounds)")
    ap.add_argument("--combat-ent-scale", type=float, default=1.0, help="Multiplier on combat entropy bonus relative to --ent-start/--ent-end (e.g. 0.35)")
    ap.add_argument("--log-floor-start", type=float, default=0.002, help="Initial universal log-floor weight (decays linearly with entropy to --log-floor-end)")
    ap.add_argument("--log-floor-end", type=float, default=0.0, help="Final universal log-floor weight (0.0 = zero steady-state policy bias)")
    ap.add_argument("--ema-decay", type=float, default=0.0, help="Legacy fixed per-step EMA decay (0 = disabled; prefer --ema-sigma-rel)")
    ap.add_argument("--ema-sigma-rel", type=float, default=0.0, help="EDM2 Power-Function EMA relative width sigma_rel (0 = disabled, e.g. 0.06)")
    ap.add_argument("--gae-mode", type=str, default="single", choices=["single", "dual"])
    ap.add_argument("--shaping-a2-start", type=float, default=0.15, help="Smoothed frozen Act-2 clear rate threshold to begin decaying Act-1 shaping")
    ap.add_argument("--shaping-a2-full", type=float, default=0.55, help="Smoothed frozen Act-2 clear rate at which Act-1 shaping reaches --shaping-min-scale")
    ap.add_argument("--shaping-a3-start", type=float, default=0.08, help="Smoothed frozen Act-3 clear rate threshold to begin decaying Act-2 shaping")
    ap.add_argument("--shaping-a3-full", type=float, default=0.35, help="Smoothed frozen Act-3 clear rate at which Act-2 shaping reaches --shaping-min-scale")
    ap.add_argument("--shaping-hw-start", type=float, default=0.05, help="Smoothed frozen Heart-win rate threshold to begin decaying Act-3/Act-4 shaping")
    ap.add_argument("--shaping-hw-full", type=float, default=0.25, help="Smoothed frozen Heart-win rate at which all intermediate rewards reach --shaping-min-scale")
    ap.add_argument("--shaping-min-scale", type=float, default=0.0, help="Floor multiplier for intermediate shaping rewards (0.0 = pure terminal Heart win)")
    ap.add_argument("--shaping-max-drop", type=float, default=0.05, help="Max reduction in any stage reward scale per eval cycle")
    ap.add_argument("--shaping-init-scales", type=str, default="", help="Optional comma-separated 'a1,a2,a3' initial stage scales applied once when start_round == --shaping-init-at-round (e.g. '0.0,0.6967802427155247,1.0' to avoid inheriting a pre-save eval cliff)")
    ap.add_argument("--shaping-init-at-round", type=int, default=0, help="Exact start_round at which --shaping-init-scales applies once (prevents re-overriding scales on later resumes)")
    ap.add_argument("--pure-heart-reward", action="store_true", default=False, help="Immediately zero all intermediate shaping rewards (act1/act2/act3/floor/key=0, heart_bonus=1.0, keep force_last_chance_keys)")
    ap.add_argument("--ref-teacher-ckpt", type=str, default="", help="Frozen reference TeacherV2 checkpoint for forward-KL policy anchoring D_KL(pi_ref || pi_theta)")
    ap.add_argument("--critic-recalib-until-round", type=int, default=0, help="Inclusive round boundary for Stage-1 policy-preserving Critic recalibration (pg_weight=0, forward-KL locked to --ref-teacher-ckpt; 0=disabled)")
    ap.add_argument("--recalib-kl-coef", type=float, default=1.0, help="Forward-KL weight to --ref-teacher-ckpt during Stage-1 Critic recalibration")
    ap.add_argument("--ref-kl-coef", type=float, default=0.0, help="Forward-KL weight to --ref-teacher-ckpt during Stage-2 PPO (r > --critic-recalib-until-round)")
    ap.add_argument("--ref-kl-end", type=float, default=None, help="Final Stage-2 forward-KL weight at --rounds (linear decay from --ref-kl-coef; default: constant)")
    ap.add_argument("--combat-lambda", type=float, default=0.95)
    ap.add_argument("--combat-value-lambda", type=float, default=None, help="Decoupled critic GAE lambda inside combat (default: matches --combat-lambda)")
    ap.add_argument("--outer-lambda", type=float, default=0.95)
    ap.add_argument("--outer-value-lambda", type=float, default=0.985)
    ap.add_argument("--no-skip-trivial-upper-lambda", action="store_true", default=False)
    ap.add_argument("--no-group-by-prefix", action="store_true", default=False)
    ap.add_argument("--compile-train", action="store_true", default=False)
    ap.add_argument("--compile-infer", action="store_true", default=False)
    ap.add_argument("--lr-wmt", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--eval-seed", type=int, default=900000000001)
    ap.add_argument("--eval-every", type=int, default=15)
    ap.add_argument("--save-every", type=int, default=0, help="Lossless checkpoint cadence (0 = --eval-every)")
    ap.add_argument("--keep-last-rank-ckpts", type=int, default=3, help="Retain last N per-rank resumable ckpts (0 = keep all)")
    ap.add_argument("--keep-milestone-every", type=int, default=90, help="Permanently retain per-rank resumable ckpts at multiples of this round (0 = disable)")
    ap.add_argument("--profile-timing", action="store_true", default=False, help="Print detailed per-phase timing breakdown every round")
    ap.add_argument("--resume-dir", type=str, default="", help="Directory containing rank{r}/stage2_rXXX.pt checkpoints")
    ap.add_argument("--resume-round", type=int, default=0, help="Specific round to resume (0 = latest)")
    ap.add_argument("--init-from-ckpt", type=str, default="", help="Warm-start teacher (and matching ctrl) weights from a standalone checkpoint file at round 1")
    ap.add_argument("--reset-wmt-on-resume", action="store_true", default=False, help="Keep fresh WMT/eta when forking from a no-search checkpoint")
    ap.add_argument("--allow-opt-reset", action="store_true", default=False, help="Allow resetting AdamW/Muon state if resuming a legacy param-group checkpoint")
    ap.add_argument("--allow-env-reset", action="store_true", default=False, help="Allow env reset if checkpoint lacks env_replay")
    ap.add_argument("--eval-only-ckpt", type=str, default="", help="Run paired NO-SEARCH + WAVE-WMT eval on a saved Stage2 checkpoint and exit")
    ap.add_argument("--eval-json", type=str, default="", help="Output JSON path for --eval-only-ckpt (includes per-seed outcomes)")
    args = ap.parse_args()
    if args.combat_micro_batch is not None and args.combat_micro_batch < 1:
        ap.error("--combat-micro-batch must be positive")
    if not math.isfinite(args.combat_ent_scale) or args.combat_ent_scale < 0.0:
        ap.error("--combat-ent-scale must be finite and non-negative")
    if not math.isfinite(args.ema_decay) or not (0.0 <= args.ema_decay < 1.0):
        ap.error("--ema-decay must be finite and in [0.0, 1.0)")
    if not math.isfinite(args.ema_sigma_rel) or not (0.0 <= args.ema_sigma_rel < 0.28):
        ap.error("--ema-sigma-rel must be finite and in [0.0, 0.28)")
    if args.ema_decay > 0.0 and args.ema_sigma_rel > 0.0:
        ap.error("Specify either --ema-sigma-rel or --ema-decay, not both")
    if not math.isfinite(args.value_sigma_ratio) or args.value_sigma_ratio <= 0.0:
        ap.error("--value-sigma-ratio must be finite and positive")
    if not math.isfinite(args.value_v_min) or not math.isfinite(args.value_v_max) or args.value_v_min >= args.value_v_max:
        ap.error("--value-v-min must be finite and strictly less than --value-v-max")
    if not math.isfinite(args.mid_start_frac) or not (0.0 <= args.mid_start_frac < 1.0):
        ap.error("--mid-start-frac must be finite and in [0.0, 1.0)")
    if args.mid_start_pool_size < 1 or args.mid_start_min_bucket < 1 or args.mid_start_max_uses < 0:
        ap.error("--mid-start-pool-size and --mid-start-min-bucket must be >= 1 and --mid-start-max-uses >= 0")
    if not math.isfinite(args.combat_value_weight) or args.combat_value_weight < 0.0:
        ap.error("--combat-value-weight must be finite and non-negative")
    if not math.isfinite(args.combat_aux_coef) or args.combat_aux_coef < 0.0:
        ap.error("--combat-aux-coef must be finite and non-negative")
    if not math.isfinite(args.combat_aux_hp_weight) or args.combat_aux_hp_weight < 0.0:
        ap.error("--combat-aux-hp-weight must be finite and non-negative")
    if args.combat_aux_coef > 0.0 and args.critic_n_layers > 0:
        ap.error("--combat-aux-coef > 0 is unsupported with decoupled critic (--critic-n-layers > 0)")
    if not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0.0:
        ap.error("--max-grad-norm must be finite and positive")
    if args.combat_value_lambda is not None and (not math.isfinite(args.combat_value_lambda) or not (0.0 <= args.combat_value_lambda <= 1.0)):
        ap.error("--combat-value-lambda must be finite and in [0.0, 1.0]")
    if args.critic_n_layers < 0:
        ap.error("--critic-n-layers must be >= 0")
    if args.eval_every <= 0:
        ap.error("--eval-every must be positive")
    if args.keep_milestone_every < 0:
        ap.error("--keep-milestone-every must be >= 0")
    if args.pure_heart_reward and args.shaping_min_scale != 0.0:
        ap.error("--pure-heart-reward requires --shaping-min-scale 0.0")
    if is_static_reward_preset(args.reward_preset) and (args.pure_heart_reward or args.shaping_init_scales or args.shaping_init_at_round):
        ap.error(f"--reward-preset {args.reward_preset} cannot be combined with --pure-heart-reward or --shaping-init-scales")
    if not math.isfinite(args.target_kl) or args.target_kl < 0.0:
        ap.error("--target-kl must be finite and >= 0")
    parsed_shaping_init: tuple[float, float, float] | None = None
    if args.shaping_init_scales or args.shaping_init_at_round:
        if not (args.shaping_init_scales and args.shaping_init_at_round > 0):
            ap.error("--shaping-init-scales and --shaping-init-at-round (>0) must be specified together")
        if args.pure_heart_reward:
            ap.error("Cannot combine --pure-heart-reward with --shaping-init-scales")
        parts = [p.strip() for p in args.shaping_init_scales.split(",")]
        if len(parts) != 3:
            ap.error(f"--shaping-init-scales must be 'a1,a2,a3', got {args.shaping_init_scales!r}")
        try:
            s_vals = tuple(float(p) for p in parts)
        except ValueError as exc:
            ap.error(f"Invalid --shaping-init-scales {args.shaping_init_scales!r}: {exc}")
        if not all(math.isfinite(v) for v in s_vals):
            ap.error(f"Non-finite --shaping-init-scales: {s_vals}")
        if not (args.shaping_min_scale - 1e-12 <= s_vals[0] <= s_vals[1] + 1e-12 and s_vals[1] <= s_vals[2] + 1e-12 and s_vals[2] <= 1.0 + 1e-12):
            ap.error(f"--shaping-init-scales must satisfy min_scale <= a1 <= a2 <= a3 <= 1.0, got {s_vals}")
        parsed_shaping_init = (s_vals[0], s_vals[1], s_vals[2])
    if args.critic_recalib_until_round < 0:
        ap.error("--critic-recalib-until-round must be >= 0")
    if args.ent_decay_start_round < 1:
        ap.error("--ent-decay-start-round must be >= 1")
    if not math.isfinite(args.recalib_kl_coef) or args.recalib_kl_coef < 0.0:
        ap.error("--recalib-kl-coef must be finite and non-negative")
    if not math.isfinite(args.ref_kl_coef) or args.ref_kl_coef < 0.0:
        ap.error("--ref-kl-coef must be finite and non-negative")
    if args.ref_kl_end is not None and (not math.isfinite(args.ref_kl_end) or args.ref_kl_end < 0.0):
        ap.error("--ref-kl-end must be finite and non-negative")
    need_ref_for_recalib = args.critic_recalib_until_round > 0 and args.recalib_kl_coef > 0.0
    need_ref_for_ppo = args.ref_kl_coef > 0.0 or (args.ref_kl_end is not None and args.ref_kl_end > 0.0)
    if (need_ref_for_recalib or need_ref_for_ppo) and not args.ref_teacher_ckpt:
        ap.error("--ref-teacher-ckpt is required when --recalib-kl-coef > 0 (with --critic-recalib-until-round > 0) or --ref-kl-coef/--ref-kl-end > 0")
    steps_per_rank_plan = int(args.num_envs) * int(args.horizon)
    n_groups_plan = max(1, (steps_per_rank_plan + int(args.macro_batch) - 1) // int(args.macro_batch))
    if not args.no_group_by_prefix and int(args.num_envs) < n_groups_plan:
        ap.error(
            f"Slot-grouped macrobatches require --num-envs ({args.num_envs}) >= planned macrobatch groups "
            f"({n_groups_plan} = ceil({args.num_envs}*{args.horizon}/{args.macro_batch})); increase --num-envs or --macro-batch."
        )
    eff_shaping_min_scale = 1.0 if is_static_reward_preset(args.reward_preset) else args.shaping_min_scale
    annealer = IntermediateRewardAnnealer(
        a2_start=args.shaping_a2_start,
        a2_full=args.shaping_a2_full,
        a3_start=args.shaping_a3_start,
        a3_full=args.shaping_a3_full,
        hw_start=args.shaping_hw_start,
        hw_full=args.shaping_hw_full,
        min_scale=eff_shaping_min_scale,
        max_drop=args.shaping_max_drop,
    )

    if args.resume_dir and not args.eval_only_ckpt:
        from .stage2_launch import admit_worker
        args.resume_round = admit_worker(args)

    rank, world_size, local_rank = _init_ddp()
    is_main = rank == 0
    os.makedirs(args.out_dir, exist_ok=True)
    rank_dir = os.path.join(args.out_dir, f"rank{rank}")
    os.makedirs(rank_dir, exist_ok=True)
    torch.manual_seed(args.seed + rank * 1009)
    np.random.seed(args.seed + rank * 1009)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")

    try:
        if args.eval_only_ckpt:
            ck = torch.load(args.eval_only_ckpt, map_location=device, weights_only=False)
            ck_obs_v = ck.get("obs_version")
            if ck_obs_v is not None and int(ck_obs_v) != int(C.OBS_VERSION):
                raise RuntimeError(
                    f"Stage2 eval-only obs_version mismatch for {args.eval_only_ckpt}: "
                    f"checkpoint has v{ck_obs_v}, native is v{int(C.OBS_VERSION)}."
                )
            unknown_m = sorted(k for k in ck.get("mcfg", {}) if k not in ModelConfig.__dataclass_fields__)
            if unknown_m:
                raise RuntimeError(
                    f"Stage2 eval-only schema mismatch for {args.eval_only_ckpt}: obsolete ModelConfig keys {unknown_m}."
                )
            unknown_w = sorted(k for k in ck.get("wcfg", {}) if k not in WMTConfig.__dataclass_fields__)
            if unknown_w:
                raise RuntimeError(
                    f"Stage2 eval-only schema mismatch for {args.eval_only_ckpt}: obsolete WMTConfig keys {unknown_w}."
                )
            m_dict_e = dict(ck["mcfg"])
            if "card_meta_dim" not in m_dict_e:
                m_dict_e["card_meta_dim"] = (
                    int(ck["teacher"]["upper_obj_card_meta_proj.weight"].shape[1])
                    if "upper_obj_card_meta_proj.weight" in ck["teacher"]
                    else 0
                )
            if "value_symlog_scale" not in m_dict_e:
                m_dict_e["value_symlog_scale"] = 0.20
            if "value_v_min" not in m_dict_e:
                m_dict_e["value_v_min"] = -0.05
            if "value_v_max" not in m_dict_e:
                m_dict_e["value_v_max"] = 2.05
            if "value_sigma_ratio" not in m_dict_e:
                m_dict_e["value_sigma_ratio"] = 0.75
            mcfg_e = ModelConfig(**m_dict_e)
            eval_reward_preset_e = str(ck.get("reward_preset", "legacy_annealed"))
            eval_reward_settings_e = get_reward_preset(eval_reward_preset_e)
            wcfg_dict = dict(ck["wcfg"])
            wcfg_dict["max_nodes"] = max(int(wcfg_dict.get("max_nodes", 4)), 1 + args.w_max * args.k_wave + 2)
            wcfg_e = WMTConfig(**wcfg_dict)
            teacher_e = TeacherV2(mcfg_e).to(device)
            ctrl_e = WaveWMTController(wcfg_e, s_adv_init=args.s_adv_init).to(device)
            teacher_e.load_state_dict(ck["teacher"], strict=True)
            ctrl_e.load_state_dict(ck["ctrl"], strict=True)
            eta_e = float(ck.get("eta", args.eta_init))
            ev0 = evaluate_stage2_whole_game(
                teacher_e, ctrl_e, games=args.eval_games, slots=128, seed=args.eval_seed,
                w_max=0, k_wave=args.k_wave, eta=0.0, device=device, use_bf16=use_bf16,
                num_threads=args.num_threads, rank=rank, world_size=world_size, return_episodes=True,
                reward_settings=eval_reward_settings_e,
            )
            expected_seeds = list(range(int(args.eval_seed), int(args.eval_seed) + int(args.eval_games)))
            assert [e["seed"] for e in ev0["episodes"]] == expected_seeds, "NO-SEARCH seed cohort mismatch!"
            ev0_ema = None
            if ck.get("teacher_ema") is not None:
                ema_ck = ck["teacher_ema"]
                ema_sr = float(ema_ck.get("sigma_rel", 0.0))
                ema_e = (
                    TeacherEMA(teacher_e, sigma_rel=ema_sr)
                    if ema_sr > 0.0
                    else TeacherEMA(teacher_e, decay=float(ema_ck.get("decay", 0.998)))
                )
                ema_e.load_state_dict(ema_ck)
                with ema_e.apply_to(teacher_e):
                    ev0_ema = evaluate_stage2_whole_game(
                        teacher_e, ctrl_e, games=args.eval_games, slots=128, seed=args.eval_seed,
                        w_max=0, k_wave=args.k_wave, eta=0.0, device=device, use_bf16=use_bf16,
                        num_threads=args.num_threads, rank=rank, world_size=world_size, return_episodes=True,
                        reward_settings=eval_reward_settings_e,
                    )
                assert [e["seed"] for e in ev0_ema["episodes"]] == expected_seeds, "NO-SEARCH-EMA seed cohort mismatch!"
            evw = None
            if args.w_max > 0:
                if ck.get("critic") is not None:
                    raise RuntimeError(
                        f"Eval-only search (--w-max {args.w_max}) is unsupported on decoupled-Critic checkpoint {args.eval_only_ckpt}; pass --w-max 0."
                    )
                evw = evaluate_stage2_whole_game(
                    teacher_e, ctrl_e, games=args.eval_games, slots=128, seed=args.eval_seed,
                    w_max=args.w_max, k_wave=args.k_wave, eta=eta_e, device=device, use_bf16=use_bf16,
                    num_threads=args.num_threads, rank=rank, world_size=world_size, return_episodes=True,
                    reward_settings=eval_reward_settings_e,
                )
                assert [e["seed"] for e in evw["episodes"]] == expected_seeds, "WAVE-WMT seed cohort mismatch!"
            if is_main:
                msg = (
                    f"[EVAL-ONLY {args.eval_only_ckpt} | g1468={wcfg_e.global_memory_readout} eta={eta_e:.6f} thr={args.num_threads}]\n"
                    f"  NO-SEARCH: A1={ev0['act1_clears']}/{ev0['games']} ({100*ev0['act1_clears']/ev0['games']:.1f}%) "
                    f"A2={ev0['act2_clears']} A3={ev0['act3_clears']} HW={ev0['heart_wins']} fl={ev0['avg_floor']:.2f} rew={ev0['avg_reward']:.4f} ({ev0['wall_s']:.1f}s)"
                )
                if ev0_ema is not None:
                    msg += (
                        f"\n  EMA-EVAL : A1={ev0_ema['act1_clears']}/{ev0_ema['games']} ({100*ev0_ema['act1_clears']/ev0_ema['games']:.1f}%) "
                        f"A2={ev0_ema['act2_clears']} A3={ev0_ema['act3_clears']} HW={ev0_ema['heart_wins']} fl={ev0_ema['avg_floor']:.2f} rew={ev0_ema['avg_reward']:.4f} ({ev0_ema['wall_s']:.1f}s)"
                    )
                if evw is not None:
                    msg += (
                        f"\n  WAVE-WMT : A1={evw['act1_clears']}/{evw['games']} ({100*evw['act1_clears']/evw['games']:.1f}%) "
                        f"A2={evw['act2_clears']} A3={evw['act3_clears']} HW={evw['heart_wins']} fl={evw['avg_floor']:.2f} rew={evw['avg_reward']:.4f} | "
                        f"nodes={evw['avg_nodes']:.2f} zero={evw['pct_zero']:.1f}% flip={evw['flip_pct']:.1f}% ({evw['wall_s']:.1f}s)"
                    )
                print(msg, flush=True)
                if args.eval_json:
                    os.makedirs(os.path.dirname(os.path.abspath(args.eval_json)), exist_ok=True)
                    payload: dict[str, Any] = {
                        "ckpt": args.eval_only_ckpt,
                        "round": int(ck.get("round", -1)),
                        "global_memory_readout": bool(wcfg_e.global_memory_readout),
                        "eta": eta_e,
                        "eval_seed": int(args.eval_seed),
                        "eval_games": int(args.eval_games),
                        "num_threads": int(args.num_threads),
                        "no_search": ev0,
                    }
                    if ev0_ema is not None:
                        payload["no_search_ema"] = ev0_ema
                    if evw is not None:
                        payload["wave_wmt"] = evw
                    with open(args.eval_json, "w") as f:
                        json.dump(payload, f, indent=2)
            return

        if args.resume_dir and args.init_from_ckpt:
            raise ValueError("Cannot combine --resume-dir and --init-from-ckpt")

        # Resolve checkpoint ModelConfig up front when resuming or warm-starting so legacy checkpoints
        # (e.g. card_meta_dim=0 or different d_model/n_layers) deserialize without shape mismatch.
        preloaded_ck: dict[str, Any] | None = None
        preloaded_ckpt_p: Path | None = None
        if args.init_from_ckpt:
            preloaded_ckpt_p = Path(args.init_from_ckpt)
            if is_main or world_size == 1:
                preloaded_ck = torch.load(preloaded_ckpt_p, map_location="cpu", weights_only=False)
        elif args.resume_dir:
            src_root = Path(args.resume_dir)
            src_rdir = src_root / f"rank{rank}"
            if args.resume_round > 0:
                target_round = int(args.resume_round)
            else:
                manifest_p = src_root / "latest_committed.json"
                if manifest_p.exists():
                    man = json.loads(manifest_p.read_text())
                    if int(man.get("world_size", world_size)) != world_size:
                        raise RuntimeError(
                            f"DDP resume world_size mismatch: checkpoint has {man.get('world_size')}, current is {world_size}"
                        )
                    target_round = int(man["round"])
                elif world_size > 1:
                    raise FileNotFoundError(
                        f"Missing {manifest_p} for multi-rank DDP resume; pass explicit --resume-round to avoid rank divergence."
                    )
                else:
                    cands = sorted(
                        src_rdir.glob("stage2_r*.pt"),
                        key=lambda p: int(p.stem.split("_r")[-1]),
                    )
                    if not cands:
                        raise FileNotFoundError(f"No stage2_r*.pt checkpoints found in {src_rdir}")
                    target_round = int(cands[-1].stem.split("_r")[-1])
            preloaded_ckpt_p = src_rdir / f"stage2_r{target_round:03d}.pt"
            preloaded_ck = torch.load(preloaded_ckpt_p, map_location="cpu", weights_only=False)

        mcfg_dict: dict[str, Any] = {
            "d_model": int(args.d_model),
            "n_layers": int(args.n_layers),
            "n_heads": int(args.n_heads),
            "ffn_dim": int(args.ffn_dim),
            "player_flt_dim": int(C.PLAYER_FLT_DIM),
            "select_task_vocab": int(C.SELECT_TASK_VOCAB),
            "card_meta_dim": int(getattr(C, "CARD_META_DIM", 0)),
            "value_n_bins": int(args.value_n_bins),
            "value_symlog_scale": float(args.value_symlog_scale),
            "value_v_min": float(args.value_v_min),
            "value_v_max": float(args.value_v_max),
            "value_sigma_ratio": float(args.value_sigma_ratio),
            "compact_map_prefix": bool(args.compact_map_prefix),
            "combat_aux_head": bool(args.combat_aux_coef > 0.0),
        }
        if preloaded_ck is not None and isinstance(preloaded_ck.get("mcfg"), dict):
            ck_m = dict(preloaded_ck["mcfg"])
            if "card_meta_dim" not in ck_m:
                t_sd = preloaded_ck.get("teacher") or {}
                ck_m["card_meta_dim"] = (
                    int(t_sd["upper_obj_card_meta_proj.weight"].shape[1])
                    if "upper_obj_card_meta_proj.weight" in t_sd
                    else 0
                )
            if "value_symlog_scale" not in ck_m:
                ck_m["value_symlog_scale"] = 0.20
            if "value_v_min" not in ck_m:
                ck_m["value_v_min"] = -0.05
            if "value_v_max" not in ck_m:
                ck_m["value_v_max"] = 2.05
            if "value_sigma_ratio" not in ck_m:
                ck_m["value_sigma_ratio"] = 0.75
            if "compact_map_prefix" not in ck_m:
                ck_m["compact_map_prefix"] = False
            if "combat_aux_head" not in ck_m:
                ck_m["combat_aux_head"] = False
            mcfg_dict.update(ck_m)

        decoupled_critic = int(args.critic_n_layers) > 0
        if preloaded_ck is not None and args.resume_dir:
            decoupled_critic = preloaded_ck.get("critic") is not None
            ck_rpreset = str(preloaded_ck.get("reward_preset", "legacy_annealed"))
            if ck_rpreset != str(args.reward_preset):
                raise RuntimeError(
                    f"Resume reward_preset mismatch: checkpoint has {ck_rpreset!r}, CLI requested {args.reward_preset!r}."
                )
        cm_dict: dict[str, Any] | None = None
        if decoupled_critic:
            cm_dict = {
                "d_model": int(args.critic_d_model),
                "n_layers": int(args.critic_n_layers),
                "n_heads": int(args.critic_n_heads),
                "ffn_dim": int(args.critic_ffn_dim),
                "player_flt_dim": int(C.PLAYER_FLT_DIM),
                "select_task_vocab": int(C.SELECT_TASK_VOCAB),
                "card_meta_dim": int(mcfg_dict["card_meta_dim"]),
                "value_n_bins": int(args.value_n_bins),
                "value_symlog_scale": float(args.value_symlog_scale),
                "value_v_min": float(args.value_v_min),
                "value_v_max": float(args.value_v_max),
                "value_sigma_ratio": float(args.value_sigma_ratio),
                "compact_map_prefix": bool(args.compact_map_prefix),
            }
            if preloaded_ck is not None and isinstance(preloaded_ck.get("critic_mcfg"), dict):
                cm_ck = dict(preloaded_ck["critic_mcfg"])
                if "value_v_min" not in cm_ck:
                    cm_ck["value_v_min"] = -0.05
                if "value_sigma_ratio" not in cm_ck:
                    cm_ck["value_sigma_ratio"] = 0.75
                if "compact_map_prefix" not in cm_ck:
                    cm_ck["compact_map_prefix"] = False
                cm_dict.update(cm_ck)
        if world_size > 1 and args.init_from_ckpt:
            obj_list = [mcfg_dict, decoupled_critic, cm_dict]
            dist.broadcast_object_list(obj_list, src=0)
            mcfg_dict, decoupled_critic, cm_dict = obj_list
        if decoupled_critic and args.w_max > 0:
            raise ValueError(
                f"Decoupled Critic requires pure zero-search training (--w-max 0), got --w-max {args.w_max}"
            )
        if args.combat_aux_coef > 0.0 and not bool(mcfg_dict.get("combat_aux_head", False)):
            raise RuntimeError(
                "Cannot enable --combat-aux-coef > 0 when resuming/warm-starting a checkpoint built with combat_aux_head=False"
            )
        if args.critic_recalib_until_round > 0 and (not decoupled_critic) and (not args.ref_teacher_ckpt or args.recalib_kl_coef <= 0.0):
            raise ValueError(
                "Shared-trunk Stage-1 Critic recalibration (--critic-recalib-until-round > 0) requires --ref-teacher-ckpt and --recalib-kl-coef > 0 to preserve policy."
            )
        critic_mcfg: ModelConfig | None = ModelConfig(**cm_dict) if (decoupled_critic and cm_dict is not None) else None

        steps_per_round = int(world_size) * int(args.num_envs) * int(args.horizon)
        resume_start_round = (int(preloaded_ck["round"]) + 1) if (args.resume_dir and preloaded_ck is not None) else 1
        prior_steps = 0
        if args.resume_dir and resume_start_round > 1:
            rjsonl = Path(args.resume_dir) / "rounds.jsonl"
            if rjsonl.is_file():
                try:
                    target_r = resume_start_round - 1
                    for ln in rjsonl.read_text().splitlines():
                        if not ln.strip():
                            continue
                        rec_r = json.loads(ln)
                        if int(rec_r.get("round", -1)) == target_r and "global_timesteps" in rec_r:
                            prior_steps = int(rec_r["global_timesteps"])
                except Exception:
                    prior_steps = 0
            if prior_steps <= 0:
                prior_steps = (resume_start_round - 1) * steps_per_round
        remaining_rounds = max(0, int(args.rounds) - resume_start_round + 1)
        planned_total_steps = prior_steps + remaining_rounds * steps_per_round
        if args.max_total_steps > 0 and planned_total_steps > int(args.max_total_steps):
            raise ValueError(
                f"Planned total env steps ({planned_total_steps:,}) exceeds --max-total-steps ({args.max_total_steps:,}); "
                f"reduce --rounds, --num-envs, or --horizon."
            )

        mcfg = ModelConfig(**mcfg_dict)
        wcfg = WMTConfig(
            d_model=256,
            n_layers=2,
            n_heads=8,
            ffn_dim=680,
            d_node_in=mcfg.d_model,
            d_act_in=mcfg.d_model,
            max_nodes=max(4, 1 + args.w_max * args.k_wave + 2),
            global_memory_readout=bool(args.global_memory_readout),
        )
        teacher = TeacherV2(mcfg).to(device)
        if args.w_max == 0:
            # Pure zero-search training: freeze dead search-only modules so AdamW/EMA/DDP skip 3.1M unused params.
            for dead_attr in ("search_feat_proj", "fusion_blocks", "fusion_head", "budget_head"):
                mod = getattr(teacher, dead_attr, None)
                if isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad_(False)
        critic: TeacherV2 | None = None
        opt_critic_adam: torch.optim.AdamW | None = None
        opt_critic_muon: PureFloat32Muon | None = None
        if decoupled_critic:
            assert critic_mcfg is not None
            # Actor never updates its own value_head or value_token when Critic is decoupled
            for p in teacher.value_head.parameters():
                p.requires_grad_(False)
            teacher.value_token.requires_grad_(False)
            critic = TeacherV2(critic_mcfg).to(device)
            for dead_c_attr in (
                "upper_policy_head",
                "combat_prior_head",
                "search_feat_proj",
                "fusion_blocks",
                "fusion_head",
                "budget_head",
            ):
                mod = getattr(critic, dead_c_attr, None)
                if isinstance(mod, nn.Module):
                    for p in mod.parameters():
                        p.requires_grad_(False)
        if not args.resume_dir and not args.init_from_ckpt:
            # Calibrate fresh value-head bias prior to initial floor reward scale (~3 floors at R1),
            # avoiding multi-bin symlog mismatch under static_heart25 without altering restored checkpoints.
            init_val_prior = 3.0 * float(get_reward_preset(args.reward_preset).floor_reward)
            teacher.value_head.reset_prior_bias(init_val_prior)
            if critic is not None:
                critic.value_head.reset_prior_bias(init_val_prior)
        ctrl = WaveWMTController(wcfg, s_adv_init=args.s_adv_init).to(device)
        opt_adam, opt_muon, opt_wmt = build_stage2_optimizers(
            teacher,
            ctrl,
            lr_teacher=args.lr_teacher,
            muon_lr=args.muon_lr,
            lr_wmt=args.lr_wmt,
            weight_decay=args.weight_decay,
            muon_weight_decay=args.muon_weight_decay,
            use_muon=not args.no_muon,
            value_lr_mult=(1.0 if decoupled_critic else args.value_lr_mult),
        )
        if decoupled_critic:
            assert critic is not None
            opt_critic_adam, opt_critic_muon = build_critic_optimizers(
                critic,
                lr_critic=args.lr_critic,
                muon_lr_critic=args.muon_lr_critic,
                weight_decay=args.weight_decay,
                muon_weight_decay=args.muon_weight_decay,
                use_muon=not args.no_muon,
            )
        val_owner = critic if decoupled_critic else teacher
        assert val_owner is not None

        eta = float(args.eta_init)
        start_round = 1
        loaded_env_replay: dict[str, Any] | None = None
        loaded_rng_state: dict[str, Any] | None = None
        loaded_ema_state: dict[str, Any] | None = None
        loaded_adv_scale_state: dict[str, Any] | None = None
        loaded_adv_norm_version: str | None = None
        loaded_ref_anchor: dict[str, Any] | None = None
        if args.init_from_ckpt:
            src_round = "?"
            if is_main:
                ck_init = preloaded_ck
                assert ck_init is not None
                ck_obs_v = ck_init.get("obs_version")
                if ck_obs_v is not None and int(ck_obs_v) != int(C.OBS_VERSION):
                    raise RuntimeError(
                        f"--init-from-ckpt obs_version mismatch: ckpt has v{ck_obs_v}, native is v{int(C.OBS_VERSION)}"
                    )
                ck_critic = ck_init.get("critic_schema")
                loading_critic = (not decoupled_critic) or (ck_init.get("critic") is not None)
                if loading_critic and ck_critic is not None and str(ck_critic) != val_owner.value_head.schema_id:
                    raise RuntimeError(
                        f"--init-from-ckpt critic_schema mismatch: ckpt has {ck_critic!r}, expected {val_owner.value_head.schema_id!r}"
                    )
                teacher.load_state_dict(ck_init["teacher"])
                if decoupled_critic and critic is not None and ck_init.get("critic") is not None:
                    critic.load_state_dict(ck_init["critic"])
                ctrl_sd = ck_init.get("ctrl")
                if isinstance(ctrl_sd, dict):
                    cur_sd = ctrl.state_dict()
                    if (
                        set(ctrl_sd.keys()) == set(cur_sd.keys())
                        and all(ctrl_sd[k].shape == cur_sd[k].shape for k in cur_sd)
                    ):
                        ctrl.load_state_dict(ctrl_sd)
                src_round = str(ck_init.get("round", "?"))
            if world_size > 1:
                _broadcast_module(teacher, src=0)
                if decoupled_critic and critic is not None:
                    _broadcast_module(critic, src=0)
                _broadcast_module(ctrl, src=0)
            if is_main:
                print(
                    f"[Wave-WMT Stage2] warm-started teacher weights from {args.init_from_ckpt} "
                    f"(source_round={src_round})",
                    flush=True,
                )
        elif args.resume_dir:
            ckpt_p = preloaded_ckpt_p
            ck = preloaded_ck
            assert ckpt_p is not None and ck is not None
            ck_obs_v = ck.get("obs_version")
            if ck_obs_v is not None and int(ck_obs_v) != int(C.OBS_VERSION):
                raise RuntimeError(
                    f"Resume obs_version mismatch for {ckpt_p}: checkpoint has v{ck_obs_v}, native is v{int(C.OBS_VERSION)}"
                )
            ck_critic = ck.get("critic_schema")
            if ck_critic is not None and str(ck_critic) != val_owner.value_head.schema_id:
                raise RuntimeError(
                    f"Resume critic_schema mismatch for {ckpt_p}: checkpoint has {ck_critic!r}, expected {val_owner.value_head.schema_id!r}"
                )
            annealer.load_state_dict(ck.get("reward_annealer"))
            if parsed_shaping_init is not None and (int(ck["round"]) + 1) == int(args.shaping_init_at_round):
                annealer.reset_scales(*parsed_shaping_init)
                if is_main:
                    print(
                        f"[Wave-WMT Stage2] applied --shaping-init-scales={parsed_shaping_init} at start_round={int(ck['round']) + 1}",
                        flush=True,
                    )
            annealer.recompute_targets()
            teacher.load_state_dict(ck["teacher"])
            if decoupled_critic and critic is not None:
                if ck.get("critic") is None:
                    raise RuntimeError(f"Resume checkpoint {ckpt_p} missing decoupled 'critic' state_dict")
                critic.load_state_dict(ck["critic"])
                if "opt_critic_adam" in ck and ck["opt_critic_adam"] is not None and opt_critic_adam is not None:
                    _load_adamw_state_preserve_fused(opt_critic_adam, ck["opt_critic_adam"])
                if opt_critic_muon is not None and ck.get("opt_critic_muon") is not None:
                    opt_critic_muon.load_state_dict(ck["opt_critic_muon"])
            if "opt_adam" in ck:
                try:
                    _load_adamw_state_preserve_fused(opt_adam, ck["opt_adam"])
                except ValueError as exc:
                    if not args.allow_opt_reset:
                        raise RuntimeError(
                            f"AdamW state mismatch when resuming {ckpt_p} ({exc}); pass --allow-opt-reset to reinitialize optimizer state."
                        ) from exc
                    if is_main:
                        print(f"[Wave-WMT Stage2 DDP] WARNING: reset opt_adam due to legacy param-group mismatch ({exc})", flush=True)
            if opt_muon is not None and ck.get("opt_muon") is not None:
                try:
                    opt_muon.load_state_dict(ck["opt_muon"])
                except ValueError as exc:
                    if not args.allow_opt_reset:
                        raise RuntimeError(
                            f"Muon state mismatch when resuming {ckpt_p} ({exc}); pass --allow-opt-reset to reinitialize optimizer state."
                        ) from exc
                    if is_main:
                        print(f"[Wave-WMT Stage2 DDP] WARNING: reset opt_muon due to legacy param-group mismatch ({exc})", flush=True)
            if args.reset_wmt_on_resume:
                if world_size > 1:
                    _broadcast_module(ctrl, src=0)
            else:
                ctrl.load_state_dict(ck["ctrl"])
                if "opt_wmt" in ck:
                    try:
                        _load_adamw_state_preserve_fused(opt_wmt, ck["opt_wmt"])
                    except ValueError as exc:
                        if not args.allow_opt_reset:
                            raise RuntimeError(
                                f"WMT AdamW state mismatch when resuming {ckpt_p} ({exc}); pass --allow-opt-reset to reinitialize optimizer state."
                            ) from exc
                        if is_main:
                            print(f"[Wave-WMT Stage2 DDP] WARNING: reset opt_wmt due to legacy param-group mismatch ({exc})", flush=True)
                eta = float(ck.get("eta", eta))
            start_round = int(ck["round"]) + 1
            loaded_ema_state = ck.get("teacher_ema")
            loaded_adv_scale_state = ck.get("adv_scale_ema")
            loaded_adv_norm_version = ck.get("adv_norm_version")
            loaded_env_replay = ck.get("env_replay")
            loaded_ref_anchor = ck.get("ref_anchor")
            loaded_rng_state = {
                "torch_rng": ck.get("torch_rng"),
                "cuda_rng": ck.get("cuda_rng"),
                "np_rng": ck.get("np_rng"),
                "nonce_counter": ck.get("nonce_counter"),
            }
            if is_main:
                print(f"[Wave-WMT Stage2 DDP] resumed from {ckpt_p} -> start_round={start_round} eta={eta:.6f}", flush=True)
        elif world_size > 1:
            _broadcast_module(teacher, src=0)
            if decoupled_critic and critic is not None:
                _broadcast_module(critic, src=0)
            _broadcast_module(ctrl, src=0)

        # Auto-preserve EMA config (Power-EMA sigma_rel or legacy decay) on resume when CLI leaves both 0.0
        eff_ema_decay = float(args.ema_decay)
        eff_ema_sigma_rel = float(args.ema_sigma_rel)
        if eff_ema_decay == 0.0 and eff_ema_sigma_rel == 0.0 and loaded_ema_state is not None:
            saved_sr = float(loaded_ema_state.get("sigma_rel", 0.0))
            if math.isfinite(saved_sr) and 0.0 < saved_sr < 0.28:
                eff_ema_sigma_rel = saved_sr
            else:
                saved_d = float(loaded_ema_state.get("decay", 0.998))
                if math.isfinite(saved_d) and 0.0 < saved_d < 1.0:
                    eff_ema_decay = saved_d
        if world_size > 1:
            ed_t = torch.tensor([eff_ema_decay, eff_ema_sigma_rel], dtype=torch.float64, device=device)
            dist.broadcast(ed_t, src=0)
            eff_ema_decay = float(ed_t[0].item())
            eff_ema_sigma_rel = float(ed_t[1].item())

        teacher_ema: TeacherEMA | None = None
        if eff_ema_sigma_rel > 0.0:
            teacher_ema = TeacherEMA(teacher, sigma_rel=eff_ema_sigma_rel)
        elif eff_ema_decay > 0.0:
            teacher_ema = TeacherEMA(teacher, decay=eff_ema_decay)

        adv_scale_ema: AdvantageScaleEMA | None = None
        if loaded_adv_scale_state is not None and AdvantageScaleEMA.validate_state_dict(loaded_adv_scale_state):
            adv_scale_ema = AdvantageScaleEMA(decay=0.80)
            adv_scale_ema.load_state_dict(loaded_adv_scale_state, strict=True)
        explicit_ema_cli = (float(args.ema_decay) > 0.0) or (float(args.ema_sigma_rel) > 0.0)
        if teacher_ema is not None:
            if is_main and loaded_ema_state is not None:
                teacher_ema.load_state_dict(loaded_ema_state, preserve_schedule=explicit_ema_cli)
            elif world_size == 1 and loaded_ema_state is not None:
                teacher_ema.load_state_dict(loaded_ema_state, preserve_schedule=explicit_ema_cli)
            if world_size > 1:
                teacher_ema.broadcast(src=0)

        # Free CPU checkpoint dicts so resume retains zero duplicate parameter/optimizer memory
        preloaded_ck = None
        loaded_ema_state = None
        loaded_adv_scale_state = None
        ck = None
        ck_init = None

        if args.pure_heart_reward:
            annealer.scale = 0.0
        elif parsed_shaping_init is not None and (not args.resume_dir) and start_round == int(args.shaping_init_at_round):
            annealer.reset_scales(*parsed_shaping_init)
            annealer.recompute_targets()

        ref_teacher: TeacherV2 | None = None
        ref_src_round = "?"
        ref_weights_sha256 = ""
        if args.ref_teacher_ckpt:
            ref_mcfg_dict: dict[str, Any] | None = None
            ck_ref: dict[str, Any] | None = None
            raw_ref_sd: dict[str, Any] | None = None
            clean_ref_sd: dict[str, Any] | None = None
            if is_main or world_size == 1:
                ck_ref = torch.load(args.ref_teacher_ckpt, map_location="cpu", weights_only=False)
                ck_ref_obs_v = ck_ref.get("obs_version")
                if ck_ref_obs_v is not None and int(ck_ref_obs_v) != int(C.OBS_VERSION):
                    raise RuntimeError(
                        f"--ref-teacher-ckpt obs_version mismatch for {args.ref_teacher_ckpt}: "
                        f"checkpoint has v{ck_ref_obs_v}, native is v{int(C.OBS_VERSION)}"
                    )
                unknown_rm = sorted(k for k in ck_ref.get("mcfg", {}) if k not in ModelConfig.__dataclass_fields__)
                if unknown_rm:
                    raise RuntimeError(
                        f"--ref-teacher-ckpt schema mismatch for {args.ref_teacher_ckpt}: obsolete ModelConfig keys {unknown_rm}"
                    )
                ref_mcfg_dict = dict(ck_ref["mcfg"])
                raw_ref_sd = ck_ref["teacher"]
                clean_ref_sd = {
                    (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
                    for k, v in raw_ref_sd.items()
                }
                raw_ref_sd = None
                if "card_meta_dim" not in ref_mcfg_dict:
                    ref_mcfg_dict["card_meta_dim"] = (
                        int(clean_ref_sd["upper_obj_card_meta_proj.weight"].shape[1])
                        if "upper_obj_card_meta_proj.weight" in clean_ref_sd
                        else 0
                    )
                if "value_symlog_scale" not in ref_mcfg_dict:
                    ref_mcfg_dict["value_symlog_scale"] = 0.20
                if "value_v_min" not in ref_mcfg_dict:
                    ref_mcfg_dict["value_v_min"] = -0.05
                if "value_v_max" not in ref_mcfg_dict:
                    ref_mcfg_dict["value_v_max"] = 2.05
                if "value_sigma_ratio" not in ref_mcfg_dict:
                    ref_mcfg_dict["value_sigma_ratio"] = 0.75
                if "compact_map_prefix" not in ref_mcfg_dict:
                    ref_mcfg_dict["compact_map_prefix"] = False
                ref_src_round = str(ck_ref.get("round", "?"))
                ref_weights_sha256 = _state_dict_sha256(clean_ref_sd)
            if world_size > 1:
                r_obj = [ref_mcfg_dict, ref_src_round, ref_weights_sha256]
                dist.broadcast_object_list(r_obj, src=0)
                ref_mcfg_dict, ref_src_round, ref_weights_sha256 = r_obj
            assert ref_mcfg_dict is not None
            ref_teacher = TeacherV2(ModelConfig(**ref_mcfg_dict)).to(device)
            if is_main or world_size == 1:
                assert clean_ref_sd is not None
                ref_teacher.load_state_dict(clean_ref_sd, strict=True)
                ck_ref = None
                clean_ref_sd = None
            if world_size > 1:
                _broadcast_module(ref_teacher, src=0)
            ref_teacher.eval()
            for p in ref_teacher.parameters():
                p.requires_grad_(False)
            if is_main:
                print(
                    f"[Wave-WMT Stage2] loaded frozen ref_teacher from {args.ref_teacher_ckpt} "
                    f"(source_round={ref_src_round}, sha={ref_weights_sha256[:12]}, "
                    f"recalib_until=R{args.critic_recalib_until_round}, "
                    f"recalib_kl={args.recalib_kl_coef:.3f}, ref_kl={args.ref_kl_coef:.4f}->"
                    f"{(args.ref_kl_coef if args.ref_kl_end is None else args.ref_kl_end):.4f})",
                    flush=True,
                )

        if args.resume_dir and isinstance(loaded_ref_anchor, dict):
            saved_recalib_until = int(loaded_ref_anchor.get("critic_recalib_until_round", 0) or 0)
            saved_sha = str(loaded_ref_anchor.get("weights_sha256") or "")
            saved_ref_kl = float(loaded_ref_anchor.get("ref_kl_coef", 0.0) or 0.0)
            saved_ref_kl_end = loaded_ref_anchor.get("ref_kl_end")
            saved_needs_stage2_ref = saved_ref_kl > 0.0 or (saved_ref_kl_end is not None and float(saved_ref_kl_end) > 0.0)
            if saved_recalib_until >= start_round and args.critic_recalib_until_round < start_round:
                raise RuntimeError(
                    f"Resumed checkpoint is mid Stage-1 Critic recalibration (saved recalib_until=R{saved_recalib_until}, "
                    f"start_round=R{start_round}); pass --critic-recalib-until-round {saved_recalib_until} and --ref-teacher-ckpt."
                )
            if saved_sha and ref_teacher is None and (saved_recalib_until >= start_round or saved_needs_stage2_ref):
                raise RuntimeError(
                    f"Resumed checkpoint was trained with reference teacher anchor (sha={saved_sha[:12]}, "
                    f"ckpt={loaded_ref_anchor.get('ckpt_path')}); pass --ref-teacher-ckpt to preserve the anchor."
                )
            if saved_sha and ref_teacher is not None and ref_weights_sha256 != saved_sha:
                raise RuntimeError(
                    f"--ref-teacher-ckpt weight hash mismatch on resume: got {ref_weights_sha256[:12]}, "
                    f"expected {saved_sha[:12]} (from {loaded_ref_anchor.get('ckpt_path')})."
                )
        loaded_ref_anchor = None

        ref_anchor_meta: dict[str, Any] | None = (
            {
                "ckpt_path": str(args.ref_teacher_ckpt),
                "source_round": ref_src_round,
                "weights_sha256": ref_weights_sha256,
                "critic_recalib_until_round": int(args.critic_recalib_until_round),
                "recalib_kl_coef": float(args.recalib_kl_coef),
                "ref_kl_coef": float(args.ref_kl_coef),
                "ref_kl_end": args.ref_kl_end,
            }
            if (ref_teacher is not None or args.critic_recalib_until_round > 0)
            else None
        )

        if args.compile_train and device.type == "cuda":
            teacher.enable_compiled_training()
            if decoupled_critic and critic is not None:
                critic.enable_compiled_training()
        if args.compile_infer and device.type == "cuda":
            teacher.enable_compiled_inference()
            if decoupled_critic and critic is not None:
                critic.enable_compiled_inference()
            # Intentionally keep frozen ref_teacher eager (no Dynamo cache/guard pressure on learner).
        fused_rollout: _Stage2FusedRolloutRunners | None = (
            _Stage2FusedRolloutRunners(teacher)
            if (args.compile_infer and device.type == "cuda" and use_bf16 and bool(getattr(teacher, "compact_map_prefix", False)))
            else None
        )

        nt_p = sum(p.numel() for p in teacher.parameters())
        nt_train_p = sum(p.numel() for p in teacher.parameters() if p.requires_grad)
        nc_train_p = sum(p.numel() for p in critic.parameters() if p.requires_grad) if (decoupled_critic and critic is not None) else 0
        nw_p = sum(p.numel() for p in ctrl.parameters())
        eff_adam_wd = float(opt_adam.param_groups[0].get("weight_decay", args.weight_decay))
        eff_muon_wd = float(opt_muon.param_groups[0].get("weight_decay", args.muon_weight_decay)) if opt_muon is not None else 0.0
        if is_main:
            critic_desc = (
                f"DecoupledCritic={nc_train_p:,} (d={critic_mcfg.d_model},L={critic_mcfg.n_layers},H={critic_mcfg.n_heads}) "
                if (decoupled_critic and critic_mcfg is not None)
                else "SharedCritic "
            )
            ema_desc = f"pema(s={eff_ema_sigma_rel:.3f})" if eff_ema_sigma_rel > 0.0 else f"ema={eff_ema_decay:.4f}"
            print(
                f"[Wave-WMT Stage2 v2 From-Scratch | world={world_size} obs_v{C.OBS_VERSION} pflt={C.PLAYER_FLT_DIM} "
                f"meta={mcfg.card_meta_dim} plan={planned_total_steps/1e6:.1f}M] "
                f"Actor={nt_train_p:,}/{nt_p:,} (d={mcfg.d_model},L={mcfg.n_layers},H={mcfg.n_heads}) + {critic_desc}+ WMT={nw_p:,} | "
                f"opt={'SplitMuon+AdamW' if opt_muon is not None else 'AdamW'} ep={args.ppo_epochs} mb={args.macro_batch}x{world_size} "
                f"micro={args.micro_batch} wd={eff_adam_wd:.0e}/{eff_muon_wd:.3g} "
                f"vcoef={args.value_coef:.2f} gae={args.gae_mode} "
                f"critic={val_owner.value_head.schema_id} critic_tgt={CRITIC_TARGET_VERSION} ent_mode={ENTROPY_BONUS_VERSION} "
                f"caux={args.combat_aux_coef:.2f}(hpw={args.combat_aux_hp_weight:.1f}) reward={args.reward_preset} "
                f"eval_seed={args.eval_seed} "
                f"mid_start={args.mid_start_frac:.0%}(pool={args.mid_start_pool_size},min={args.mid_start_min_bucket},uses={args.mid_start_max_uses}) "
                f"shp={annealer.scale:.2f} "
                f"(a1/a2/a3={annealer.act1_scale:.2f}/{annealer.act2_scale:.2f}/{annealer.act3_scale:.2f}, "
                f"a2={annealer.a2_start:.0%}->{annealer.a2_full:.0%}, a3={annealer.a3_start:.0%}->{annealer.a3_full:.0%}, "
                f"hw={annealer.hw_start:.0%}->{annealer.hw_full:.0%}, min={annealer.min_scale:.2f}) "
                f"c_ent_scale={args.combat_ent_scale:.2f} fl={args.log_floor_start:.4f}->{args.log_floor_end:.4f} {ema_desc} "
                f"grp_slot={not args.no_group_by_prefix} cmap={int(mcfg.compact_map_prefix)} comp={int(args.compile_train)}/{int(args.compile_infer)} | "
                f"W_max={args.w_max} K={args.k_wave} B={args.target_budget} eta0={eta:.1e} search_start={args.search_start_round}",
                flush=True,
            )
            seed_ov = _find_eval_train_seed_overlap(
                args.seed,
                args.eval_seed,
                args.eval_games,
                args.num_envs,
                world_size,
                max_episodes_per_slot=max(100000, int(args.rounds) * int(args.horizon)),
            )
            if seed_ov is not None:
                ov_rk, ov_slot, ov_cnt = seed_ov
                print(
                    f"[WARNING] Frozen eval seeds [{args.eval_seed}, {args.eval_seed + args.eval_games}) "
                    f"overlap training rank={ov_rk} slot={ov_slot} ({ov_cnt} seeds); pass a disjoint --eval-seed!",
                    flush=True,
                )

        base_reward_settings = get_reward_preset(args.reward_preset)
        rcfg = annealer.build_reward_config(base_reward_settings)
        env = _make_vec_env(
            args.num_envs,
            ascension=20,
            base_seed=args.seed + rank * 1000000007,
            num_threads=args.num_threads,
            reward_config=rcfg,
            character="ironclad",
        )
        capture_inventory = args.w_max == 0 and hasattr(env, "enable_inventory")
        if capture_inventory:
            env.enable_inventory()
        mid_start_active = float(args.mid_start_frac) > 0.0
        if mid_start_active:
            if not hasattr(env, "configure_mid_start"):
                raise RuntimeError("Native VecStsEnv lacks configure_mid_start; rebuild native extension.")
            n_mid_slots = int(round(int(args.num_envs) * float(args.mid_start_frac)))
            n_full_slots = max(1, int(args.num_envs) - n_mid_slots)
            env.configure_mid_start(
                n_full_slots,
                max_per_bucket=int(args.mid_start_pool_size),
                min_bucket_size=int(args.mid_start_min_bucket),
                max_uses=int(args.mid_start_max_uses),
                rng_seed=int(args.seed + 77773 + rank * 100003),
            )
        if args.resume_dir:
            if loaded_env_replay is not None and hasattr(env, "load_replay_state"):
                saved_env_n = int(loaded_env_replay.get("num_envs", args.num_envs))
                replay_to_load = (
                    _expand_env_replay_state(loaded_env_replay, env)
                    if saved_env_n != int(args.num_envs)
                    else loaded_env_replay
                )
                env.load_replay_state(replay_to_load)
                if mid_start_active and hasattr(env, "configure_mid_start"):
                    saved_mid_rng = (
                        int(loaded_env_replay["mid_start_rng_state"])
                        if isinstance(loaded_env_replay, dict) and "mid_start_rng_state" in loaded_env_replay
                        else int(args.seed + 77773 + rank * 100003)
                    )
                    env.configure_mid_start(
                        n_full_slots,
                        max_per_bucket=int(args.mid_start_pool_size),
                        min_bucket_size=int(args.mid_start_min_bucket),
                        max_uses=int(args.mid_start_max_uses),
                        rng_seed=saved_mid_rng,
                    )
                if is_main:
                    if saved_env_n != int(args.num_envs):
                        print(
                            f"[Wave-WMT Stage2 DDP] expanded in-flight env_replay {saved_env_n}->{args.num_envs} "
                            f"(preserving all {saved_env_n} in-flight games & mid_start_pool) on all {world_size} ranks",
                            flush=True,
                        )
                    else:
                        print(f"[Wave-WMT Stage2 DDP] restored in-flight env_replay on all {world_size} ranks", flush=True)
            elif not args.allow_env_reset:
                raise RuntimeError("Resume checkpoint missing env_replay; pass --allow-env-reset to reset in-flight envs.")
        pool = (
            C.CombatSearchPool(args.num_envs, max_nodes=max(4, 1 + args.w_max * args.k_wave + 2), max_worlds=6, max_forced_chain=8)
            if args.w_max > 0
            else None
        )
        pbank = TeacherPrefixBank(args.num_envs, device)

        nonce_counter = [24681357 + rank * 10000019]
        rng_np = np.random.default_rng(args.seed + 13 + rank * 997)
        if loaded_rng_state is not None:
            if loaded_rng_state["torch_rng"] is not None:
                torch.set_rng_state(loaded_rng_state["torch_rng"].cpu())
            if device.type == "cuda" and loaded_rng_state["cuda_rng"] is not None:
                torch.cuda.set_rng_state(loaded_rng_state["cuda_rng"].cpu(), device=device)
            if loaded_rng_state["np_rng"] is not None:
                rng_np.bit_generator.state = loaded_rng_state["np_rng"]
            if loaded_rng_state["nonce_counter"] is not None:
                nonce_counter[0] = int(loaded_rng_state["nonce_counter"])
        history: dict[str, Any] = {"args": vars(args), "world_size": world_size, "obs_version": int(C.OBS_VERSION), "rounds": [], "evals": []}
        hist_path = os.path.join(args.out_dir, "history.json")
        if is_main and args.resume_dir and os.path.exists(hist_path):
            with open(hist_path) as f:
                history = json.load(f)

        save_every = args.save_every if args.save_every > 0 else args.eval_every
        ent_decay_rounds = args.ent_decay_rounds if args.ent_decay_rounds > 0 else args.rounds
        shaping_step_per_round = 0.0 if is_static_reward_preset(args.reward_preset) else float(args.shaping_max_drop) / float(max(1, int(args.eval_every)))

        # Track best frozen-eval checkpoints (auto-pinned against pruning on all DDP ranks)
        best_ema_round = 0
        best_ema_score: tuple[float, int] | None = None
        best_ns_round = 0
        best_ns_score: tuple[float, int] | None = None
        same_resume_dir = bool(args.resume_dir) and (Path(args.resume_dir).resolve() == Path(args.out_dir).resolve())
        if is_main and same_resume_dir and history.get("evals"):
            for ev_prev in history["evals"]:
                er = int(ev_prev.get("round", 0))
                if er <= 0 or er >= start_round:
                    continue
                if not all(
                    (Path(args.out_dir) / f"rank{rk_i}" / f"stage2_r{er:03d}.pt").is_file()
                    for rk_i in range(world_size)
                ):
                    continue
                s_ns = _eval_rank_score(ev_prev.get("no_search"))
                if s_ns is not None and (best_ns_score is None or s_ns >= best_ns_score):
                    best_ns_score = s_ns
                    best_ns_round = er
                s_em = _eval_rank_score(ev_prev.get("no_search_ema"))
                if s_em is not None and (best_ema_score is None or s_em >= best_ema_score):
                    best_ema_score = s_em
                    best_ema_round = er
        if world_size > 1:
            b_vec = torch.tensor([best_ema_round, best_ns_round], dtype=torch.long, device=device)
            dist.broadcast(b_vec, src=0)
            best_ema_round = int(b_vec[0].item())
            best_ns_round = int(b_vec[1].item())

        for r in range(start_round, args.rounds + 1):
            t_r0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            B, H = args.num_envs, args.horizon
            phases_buf = np.zeros((H, B), dtype=np.int8)
            acts_buf = np.ones((H, B), dtype=np.int8)
            floors_buf = np.zeros((H, B), dtype=np.int16)
            start_act_buf = np.ones((H, B), dtype=np.int8)
            upper_multi_buf = np.zeros((H, B), dtype=bool)
            combat_multi_buf = np.zeros((H, B), dtype=bool)
            combat_searched_buf = np.zeros((H, B), dtype=bool)
            rew_buf = np.zeros((H, B), dtype=np.float32)
            term_buf = np.zeros((H, B), dtype=bool)
            trunc_buf = np.zeros((H, B), dtype=bool)
            val_buf = np.zeros((H, B), dtype=np.float32)
            n_v_bins = int(val_owner.value_head.n_bins)
            use_gpu_val_probs = (device.type == "cuda") and (not decoupled_critic)
            val_probs_buf: np.ndarray | torch.Tensor = (
                torch.zeros((H, B, n_v_bins), dtype=torch.float32, device=device)
                if use_gpu_val_probs
                else np.zeros((H, B, n_v_bins), dtype=np.float32)
            )

            upper_records: list[dict[str, Any]] = []
            combat_records: list[dict[str, Any]] = []
            exit_records: list[dict[str, Any]] = []
            wmt_records: list[RootSearchRecord] = []
            r_stats = {
                "multi_roots": 0, "zero_search_roots": 0, "searched_roots": 0,
                "total_waves": 0, "total_sim_nodes": 0, "total_worlds": 0,
                "commit_flips_on_searched": 0,
            }

            use_search_now = (args.w_max > 0) and (r >= args.search_start_round)
            in_wmt_warmup = use_search_now and (r < args.search_start_round + args.wmt_warmup_rounds)
            cur_eta = 0.0 if in_wmt_warmup else eta

            pbank.reset_round_store()
            teacher.eval()
            if decoupled_critic and critic is not None:
                critic.eval()
            ctrl.eval()

            c_enc_s = c_u_s = c_c_s = c_e_s = c_pref_s = c_step_s = 0.0
            compact_map_t = bool(getattr(teacher, "compact_map_prefix", False))
            pure_nosearch_step = (args.w_max <= 0) or (not use_search_now)
            for t in range(H):
                phases, versions, _, acts_now, floors_now = env.get_phases_and_versions()
                phases_buf[t] = phases
                acts_buf[t] = acts_now
                floors_buf[t] = floors_now
                if mid_start_active:
                    start_act_buf[t] = env.get_slot_start_acts()
                actions = np.zeros(B, dtype=np.int32)
                v_step = np.zeros(B, dtype=np.float32)

                u_slots = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
                c_slots = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)
                e_slots = np.nonzero(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)

                # Single coalesced prefix sync for all combat + exit slots this step (no CPU-GPU sync!)
                if len(c_slots) > 0 or len(e_slots) > 0:
                    t0 = time.perf_counter()
                    ce_slots = c_slots if len(e_slots) == 0 else (e_slots if len(c_slots) == 0 else np.concatenate([e_slots, c_slots]))
                    if fused_rollout is not None:
                        fused_rollout.sync_prefix(pbank, env, ce_slots, versions, use_bf16=use_bf16, store_cpu=True)
                    else:
                        pbank.sync_slots(env, teacher, ce_slots, versions, use_bf16, store_cpu=True)
                    c_pref_s += time.perf_counter() - t0

                uo = None
                u_pack_gpu = None
                if len(u_slots) > 0:
                    t0 = time.perf_counter()
                    uo = env.encode_upper_batch(u_slots)
                    c_enc_s += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    if fused_rollout is not None:
                        u_pack_gpu = fused_rollout.upper_step(
                            uo, device, use_bf16=use_bf16, return_val_probs=not decoupled_critic
                        )
                    if u_pack_gpu is None:
                        u_map_max = None if compact_map_t else _map_max_len_np(uo)
                        u_s_max = _static_s_max_len_np(uo, compact_map=compact_map_t)
                        u_r_max = _resource_r_max_len_np(uo)
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            u_out = teacher.forward_upper(
                                _to_device_dict(uo, device),
                                map_max_len=u_map_max,
                                s_max_len=u_s_max,
                                r_max_len=u_r_max,
                            )
                        u_logits = u_out["logits"].float()
                        u_lp_all = F.log_softmax(u_logits, dim=-1)
                        u_choice = _sample_categorical_gumbel(u_lp_all, u_out["legal_mask"])
                        u_lp_t = u_lp_all.gather(1, u_choice.unsqueeze(-1)).squeeze(-1)
                        if not decoupled_critic:
                            u_pack_gpu = torch.cat(
                                [
                                    torch.stack([u_out["value"].float(), u_lp_t, u_choice.float()], dim=0),
                                    u_out["value_probs"].T,
                                ],
                                dim=0,
                            )
                        else:
                            u_pack_gpu = torch.stack([u_out["value"].float(), u_lp_t, u_choice.float()], dim=0)
                    c_u_s += time.perf_counter() - t0

                # Overlap CPU exit + combat encoding while GPU executes encode_prefix + forward_upper!
                if len(e_slots) > 0:
                    t0 = time.perf_counter()
                    e_obs_np = env.encode_exit_batch(e_slots)
                    c_e_s += time.perf_counter() - t0
                    exit_records.append({
                        "t": t, "slots": e_slots, "pref_refs": pbank.prefix_ref[e_slots].copy(), "obs": e_obs_np,
                    })

                co = None
                c_pack_gpu = None
                if len(c_slots) > 0:
                    if pure_nosearch_step:
                        t0 = time.perf_counter()
                        co = env.encode_combat_batch(c_slots)
                        c_enc_s += time.perf_counter() - t0
                        t0 = time.perf_counter()
                        if fused_rollout is not None:
                            c_pack_gpu = fused_rollout.combat_step(
                                pbank, c_slots, co, device, use_bf16=use_bf16, return_val_probs=not decoupled_critic
                            )
                        if c_pack_gpu is None:
                            c_br_max = _combat_br_max_len_np(co)
                            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                c_out = teacher.forward_combat_prior(
                                    pbank.gather_teacher(c_slots),
                                    _to_device_dict(co, device),
                                    br_max_len=c_br_max,
                                )
                            c_logits = c_out["prior_logits"].float()
                            c_lp_all = F.log_softmax(c_logits, dim=-1)
                            c_choice = _sample_categorical_gumbel(c_lp_all, c_out["legal_mask"])
                            c_lp_t = c_lp_all.gather(1, c_choice.unsqueeze(-1)).squeeze(-1)
                            if not decoupled_critic:
                                c_pack_gpu = torch.cat(
                                    [
                                        torch.stack([c_out["value"].float(), c_lp_t, c_choice.float()], dim=0),
                                        c_out["value_probs"].T,
                                    ],
                                    dim=0,
                                )
                            else:
                                c_pack_gpu = torch.stack([c_out["value"].float(), c_lp_t, c_choice.float()], dim=0)
                        c_c_s += time.perf_counter() - t0
                    else:
                        t0 = time.perf_counter()
                        w_min_arr = rng_np.integers(0, min(args.w_max, 2) + 1, size=B, dtype=np.int32) if in_wmt_warmup else None
                        cres = run_stage2_combat_batch(
                            env, pool, pbank, teacher, ctrl, c_slots,
                            w_max=(args.w_max if use_search_now else 0),
                            k_wave=args.k_wave, eta=cur_eta, nonce_counter=nonce_counter,
                            device=device, use_bf16=use_bf16, deterministic=False,
                            w_min_arr=w_min_arr, record_traces=use_search_now, step_t=t,
                            eval_stats=(r_stats if use_search_now else None),
                            return_val_probs=not decoupled_critic,
                        )
                        c_c_s += time.perf_counter() - t0
                        actions[c_slots] = cres["chosen_action_ids"]
                        v_step[c_slots] = cres["root_v_np"]
                        if not decoupled_critic:
                            if isinstance(val_probs_buf, torch.Tensor):
                                val_probs_buf[t].index_copy_(
                                    0,
                                    torch.from_numpy(c_slots.astype(np.int64, copy=False)).to(device=device),
                                    torch.from_numpy(np.asarray(cres["root_v_probs_np"], dtype=np.float32)).to(device=device),
                                )
                            else:
                                val_probs_buf[t, c_slots] = cres["root_v_probs_np"]
                        combat_multi_buf[t, c_slots] = cres["root_obs_np"]["n_legal"] >= 2
                        wmt_records.extend(cres["records"])
                        srch_f = cres["searched_flags"]
                        combat_searched_buf[t, c_slots] = srch_f
                        combat_records.append({
                            "t": t,
                            "slots": c_slots,
                            "pref_refs": pbank.prefix_ref[c_slots].copy(),
                            "obs": cres["root_obs_np"],
                            "act": cres["chosen_action_slots"],
                            "old_lp": cres["prior_action_logps"],
                            "beh_lp": cres["behavior_action_logps"],
                            "searched": srch_f,
                            "target_probs": cres["commit_probs_all"] if srch_f.any() else None,
                        })

                # Keep value_probs GPU-resident when CUDA shared-critic is active; D2H only 3 scalars/slot (~3 KB vs 134 KB)!
                if use_gpu_val_probs and isinstance(val_probs_buf, torch.Tensor):
                    if u_pack_gpu is not None:
                        u_sl_t = torch.from_numpy(u_slots.astype(np.int64, copy=False)).to(device=device, non_blocking=True)
                        val_probs_buf[t].index_copy_(0, u_sl_t, u_pack_gpu[3:].T)
                    if c_pack_gpu is not None:
                        c_sl_t = torch.from_numpy(c_slots.astype(np.int64, copy=False)).to(device=device, non_blocking=True)
                        val_probs_buf[t].index_copy_(0, c_sl_t, c_pack_gpu[3:].T)
                    u_xfer = u_pack_gpu[:3] if u_pack_gpu is not None else None
                    c_xfer = c_pack_gpu[:3] if c_pack_gpu is not None else None
                else:
                    u_xfer = u_pack_gpu
                    c_xfer = c_pack_gpu

                # Coalesced D2H sync once per step (upper is already complete on GPU while combat ran!)
                if u_xfer is not None and c_xfer is not None:
                    t0 = time.perf_counter()
                    n_u = len(u_slots)
                    both_pack = torch.cat([u_xfer, c_xfer], dim=1).cpu().numpy()
                    u_pack = both_pack[:, :n_u]
                    c_pack = both_pack[:, n_u:]
                    c_c_s += time.perf_counter() - t0
                else:
                    if u_xfer is not None:
                        t0 = time.perf_counter()
                        u_pack = u_xfer.cpu().numpy()
                        c_u_s += time.perf_counter() - t0
                    if c_xfer is not None:
                        t0 = time.perf_counter()
                        c_pack = c_xfer.cpu().numpy()
                        c_c_s += time.perf_counter() - t0

                if u_pack_gpu is not None:
                    assert uo is not None
                    u_val_np = u_pack[0].astype(np.float32, copy=False)
                    u_lp = u_pack[1].astype(np.float32, copy=False)
                    u_choice_np = u_pack[2].astype(np.int32, copy=False)
                    actions[u_slots] = uo["legal_action_id"][np.arange(len(u_slots)), u_choice_np]
                    v_step[u_slots] = u_val_np
                    if (not decoupled_critic) and (not use_gpu_val_probs):
                        val_probs_buf[t, u_slots] = u_pack[3:].T.astype(np.float32, copy=False)
                    upper_multi_buf[t, u_slots] = uo["n_legal"] >= 2
                    upper_records.append({
                        "t": t, "slots": u_slots, "obs": uo, "act": u_choice_np, "old_lp": u_lp,
                    })

                if c_pack_gpu is not None:
                    assert co is not None
                    c_val_np = c_pack[0].astype(np.float32, copy=False)
                    c_lp = c_pack[1].astype(np.float32, copy=False)
                    c_choice_np = c_pack[2].astype(np.int32, copy=False)
                    c_n_leg = co["n_legal"]
                    c_leg_ids = co["legal_action_id"]
                    actions[c_slots] = np.where(
                        c_n_leg > 0,
                        c_leg_ids[np.arange(len(c_slots)), np.clip(c_choice_np, 0, c_leg_ids.shape[1] - 1)],
                        0,
                    ).astype(np.int32, copy=False)
                    v_step[c_slots] = c_val_np
                    if (not decoupled_critic) and (not use_gpu_val_probs):
                        val_probs_buf[t, c_slots] = c_pack[3:].T.astype(np.float32, copy=False)
                    combat_multi_buf[t, c_slots] = c_n_leg >= 2
                    combat_records.append({
                        "t": t,
                        "slots": c_slots,
                        "pref_refs": pbank.prefix_ref[c_slots].copy(),
                        "obs": co,
                        "act": c_choice_np,
                        "old_lp": c_lp,
                        "beh_lp": c_lp.copy(),
                        "searched": np.zeros(len(c_slots), dtype=bool),
                        "target_probs": None,
                    })

                t0 = time.perf_counter()
                rews, dones, truncs, _, _ = env.step_all(actions, True)
                c_step_s += time.perf_counter() - t0
                rew_buf[t] = rews
                term_buf[t] = dones != 0
                trunc_buf[t] = truncs != 0
                val_buf[t] = v_step
            if decoupled_critic:
                assert critic is not None
                t0 = time.perf_counter()
                _eval_deferred_critic_rollout(
                    critic,
                    pbank.round_prefixes,
                    upper_records,
                    combat_records,
                    exit_records,
                    val_buf,
                    device=device,
                    use_bf16=use_bf16,
                    micro_batch=args.micro_batch,
                    combat_micro_batch=args.combat_micro_batch,
                    respect_32g_caps=not args.no_32g_microbatch_caps,
                    val_probs_buf=val_probs_buf,
                )
                c_e_s += time.perf_counter() - t0
            elif exit_records:
                t0 = time.perf_counter()
                _eval_deferred_exit_records(
                    teacher,
                    pbank.round_prefixes,
                    exit_records,
                    val_buf,
                    device=device,
                    use_bf16=use_bf16,
                    micro_batch=args.micro_batch,
                    val_probs_buf=val_probs_buf,
                )
                c_e_s += time.perf_counter() - t0
            c_gpu_s = c_u_s + c_c_s + c_e_s + c_pref_s

            # Bootstrap final values & bin distributions for untouched whole-game GAE + GMAC SR(lambda)
            phases_end, versions_end, _, _, _ = env.get_phases_and_versions()
            v_next = np.zeros(B, dtype=np.float32)
            p_next = np.zeros((B, n_v_bins), dtype=np.float32)
            u_end = np.nonzero(phases_end == C.PHASE_UPPER)[0].astype(np.int32)
            c_end = np.nonzero(phases_end == C.PHASE_COMBAT)[0].astype(np.int32)
            e_end = np.nonzero(phases_end == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
            e_end_obs_np: dict[str, np.ndarray] | None = None
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if len(u_end) > 0:
                    uo_end = env.encode_upper_batch(u_end)
                    u_end_out = val_owner.forward_upper(_to_device_dict(uo_end, device), map_max_len=_map_max_len_np(uo_end))
                    v_next[u_end] = u_end_out["value"].float().cpu().numpy()
                    p_next[u_end] = F.softmax(u_end_out["value_logits"].float(), dim=-1).cpu().numpy()
                if len(c_end) > 0:
                    if decoupled_critic:
                        pref_ce_np = env.encode_static_prefixes(c_end)
                        ce_pref = val_owner.encode_prefix(_to_device_dict(pref_ce_np, device), map_max_len=_map_max_len_np(pref_ce_np), need_hidden=False)
                        c_end_out = val_owner.forward_combat_prior(ce_pref, _to_device_dict(env.encode_combat_batch(c_end), device))
                    else:
                        pbank.sync_slots(env, teacher, c_end, versions_end, use_bf16, store_cpu=False)
                        c_end_out = teacher.forward_combat_prior(pbank.gather_teacher(c_end), _to_device_dict(env.encode_combat_batch(c_end), device))
                    v_next[c_end] = c_end_out["value"].float().cpu().numpy()
                    p_next[c_end] = F.softmax(c_end_out["value_logits"].float(), dim=-1).cpu().numpy()
                if len(e_end) > 0:
                    e_end_obs_np = env.encode_exit_batch(e_end)
                    if decoupled_critic:
                        pref_ee_np = env.encode_static_prefixes(e_end)
                        ee_pref = val_owner.encode_prefix(_to_device_dict(pref_ee_np, device), map_max_len=_map_max_len_np(pref_ee_np), need_hidden=False)
                        ev_end, ev_end_logits = val_owner.forward_exit(ee_pref, _to_device_dict(e_end_obs_np, device), return_logits=True)
                    else:
                        pbank.sync_slots(env, teacher, e_end, versions_end, use_bf16, store_cpu=False)
                        ev_end, ev_end_logits = teacher.forward_exit(pbank.gather_teacher(e_end), _to_device_dict(e_end_obs_np, device), return_logits=True)
                    v_next[e_end] = ev_end.float().cpu().numpy()
                    p_next[e_end] = F.softmax(ev_end_logits.float(), dim=-1).cpu().numpy()

            if args.gae_mode == "dual":
                g_real_buf, adv_buf = compute_dual_clock_gae(
                    phases_buf, rew_buf, val_buf, v_next, term_buf, trunc_buf,
                    combat_lambda=args.combat_lambda,
                    combat_value_lambda=args.combat_value_lambda,
                    outer_lambda=args.outer_lambda,
                    outer_value_lambda=args.outer_value_lambda,
                    upper_multi_buf=upper_multi_buf,
                    skip_trivial_upper_lambda=not args.no_skip_trivial_upper_lambda,
                    combat_multi_buf=combat_multi_buf,
                    skip_trivial_combat_lambda=True,
                    next_phases=phases_end,
                )
                g_dist_buf = compute_dual_clock_gmac_sr_targets(
                    phases_buf, rew_buf, val_probs_buf, p_next, term_buf, trunc_buf,
                    val_owner.value_head,
                    combat_lambda=args.combat_lambda,
                    combat_value_lambda=args.combat_value_lambda,
                    outer_lambda=args.outer_lambda,
                    outer_value_lambda=args.outer_value_lambda,
                    upper_multi_buf=upper_multi_buf,
                    skip_trivial_upper_lambda=not args.no_skip_trivial_upper_lambda,
                    combat_multi_buf=combat_multi_buf,
                    skip_trivial_combat_lambda=True,
                    next_phases=phases_end,
                    dual_clock=True,
                    rng_seed=args.seed + r * 3571 + rank * 101,
                    device=device,
                    return_tensor=use_gpu_val_probs,
                )
            else:
                g_real_buf, adv_buf = compute_whole_game_gae(rew_buf, val_buf, v_next, term_buf, trunc_buf, gae_lam=0.985)
                g_dist_buf = compute_dual_clock_gmac_sr_targets(
                    phases_buf, rew_buf, val_probs_buf, p_next, term_buf, trunc_buf,
                    val_owner.value_head,
                    combat_lambda=0.985,
                    combat_value_lambda=0.985,
                    outer_lambda=0.985,
                    outer_value_lambda=0.985,
                    dual_clock=False,
                    rng_seed=args.seed + r * 3571 + rank * 101,
                    device=device,
                    return_tensor=use_gpu_val_probs,
                )

            active_rs = annealer.build_reward_config(base_reward_settings)
            dist_m = _compute_dist_target_metrics(
                val_probs_buf,
                g_dist_buf,
                g_real_buf,
                val_owner.value_head.centers,
                acts_buf=acts_buf,
                floors_buf=floors_buf,
                reward_settings=active_rs,
            )

            for rec in wmt_records:
                rec.g_real = float(g_real_buf[rec.step_t, rec.slot_id])

            c_mask = phases_buf == C.PHASE_COMBAT
            u_mask = phases_buf == C.PHASE_UPPER
            e_mask = phases_buf == C.PHASE_EXIT_ANCHOR
            val_symlog_scale = float(getattr(val_owner.value_head, "symlog_scale", 0.0))
            ev_mom_c = _ev_moments(val_buf[c_mask], g_real_buf[c_mask], 0.0)
            ev_mom_u = _ev_moments(val_buf[u_mask], g_real_buf[u_mask], 0.0)
            ev_mom_e = _ev_moments(val_buf[e_mask], g_real_buf[e_mask], 0.0)
            ev_sym_mom_c = _ev_moments(val_buf[c_mask], g_real_buf[c_mask], val_symlog_scale)
            ev_sym_mom_u = _ev_moments(val_buf[u_mask], g_real_buf[u_mask], val_symlog_scale)
            ev_sym_mom_e = _ev_moments(val_buf[e_mask], g_real_buf[e_mask], val_symlog_scale)
            val_mae = float(np.mean(np.abs(val_buf - g_real_buf)))
            val_bias = float(np.mean(val_buf - g_real_buf))
            exit_bias_sum = float(np.sum(val_buf[e_mask] - g_real_buf[e_mask])) if np.any(e_mask) else 0.0
            exit_bias_cnt = int(np.sum(e_mask))
            upper_bias_sum = float(np.sum(val_buf[u_mask] - g_real_buf[u_mask])) if np.any(u_mask) else 0.0
            upper_bias_cnt = int(np.sum(u_mask))
            combat_pg_mask = combat_multi_buf if args.is_ppo_on_searched else (combat_multi_buf & (~combat_searched_buf))
            pg_elig_buf = ((u_mask & upper_multi_buf) | (c_mask & combat_pg_mask)) & (~trunc_buf)
            full_row_mask = start_act_buf == 1
            mid_row_mask = start_act_buf >= 2
            local_full_rows = int(full_row_mask.sum())
            local_mid_rows = int(mid_row_mask.sum())
            local_mid_a2_rows = int((start_act_buf == 2).sum())
            local_mid_a3_rows = int((start_act_buf == 3).sum())
            local_mid_a4_rows = int((start_act_buf == 4).sum())
            local_full_pg_rows = int((pg_elig_buf & full_row_mask).sum())
            local_mid_pg_rows = int((pg_elig_buf & mid_row_mask).sum())

            t_col = time.perf_counter() - t_r0
            t_u0 = time.perf_counter()
            pbank.release_gpu_cache()

            lr_scale = scheduled_stage2_lr_scale(
                r,
                warmup_rounds=args.lr_warmup_rounds,
                decay_rounds=args.lr_decay_rounds,
                min_lr_ratio=args.min_lr_ratio,
                decay_start_round=args.lr_decay_start_round,
            )
            cur_lr_t = args.lr_teacher * lr_scale
            cur_lr_m = args.muon_lr * lr_scale
            for pg in opt_adam.param_groups:
                pg["lr"] = cur_lr_t * float(pg.get("lr_mult", 1.0))
            if opt_muon is not None:
                for pg in opt_muon.param_groups:
                    pg["lr"] = cur_lr_m
            eff_adam_lrs = [float(pg["lr"]) for pg in opt_adam.param_groups]
            eff_muon_lrs = [float(pg["lr"]) for pg in opt_muon.param_groups] if opt_muon is not None else []
            cur_lr_m_eff = eff_muon_lrs[0] if eff_muon_lrs else 0.0
            if is_main and r == start_round:
                eff_adam_wds = [float(pg.get("weight_decay", 0.0)) for pg in opt_adam.param_groups]
                eff_muon_wds = (
                    [float(pg.get("weight_decay", 0.0)) for pg in opt_muon.param_groups]
                    if opt_muon is not None
                    else []
                )
                print(
                    f"[Wave-WMT Stage2 Opt R{r:03d}] lr_scale={lr_scale:.6f} "
                    f"adam_lr={eff_adam_lrs} adam_wd={eff_adam_wds} "
                    f"muon_lr={eff_muon_lrs} muon_wd={eff_muon_wds}",
                    flush=True,
                )
            if decoupled_critic and opt_critic_adam is not None:
                cur_lr_c = args.lr_critic * lr_scale
                cur_lr_cm = args.muon_lr_critic * lr_scale
                for pg in opt_critic_adam.param_groups:
                    pg["lr"] = cur_lr_c * float(pg.get("lr_mult", 1.0))
                if opt_critic_muon is not None:
                    for pg in opt_critic_muon.param_groups:
                        pg["lr"] = cur_lr_cm

            prog_ent = min(1.0, max(0.0, float(r - args.ent_decay_start_round) / float(max(1, ent_decay_rounds))))
            cur_ent = args.ent_start + (args.ent_end - args.ent_start) * prog_ent
            cur_combat_ent = cur_ent * args.combat_ent_scale
            cur_log_floor = args.log_floor_start + (args.log_floor_end - args.log_floor_start) * prog_ent
            in_critic_recalib, cur_pg_weight, cur_ref_kl = scheduled_ref_kl_coef(
                r,
                recalib_until_round=args.critic_recalib_until_round,
                recalib_kl_coef=args.recalib_kl_coef,
                ref_kl_coef=args.ref_kl_coef,
                ref_kl_end=args.ref_kl_end,
                total_rounds=args.rounds,
            )
            if (
                ref_teacher is not None
                and not in_critic_recalib
                and args.ref_kl_coef == 0.0
                and (args.ref_kl_end is None or args.ref_kl_end == 0.0)
            ):
                ref_teacher = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if is_main:
                    print(f"[Wave-WMT Stage2] released frozen ref_teacher before R{r} (Stage-2 ref_kl=0.0)", flush=True)
            val_std_buf = _compute_val_probs_std(
                val_probs_buf,
                val_owner.value_head.centers,
            )
            val_probs_buf = None
            combat_aux_won: np.ndarray | None = None
            combat_aux_hp: np.ndarray | None = None
            combat_aux_valid: np.ndarray | None = None
            caux_counts: dict[str, int] = {"victories": 0, "escapes": 0, "deaths": 0}
            if args.combat_aux_coef > 0.0:
                combat_aux_won, combat_aux_hp, combat_aux_valid, caux_counts = compute_combat_aux_targets(
                    phases_buf,
                    term_buf,
                    trunc_buf,
                    exit_records,
                    phases_end=phases_end,
                    e_end_slots=e_end,
                    e_end_obs=e_end_obs_np,
                )
            t_upd = ppo_update_teacher_stage2(
                teacher, opt_adam, opt_muon,
                round_prefixes=pbank.round_prefixes,
                upper_records=upper_records,
                combat_records=combat_records,
                exit_records=exit_records,
                targets=g_real_buf,
                advantages=adv_buf,
                targets_dist=g_dist_buf,
                trunc_buf=trunc_buf,
                device=device, use_bf16=use_bf16,
                epochs=args.ppo_epochs,
                macro_batch=args.macro_batch,
                micro_batch=args.micro_batch,
                combat_micro_batch=args.combat_micro_batch,
                respect_32g_caps=not args.no_32g_microbatch_caps,
                value_coef=args.value_coef,
                combat_value_weight=args.combat_value_weight,
                max_grad_norm=args.max_grad_norm,
                upper_policy_weight=args.upper_policy_weight,
                ent_coef=cur_ent,
                combat_ent_coef=cur_combat_ent,
                prior_distill_coef=args.prior_distill_coef,
                is_ppo_on_searched=args.is_ppo_on_searched,
                is_ratio_cap=args.is_ratio_cap,
                group_by_prefix=not args.no_group_by_prefix,
                rng_seed=args.seed + r * 997 + rank * 37,
                world_size=world_size,
                teacher_ema=teacher_ema,
                critic=critic,
                opt_critic_adam=opt_critic_adam,
                opt_critic_muon=opt_critic_muon,
                log_floor_weight=cur_log_floor,
                ref_teacher=ref_teacher,
                pg_weight=cur_pg_weight,
                ref_kl_coef=cur_ref_kl,
                adv_scale_ema=adv_scale_ema,
                val_std_buf=val_std_buf,
                adv_vstd_alpha=ADV_VSTD_ALPHA,
                target_kl=args.target_kl,
                combat_aux_won=combat_aux_won,
                combat_aux_hp=combat_aux_hp,
                combat_aux_valid=combat_aux_valid,
                combat_aux_coef=args.combat_aux_coef,
                combat_aux_hp_weight=args.combat_aux_hp_weight,
            )

            w_upd: dict[str, float] = {"vf_loss": 0.0, "qf_tree_loss": 0.0, "s_adv": float(F.softplus(ctrl.head.q_gain_scale).item()), "max_replay_err": 0.0}
            if use_search_now:
                wmt_mb = 256
                local_wmt_steps = sum(1 for st in range(0, len(wmt_records), wmt_mb) if min(wmt_mb, len(wmt_records) - st) >= 8)
                if world_size > 1:
                    ws_t = torch.tensor([local_wmt_steps], dtype=torch.int64, device=device)
                    dist.all_reduce(ws_t, op=dist.ReduceOp.MIN)
                    sync_wmt_steps = int(ws_t.item())
                else:
                    sync_wmt_steps = local_wmt_steps
                if sync_wmt_steps > 0:
                    w_upd = ppo_update_wmt(
                        ctrl, opt_wmt, wmt_records,
                        eta=cur_eta, k_wave=args.k_wave, device=device, use_bf16=use_bf16,
                        open_loop=False, ent_coef_commit=0.0,
                        q_real_weight=0.0, backup_mode=args.backup_mode, kl_backup_beta=args.kl_backup_beta,
                        verify_logp_replay=(r == args.search_start_round),
                        grad_sync_fn=(lambda m: _sync_module_grads(m, device, world_size)) if world_size > 1 else None,
                        max_steps_per_epoch=sync_wmt_steps if world_size > 1 else None,
                        adv_norm_fn=(lambda a: _global_mean_std(a, device, world_size)) if world_size > 1 else None,
                        rng_seed=args.seed + r * 131 + rank * 17,
                    )
                    if r == args.search_start_round:
                        err_val = float(w_upd["max_replay_err"])
                        if world_size > 1:
                            et = torch.tensor([err_val], dtype=torch.float64, device=device)
                            dist.all_reduce(et, op=dist.ReduceOp.MAX)
                            err_val = float(et.item())
                            w_upd["max_replay_err"] = err_val
                        if err_val > 0.05:
                            raise RuntimeError(f"Stage2 WMT log-prob replay check FAILED: {err_val:.4f}")
            t_upd_s = time.perf_counter() - t_u0
            local_n_upper = sum(len(rec["slots"]) for rec in upper_records)
            local_n_combat = sum(len(rec["slots"]) for rec in combat_records)
            local_n_exit = sum(len(rec["slots"]) for rec in exit_records)
            upper_records.clear()
            combat_records.clear()
            exit_records.clear()
            pbank.round_prefixes = []
            pbank._prefix_count = 0
            pbank.prefix_ref.fill(-1)
            g_dist_buf = None
            val_probs_buf = None
            if r % 20 == 0 or r == args.rounds:
                _release_host_memory()

            eps = env.drain_completed()
            beh = env.drain_behavior_counters() if hasattr(env, "drain_behavior_counters") else {}
            _beh_keys = (
                "camp_both_opp", "camp_both_smith", "camp_fullhp_opp", "camp_fullhp_smith",
                "camp_recall_chosen", "gold_opp", "gold_taken", "relic_opp", "relic_taken",
                "potion_opp", "potion_taken", "card_opp", "card_skipped",
                "boss_relic_opp", "boss_relic_skipped",
            )
            full_eps = [e for e in eps if int(e.get("start_act", 1)) == 1]
            mid_eps = [e for e in eps if int(e.get("start_act", 1)) >= 2]
            ep_cnt = len(full_eps)
            ep_fl_sum = float(sum(e["end_floor"] for e in full_eps))
            ep_rew_sum = float(sum(e["total_reward"] for e in full_eps))
            ep_steps_sum = float(sum(e["steps"] for e in full_eps))
            ep_keys_sum = float(sum(e["keys"] for e in full_eps))
            ep_a1 = sum(1 for e in full_eps if e["end_act"] >= 2)
            ep_a2 = sum(1 for e in full_eps if e["end_act"] >= 3)
            ep_a3 = sum(e["act3_clear"] for e in full_eps)
            ep_hw = sum(e["heart_win"] for e in full_eps)
            ep_tr = sum(e["truncated"] for e in full_eps)
            mid_ep_cnt = len(mid_eps)
            mid_ep_a2 = sum(1 for e in mid_eps if int(e.get("start_act", 1)) == 2)
            mid_ep_a3 = sum(1 for e in mid_eps if int(e.get("start_act", 1)) == 3)
            mid_ep_a4 = sum(1 for e in mid_eps if int(e.get("start_act", 1)) == 4)
            mid_ep_hw = sum(e["heart_win"] for e in mid_eps)
            mid_ep_tr = sum(e["truncated"] for e in mid_eps)
            mid_ep_rew_sum = float(sum(e["total_reward"] for e in mid_eps))
            pool_sz = env.get_mid_start_pool_sizes() if hasattr(env, "get_mid_start_pool_sizes") else (0, 0, 0)

            agg_list = [
                float(r_stats["multi_roots"]),
                float(r_stats["total_sim_nodes"]),
                float(r_stats["zero_search_roots"]),
                float(ep_cnt),
                ep_fl_sum,
                float(ep_a1),
                float(ep_a2),
                float(ep_a3),
                float(ep_hw),
                float(ep_tr),
                0.0,
                0.0,
                0.0,
                val_mae,
                val_bias,
                ep_rew_sum,
                ep_steps_sum,
                ep_keys_sum,
                float(local_n_upper),
                float(local_n_combat),
                float(local_n_exit),
                *[float(beh.get(k, 0)) for k in _beh_keys],
                exit_bias_sum,
                float(exit_bias_cnt),
                upper_bias_sum,
                float(upper_bias_cnt),
                float(local_full_rows),
                float(local_mid_rows),
                float(local_mid_a2_rows),
                float(local_mid_a3_rows),
                float(local_mid_a4_rows),
                float(local_full_pg_rows),
                float(local_mid_pg_rows),
                float(mid_ep_cnt),
                float(mid_ep_a2),
                float(mid_ep_a3),
                float(mid_ep_a4),
                float(mid_ep_hw),
                float(mid_ep_tr),
                mid_ep_rew_sum,
                float(pool_sz[0]),
                float(pool_sz[1]),
                float(pool_sz[2]),
                *ev_mom_c,
                *ev_mom_u,
                *ev_mom_e,
                *ev_sym_mom_c,
                *ev_sym_mom_u,
                *ev_sym_mom_e,
                dist_m["dist_mean_mae_sum"],
                dist_m["dist_rows"],
                dist_m["tgt_hw_mass_sum"],
                dist_m["pred_hw_mass_sum"],
                dist_m["tgt_mid_mass_sum"],
                dist_m["pred_mid_mass_sum"],
                dist_m["hw_row_cnt"],
                dist_m["hw_row_tgt_hw_sum"],
                dist_m["hw_row_pred_hw_sum"],
                dist_m["hw_row_tgt_mid_sum"],
                dist_m["hw_row_pred_mid_sum"],
                dist_m["dist_cal_hw_thr_sum"],
                dist_m["dist_cal_mid_lo_sum"],
                dist_m["dist_cal_a1_rows"],
                dist_m["dist_cal_a1_hw_thr_sum"],
                dist_m["dist_cal_a2_rows"],
                dist_m["dist_cal_a2_hw_thr_sum"],
                dist_m["dist_cal_a3_rows"],
                dist_m["dist_cal_a3_hw_thr_sum"],
                dist_m["dist_cal_a4_rows"],
                dist_m["dist_cal_a4_hw_thr_sum"],
                float(caux_counts["victories"]),
                float(caux_counts["escapes"]),
                float(caux_counts["deaths"]),
            ]
            agg_vec = torch.tensor(agg_list, dtype=torch.float64, device=device)
            if world_size > 1:
                dist.all_reduce(agg_vec, op=dist.ReduceOp.SUM)

            # Per-rank GPU peak memory (allocated & reserved MiB) for this round
            if device.type == "cuda":
                local_mem = torch.tensor(
                    [
                        float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0),
                        float(torch.cuda.max_memory_reserved(device)) / (1024.0 * 1024.0),
                    ],
                    dtype=torch.float64,
                    device=device,
                )
            else:
                local_mem = torch.zeros(2, dtype=torch.float64, device=device)
            if world_size > 1:
                gathered_mem = [torch.zeros(2, dtype=torch.float64, device=device) for _ in range(world_size)]
                dist.all_gather(gathered_mem, local_mem)
                peak_alloc_ranks = [round(float(t[0].item()), 1) for t in gathered_mem]
                peak_res_ranks = [round(float(t[1].item()), 1) for t in gathered_mem]
            else:
                peak_alloc_ranks = [round(float(local_mem[0].item()), 1)]
                peak_res_ranks = [round(float(local_mem[1].item()), 1)]

            g_mr = max(float(agg_vec[0].item()), 1.0)
            avg_nodes = float(agg_vec[1].item()) / g_mr if use_search_now else 0.0
            pct_z = 100.0 * float(agg_vec[2].item()) / g_mr if use_search_now else 100.0
            if use_search_now and not in_wmt_warmup:
                eta = update_budget_dual(eta, avg_nodes, args.target_budget, lr=0.12, eta_min=1e-6, eta_max=0.05)

            g_ep_n = int(agg_vec[3].item())
            ep_fl = float(agg_vec[4].item()) / max(g_ep_n, 1)
            g_ep_a1 = int(agg_vec[5].item())
            g_ep_a2 = int(agg_vec[6].item())
            g_ep_a3 = int(agg_vec[7].item())
            g_ep_hw = int(agg_vec[8].item())
            g_ep_tr = int(agg_vec[9].item())
            g_val_mae = float(agg_vec[13].item()) / world_size
            g_val_bias = float(agg_vec[14].item()) / world_size
            g_ep_rew_sum = float(agg_vec[15].item())
            g_ep_steps_sum = int(agg_vec[16].item())
            g_ep_keys_sum = int(agg_vec[17].item())
            g_n_upper = int(agg_vec[18].item())
            g_n_combat = int(agg_vec[19].item())
            g_n_exit = int(agg_vec[20].item())
            g_beh = {f"beh_{k}": int(agg_vec[21 + i].item()) for i, k in enumerate(_beh_keys)}
            _ext = 21 + len(_beh_keys)
            g_exit_bias = float(agg_vec[_ext + 0].item()) / max(float(agg_vec[_ext + 1].item()), 1.0)
            g_upper_bias = float(agg_vec[_ext + 2].item()) / max(float(agg_vec[_ext + 3].item()), 1.0)
            g_full_rows = int(agg_vec[_ext + 4].item())
            g_mid_rows = int(agg_vec[_ext + 5].item())
            g_mid_a2_rows = int(agg_vec[_ext + 6].item())
            g_mid_a3_rows = int(agg_vec[_ext + 7].item())
            g_mid_a4_rows = int(agg_vec[_ext + 8].item())
            g_full_pg_rows = int(agg_vec[_ext + 9].item())
            g_mid_pg_rows = int(agg_vec[_ext + 10].item())
            g_mid_ep_n = int(agg_vec[_ext + 11].item())
            g_mid_ep_a2 = int(agg_vec[_ext + 12].item())
            g_mid_ep_a3 = int(agg_vec[_ext + 13].item())
            g_mid_ep_a4 = int(agg_vec[_ext + 14].item())
            g_mid_ep_hw = int(agg_vec[_ext + 15].item())
            g_mid_ep_tr = int(agg_vec[_ext + 16].item())
            g_mid_ep_rew_sum = float(agg_vec[_ext + 17].item())
            g_pool_a2 = int(agg_vec[_ext + 18].item())
            g_pool_a3 = int(agg_vec[_ext + 19].item())
            g_pool_a4 = int(agg_vec[_ext + 20].item())
            _em = _ext + 21
            g_ev_c = _ev_from_moments(*(float(agg_vec[_em + i].item()) for i in range(0, 5)))
            g_ev_u = _ev_from_moments(*(float(agg_vec[_em + i].item()) for i in range(5, 10)))
            g_ev_e = _ev_from_moments(*(float(agg_vec[_em + i].item()) for i in range(10, 15)))
            g_ev_sym_c = _ev_from_moments(*(float(agg_vec[_em + i].item()) for i in range(15, 20)))
            g_ev_sym_u = _ev_from_moments(*(float(agg_vec[_em + i].item()) for i in range(20, 25)))
            g_ev_sym_e = _ev_from_moments(*(float(agg_vec[_em + i].item()) for i in range(25, 30)))
            _dm = _em + 30
            g_dist_rows = max(float(agg_vec[_dm + 1].item()), 1.0)
            g_dist_mean_mae = float(agg_vec[_dm + 0].item()) / g_dist_rows
            g_tgt_hw_mass = float(agg_vec[_dm + 2].item()) / g_dist_rows
            g_pred_hw_mass = float(agg_vec[_dm + 3].item()) / g_dist_rows
            g_tgt_mid_mass = float(agg_vec[_dm + 4].item()) / g_dist_rows
            g_pred_mid_mass = float(agg_vec[_dm + 5].item()) / g_dist_rows
            g_hw_row_cnt = float(agg_vec[_dm + 6].item())
            g_hw_row_frac = g_hw_row_cnt / g_dist_rows
            g_hw_row_tgt_hw = float(agg_vec[_dm + 7].item()) / g_hw_row_cnt if g_hw_row_cnt > 0.0 else 0.0
            g_hw_row_pred_hw = float(agg_vec[_dm + 8].item()) / g_hw_row_cnt if g_hw_row_cnt > 0.0 else 0.0
            g_hw_row_tgt_mid = float(agg_vec[_dm + 9].item()) / g_hw_row_cnt if g_hw_row_cnt > 0.0 else 0.0
            g_hw_row_pred_mid = float(agg_vec[_dm + 10].item()) / g_hw_row_cnt if g_hw_row_cnt > 0.0 else 0.0
            g_dist_cal_hw_thr_mean = float(agg_vec[_dm + 11].item()) / g_dist_rows
            g_dist_cal_mid_lo_mean = float(agg_vec[_dm + 12].item()) / g_dist_rows
            g_dist_cal_act_thrs: dict[str, float | None] = {}
            for _ai, _act_idx in enumerate((1, 2, 3, 4)):
                _a_rows = float(agg_vec[_dm + 13 + 2 * _ai].item())
                _a_sum = float(agg_vec[_dm + 14 + 2 * _ai].item())
                g_dist_cal_act_thrs[f"dist_cal_hw_thr_a{_act_idx}"] = (_a_sum / _a_rows) if _a_rows > 0.0 else None
            g_caux_vic = int(agg_vec[_dm + 21].item())
            g_caux_esc = int(agg_vec[_dm + 22].item())
            g_caux_death = int(agg_vec[_dm + 23].item())
            g_total_rows = max(1, g_full_rows + g_mid_rows)
            g_total_pg_rows = max(1, g_full_pg_rows + g_mid_pg_rows)
            mid_row_frac = float(g_mid_rows) / float(g_total_rows)
            mid_pg_frac = float(g_mid_pg_rows) / float(g_total_pg_rows)
            ep_rew_mean = g_ep_rew_sum / max(g_ep_n, 1)
            mid_ep_rew_mean = g_mid_ep_rew_sum / max(g_mid_ep_n, 1)

            if is_main:
                row = {
                    "round": r, "global_timesteps": int(prior_steps + (r - resume_start_round + 1) * steps_per_round),
                    "reward_preset": str(args.reward_preset),
                    "col_s": t_col, "upd_s": t_upd_s,
                    "c_enc_s": c_enc_s, "c_gpu_s": c_gpu_s, "c_step_s": c_step_s,
                    "lr": cur_lr_t, "muon_lr": cur_lr_m_eff, "lr_scale": float(lr_scale),
                    "adam_group_lrs": eff_adam_lrs, "muon_group_lrs": eff_muon_lrs,
                    "ent_coef": cur_ent, "combat_ent_coef": cur_combat_ent,
                    "pg_weight": cur_pg_weight, "ref_kl_coef": cur_ref_kl, "in_critic_recalib": bool(in_critic_recalib),
                    "ema_updates": teacher_ema.updates if teacher_ema is not None else 0,
                    "shaping_scale": annealer.scale,
                    "shaping_a1": annealer.act1_scale,
                    "shaping_a2": annealer.act2_scale,
                    "shaping_a3": annealer.act3_scale,
                    "shaping_fl": annealer.floor_scale,
                    "shaping_key": annealer.key_scale,
                    "nodes": avg_nodes, "pct_zero": pct_z, "eta": cur_eta,
                    "ep_n": g_ep_n, "ep_fl": ep_fl,
                    "ep_reward_sum": g_ep_rew_sum, "ep_reward_mean": ep_rew_mean,
                    "ep_steps_sum": g_ep_steps_sum, "ep_keys_sum": g_ep_keys_sum,
                    "ep_a1": g_ep_a1, "ep_a2": g_ep_a2, "ep_a3": g_ep_a3, "ep_hw": g_ep_hw, "ep_tr": g_ep_tr,
                    "mid_ep_n": g_mid_ep_n, "mid_ep_a2": g_mid_ep_a2, "mid_ep_a3": g_mid_ep_a3, "mid_ep_a4": g_mid_ep_a4,
                    "mid_ep_hw": g_mid_ep_hw, "mid_ep_tr": g_mid_ep_tr, "mid_ep_reward_mean": mid_ep_rew_mean,
                    "total_ep_hw": g_ep_hw + g_mid_ep_hw,
                    "full_rows": g_full_rows, "mid_rows": g_mid_rows,
                    "mid_a2_rows": g_mid_a2_rows, "mid_a3_rows": g_mid_a3_rows, "mid_a4_rows": g_mid_a4_rows,
                    "mid_row_frac": mid_row_frac, "mid_pg_frac": mid_pg_frac,
                    "pool_a2": g_pool_a2, "pool_a3": g_pool_a3, "pool_a4": g_pool_a4,
                    "n_upper_rows": g_n_upper, "n_combat_rows": g_n_combat, "n_exit_rows": g_n_exit,
                    "cuda_peak_alloc_mb_ranks": peak_alloc_ranks if device.type == "cuda" else None,
                    "cuda_peak_res_mb_ranks": peak_res_ranks if device.type == "cuda" else None,
                    "cuda_peak_alloc_mb_max": max(peak_alloc_ranks) if device.type == "cuda" else None,
                    "cuda_peak_res_mb_max": max(peak_res_ranks) if device.type == "cuda" else None,
                    **g_beh,
                    "ev_c": g_ev_c, "ev_u": g_ev_u, "ev_e": g_ev_e,
                    "ev_sym_c": g_ev_sym_c, "ev_sym_u": g_ev_sym_u, "ev_sym_e": g_ev_sym_e,
                    "critic_target_version": CRITIC_TARGET_VERSION,
                    "adv_norm_version": ADV_NORM_VERSION,
                    "entropy_bonus_version": ENTROPY_BONUS_VERSION,
                    "combat_aux_coef": float(args.combat_aux_coef),
                    "combat_aux_hp_weight": float(args.combat_aux_hp_weight),
                    "caux_fights_vic": g_caux_vic,
                    "caux_fights_esc": g_caux_esc,
                    "caux_fights_death": g_caux_death,
                    "u_vstd_mean": t_upd["u_vstd_mean"],
                    "c_vstd_mean": t_upd["c_vstd_mean"],
                    "u_vstd_med": t_upd["u_vstd_med"],
                    "c_vstd_med": t_upd["c_vstd_med"],
                    "u_vstd_mig_ratio": t_upd["u_vstd_mig_ratio"],
                    "c_vstd_mig_ratio": t_upd["c_vstd_mig_ratio"],
                    "dist_mean_mae": g_dist_mean_mae,
                    "dist_cal_version": 2,
                    "dist_cal_rows": int(round(g_dist_rows)),
                    "dist_cal_tgt_hw_mass": g_tgt_hw_mass, "dist_cal_pred_hw_mass": g_pred_hw_mass,
                    "dist_cal_tgt_mid_mass": g_tgt_mid_mass, "dist_cal_pred_mid_mass": g_pred_mid_mass,
                    "dist_cal_hw_row_cnt": int(round(g_hw_row_cnt)),
                    "dist_cal_hw_row_frac": g_hw_row_frac,
                    "dist_cal_hw_row_tgt_hw": g_hw_row_tgt_hw, "dist_cal_hw_row_pred_hw": g_hw_row_pred_hw,
                    "dist_cal_hw_row_tgt_mid": g_hw_row_tgt_mid, "dist_cal_hw_row_pred_mid": g_hw_row_pred_mid,
                    "dist_cal_hw_thr_mean": g_dist_cal_hw_thr_mean,
                    "dist_cal_mid_lo_mean": g_dist_cal_mid_lo_mean,
                    **g_dist_cal_act_thrs,
                    "val_mae": g_val_mae, "val_bias": g_val_bias,
                    "exit_bias": g_exit_bias, "upper_bias": g_upper_bias,
                    **t_upd, "w_qft": w_upd["qf_tree_loss"], "s_adv": w_upd["s_adv"],
                }
                history["rounds"].append(row)
                rounds_jsonl = os.path.join(args.out_dir, "rounds.jsonl")
                with open(rounds_jsonl, "a", encoding="utf-8") as jf:
                    jf.write(json.dumps(row, separators=(",", ":")) + "\n")
                gn_str = (
                    f"gn={t_upd['grad_norm']:.2f}/{t_upd['critic_grad_norm']:.2f}"
                    if decoupled_critic
                    else f"gn={t_upd['grad_norm']:.2f}(a={t_upd['adam_grad_norm']:.2f}/m={t_upd['muon_grad_norm']:.2f},mmax={t_upd['max_muon_grad_norm_step']:.2f},gc={t_upd['grad_clip_frac']:.2f})"
                )
                line = (
                    f"[R{r:03d}] col={t_col:.1f}s upd={t_upd_s:.1f}s ({int(t_upd['n_steps'])}st) | "
                    f"ep={g_ep_n} fl={ep_fl:.1f} rew={ep_rew_mean:.4f} a1={g_ep_a1} a2={g_ep_a2} a3={g_ep_a3} hw={g_ep_hw} tr={g_ep_tr} | "
                    f"ev(u/c/e)={g_ev_u:.2f}/{g_ev_c:.2f}/{g_ev_e:.2f} "
                    f"ev_s(u/c/e)={g_ev_sym_u:.2f}/{g_ev_sym_c:.2f}/{g_ev_sym_e:.2f} "
                    f"dm={g_dist_mean_mae:.4f} hwm_cal={g_hw_row_tgt_hw:.2f}/{g_hw_row_pred_hw:.2f} "
                    f"midm_cal={g_hw_row_tgt_mid:.2f}/{g_hw_row_pred_mid:.2f} "
                    f"cal_sel={int(round(g_hw_row_cnt))}/{int(round(g_dist_rows))} "
                    f"cal_thr={g_dist_cal_hw_thr_mean:.2f}/{g_dist_cal_mid_lo_mean:.2f} "
                    f"ent(u/c)={t_upd['ent_u']:.2f}/{t_upd['ent_c']:.2f} "
                    f"gini(u/c)={t_upd['gini_u']:.2f}/{t_upd['gini_c']:.2f} "
                    f"kl={t_upd['approx_kl']:.4f} clp={t_upd['clip_frac']:.2f} "
                    f"kl_uc={t_upd['kl_u']:.4f}/{t_upd['kl_c']:.4f} clp_uc={t_upd['clip_u']:.2f}/{t_upd['clip_c']:.2f} "
                    f"ascale={t_upd['u_adv_scale']:.4f}/{t_upd['c_adv_scale']:.4f} "
                    f"astd={t_upd['u_adv_std']:.4f}/{t_upd['c_adv_std']:.4f} "
                    f"{gn_str} lr={cur_lr_t:.1e} shp={annealer.scale:.2f} shp_s={annealer.act1_scale:.2f}/{annealer.act2_scale:.2f}/{annealer.act3_scale:.2f}"
                )
                if args.combat_aux_coef > 0.0:
                    line += (
                        f" | caux={t_upd['c_aux']:.4f}(w={t_upd['c_aux_win']:.3f}/hp={t_upd['c_aux_hp']:.4f},"
                        f"cov={100*t_upd['c_aux_cov']:.0f}%)"
                    )
                if mid_start_active:
                    line += (
                        f" | mid(ep={g_mid_ep_n}[{g_mid_ep_a2}/{g_mid_ep_a3}/{g_mid_ep_a4}] hw={g_mid_ep_hw} "
                        f"row={100*mid_row_frac:.1f}% pg={100*mid_pg_frac:.1f}% pool={g_pool_a2}/{g_pool_a3}/{g_pool_a4})"
                    )
                if ref_teacher is not None or in_critic_recalib:
                    mode_tag = "RECALIB" if in_critic_recalib else "REFKL"
                    line += (
                        f" | {mode_tag}({cur_ref_kl:.3f}) kl_ref={t_upd['kl_ref_u']:.4f}/{t_upd['kl_ref_c']:.4f} "
                        f"vb={g_val_bias:+.4f}"
                    )
                if use_search_now:
                    line += (
                        f" | c_kl={t_upd['c_dist']:.3f} nodes={avg_nodes:.2f} zero={pct_z:.0f}% "
                        f"eta={cur_eta:.5f} qft={w_upd['qf_tree_loss']:.4f} s_adv={w_upd['s_adv']:.2f}"
                    )
                    if r == args.search_start_round:
                        line += f" replay_err={w_upd['max_replay_err']:.2e}"
                if args.profile_timing:
                    line += (
                        f" | prof: col(enc={c_enc_s:.1f} pref={c_pref_s:.1f} u={c_u_s:.1f} c={c_c_s:.1f} e={c_e_s:.1f} step={c_step_s:.1f}) "
                        f"upd(flat={t_upd['flat_s']:.1f} u={t_upd['upper_s']:.1f} c={t_upd['combat_s']:.1f} "
                        f"e={t_upd['exit_s']:.1f} sync={t_upd['sync_s']:.1f} opt={t_upd['opt_s']:.1f})"
                    )
                print(line, flush=True)

            do_eval = (r % args.eval_every == 0) or (r == args.rounds)
            do_save = do_eval or (r % save_every == 0)
            ev_rec: dict[str, Any] | None = None
            if do_eval:
                ev0 = evaluate_stage2_whole_game(
                    teacher, ctrl, games=args.eval_games, slots=128, seed=args.eval_seed,
                    w_max=0, k_wave=args.k_wave, eta=0.0, device=device, use_bf16=use_bf16,
                    num_threads=args.num_threads, rank=rank, world_size=world_size,
                    reward_settings=base_reward_settings,
                )
                ev0_ema: dict[str, Any] | None = None
                if teacher_ema is not None:
                    with teacher_ema.apply_to(teacher):
                        ev0_ema = evaluate_stage2_whole_game(
                            teacher, ctrl, games=args.eval_games, slots=128, seed=args.eval_seed,
                            w_max=0, k_wave=args.k_wave, eta=0.0, device=device, use_bf16=use_bf16,
                            num_threads=args.num_threads, rank=rank, world_size=world_size,
                            reward_settings=base_reward_settings,
                        )
                prev_scales = annealer.scales_tuple()
                prev_scale = annealer.scale
                if is_main:
                    # Feed smoother EMA frozen clear rates into staged annealer when EMA is active (falls back to raw otherwise)
                    rate_src = ev0_ema if ev0_ema is not None else ev0
                    n_ev = max(1, int(rate_src["games"]))
                    a2_rate = float(rate_src["act2_clears"]) / n_ev
                    a3_rate = float(rate_src["act3_clears"]) / n_ev
                    hw_rate = float(rate_src["heart_wins"]) / n_ev
                    annealer.observe_eval(hw_rate, frozen_a2_rate=a2_rate, frozen_a3_rate=a3_rate)
                    s_ns = _eval_rank_score(ev0)
                    if s_ns is not None and (best_ns_score is None or s_ns >= best_ns_score):
                        best_ns_score = s_ns
                        best_ns_round = r
                    s_em = _eval_rank_score(ev0_ema)
                    if s_em is not None and (best_ema_score is None or s_em >= best_ema_score):
                        best_ema_score = s_em
                        best_ema_round = r
                if world_size > 1:
                    shp_vec = torch.tensor(
                        [
                            annealer.act1_scale,
                            annealer.act2_scale,
                            annealer.act3_scale,
                            annealer.target_act1_scale,
                            annealer.target_act2_scale,
                            annealer.target_act3_scale,
                            -1.0 if annealer.a2_ema is None else annealer.a2_ema,
                            -1.0 if annealer.a3_ema is None else annealer.a3_ema,
                            -1.0 if annealer.hw_ema is None else annealer.hw_ema,
                            float(best_ema_round),
                            float(best_ns_round),
                        ],
                        dtype=torch.float64,
                        device=device,
                    )
                    dist.broadcast(shp_vec, src=0)
                    annealer.act1_scale = float(shp_vec[0].item())
                    annealer.act2_scale = float(shp_vec[1].item())
                    annealer.act3_scale = float(shp_vec[2].item())
                    annealer.target_act1_scale = float(shp_vec[3].item())
                    annealer.target_act2_scale = float(shp_vec[4].item())
                    annealer.target_act3_scale = float(shp_vec[5].item())
                    annealer.a2_ema = None if float(shp_vec[6].item()) < 0.0 else float(shp_vec[6].item())
                    annealer.a3_ema = None if float(shp_vec[7].item()) < 0.0 else float(shp_vec[7].item())
                    annealer.hw_ema = None if float(shp_vec[8].item()) < 0.0 else float(shp_vec[8].item())
                    best_ema_round = int(round(float(shp_vec[9].item())))
                    best_ns_round = int(round(float(shp_vec[10].item())))
                annealer.step_round(shaping_step_per_round)
                if annealer.scales_tuple() != prev_scales:
                    env.set_reward_config(annealer.build_reward_config(base_reward_settings))
                ev_rec = {
                    "round": r,
                    "no_search": ev0,
                    "shaping_scale": annealer.scale,
                    "shaping_a1": annealer.act1_scale,
                    "shaping_a2": annealer.act2_scale,
                    "shaping_a3": annealer.act3_scale,
                    "shaping_fl": annealer.floor_scale,
                    "shaping_key": annealer.key_scale,
                    "a2_ema": annealer.a2_ema,
                    "a3_ema": annealer.a3_ema,
                    "hw_ema": annealer.hw_ema,
                }
                if ev0_ema is not None:
                    ev_rec["no_search_ema"] = ev0_ema
                if is_main:
                    stage_str = f"{annealer.act1_scale:.2f}/{annealer.act2_scale:.2f}/{annealer.act3_scale:.2f}"
                    ema_str = (
                        f"a2={annealer.a2_ema:.1%} a3={annealer.a3_ema:.1%} hw={annealer.hw_ema:.1%}"
                        if (annealer.a2_ema is not None and annealer.a3_ema is not None and annealer.hw_ema is not None)
                        else f"hw_ema={annealer.hw_ema:.1%}"
                    )
                    shp_note = (
                        f" | shp {prev_scale:.2f}->{annealer.scale:.2f} [{stage_str}] ({ema_str})"
                        if annealer.scales_tuple() != prev_scales
                        else f" | shp={annealer.scale:.2f} [{stage_str}]"
                    )
                    print(
                        f"  >>> [EVAL R{r:03d} NO-SEARCH] A1={ev0['act1_clears']}/{ev0['games']} ({100*ev0['act1_clears']/ev0['games']:.1f}%) "
                        f"A2={ev0['act2_clears']} A3={ev0['act3_clears']} HW={ev0['heart_wins']} fl={ev0['avg_floor']:.2f} p50={ev0['floor_p50']:.0f} rew={ev0['avg_reward']:.4f} ({ev0['wall_s']:.1f}s){shp_note}",
                        flush=True,
                    )
                    if ev0_ema is not None and teacher_ema is not None:
                        dfl = ev0_ema["avg_floor"] - ev0["avg_floor"]
                        drew = ev0_ema["avg_reward"] - ev0["avg_reward"]
                        print(
                            f"  >>> [EVAL R{r:03d} EMA({teacher_ema.updates}) ] A1={ev0_ema['act1_clears']}/{ev0_ema['games']} ({100*ev0_ema['act1_clears']/ev0_ema['games']:.1f}%) "
                            f"A2={ev0_ema['act2_clears']} A3={ev0_ema['act3_clears']} HW={ev0_ema['heart_wins']} fl={ev0_ema['avg_floor']:.2f} p50={ev0_ema['floor_p50']:.0f} rew={ev0_ema['avg_reward']:.4f} "
                            f"(dfl={dfl:+.2f} drew={drew:+.4f}, {ev0_ema['wall_s']:.1f}s)",
                            flush=True,
                        )
                if use_search_now:
                    evw = evaluate_stage2_whole_game(
                        teacher, ctrl, games=args.eval_games, slots=128, seed=args.eval_seed,
                        w_max=args.w_max, k_wave=args.k_wave, eta=eta, device=device, use_bf16=use_bf16,
                        num_threads=args.num_threads, rank=rank, world_size=world_size,
                        reward_settings=base_reward_settings,
                    )
                    if is_main:
                        ci = run_causal_intervention_check(ctrl, wmt_records, device, use_bf16)
                        ev_rec["wave_wmt"] = evw
                        ev_rec["causal"] = ci
                        print(
                            f"  >>> [EVAL R{r:03d} WAVE-WMT ] A1={evw['act1_clears']}/{evw['games']} ({100*evw['act1_clears']/evw['games']:.1f}%) "
                            f"A2={evw['act2_clears']} A3={evw['act3_clears']} HW={evw['heart_wins']} fl={evw['avg_floor']:.2f} p50={evw['floor_p50']:.0f} rew={evw['avg_reward']:.4f} | "
                            f"nodes={evw['avg_nodes']:.2f} zero={evw['pct_zero']:.1f}% flip={evw['flip_pct']:.1f}% CAUSAL={ci['argmax_flip_pct']:.1f}% ({evw['wall_s']:.1f}s)",
                            flush=True,
                        )

            else:
                prev_scales_r = annealer.scales_tuple()
                annealer.step_round(shaping_step_per_round)
                if annealer.scales_tuple() != prev_scales_r:
                    env.set_reward_config(annealer.build_reward_config(base_reward_settings))

            wmt_records.clear()
            round_notable_inventories = (
                env.drain_notable_inventories()
                if (capture_inventory and hasattr(env, "drain_notable_inventories"))
                else []
            )
            if do_save:
                # Lossless per-rank checkpoint (includes optimizer states, RNGs, nonce, + in-flight env_replay)
                env_replay = env.get_replay_state() if hasattr(env, "get_replay_state") else None
                inventory_rows = (
                    _collect_checkpoint_inventory_rows(env, round_notable_inventories, max_notable=64)
                    if capture_inventory
                    else None
                )
                rank_ckpt_tmp = os.path.join(rank_dir, f"stage2_r{r:03d}.pt.tmp")
                rank_ckpt = os.path.join(rank_dir, f"stage2_r{r:03d}.pt")
                torch.save(
                    {
                        "round": r,
                        "world_size": world_size,
                        "obs_version": int(C.OBS_VERSION),
                        "critic_schema": val_owner.value_head.schema_id,
                        "critic_target_version": CRITIC_TARGET_VERSION,
                        "adv_norm_version": ADV_NORM_VERSION,
                        "entropy_bonus_version": ENTROPY_BONUS_VERSION,
                        "adv_scale_ema": adv_scale_ema.state_dict() if adv_scale_ema is not None else None,
                        "reward_preset": str(args.reward_preset),
                        "reward_settings": asdict(base_reward_settings),
                        "reward_annealer": annealer.state_dict(),
                        "ref_anchor": ref_anchor_meta,
                        "mcfg": asdict(mcfg),
                        "critic_mcfg": asdict(critic_mcfg) if (decoupled_critic and critic_mcfg is not None) else None,
                        "wcfg": asdict(wcfg),
                        "teacher": teacher.state_dict(),
                        "critic": critic.state_dict() if (decoupled_critic and critic is not None) else None,
                        "teacher_ema": teacher_ema.state_dict() if teacher_ema is not None else None,
                        "ctrl": ctrl.state_dict(),
                        "opt_adam": opt_adam.state_dict(),
                        "opt_muon": opt_muon.state_dict() if opt_muon is not None else None,
                        "opt_critic_adam": opt_critic_adam.state_dict() if opt_critic_adam is not None else None,
                        "opt_critic_muon": opt_critic_muon.state_dict() if opt_critic_muon is not None else None,
                        "opt_wmt": opt_wmt.state_dict(),
                        "eta": eta,
                        "env_replay": env_replay,
                        "inventory_rows": inventory_rows,
                        "torch_rng": torch.get_rng_state().cpu(),
                        "cuda_rng": torch.cuda.get_rng_state(device).cpu() if device.type == "cuda" else None,
                        "np_rng": rng_np.bit_generator.state,
                        "nonce_counter": int(nonce_counter[0]),
                    },
                    rank_ckpt_tmp,
                )
                os.replace(rank_ckpt_tmp, rank_ckpt)
                if args.keep_last_rank_ckpts > 0:
                    protected_rounds = {rk for rk in (best_ema_round, best_ns_round, r) if rk > 0}
                    for old_p in select_rank_ckpts_to_prune(
                        list(Path(rank_dir).glob("stage2_r*.pt")),
                        keep_last=int(args.keep_last_rank_ckpts),
                        milestone_every=int(args.keep_milestone_every),
                        protected_rounds=protected_rounds,
                        current_round=r,
                    ):
                        try:
                            old_p.unlink()
                        except OSError:
                            pass
                if world_size > 1:
                    dist.barrier()
                if is_main:
                    if ev_rec is not None:
                        history["evals"].append(ev_rec)
                    if do_eval:
                        top_tmp = os.path.join(args.out_dir, f"stage2_r{r:03d}.pt.tmp")
                        top_ckpt = os.path.join(args.out_dir, f"stage2_r{r:03d}.pt")
                        torch.save(
                            {
                                "round": r,
                                "obs_version": int(C.OBS_VERSION),
                                "critic_schema": val_owner.value_head.schema_id,
                                "reward_preset": str(args.reward_preset),
                                "reward_settings": asdict(base_reward_settings),
                                "reward_annealer": annealer.state_dict(),
                                "ref_anchor": ref_anchor_meta,
                                "mcfg": asdict(mcfg),
                                "critic_mcfg": asdict(critic_mcfg) if (decoupled_critic and critic_mcfg is not None) else None,
                                "wcfg": asdict(wcfg),
                                "teacher": teacher.state_dict(),
                                "critic": critic.state_dict() if (decoupled_critic and critic is not None) else None,
                                "teacher_ema": teacher_ema.state_dict() if teacher_ema is not None else None,
                                "ctrl": ctrl.state_dict(),
                                "eta": eta,
                            },
                            top_tmp,
                        )
                        os.replace(top_tmp, top_ckpt)
                    hist_tmp = hist_path + ".tmp"
                    with open(hist_tmp, "w") as f:
                        json.dump(history, f, indent=2)
                    os.replace(hist_tmp, hist_path)
                    if best_ema_round > 0 or best_ns_round > 0:
                        best_p = os.path.join(args.out_dir, "best_checkpoints.json")
                        best_tmp = best_p + ".tmp"
                        with open(best_tmp, "w") as f:
                            json.dump(
                                {
                                    "best_ema_round": best_ema_round,
                                    "best_ema_reward": best_ema_score[0] if best_ema_score is not None else None,
                                    "best_ema_heart_wins": best_ema_score[1] if best_ema_score is not None else None,
                                    "best_ns_round": best_ns_round,
                                    "best_ns_reward": best_ns_score[0] if best_ns_score is not None else None,
                                    "best_ns_heart_wins": best_ns_score[1] if best_ns_score is not None else None,
                                },
                                f,
                                indent=2,
                            )
                        os.replace(best_tmp, best_p)
                    man_tmp = os.path.join(args.out_dir, "latest_committed.json.tmp")
                    man_path = os.path.join(args.out_dir, "latest_committed.json")
                    with open(man_tmp, "w") as f:
                        json.dump({"round": r, "world_size": world_size}, f)
                    os.replace(man_tmp, man_path)
                if world_size > 1:
                    dist.barrier()
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
