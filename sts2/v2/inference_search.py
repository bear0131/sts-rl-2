"""High-performance, 100% rule-legal test-time inference & search engine for TeacherV2.

Combines four orthogonal, strictly vanilla-legal test-time levers on top of trained
Stage-2 `TeacherV2` checkpoints:
  1. Multi-checkpoint Weight Soup (SWA) and Policy+Value Ensembling (`TeacherEnsemble`).
  2. TeacherV2-backed Multi-World Adaptive Batched MCTS (`C.BatchedMctsEngine`) with
     V2-DOME-verified `redeterminizePreserveKnown`, cached `TeacherPrefixBank`,
     calibrated `forward_combat_prior` / `forward_exit` leaf evaluation, Two-Zone
     Survival-Aware PUCT (`robust_q_norm`), and KL-regularized / LCB root commit rules.
  3. Leak-free Multi-World Upper-Layer Bellman Lookahead (`expand_upper_lookahead` +
     `redeterminizeUpperSlot`) aligned strictly to `terminal_mix=1.0` (`heart_bonus=4.0`,
     zero intermediate rewards) with 2-step `CARD_SELECT` resolution and screen filtering.
  4. Optional post-hoc monotone value calibration (e.g., danger-tail correction).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import sts_v2_native as C
from .config import ModelConfig, RewardSettings, get_reward_preset
from .model import TeacherV2
from .wmt_stage2 import (
    TeacherPrefixBank,
    _init_ddp,
    _make_vec_env,
    _map_max_len_np,
    _static_s_max_len_np,
    _to_device_dict,
    build_native_reward_config,
)

# ScreenState enum values from game/include/game/GameContext.h
SCREEN_EVENT = 1
SCREEN_REWARDS = 2
SCREEN_BOSS_RELIC = 3
SCREEN_CARD_SELECT = 4
SCREEN_MAP = 5
SCREEN_TREASURE = 6
SCREEN_REST = 7
SCREEN_SHOP = 8

SCREEN_NAME_TO_ID: dict[str, int] = {
    "event": SCREEN_EVENT,
    "rewards": SCREEN_REWARDS,
    "boss_relic": SCREEN_BOSS_RELIC,
    "card_select": SCREEN_CARD_SELECT,
    "map": SCREEN_MAP,
    "treasure": SCREEN_TREASURE,
    "rest": SCREEN_REST,
    "shop": SCREEN_SHOP,
}

# Screens where most transitions are deterministic given public state
DETERMINISTIC_UPPER_SCREENS = frozenset({
    SCREEN_REWARDS,
    SCREEN_BOSS_RELIC,
    SCREEN_CARD_SELECT,
    SCREEN_REST,
    SCREEN_SHOP,
})

_BG_POOL: ThreadPoolExecutor | None = None


def _get_bg_pool() -> ThreadPoolExecutor:
    global _BG_POOL
    if _BG_POOL is None:
        _BG_POOL = ThreadPoolExecutor(max_workers=1)
    return _BG_POOL


def build_terminal_reward_config(heart_bonus: float = 4.0) -> C.RewardConfig:
    """Strict vanilla RewardConfig matching `terminal_mix=1.0` V(s) = heart_bonus * P(heart_win)."""
    rc = C.RewardConfig()
    rc.floor_reward = 0.0
    rc.act1_bonus = 0.0
    rc.act2_bonus = 0.0
    rc.act3_bonus = 0.0
    rc.key_bonus = 0.0
    rc.act4_entry_bonus = 0.0
    rc.heart_bonus = float(heart_bonus)
    rc.enable_act4 = True
    rc.force_last_chance_keys = True
    if hasattr(rc, "heavenly_punishment"):
        rc.heavenly_punishment = False
    return rc


def _parse_ckpt_spec(spec: str) -> tuple[str, str, float]:
    """Parse `path[:ema|raw[:weight]]`."""
    parts = spec.rsplit(":", 2)
    if len(parts) == 3 and parts[1] in ("ema", "raw"):
        return parts[0], parts[1], float(parts[2])
    parts2 = spec.rsplit(":", 1)
    if len(parts2) == 2 and parts2[1] in ("ema", "raw"):
        return parts2[0], parts2[1], 1.0
    return spec, "ema", 1.0


def _build_mcfg_from_ckpt(ck: dict[str, Any], path_hint: str) -> ModelConfig:
    ck_obs_v = ck.get("obs_version")
    if ck_obs_v is not None and int(ck_obs_v) != int(C.OBS_VERSION):
        raise RuntimeError(
            f"obs_version mismatch for {path_hint}: ckpt v{ck_obs_v} != native v{int(C.OBS_VERSION)}"
        )
    m_dict = dict(ck["mcfg"])
    if "card_meta_dim" not in m_dict:
        m_dict["card_meta_dim"] = (
            int(ck["teacher"]["upper_obj_card_meta_proj.weight"].shape[1])
            if "upper_obj_card_meta_proj.weight" in ck["teacher"]
            else 0
        )
    if "floor_embedding" not in m_dict:
        m_dict["floor_embedding"] = "floor_emb.weight" in ck["teacher"]
    if "map_dag_max_pool" not in m_dict:
        m_dict["map_dag_max_pool"] = "map_dag_max_proj.weight" in ck["teacher"]
    if "compact_map_prefix" not in m_dict:
        m_dict["compact_map_prefix"] = False
    if "base_combat_obs" not in m_dict:
        m_dict["base_combat_obs"] = False
    return ModelConfig(**m_dict)


def _extract_state_dict(ck: dict[str, Any], head: str) -> dict[str, torch.Tensor]:
    base_sd = dict(ck["teacher"])
    if head == "raw":
        return base_sd
    ema_obj = ck.get("teacher_ema")
    if ema_obj is None:
        raise RuntimeError("Checkpoint has no `teacher_ema` state dict; specify `:raw` explicitly.")
    if isinstance(ema_obj, dict) and isinstance(ema_obj.get("shadow"), dict):
        merged = dict(base_sd)
        for k, v in ema_obj["shadow"].items():
            merged[k] = v
        return merged
    return dict(ema_obj)


def load_teacher_member(spec: str, device: torch.device) -> tuple[TeacherV2, float, dict[str, Any]]:
    """Load one TeacherV2 member or a `soup:spec1,spec2,...` weight-averaged TeacherV2."""
    if spec.startswith("soup:"):
        sub_str = spec[len("soup:"):]
        # Optional trailing weight after `|w`
        if "|" in sub_str:
            sub_str, w_str = sub_str.rsplit("|", 1)
            out_w = float(w_str)
        else:
            out_w = 1.0
        sub_specs = [s.strip() for s in sub_str.split(",") if s.strip()]
        if not sub_specs:
            raise ValueError(f"Empty soup spec: {spec!r}")
        acc_sd: dict[str, torch.Tensor] | None = None
        w_sum = 0.0
        mcfg: ModelConfig | None = None
        meta: dict[str, Any] = {"soup_members": []}
        for ss in sub_specs:
            p, head, sw = _parse_ckpt_spec(ss)
            ck = torch.load(p, map_location="cpu", weights_only=False)
            if mcfg is None:
                mcfg = _build_mcfg_from_ckpt(ck, p)
                meta["reward_preset"] = str(ck.get("reward_preset", "ad_ladder_v1"))
            sd = _extract_state_dict(ck, head)
            if acc_sd is None:
                acc_sd = {k: (v.float() * sw if v.is_floating_point() else v.clone()) for k, v in sd.items()}
            else:
                for k, v in sd.items():
                    if v.is_floating_point():
                        acc_sd[k].add_(v.float(), alpha=sw)
            w_sum += sw
            meta["soup_members"].append(f"{Path(p).name}:{head}:{sw}")
        assert mcfg is not None and acc_sd is not None
        final_sd = {k: (v / w_sum if v.is_floating_point() else v) for k, v in acc_sd.items()}
        model = TeacherV2(mcfg).to(device)
        model.load_state_dict(final_sd, strict=True)
        model.eval()
        return model, out_w, meta

    p, head, weight = _parse_ckpt_spec(spec)
    ck = torch.load(p, map_location=device, weights_only=False)
    mcfg = _build_mcfg_from_ckpt(ck, p)
    sd = _extract_state_dict(ck, head)
    model = TeacherV2(mcfg).to(device)
    model.load_state_dict(sd, strict=True)
    model.eval()
    return model, weight, {
        "path": str(p),
        "head": head,
        "weight": weight,
        "reward_preset": str(ck.get("reward_preset", "ad_ladder_v1")),
    }


@dataclass
class ValueCalibrator:
    """Optional piecewise-linear monotone value calibrator on V in [0, 4]."""

    knots_x: np.ndarray | None = None
    knots_y: np.ndarray | None = None

    def apply_tensor(self, v: torch.Tensor) -> torch.Tensor:
        if self.knots_x is None or self.knots_y is None:
            return v
        v_np = v.detach().float().cpu().numpy()
        c_np = np.interp(v_np, self.knots_x, self.knots_y).astype(np.float32)
        return torch.from_numpy(c_np).to(device=v.device, dtype=v.dtype)

    def apply_np(self, v: np.ndarray) -> np.ndarray:
        if self.knots_x is None or self.knots_y is None:
            return v
        return np.interp(v, self.knots_x, self.knots_y).astype(np.float32)

    @classmethod
    def from_json(cls, path: str | None) -> "ValueCalibrator":
        if not path:
            return cls()
        d = json.loads(Path(path).read_text())
        return cls(
            knots_x=np.asarray(d["knots_x"], dtype=np.float32),
            knots_y=np.asarray(d["knots_y"], dtype=np.float32),
        )


class TeacherEnsemble:
    """Weighted ensemble of 1..M TeacherV2 models with per-model Static-KV TeacherPrefixBanks."""

    def __init__(
        self,
        specs: list[str],
        num_envs: int,
        device: torch.device,
        *,
        fusion: str = "log_prob",  # "log_prob" | "prob"
        value_lcb_z: float = 0.0,
        calibrator: ValueCalibrator | None = None,
    ):
        if not specs:
            raise ValueError("TeacherEnsemble requires at least one checkpoint spec")
        if fusion not in ("log_prob", "prob"):
            raise ValueError(f"Unsupported fusion={fusion!r}")
        self.device = device
        self.fusion = fusion
        self.value_lcb_z = float(value_lcb_z)
        self.calibrator = calibrator if calibrator is not None else ValueCalibrator()
        self.models: list[TeacherV2] = []
        raw_weights: list[float] = []
        self.metas: list[dict[str, Any]] = []
        for sp in specs:
            m, w, meta = load_teacher_member(sp, device)
            self.models.append(m)
            raw_weights.append(float(w))
            self.metas.append(meta)
        w_sum = sum(raw_weights)
        self.weights = [w / w_sum for w in raw_weights]
        self.banks = [TeacherPrefixBank(num_envs, device) for _ in self.models]
        self.reward_preset = str(self.metas[0].get("reward_preset", "ad_ladder_v1"))
        self._meta_versions = np.zeros(num_envs, dtype=np.int64)
        self.slot_has_dome = np.zeros(num_envs, dtype=bool)
        self.slot_is_heart_fight = np.zeros(num_envs, dtype=bool)
        # obs_v21.h encodes relic_id as (static_cast<int>(id) + 1) because 0 is PAD.
        self._dome_relic_id = int(C.relic_id_by_name("RUNIC_DOME")) + 1

    def reset_caches(self) -> None:
        for bank in self.banks:
            bank.release_gpu_cache()
        self._meta_versions.fill(0)
        self.slot_has_dome.fill(False)
        self.slot_is_heart_fight.fill(False)

    @property
    def size(self) -> int:
        return len(self.models)

    @torch.no_grad()
    def sync_slots(
        self,
        env: C.VecStsEnv,
        slots: np.ndarray,
        versions: np.ndarray,
        use_bf16: bool,
    ) -> None:
        if len(slots) > 0:
            stale_mask = versions[slots] != self._meta_versions[slots]
            if stale_mask.any():
                stale_s = np.asarray(slots[stale_mask], dtype=np.int32)
                pref_np = env.encode_static_prefixes(stale_s)
                n_rel = pref_np["n_relics"]
                rel_ids = pref_np["relic_id"]
                run_int = pref_np["run_int"]
                run_flt = pref_np["run_flt"]
                for i, sid in enumerate(stale_s):
                    nr = int(n_rel[i])
                    self.slot_has_dome[sid] = bool(nr > 0 and (rel_ids[i, :nr] == self._dome_relic_id).any())
                    self.slot_is_heart_fight[sid] = bool(int(run_int[i, 7]) == 1 and float(run_flt[i, 11]) > 0.5)
                self._meta_versions[stale_s] = versions[stale_s]
        for m, bank in zip(self.models, self.banks):
            bank.sync_slots(env, m, slots, versions, use_bf16, store_cpu=False)

    def _combine_policy_and_value(
        self,
        logits_list: list[torch.Tensor],
        values_list: list[torch.Tensor],
        legal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(logits_list) == 1:
            lg = logits_list[0].float()
            lp = F.log_softmax(lg, dim=-1).masked_fill(~legal_mask, -1e9)
            pr = F.softmax(lg, dim=-1) * legal_mask.float()
            v = self.calibrator.apply_tensor(values_list[0].float())
            return lp, pr, v, torch.zeros_like(v)

        k_m = len(logits_list)
        w_sub = self.weights[:k_m]
        w_norm = [w / sum(w_sub) for w in w_sub]
        if self.fusion == "log_prob":
            lp = torch.zeros_like(logits_list[0], dtype=torch.float32)
            for w, lg in zip(w_norm, logits_list):
                lp = lp + w * F.log_softmax(lg.float(), dim=-1)
            lp = lp.masked_fill(~legal_mask, -1e9)
            lp = F.log_softmax(lp, dim=-1).masked_fill(~legal_mask, -1e9)
            pr = lp.exp() * legal_mask.float()
        else:
            pr = torch.zeros_like(logits_list[0], dtype=torch.float32)
            for w, lg in zip(w_norm, logits_list):
                pr = pr + w * (F.softmax(lg.float(), dim=-1) * legal_mask.float())
            pr = pr / pr.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            lp = torch.log(pr.clamp(min=1e-12)).masked_fill(~legal_mask, -1e9)

        vs = torch.stack([self.calibrator.apply_tensor(v.float()) for v in values_list], dim=0)
        w_t = torch.tensor(w_norm, dtype=torch.float32, device=vs.device).view(-1, 1)
        v_mean = (vs * w_t).sum(dim=0)
        v_var = ((vs - v_mean.unsqueeze(0)).pow(2) * w_t).sum(dim=0)
        v_std = v_var.clamp(min=0.0).sqrt()
        v_eff = v_mean - self.value_lcb_z * v_std
        return lp, pr, v_eff, v_std

    @torch.no_grad()
    def forward_upper(
        self,
        upper_obs_np: dict[str, np.ndarray],
        use_bf16: bool,
    ) -> dict[str, torch.Tensor]:
        u_map_max = _map_max_len_np(upper_obs_np)
        u_t = _to_device_dict(upper_obs_np, self.device)
        logits_list: list[torch.Tensor] = []
        values_list: list[torch.Tensor] = []
        legal_mask: torch.Tensor | None = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for m in self.models:
                out = m.forward_upper(u_t, map_max_len=u_map_max)
                logits_list.append(out["logits"])
                values_list.append(out["value"])
                if legal_mask is None:
                    legal_mask = out["legal_mask"]
        assert legal_mask is not None
        lp, pr, v_eff, v_std = self._combine_policy_and_value(logits_list, values_list, legal_mask)
        return {
            "log_probs": lp,
            "probs": pr,
            "value": v_eff,
            "value_std": v_std,
            "legal_mask": legal_mask,
        }

    @torch.no_grad()
    def forward_combat_prior(
        self,
        slot_ids: np.ndarray,
        combat_obs_np: dict[str, np.ndarray],
        use_bf16: bool,
        max_models: int | None = None,
    ) -> dict[str, torch.Tensor]:
        cb_t = _to_device_dict(combat_obs_np, self.device)
        logits_list: list[torch.Tensor] = []
        values_list: list[torch.Tensor] = []
        legal_mask: torch.Tensor | None = None
        k_m = len(self.models) if (max_models is None or max_models <= 0) else min(len(self.models), int(max_models))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for m, bank in zip(self.models[:k_m], self.banks[:k_m]):
                pref = bank.gather_teacher(slot_ids)
                out = m.forward_combat_prior(pref, cb_t)
                logits_list.append(out["prior_logits"])
                values_list.append(out["value"])
                if legal_mask is None:
                    legal_mask = out["legal_mask"]
        assert legal_mask is not None
        lp, pr, v_eff, v_std = self._combine_policy_and_value(logits_list, values_list, legal_mask)
        return {
            "log_probs": lp,
            "probs": pr,
            "value": v_eff,
            "value_std": v_std,
            "legal_mask": legal_mask,
        }

    @torch.no_grad()
    def forward_exit(
        self,
        slot_ids: np.ndarray,
        exit_obs_np: dict[str, np.ndarray],
        use_bf16: bool,
        max_models: int | None = None,
    ) -> torch.Tensor:
        ex_t = _to_device_dict(exit_obs_np, self.device)
        vals: list[torch.Tensor] = []
        k_m = len(self.models) if (max_models is None or max_models <= 0) else min(len(self.models), int(max_models))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            for m, bank in zip(self.models[:k_m], self.banks[:k_m]):
                pref = bank.gather_teacher(slot_ids)
                v = m.forward_exit(pref, ex_t)
                vals.append(v)
        if len(vals) == 1:
            return self.calibrator.apply_tensor(vals[0].float())
        vs = torch.stack([self.calibrator.apply_tensor(v.float()) for v in vals], dim=0)
        w_sub = self.weights[:k_m]
        w_sum = sum(w_sub)
        w_t = torch.tensor([w / w_sum for w in w_sub], dtype=torch.float32, device=vs.device).view(-1, 1)
        v_mean = (vs * w_t).sum(dim=0)
        if self.value_lcb_z != 0.0:
            v_std = ((vs - v_mean.unsqueeze(0)).pow(2) * w_t).sum(dim=0).clamp(min=0.0).sqrt()
            return v_mean - self.value_lcb_z * v_std
        return v_mean

    @torch.no_grad()
    def eval_scratch_values(
        self,
        env: C.VecStsEnv,
        slot_ids: list[int] | np.ndarray,
        phases: list[int] | np.ndarray,
        dones: list[bool] | np.ndarray,
        use_bf16: bool,
    ) -> np.ndarray:
        """Evaluate ensemble V(s') across arbitrary upper, combat, or exit-anchor scratch slots."""
        K = len(slot_ids)
        vals = np.zeros(K, dtype=np.float32)
        if K == 0:
            return vals

        u_pos = [i for i in range(K) if (not bool(dones[i])) and int(phases[i]) == C.PHASE_UPPER]
        c_pos = [i for i in range(K) if (not bool(dones[i])) and int(phases[i]) == C.PHASE_COMBAT]
        e_pos = [i for i in range(K) if (not bool(dones[i])) and int(phases[i]) == C.PHASE_EXIT_ANCHOR]

        if u_pos:
            sids = np.array([int(slot_ids[i]) for i in u_pos], dtype=np.int32)
            u_obs = env.encode_upper_batch(sids)
            v = self.forward_upper(u_obs, use_bf16)["value"].cpu().numpy()
            for k, idx in enumerate(u_pos):
                vals[idx] = float(v[k])

        if c_pos:
            sids = np.array([int(slot_ids[i]) for i in c_pos], dtype=np.int32)
            pref_np = env.encode_static_prefixes(sids)
            cb_np = env.encode_combat_batch(sids)
            pref_t = _to_device_dict(pref_np, self.device)
            cb_t = _to_device_dict(cb_np, self.device)
            vs_c: list[torch.Tensor] = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                for m in self.models:
                    compact_map = bool(getattr(m, "compact_map_prefix", False))
                    p_map_max = None if compact_map else _map_max_len_np(pref_np)
                    p_s_max = _static_s_max_len_np(pref_np, compact_map=compact_map)
                    pc = m.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                    vs_c.append(m.forward_combat_prior(pc, cb_t)["value"])
            v_c = self._combine_values_only(vs_c).cpu().numpy()
            for k, idx in enumerate(c_pos):
                vals[idx] = float(v_c[k])

        if e_pos:
            sids = np.array([int(slot_ids[i]) for i in e_pos], dtype=np.int32)
            pref_np = env.encode_static_prefixes(sids)
            ex_np = env.encode_exit_batch(sids)
            pref_t = _to_device_dict(pref_np, self.device)
            ex_t = _to_device_dict(ex_np, self.device)
            vs_e: list[torch.Tensor] = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                for m in self.models:
                    compact_map = bool(getattr(m, "compact_map_prefix", False))
                    p_map_max = None if compact_map else _map_max_len_np(pref_np)
                    p_s_max = _static_s_max_len_np(pref_np, compact_map=compact_map)
                    pc = m.encode_prefix(pref_t, map_max_len=p_map_max, need_hidden=False, s_max_len=p_s_max)
                    vs_e.append(m.forward_exit(pc, ex_t))
            v_e = self._combine_values_only(vs_e).cpu().numpy()
            for k, idx in enumerate(e_pos):
                vals[idx] = float(v_e[k])

        return vals

    def _combine_values_only(self, vals: list[torch.Tensor]) -> torch.Tensor:
        if len(vals) == 1:
            return self.calibrator.apply_tensor(vals[0].float())
        vs = torch.stack([self.calibrator.apply_tensor(v.float()) for v in vals], dim=0)
        w_t = torch.tensor(self.weights, dtype=torch.float32, device=vs.device).view(-1, 1)
        v_mean = (vs * w_t).sum(dim=0)
        if self.value_lcb_z != 0.0:
            v_std = ((vs - v_mean.unsqueeze(0)).pow(2) * w_t).sum(dim=0).clamp(min=0.0).sqrt()
            return v_mean - self.value_lcb_z * v_std
        return v_mean


@dataclass
class SearchPolicyConfig:
    # Search engine selection:
    #   "mcts"        (BatchedMctsEngine PUCT everywhere)
    #   "crn_rollout" (CombatSearchPool CRN Equal-World Rollout/Beam everywhere)
    #   "hybrid"      (CRN Equal-World Rollout on Non-Boss + Deep PUCT MCTS on Boss/Heart!)
    search_engine: str = "mcts"
    # CRN Rollout/Beam specific args
    rollout_top_k: int = 6          # Max candidate root actions expanded per root (by prior)
    rollout_depth: int = 6          # Total lookahead steps (depth 6 ~ full turn + enemy attack + next turn)
    rollout_beam_width: int = 1     # Ply-2 branching factor for non-boss (1 = pure teacher rollout)
    boss_beam_width: int = 0        # Optional Ply-2 beam width ONLY on Boss/Heart (0 = inherit rollout_beam_width)
    rollout_min_prior: float = 0.005  # Always include top-2; also include up to top_k if prior >= min_prior
    mcts_lcb_z: float | None = None  # Optional separate lcb_z for MCTS in hybrid mode (default: 0.0 in hybrid)

    # Combat MCTS / CRN world counts (4-tier surgical allocation: normal / hard / boss / heart!)
    normal_worlds: int = 0
    normal_sims: int = 0
    hard_worlds: int = 0
    hard_sims: int = 0
    boss_worlds: int = 0            # Optional dedicated Act 1-3 Boss budget (0 = inherit hard)
    boss_sims: int = 0
    heart_worlds: int = 0           # Optional dedicated Corrupt Heart budget (0 = inherit boss/hard)
    heart_sims: int = 0
    leaf_models: int = 0            # 0 = all ensemble models on search leaves; >0 = use first N models on leaves!
    skip_prob: float = 1.0          # Skip MCTS if top-1 prior prob >= skip_prob (1.0 = never skip)
    hard_prob: float = 0.75         # Escalate to hard budget if top-1 prior prob < hard_prob
    low_v_thresh: float = 2.4       # Escalate to hard budget if root V <= low_v_thresh (60% WR)
    force_boss_elite: bool = True   # Never skip MCTS on elites/bosses, escalate to hard budget
    c_puct: float = 1.25
    fpu_reduction: float = 0.03
    root_fpu_reduction: float = 0.01
    root_prior_mix: float = 0.05
    vl_batch: int = 4
    vl_penalty: float = 0.15
    max_tree_depth: int = 32
    max_forced_chain: int = 8
    robust_q_norm: bool = True
    commit_rule: str = "prior_q"    # "prior_q" | "q" | "visits" | "q_lcb"
    prior_q_beta: float = 25.0      # KL-regularized improvement strength (per unit V in [0, 4])
    lcb_z: float = 0.0              # Cross-world SE penalty weight
    min_visits_q: int = 2           # Min visits guard for pure `q` / `q_lcb`
    mcts_overlap: bool = True

    # Upper-layer lookahead (strictly deterministic/non-encounter screens by default to
    # guarantee zero mid-act encounter multiset leakage)
    upper_lookahead: bool = False
    upper_worlds: int = 4           # Multi-world averaging for stochastic actions
    upper_det_worlds: int = 1       # Worlds for deterministic screens (1 = exact)
    upper_beta: float = 25.0        # log_prior + upper_beta * (Q - Q_mean); >=1e4 = pure argmax Q
    upper_screens: tuple[int, ...] = (
        SCREEN_REWARDS,
        SCREEN_BOSS_RELIC,
        SCREEN_CARD_SELECT,
        SCREEN_REST,
        SCREEN_SHOP,
    )
    upper_max_legal: int = 24
    upper_resolve_card_select: bool = True
    upper_max_cs_cards: int = 24
    upper_min_gap_skip: float = 0.995  # Skip upper LA if top-1 prior >= thresh
    exclude_dome_mcts: bool = True     # Skip MCTS on Runic Dome roots (zero miscInfo leak)
    exact_heart_exit_val: float = 4.0  # Exact terminal backup on confirmed Corrupt Heart kill


def select_mcts_action(
    *,
    n_legal: int,
    log_prior: np.ndarray,   # [K]
    root_v: float,
    q_mean: np.ndarray,      # [K]
    visits: np.ndarray,      # [K]
    feats: np.ndarray,       # [K, 8]
    cfg: SearchPolicyConfig,
) -> int:
    """Select root combat action index in [0..n_legal-1] from multi-world MCTS stats."""
    lp = log_prior[:n_legal]
    q = q_mean[:n_legal]
    nv = visits[:n_legal]
    f = feats[:n_legal]
    visited = nv > 0
    if not visited.any():
        return int(np.argmax(lp))

    rule = cfg.commit_rule
    if rule == "visits":
        max_n = int(nv.max())
        cands = np.where(nv == max_n)[0]
        return int(cands[int(np.argmax(q[cands]))])

    if rule == "q":
        elig = nv >= cfg.min_visits_q
        if not elig.any():
            elig = visited
        scores = np.where(elig, q, -1e9)
        return int(np.argmax(scores))

    if rule == "q_lcb":
        elig = nv >= cfg.min_visits_q
        if not elig.any():
            elig = visited
        # f[:, 1] = (Q - bestQ) / rootSpan, f[:, 5] = SE / rootSpan -> exact same scale!
        scores = np.where(elig, f[:, 1] - cfg.lcb_z * f[:, 5], -1e9)
        return int(np.argmax(scores))

    if rule == "prior_q":
        # Gumbel/KL-regularized completed-Q improvement in physical V in [0, 4] units.
        # Unvisited actions are completed with min(root_v, min_visited_q) so low-prior
        # unvisited actions cannot accidentally outscore visited good actions.
        v_vis = q[visited]
        # Recover approximate rootSpan in V-units for optional cross-world SE penalty
        q_span = max(0.005, float(v_vis.max() - v_vis.min()))
        # Weighted average Q of visited actions (visit-weighted) as baseline V_mix
        n_vis_sum = float(nv[visited].sum())
        v_mix = float((q[visited] * nv[visited]).sum() / max(1.0, n_vis_sum))
        unvis_q = min(float(root_v), float(v_vis.min()))
        q_eff = np.where(visited, q - cfg.lcb_z * f[:, 5] * q_span, unvis_q)
        scores = lp + cfg.prior_q_beta * (q_eff - v_mix)
        return int(np.argmax(scores))

    raise ValueError(f"Unknown commit_rule={rule!r}")


@torch.no_grad()
def run_teacher_mcts(
    env: C.VecStsEnv,
    mcts: C.BatchedMctsEngine,
    ensemble: TeacherEnsemble,
    combat_ids: np.ndarray,
    prior_out: dict[str, torch.Tensor],
    worlds_per_root: np.ndarray,
    sims_per_world: np.ndarray,
    seed_nonce: int,
    use_bf16: bool,
    *,
    overlap: bool = True,
    exact_heart_exit_val: float = 4.0,
    leaf_models: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Run multi-world virtual-loss wave PUCT MCTS evaluated by `TeacherEnsemble`."""
    B_c = len(combat_ids)
    max_leg = prior_out["probs"].shape[1]
    prior_np = prior_out["probs"].cpu().numpy().astype(np.float32, copy=False)
    rvals_np = prior_out["value"].cpu().numpy().astype(np.float32, copy=False)

    mcts.begin_search(
        env,
        combat_ids,
        prior_np,
        rvals_np,
        worlds_per_root.astype(np.int32),
        sims_per_world.astype(np.int32),
        int(seed_nonce),
    )

    max_iters = int(sims_per_world.max()) if B_c > 0 else 0
    total_mid = 0
    total_exit = 0
    _empty_v = np.empty(0, dtype=np.float32)
    _empty_p = np.empty((0, 1), dtype=np.float32)

    def _eval_gpu(n_mid: int, mid_slots, mid_obs, n_ex: int, ex_slots, ex_obs):
        if n_mid == 0 and n_ex == 0:
            return _empty_v, _empty_p, _empty_v
        if n_mid > 0:
            m_out = ensemble.forward_combat_prior(mid_slots, mid_obs, use_bf16, max_models=leaf_models)
            mid_vals = m_out["value"].cpu().numpy().astype(np.float32, copy=False)
            mid_probs = m_out["probs"].cpu().numpy().astype(np.float32, copy=False)
        else:
            mid_vals = _empty_v
            mid_probs = _empty_p
        if n_ex > 0:
            ex_vals = ensemble.forward_exit(ex_slots, ex_obs, use_bf16, max_models=leaf_models).cpu().numpy().astype(np.float32, copy=True)
            if exact_heart_exit_val > 0.0:
                heart_mask = ensemble.slot_is_heart_fight[ex_slots]
                if heart_mask.any():
                    ex_vals[heart_mask] = float(exact_heart_exit_val)
        else:
            ex_vals = _empty_v
        return mid_vals, mid_probs, ex_vals

    T = int(mcts.total_trees)
    use_overlap = (
        overlap
        and T >= 16
        and max_iters >= 2
        and hasattr(mcts, "backup_and_select_leaves_range")
    )

    if use_overlap:
        mid_t = T // 2
        bg_pool = _get_bg_pool()
        done0 = False
        done1 = False

        l0 = mcts.select_leaves_range(env, 0, mid_t)
        if l0[0] == 0 and l0[3] == 0:
            done0 = True
        fut1 = bg_pool.submit(mcts.select_leaves_range, env, mid_t, T)
        r0 = _eval_gpu(*l0)
        l1 = fut1.result()
        if l1[0] == 0 and l1[3] == 0:
            done1 = True

        for _wave in range(max_iters + 4):
            n_m = l0[0] + l1[0]
            n_e = l0[3] + l1[3]
            if n_m == 0 and n_e == 0:
                break
            total_mid += n_m
            total_exit += n_e

            if not done0 and (l0[0] > 0 or l0[3] > 0):
                fut0 = bg_pool.submit(
                    mcts.backup_and_select_leaves_range,
                    env, 0, mid_t, r0[0], r0[1], r0[2], 0, mid_t,
                )
            else:
                fut0 = None

            r1 = _eval_gpu(*l1)

            if fut0 is not None:
                l0 = fut0.result()
                if l0[0] == 0 and l0[3] == 0:
                    done0 = True
            else:
                l0 = (0, None, None, 0, None, None)

            if not done1 and (l1[0] > 0 or l1[3] > 0):
                fut1 = bg_pool.submit(
                    mcts.backup_and_select_leaves_range,
                    env, mid_t, T, r1[0], r1[1], r1[2], mid_t, T,
                )
            else:
                fut1 = None

            r0 = _eval_gpu(*l0)

            if fut1 is not None:
                l1 = fut1.result()
                if l1[0] == 0 and l1[3] == 0:
                    done1 = True
            else:
                l1 = (0, None, None, 0, None, None)
    else:
        for _wave in range(max_iters + 4):
            n_mid, mid_slots, mid_obs, n_ex, ex_slots, ex_obs = mcts.select_leaves(env)
            if n_mid == 0 and n_ex == 0:
                break
            total_mid += n_mid
            total_exit += n_ex
            mid_vals, mid_probs, ex_vals = _eval_gpu(n_mid, mid_slots, mid_obs, n_ex, ex_slots, ex_obs)
            mcts.backup_leaves(env, mid_vals, mid_probs, ex_vals)

    sf_np, q_np, n_np = mcts.extract_root_stats(env)
    return sf_np[:, :max_leg], q_np[:, :max_leg], n_np[:, :max_leg], {
        "mid_evals": total_mid,
        "exit_evals": total_exit,
    }


def _concat_obs_dicts(obs_list: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate a list of packed C++ obs dicts along axis 0, zero-padding ragged axis-1 dims."""
    if len(obs_list) == 1:
        return obs_list[0]
    out: dict[str, np.ndarray] = {}
    keys = obs_list[0].keys()
    for k in keys:
        arrs = [d[k] for d in obs_list]
        if arrs[0].ndim == 1:
            out[k] = np.concatenate(arrs, axis=0)
            continue
        max_shape = list(arrs[0].shape[1:])
        same = True
        for a in arrs[1:]:
            for ax in range(1, a.ndim):
                if a.shape[ax] != max_shape[ax - 1]:
                    same = False
                    if a.shape[ax] > max_shape[ax - 1]:
                        max_shape[ax - 1] = a.shape[ax]
        if same:
            out[k] = np.concatenate(arrs, axis=0)
        else:
            tot_b = sum(a.shape[0] for a in arrs)
            buf = np.zeros((tot_b, *max_shape), dtype=arrs[0].dtype)
            pos = 0
            for a in arrs:
                b = a.shape[0]
                slc = (slice(pos, pos + b),) + tuple(slice(0, s) for s in a.shape[1:])
                buf[slc] = a
                pos += b
            out[k] = buf
    return out


@torch.no_grad()
def run_crn_beam_rollout(
    env: C.VecStsEnv,
    pool: C.CombatSearchPool,
    ensemble: TeacherEnsemble,
    combat_ids: np.ndarray,
    n_legal_arr: np.ndarray,
    prior_out: dict[str, torch.Tensor],
    worlds_per_root: np.ndarray,
    rng: np.random.Generator,
    use_bf16: bool,
    scfg: SearchPolicyConfig,
) -> tuple[np.ndarray, dict[str, int]]:
    """CRN Equal-World-Weighted Multi-Step Rollout / Beam Expectimax via `CombatSearchPool`.

    For each searched root `r`:
      1. Selects up to `top_k` candidate root actions (top-2 always + any with prior >= min_prior).
      2. Opens `W = worlds_per_root[r]` CRN-paired redeterminized worlds via `CombatSearchPool`
         so EVERY candidate root action is evaluated in the EXACT SAME `W` worlds (zero PUCT
         visit-weighting bias!).
      3. Rolls each `(r, k, w)` trajectory forward to `rollout_depth` steps using `TeacherEnsemble`
         (optionally branching top-`beam_width` at ply 2 with exact max-backup inside world `w`),
         with exact `0.0` on death, exact `exact_heart_exit_val` (`4.0`) on Heart kill, and
         `forward_exit` on non-Heart combat victory.
      4. Aggregates exact equal-world mean `Q_bar(k)` and exact paired-world contrast SE in
         physical `V in [0, 4]` units, then commits via `prior_q` / `q` / `q_lcb`.
    """
    R = len(combat_ids)
    lp_all = prior_out["log_probs"].cpu().numpy()
    pr_all = prior_out["probs"].cpu().numpy()
    rv_all = prior_out["value"].cpu().numpy()
    chosen_slots = np.argmax(lp_all, axis=-1).astype(np.int32)
    total_mid = 0
    total_exit = 0
    if R == 0:
        return chosen_slots, {"mid_evals": 0, "exit_evals": 0}

    # Pick candidate root action slots per root
    cand_lists: list[list[int]] = []
    for r in range(R):
        nl = int(n_legal_arr[r])
        order = np.argsort(-pr_all[r, :nl])
        k_lim = min(nl, max(2, int(scfg.rollout_top_k)))
        cands: list[int] = []
        for idx in order[:k_lim]:
            if len(cands) < 2 or float(pr_all[r, idx]) >= scfg.rollout_min_prior:
                cands.append(int(idx))
        cand_lists.append(cands)

    # Reset leak-free World 0 roots
    w0_nonces = rng.integers(1, 2**62, size=R, dtype=np.uint64)
    pool.reset_roots(env, combat_ids, w0_nonces)

    W_max = int(worlds_per_root.max())
    depth_max = max(1, int(scfg.rollout_depth))
    beam_norm = max(1, int(scfg.rollout_beam_width))
    beam_boss = max(1, int(scfg.boss_beam_width)) if scfg.boss_beam_width > 0 else beam_norm
    beam_w_max = max(beam_norm, beam_boss)
    heart_val = float(scfg.exact_heart_exit_val)
    # Determine per-root ply-2 beam width (boss_beam_width on boss/heart fights, beam_norm otherwise)
    root_is_boss = np.zeros(R, dtype=bool)
    if beam_boss != beam_norm:
        cb_check = env.encode_combat_batch(combat_ids)
        root_is_boss = (cb_check["player_flt"][:, 18] > 0.5) | ensemble.slot_is_heart_fight[combat_ids]
    root_beam_w = np.where(root_is_boss, beam_boss, beam_norm).astype(np.int32)

    # Helper to evaluate mid & exit observations from one or more expand_batch results (GPU-batched!)
    def _eval_batches(
        ex_list: list[dict[str, Any]],
        *,
        need_actions: bool,
    ) -> tuple[list[np.ndarray], list[dict[int, list[int]]]]:
        nonlocal total_mid, total_exit
        vals_list = [np.zeros(len(er["new_node_ids"]), dtype=np.float32) for er in ex_list]
        acts_list: list[dict[int, list[int]]] = [{} for _ in ex_list]

        # Merge all exit observations across waves into ONE GPU call
        ex_obs_parts: list[dict[str, np.ndarray]] = []
        ex_slot_parts: list[np.ndarray] = []
        ex_map: list[tuple[int, np.ndarray]] = []
        for bi, er in enumerate(ex_list):
            eq = er["exit_query_idx"]
            if len(eq) > 0:
                ex_obs_parts.append(er["exit_obs"])
                ex_slot_parts.append(er["exit_slots"])
                ex_map.append((bi, eq))
        if ex_obs_parts:
            all_ex_slots = np.concatenate(ex_slot_parts, axis=0)
            all_ex_obs = _concat_obs_dicts(ex_obs_parts)
            total_exit += len(all_ex_slots)
            ev = ensemble.forward_exit(all_ex_slots, all_ex_obs, use_bf16, max_models=scfg.leaf_models).cpu().numpy().astype(np.float32, copy=True)
            if heart_val > 0.0:
                hm = ensemble.slot_is_heart_fight[all_ex_slots]
                if hm.any():
                    ev[hm] = heart_val
            off = 0
            for bi, eq in ex_map:
                n_e = len(eq)
                vals_list[bi][eq] = ev[off : off + n_e]
                off += n_e

        # Merge all mid observations across waves into ONE GPU call (chunked at 4096)
        mid_obs_parts: list[dict[str, np.ndarray]] = []
        mid_slot_parts: list[np.ndarray] = []
        mid_map: list[tuple[int, np.ndarray]] = []
        for bi, er in enumerate(ex_list):
            mq = er["mid_query_idx"]
            if len(mq) > 0:
                mid_obs_parts.append(er["mid_obs"])
                mid_slot_parts.append(er["mid_slots"])
                mid_map.append((bi, mq))
        if mid_obs_parts:
            all_mid_slots = np.concatenate(mid_slot_parts, axis=0)
            all_mid_obs = _concat_obs_dicts(mid_obs_parts)
            n_m = len(all_mid_slots)
            total_mid += n_m
            all_mv = np.empty(n_m, dtype=np.float32)
            all_top: np.ndarray | None = None
            k_top = beam_w_max if need_actions else 0
            if k_top > 0:
                all_top = np.empty((n_m, k_top), dtype=np.int32)
            chunk_sz = 4096
            for c0 in range(0, n_m, chunk_sz):
                c1 = min(n_m, c0 + chunk_sz)
                if c0 == 0 and c1 == n_m:
                    sub_obs = all_mid_obs
                    sub_s = all_mid_slots
                else:
                    sub_obs = {k: v[c0:c1] for k, v in all_mid_obs.items()}
                    sub_s = all_mid_slots[c0:c1]
                mout = ensemble.forward_combat_prior(sub_s, sub_obs, use_bf16, max_models=scfg.leaf_models)
                all_mv[c0:c1] = mout["value"].cpu().numpy()
                if k_top == 1:
                    assert all_top is not None
                    all_top[c0:c1, 0] = mout["log_probs"].argmax(dim=-1).cpu().numpy()
                elif k_top > 1:
                    assert all_top is not None
                    lp_t = mout["log_probs"]
                    k_eff = min(k_top, lp_t.shape[1])
                    idx_t = torch.topk(lp_t, k=k_eff, dim=-1).indices.cpu().numpy()
                    all_top[c0:c1, :k_eff] = idx_t
                    if k_eff < k_top:
                        all_top[c0:c1, k_eff:] = 0

            nl_all = all_mid_obs["n_legal"]
            off = 0
            for bi, mq in mid_map:
                n_b = len(mq)
                vals_list[bi][mq] = all_mv[off : off + n_b]
                if k_top > 0 and all_top is not None:
                    ad = acts_list[bi]
                    for loc_i in range(n_b):
                        gi = off + loc_i
                        nl_i = int(nl_all[gi])
                        if nl_i > 0:
                            kt = min(nl_i, k_top)
                            ad[int(mq[loc_i])] = all_top[gi, :kt].tolist()
                off += n_b

        return vals_list, acts_list

    # Track per-(r, k_pos, w) value (each leaf rolls into its root-action slot & world)
    # q_world[r] has shape [len(cand_lists[r]), worlds_per_root[r]]
    q_world: list[np.ndarray] = [
        np.full((len(cand_lists[r]), int(worlds_per_root[r])), -1e9, dtype=np.float32)
        for r in range(R)
    ]

    # Frontier records for depth 1 -> depth_max:
    # Each entry: (r_idx, k_pos, w_idx, slot_id, node_id, top_actions_list)
    frontier: list[tuple[int, int, int, int, int, list[int]]] = []

    # Step 1: Open W CRN-paired worlds in C++, then evaluate ALL worlds in ONE merged GPU pass!
    step1_ex: list[dict[str, Any]] = []
    step1_meta: list[list[tuple[int, int, int]]] = []
    for w in range(W_max):
        q_sids: list[int] = []
        q_pnodes: list[int] = []
        q_lidxs: list[int] = []
        q_wids: list[int] = []
        q_open: list[int] = []
        q_nonces: list[int] = []
        q_meta: list[tuple[int, int, int]] = []  # (r_idx, k_pos, w)
        for r in range(R):
            if w >= int(worlds_per_root[r]):
                continue
            sid = int(combat_ids[r])
            w_nonce = int(rng.integers(1, 2**62)) if w > 0 else 0
            for k_pos, a_slot in enumerate(cand_lists[r]):
                q_sids.append(sid)
                q_pnodes.append(0)
                q_lidxs.append(a_slot)
                q_wids.append(0 if w == 0 else -1)
                q_open.append(0 if w == 0 else 1)
                q_nonces.append(w_nonce)
                q_meta.append((r, k_pos, w))
        if not q_sids:
            continue
        ex_res = pool.expand_batch(
            env,
            np.asarray(q_sids, dtype=np.int32),
            np.asarray(q_pnodes, dtype=np.int32),
            np.asarray(q_lidxs, dtype=np.int32),
            np.asarray(q_wids, dtype=np.int32),
            np.asarray(q_open, dtype=np.int8),
            np.asarray(q_nonces, dtype=np.uint64),
            w,
        )
        step1_ex.append(ex_res)
        step1_meta.append(q_meta)

    if step1_ex:
        vals_l, acts_l = _eval_batches(step1_ex, need_actions=(depth_max >= 2))
        for ex_res, q_meta, vals, mid_top in zip(step1_ex, step1_meta, vals_l, acts_l):
            ntypes = ex_res["node_types"]
            nids = ex_res["new_node_ids"]
            for qi, (r_idx, k_pos, w_idx) in enumerate(q_meta):
                nt = int(ntypes[qi])
                nid = int(nids[qi])
                if nt == 3:  # LOSS -> exact 0.0
                    q_world[r_idx][k_pos, w_idx] = 0.0
                elif nt == 2:  # WIN_EXIT (or Heart exact 4.0)
                    q_world[r_idx][k_pos, w_idx] = float(vals[qi])
                elif nt == 1:  # MID_COMBAT
                    q_world[r_idx][k_pos, w_idx] = float(vals[qi])
                    acts = mid_top.get(qi)
                    if depth_max >= 2 and nid > 0 and acts:
                        frontier.append((r_idx, k_pos, w_idx, int(combat_ids[r_idx]), nid, acts))

    # Step 2: Multi-step teacher rollout (with optional ply-2 beam_width branching)
    # Note: for beam_width > 1 at depth 2, multiple branches share (r_idx, k_pos, w_idx)
    # and we take exact max over branches for that (r_idx, k_pos, w_idx)!
    branch_best: dict[tuple[int, int, int], float] = {}
    for d in range(2, depth_max + 1):
        if not frontier:
            break
        q_sids = []
        q_pnodes = []
        q_lidxs = []
        q_wids = []
        q_open = []
        q_nonces = []
        q_meta2: list[tuple[int, int, int, int]] = []  # (r_idx, k_pos, w_idx, sid)
        for r_idx, k_pos, w_idx, sid, nid, acts in frontier:
            branch_k = int(root_beam_w[r_idx]) if d == 2 else 1
            for a_idx in acts[:branch_k]:
                q_sids.append(sid)
                q_pnodes.append(nid)
                q_lidxs.append(a_idx)
                q_wids.append(w_idx)
                q_open.append(0)
                q_nonces.append(0)
                q_meta2.append((r_idx, k_pos, w_idx, sid))
        if not q_sids:
            break
        ex_res = pool.expand_batch(
            env,
            np.asarray(q_sids, dtype=np.int32),
            np.asarray(q_pnodes, dtype=np.int32),
            np.asarray(q_lidxs, dtype=np.int32),
            np.asarray(q_wids, dtype=np.int32),
            np.asarray(q_open, dtype=np.int8),
            np.asarray(q_nonces, dtype=np.uint64),
            W_max + d,
        )
        vals_l2, acts_l2 = _eval_batches([ex_res], need_actions=(d < depth_max))
        vals, mid_top = vals_l2[0], acts_l2[0]
        ntypes = ex_res["node_types"]
        nids = ex_res["new_node_ids"]
        next_frontier: list[tuple[int, int, int, int, int, list[int]]] = []
        for qi, (r_idx, k_pos, w_idx, sid) in enumerate(q_meta2):
            nt = int(ntypes[qi])
            nid = int(nids[qi])
            key = (r_idx, k_pos, w_idx)
            if nt == 3:
                v_leaf = 0.0
                if key not in branch_best or v_leaf > branch_best[key]:
                    branch_best[key] = v_leaf
            elif nt == 2:
                v_leaf = float(vals[qi])
                if key not in branch_best or v_leaf > branch_best[key]:
                    branch_best[key] = v_leaf
            elif nt == 1:
                v_leaf = float(vals[qi])
                acts = mid_top.get(qi)
                if d < depth_max and nid > 0 and acts:
                    next_frontier.append((r_idx, k_pos, w_idx, sid, nid, acts))
                else:
                    if key not in branch_best or v_leaf > branch_best[key]:
                        branch_best[key] = v_leaf
        frontier = next_frontier

    # Commit final multi-step values back into q_world
    for (r_idx, k_pos, w_idx), v_fin in branch_best.items():
        q_world[r_idx][k_pos, w_idx] = v_fin

    # Step 3: Exact Equal-World-Weighted Aggregation & Paired-World Contrast SE Commit
    for r in range(R):
        cands = cand_lists[r]
        K_c = len(cands)
        qw = q_world[r]  # [K_c, W_r]
        W_r = qw.shape[1]
        q_mean = qw.mean(axis=1)  # exact equal-world mean in physical V in [0, 4]!
        # Paired contrast vs prior leader (k_pos = 0 is always highest-prior candidate!)
        if W_r >= 2:
            diff_vs_0 = qw - qw[0:1, :]  # [K_c, W_r]
            se_paired = diff_vs_0.std(axis=1, ddof=1) / math.sqrt(float(W_r))
        else:
            se_paired = np.zeros(K_c, dtype=np.float32)

        rule = scfg.commit_rule
        if rule == "q":
            best_k = int(np.argmax(q_mean))
        elif rule == "q_lcb":
            # LCB on paired improvement over prior leader: prior leader has se=0
            best_k = int(np.argmax(q_mean - scfg.lcb_z * se_paired))
        elif rule == "prior_q":
            lp_c = np.array([float(lp_all[r, a_slot]) for a_slot in cands], dtype=np.float32)
            q_eff = q_mean - scfg.lcb_z * se_paired
            scores = lp_c + scfg.prior_q_beta * (q_eff - float(q_eff[0]))
            best_k = int(np.argmax(scores))
        else:
            best_k = int(np.argmax(q_mean))
        chosen_slots[r] = int(cands[best_k])

    return chosen_slots, {"mid_evals": total_mid, "exit_evals": total_exit}


@torch.no_grad()
def score_upper_lookahead_multiworld(
    src_env: C.VecStsEnv,
    scratch_env: C.VecStsEnv,
    cs_env: C.VecStsEnv | None,
    ensemble: TeacherEnsemble,
    src_slots: list[int],
    legal_lists: list[list[int]],
    world_counts: list[int],
    rng: np.random.Generator,
    use_bf16: bool,
    *,
    resolve_card_select: bool = True,
    max_cs_cards: int = 24,
) -> list[np.ndarray]:
    """Leak-free multi-world redeterminized upper Bellman lookahead `E_w[r + V(s')]`.

    IMPORTANT: `scratch_env` and `cs_env` MUST be constructed with `build_terminal_reward_config`
    (`terminal_mix=1.0`, `heart_bonus=4.0`, zero intermediate rewards) so `r + V(s')` matches
    the Stage-2 TeacherV2 value head scale exactly without double-counting floor/act bonuses!
    """
    R = len(src_slots)
    if R == 0:
        return []

    # Expand (root r, world w) pairs into flat lookahead tasks, then average across w per root!
    flat_roots: list[int] = []
    flat_sids: list[int] = []
    flat_legs: list[list[int]] = []
    flat_nonces: list[int] = []
    for r in range(R):
        w_cnt = max(1, int(world_counts[r]))
        for _w in range(w_cnt):
            flat_roots.append(r)
            flat_sids.append(int(src_slots[r]))
            flat_legs.append(legal_lists[r])
            flat_nonces.append(int(rng.integers(1, 2**62)))

    T_tasks = len(flat_roots)
    cap = int(scratch_env.num_envs)
    q_sums: list[np.ndarray] = [np.zeros(len(la), dtype=np.float64) for la in legal_lists]
    q_cnts: list[np.ndarray] = [np.zeros(len(la), dtype=np.int32) for la in legal_lists]
    # For multi-world CARD_SELECT actions, accumulate E_w[r1 + r2(c) + V(s''(c))] per candidate
    # action_id `c` FIRST across worlds, then take max_c (eliminates E[max] optimism!).
    cs_action_sums: dict[tuple[int, int], dict[int, list[float]]] = {}

    t_start = 0
    while t_start < T_tasks:
        t_end = t_start
        total_m = 0
        while t_end < T_tasks:
            k_r = len(flat_legs[t_end])
            if total_m > 0 and total_m + k_r > cap:
                break
            if k_r > cap:
                raise ValueError(f"root has {k_r} legal actions > scratch_env capacity {cap}")
            total_m += k_r
            t_end += 1

        flat_src = np.empty(total_m, dtype=np.int32)
        flat_aid = np.empty(total_m, dtype=np.int32)
        flat_nonce = np.empty(total_m, dtype=np.uint64)
        flat_dst = np.arange(total_m, dtype=np.int32)
        flat_root_of = np.empty(total_m, dtype=np.int32)
        flat_aidx_of = np.empty(total_m, dtype=np.int32)
        offsets: list[tuple[int, int, int]] = []
        pos = 0
        for ti in range(t_start, t_end):
            la = flat_legs[ti]
            k_r = len(la)
            flat_src[pos : pos + k_r] = flat_sids[ti]
            flat_aid[pos : pos + k_r] = la
            flat_nonce[pos : pos + k_r] = np.uint64(flat_nonces[ti])
            flat_root_of[pos : pos + k_r] = flat_roots[ti]
            flat_aidx_of[pos : pos + k_r] = np.arange(k_r, dtype=np.int32)
            offsets.append((flat_roots[ti], pos, k_r))
            pos += k_r

        rews, dones, truncs, phases, screens = src_env.expand_upper_lookahead(
            scratch_env, flat_src, flat_aid, flat_nonce, flat_dst,
        )
        done_mask = (dones != 0) | (truncs != 0)

        cs_resolved = np.zeros(total_m, dtype=bool)
        cs_best_val = np.zeros(total_m, dtype=np.float32)
        if resolve_card_select and cs_env is not None:
            cs_parents = [
                j for j in range(total_m)
                if (not done_mask[j]) and int(phases[j]) == C.PHASE_UPPER and int(screens[j]) == SCREEN_CARD_SELECT
            ]
            if cs_parents:
                cs_p_arr = np.array(cs_parents, dtype=np.int32)
                cs_obs = scratch_env.encode_upper_batch(cs_p_arr)
                need_rank = any(int(cs_obs["n_legal"][idx]) > max_cs_cards for idx in range(len(cs_parents)))
                cs_lp = None
                if need_rank:
                    cs_lp = ensemble.forward_upper(cs_obs, use_bf16)["log_probs"].cpu().numpy()

                cs_cand_lists: list[list[int]] = []
                for idx in range(len(cs_parents)):
                    nl_c = int(cs_obs["n_legal"][idx])
                    la_c = cs_obs["legal_action_id"][idx, :nl_c]
                    if nl_c <= max_cs_cards:
                        cs_cand_lists.append(la_c.tolist())
                    else:
                        assert cs_lp is not None
                        top_idx = np.argpartition(cs_lp[idx, :nl_c], -max_cs_cards)[-max_cs_cards:]
                        cs_cand_lists.append(la_c[top_idx].tolist())

                cs_cap = int(cs_env.num_envs)
                p_start = 0
                while p_start < len(cs_parents):
                    p_end = p_start
                    cs_m = 0
                    while p_end < len(cs_parents):
                        kc = len(cs_cand_lists[p_end])
                        if cs_m > 0 and cs_m + kc > cs_cap:
                            break
                        if kc > cs_cap:
                            cs_cand_lists[p_end] = cs_cand_lists[p_end][:cs_cap]
                            kc = cs_cap
                        cs_m += kc
                        p_end += 1

                    c_src = np.empty(cs_m, dtype=np.int32)
                    c_aid = np.empty(cs_m, dtype=np.int32)
                    c_non = np.zeros(cs_m, dtype=np.uint64)  # keep parent's redeterminized worldline
                    c_dst = np.arange(cs_m, dtype=np.int32)
                    c_offs: list[tuple[int, int, int]] = []
                    cpos = 0
                    for pi in range(p_start, p_end):
                        cands = cs_cand_lists[pi]
                        kc = len(cands)
                        c_src[cpos : cpos + kc] = cs_parents[pi]
                        c_aid[cpos : cpos + kc] = cands
                        c_offs.append((cs_parents[pi], cpos, kc))
                        cpos += kc

                    r2, d2, tr2, ph2, _sc2 = scratch_env.expand_upper_lookahead(
                        cs_env, c_src, c_aid, c_non, c_dst,
                    )
                    d2_mask = (d2 != 0) | (tr2 != 0)
                    v2 = ensemble.eval_scratch_values(cs_env, c_dst, ph2, d2_mask, use_bf16)
                    q2 = r2 + np.where(d2_mask, 0.0, v2)
                    for parent_j, c0, kc in c_offs:
                        cs_resolved[parent_j] = True
                        r_id = int(flat_root_of[parent_j])
                        a_id = int(flat_aidx_of[parent_j])
                        r1_val = float(rews[parent_j])
                        bucket = cs_action_sums.setdefault((r_id, a_id), {})
                        for off_i in range(kc):
                            cand_aid = int(c_aid[c0 + off_i])
                            tot_q = r1_val + float(q2[c0 + off_i])
                            rec = bucket.get(cand_aid)
                            if rec is None:
                                bucket[cand_aid] = [tot_q, 1.0]
                            else:
                                rec[0] += tot_q
                                rec[1] += 1.0
                    p_start = p_end

        rem_idx = [j for j in range(total_m) if (not done_mask[j]) and (not cs_resolved[j])]
        v1 = np.zeros(total_m, dtype=np.float32)
        if rem_idx:
            rem_vals = ensemble.eval_scratch_values(
                scratch_env,
                rem_idx,
                [int(phases[j]) for j in rem_idx],
                [False] * len(rem_idx),
                use_bf16,
            )
            for k, j in enumerate(rem_idx):
                v1[j] = float(rem_vals[k])

        q_flat = rews + np.where(done_mask, 0.0, v1)
        for r_idx, p0, k_r in offsets:
            for a_i in range(k_r):
                j = p0 + a_i
                if not cs_resolved[j]:
                    q_sums[r_idx][a_i] += float(q_flat[j])
                    q_cnts[r_idx][a_i] += 1

        t_start = t_end

    out_qs: list[np.ndarray] = []
    for r in range(R):
        arr = np.zeros(len(legal_lists[r]), dtype=np.float32)
        for a_i in range(len(legal_lists[r])):
            cs_bucket = cs_action_sums.get((r, a_i))
            if cs_bucket:
                # max_c E_w[Q_w(c)] across worlds — no E[max] optimism!
                arr[a_i] = max(s / max(1.0, c) for s, c in cs_bucket.values())
            else:
                arr[a_i] = float(q_sums[r][a_i] / max(1, int(q_cnts[r][a_i])))
        out_qs.append(arr)
    return out_qs


@torch.no_grad()
def evaluate_search_whole_game(
    ensemble: TeacherEnsemble,
    scfg: SearchPolicyConfig,
    *,
    games: int,
    slots: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    num_threads: int = 16,
    rank: int = 0,
    world_size: int = 1,
    reward_settings: RewardSettings | None = None,
    return_episodes: bool = True,
) -> dict[str, Any]:
    """Strict vanilla A20H evaluation with TeacherEnsemble + Adaptive MCTS + Upper Lookahead."""
    t0 = time.perf_counter()

    base_g = int(games) // world_size
    rem_g = int(games) % world_size
    local_games = base_g + (1 if rank < rem_g else 0)
    local_seed = int(seed) + rank * base_g + min(rank, rem_g)

    done_records: list[dict[str, Any]] = []
    stats = {
        "combat_multi_roots": 0,
        "combat_searched_roots": 0,
        "combat_hard_roots": 0,
        "combat_flips": 0,
        "mcts_mid_evals": 0,
        "mcts_exit_evals": 0,
        "upper_multi_roots": 0,
        "upper_la_calls": 0,
        "upper_la_flips": 0,
    }

    use_mcts = (
        scfg.search_engine in ("mcts", "hybrid")
        and (
            (scfg.normal_worlds > 0 and scfg.normal_sims > 0)
            or (scfg.hard_worlds > 0 and scfg.hard_sims > 0)
            or (scfg.boss_worlds > 0 and scfg.boss_sims > 0)
            or (scfg.heart_worlds > 0 and scfg.heart_sims > 0)
        )
    )
    use_crn = (
        scfg.search_engine in ("crn_rollout", "hybrid")
        and (scfg.normal_worlds > 0 or scfg.hard_worlds > 0 or scfg.boss_worlds > 0 or scfg.heart_worlds > 0)
    )
    upper_screen_set = set(scfg.upper_screens)

    if local_games > 0:
        ensemble.reset_caches()
        eval_rs = reward_settings if reward_settings is not None else get_reward_preset(ensemble.reward_preset)
        rcfg = build_native_reward_config(eval_rs, heavenly_punishment=False)
        local_slots = min(int(slots), local_games)
        env = _make_vec_env(
            local_slots, ascension=20, base_seed=local_seed,
            num_threads=num_threads, reward_config=rcfg, character="ironclad",
        )
        for i in range(local_slots):
            env.reset_slot(i, int(local_seed + i))

        # Terminal-mix=1.0 scratch environments for exact V(s') Bellman lookahead!
        term_rcfg = build_terminal_reward_config(heart_bonus=4.0)
        scratch_env = (
            _make_vec_env(
                512, ascension=20, base_seed=local_seed + 500001,
                num_threads=num_threads, reward_config=term_rcfg, character="ironclad",
            )
            if scfg.upper_lookahead
            else None
        )
        cs_env = (
            _make_vec_env(
                512, ascension=20, base_seed=local_seed + 600001,
                num_threads=num_threads, reward_config=term_rcfg, character="ironclad",
            )
            if (scfg.upper_lookahead and scfg.upper_resolve_card_select)
            else None
        )

        mcts: C.BatchedMctsEngine | None = None
        crn_pool: C.CombatSearchPool | None = None
        if use_mcts:
            mc = C.MctsConfig()
            mc.c_puct = float(scfg.c_puct)
            mc.fpu_reduction = float(scfg.fpu_reduction)
            mc.root_fpu_reduction = float(scfg.root_fpu_reduction)
            mc.root_prior_mix = float(scfg.root_prior_mix)
            mc.vl_batch = int(scfg.vl_batch)
            mc.vl_penalty = float(scfg.vl_penalty)
            mc.max_tree_depth = int(scfg.max_tree_depth)
            mc.max_forced_chain = int(scfg.max_forced_chain)
            mc.robust_q_norm = bool(scfg.robust_q_norm)
            mcts = C.BatchedMctsEngine(mc)
        if use_crn:
            max_w = max(1, int(scfg.normal_worlds), int(scfg.hard_worlds), int(scfg.boss_worlds), int(scfg.heart_worlds))
            top_k = max(2, int(scfg.rollout_top_k))
            d_max = max(1, int(scfg.rollout_depth))
            bw = max(1, int(scfg.rollout_beam_width), int(scfg.boss_beam_width))
            max_nodes = 1 + top_k * max_w * (1 + bw * max(0, d_max - 1)) + 8
            crn_pool = C.CombatSearchPool(
                local_slots,
                max_nodes=max_nodes,
                max_worlds=max_w,
                max_forced_chain=int(scfg.max_forced_chain),
            )

        rng = np.random.default_rng(local_seed + 99991 + rank * 100003)
        next_seed = local_seed + local_slots
        active_mask = np.ones(local_slots, dtype=bool)
        last_prog_t = time.perf_counter()

        while len(done_records) < local_games:
            phases, versions, _, _, _ = env.get_phases_and_versions()
            actions = np.full(local_slots, -1, dtype=np.int32)
            actions[active_mask & (phases == C.PHASE_EXIT_ANCHOR)] = 0

            # --- Upper Phase ---
            u_slots = np.nonzero((phases == C.PHASE_UPPER) & active_mask)[0].astype(np.int32)
            if len(u_slots) > 0:
                uo = env.encode_upper_batch(u_slots)
                u_out = ensemble.forward_upper(uo, use_bf16)
                u_lp = u_out["log_probs"].cpu().numpy()
                u_pr = u_out["probs"].cpu().numpy()
                u_choice = np.argmax(u_lp, axis=-1)
                screens_np = uo["run_int"][:, 3]

                la_k: list[int] = []
                la_src: list[int] = []
                la_legs: list[list[int]] = []
                la_wcnt: list[int] = []
                for k, sid in enumerate(u_slots):
                    nl = int(uo["n_legal"][k])
                    la = uo["legal_action_id"][k, :nl].tolist()
                    actions[sid] = int(la[int(u_choice[k])]) if nl > 0 else 0
                    if nl >= 2:
                        stats["upper_multi_roots"] += 1
                    if (
                        scfg.upper_lookahead
                        and 2 <= nl <= scfg.upper_max_legal
                        and int(screens_np[k]) in upper_screen_set
                        and float(u_pr[k, :nl].max()) < scfg.upper_min_gap_skip
                    ):
                        la_k.append(k)
                        la_src.append(int(sid))
                        la_legs.append(la)
                        is_det = int(screens_np[k]) in DETERMINISTIC_UPPER_SCREENS
                        la_wcnt.append(scfg.upper_det_worlds if is_det else scfg.upper_worlds)

                if la_k:
                    assert scratch_env is not None
                    q_list = score_upper_lookahead_multiworld(
                        env, scratch_env, cs_env, ensemble,
                        la_src, la_legs, la_wcnt, rng, use_bf16,
                        resolve_card_select=scfg.upper_resolve_card_select,
                        max_cs_cards=scfg.upper_max_cs_cards,
                    )
                    for k, la, q1 in zip(la_k, la_legs, q_list):
                        sid = int(u_slots[k])
                        pi_idx = int(u_choice[k])
                        stats["upper_la_calls"] += 1
                        if scfg.upper_beta >= 1e4:
                            best_idx = int(np.argmax(q1))
                        else:
                            nl = len(la)
                            scores = u_lp[k, :nl] + scfg.upper_beta * (q1 - float(q1.mean()))
                            best_idx = int(np.argmax(scores))
                        if best_idx != pi_idx:
                            stats["upper_la_flips"] += 1
                        actions[sid] = int(la[best_idx])

            # --- Combat Phase ---
            c_slots = np.nonzero((phases == C.PHASE_COMBAT) & active_mask)[0].astype(np.int32)
            if len(c_slots) > 0:
                ensemble.sync_slots(env, c_slots, versions, use_bf16)
                cb_obs = env.encode_combat_batch(c_slots)
                prior_out = ensemble.forward_combat_prior(c_slots, cb_obs, use_bf16)

                n_legal_np = cb_obs["n_legal"].astype(np.int32)
                legal_ids_np = cb_obs["legal_action_id"].astype(np.int32)
                lp_np = prior_out["log_probs"].cpu().numpy()
                pr_np = prior_out["probs"].cpu().numpy()
                rv_np = prior_out["value"].cpu().numpy()
                prior_choice = np.argmax(lp_np, axis=-1)

                B_c = len(c_slots)
                multi = n_legal_np >= 2
                stats["combat_multi_roots"] += int(multi.sum())

                # Default to prior argmax
                for k, sid in enumerate(c_slots):
                    nl = int(n_legal_np[k])
                    actions[sid] = int(legal_ids_np[k, int(prior_choice[k])]) if nl > 0 else 0

                if (use_mcts or use_crn) and multi.any():
                    is_boss = cb_obs["player_flt"][:, 18] > 0.5
                    is_elite = cb_obs["player_flt"][:, 19] > 0.5
                    top1_p = pr_np.max(axis=-1)

                    worlds = np.zeros(B_c, dtype=np.int32)
                    sims = np.zeros(B_c, dtype=np.int32)
                    for k in range(B_c):
                        if not multi[k]:
                            continue
                        sid_k = int(c_slots[k])
                        if scfg.exclude_dome_mcts and ensemble.slot_has_dome[sid_k]:
                            continue
                        is_heart_k = bool(ensemble.slot_is_heart_fight[sid_k])
                        if is_heart_k and scfg.heart_worlds > 0 and (use_crn or scfg.heart_sims > 0):
                            worlds[k] = scfg.heart_worlds
                            sims[k] = scfg.heart_sims
                            stats["combat_hard_roots"] += 1
                            continue
                        if is_boss[k] and scfg.boss_worlds > 0 and (use_crn or scfg.boss_sims > 0):
                            worlds[k] = scfg.boss_worlds
                            sims[k] = scfg.boss_sims
                            stats["combat_hard_roots"] += 1
                            continue
                        critical = bool(
                            (scfg.force_boss_elite and (is_boss[k] or is_elite[k]))
                            or (scfg.low_v_thresh > 0.0 and float(rv_np[k]) <= scfg.low_v_thresh)
                            or (float(top1_p[k]) < scfg.hard_prob)
                        )
                        if critical and scfg.hard_worlds > 0 and (use_crn or scfg.hard_sims > 0):
                            worlds[k] = scfg.hard_worlds
                            sims[k] = scfg.hard_sims
                            stats["combat_hard_roots"] += 1
                        elif (not critical) and float(top1_p[k]) >= scfg.skip_prob:
                            continue
                        elif scfg.normal_worlds > 0 and (use_crn or scfg.normal_sims > 0):
                            worlds[k] = scfg.normal_worlds
                            sims[k] = scfg.normal_sims

                    search_idx = np.nonzero(worlds > 0)[0]
                    if len(search_idx) > 0:
                        stats["combat_searched_roots"] += len(search_idx)
                        if scfg.search_engine == "hybrid":
                            mcts_idx = np.array([k for k in search_idx if is_boss[k] and sims[k] > 0], dtype=np.int64)
                            crn_idx = np.array([k for k in search_idx if not (is_boss[k] and sims[k] > 0)], dtype=np.int64)
                        elif use_mcts:
                            mcts_idx = search_idx
                            crn_idx = np.empty(0, dtype=np.int64)
                        else:
                            mcts_idx = np.empty(0, dtype=np.int64)
                            crn_idx = search_idx

                        if len(mcts_idx) > 0 and mcts is not None:
                            sub_slots = c_slots[mcts_idx]
                            sub_prior = {
                                "probs": prior_out["probs"][mcts_idx],
                                "value": prior_out["value"][mcts_idx],
                            }
                            sf_np, q_np, n_np, mstats = run_teacher_mcts(
                                env, mcts, ensemble, sub_slots, sub_prior,
                                worlds[mcts_idx], sims[mcts_idx],
                                int(rng.integers(1, 2**62)), use_bf16,
                                overlap=scfg.mcts_overlap,
                                exact_heart_exit_val=scfg.exact_heart_exit_val,
                                leaf_models=scfg.leaf_models,
                            )
                            stats["mcts_mid_evals"] += mstats["mid_evals"]
                            stats["mcts_exit_evals"] += mstats["exit_evals"]

                            mcts_cfg = scfg
                            if scfg.search_engine == "hybrid" and scfg.lcb_z != (scfg.mcts_lcb_z if scfg.mcts_lcb_z is not None else 0.0):
                                from dataclasses import replace
                                mcts_cfg = replace(scfg, lcb_z=0.0 if scfg.mcts_lcb_z is None else float(scfg.mcts_lcb_z))

                            for si, k in enumerate(mcts_idx):
                                nl = int(n_legal_np[k])
                                chosen_slot = select_mcts_action(
                                    n_legal=nl,
                                    log_prior=lp_np[k],
                                    root_v=float(rv_np[k]),
                                    q_mean=q_np[si],
                                    visits=n_np[si],
                                    feats=sf_np[si],
                                    cfg=mcts_cfg,
                                )
                                if chosen_slot != int(prior_choice[k]):
                                    stats["combat_flips"] += 1
                                actions[c_slots[k]] = int(legal_ids_np[k, chosen_slot])

                        if len(crn_idx) > 0 and crn_pool is not None:
                            sub_slots = c_slots[crn_idx]
                            sub_prior = {
                                "log_probs": prior_out["log_probs"][crn_idx],
                                "probs": prior_out["probs"][crn_idx],
                                "value": prior_out["value"][crn_idx],
                            }
                            chosen_crn, mstats = run_crn_beam_rollout(
                                env, crn_pool, ensemble, sub_slots, n_legal_np[crn_idx],
                                sub_prior, worlds[crn_idx], rng, use_bf16, scfg,
                            )
                            stats["mcts_mid_evals"] += mstats["mid_evals"]
                            stats["mcts_exit_evals"] += mstats["exit_evals"]
                            for si, k in enumerate(crn_idx):
                                cs = int(chosen_crn[si])
                                if cs != int(prior_choice[k]):
                                    stats["combat_flips"] += 1
                                actions[c_slots[k]] = int(legal_ids_np[k, cs])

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

            if rank == 0 and (time.perf_counter() - last_prog_t) >= 30.0:
                last_prog_t = time.perf_counter()
                n_done_l = len(done_records)
                hw_l = sum(e["heart_win"] for e in done_records)
                wr_l = (100.0 * hw_l / n_done_l) if n_done_l > 0 else 0.0
                print(
                    f"[PROG r0] done={n_done_l}/{local_games} hw={hw_l} ({wr_l:.1f}%) "
                    f"c_srch={stats['combat_searched_roots']}/{max(1, stats['combat_multi_roots'])} "
                    f"flips={stats['combat_flips']} wall={last_prog_t - t0:.0f}s",
                    flush=True,
                )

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
            float(sum(1 for e in done_records if e.get("truncated", False))),
            float(stats["combat_multi_roots"]),
            float(stats["combat_searched_roots"]),
            float(stats["combat_hard_roots"]),
            float(stats["combat_flips"]),
            float(stats["mcts_mid_evals"]),
            float(stats["mcts_exit_evals"]),
            float(stats["upper_multi_roots"]),
            float(stats["upper_la_calls"]),
            float(stats["upper_la_flips"]),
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
    hw = int(local_vec[1].item())
    a3 = int(local_vec[2].item())
    a2 = int(local_vec[3].item())
    a1 = int(local_vec[4].item())
    cm = max(1.0, float(local_vec[8].item()))
    cs = max(1.0, float(local_vec[9].item()))
    ul = max(1.0, float(local_vec[15].item()))
    p_wr = hw / g_n
    se = math.sqrt(p_wr * (1.0 - p_wr) / g_n)

    res: dict[str, Any] = {
        "games": int(local_vec[0].item()),
        "seed": int(seed),
        "heart_wins": hw,
        "wr": round(p_wr, 5),
        "ci95_half": round(1.96 * se, 5),
        "act1_clears": a1,
        "act2_clears": a2,
        "act3_clears": a3,
        "a3_to_hw": round(hw / max(1, a3), 5),
        "avg_floor": float(local_vec[5].item()) / g_n,
        "floor_p50": float(np.median(np.array(all_floors, dtype=np.float32))) if all_floors else 0.0,
        "avg_reward": float(local_vec[6].item()) / g_n,
        "truncations": int(local_vec[7].item()),
        "combat_multi_roots": int(local_vec[8].item()),
        "combat_searched_roots": int(local_vec[9].item()),
        "combat_hard_roots": int(local_vec[10].item()),
        "combat_search_pct": round(100.0 * float(local_vec[9].item()) / cm, 2),
        "combat_flip_pct": round(100.0 * float(local_vec[11].item()) / cs, 2) if local_vec[9].item() > 0 else 0.0,
        "avg_mcts_evals_per_searched": round((float(local_vec[12].item()) + float(local_vec[13].item())) / cs, 1) if local_vec[9].item() > 0 else 0.0,
        "upper_multi_roots": int(local_vec[14].item()),
        "upper_la_calls": int(local_vec[15].item()),
        "upper_la_flip_pct": round(100.0 * float(local_vec[16].item()) / ul, 2) if local_vec[15].item() > 0 else 0.0,
        "wall_s": round(time.perf_counter() - t0, 2),
        "ensemble_size": ensemble.size,
        "ensemble_fusion": ensemble.fusion,
        "ensemble_members": ensemble.metas,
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
        a1_l = sum(1 for e in all_eps if not e["act1_clear"])
        a2_l = sum(1 for e in all_eps if e["act1_clear"] and not e["act2_clear"])
        a3_l = sum(1 for e in all_eps if e["act2_clear"] and not e["act3_clear"])
        a4_l = sum(1 for e in all_eps if e["act3_clear"] and not e["heart_win"])
        res["losses_by_act"] = [a1_l, a2_l, a3_l, a4_l]

    return res


def compute_paired_stats(eps_a: list[dict[str, Any]], eps_b: list[dict[str, Any]]) -> dict[str, Any]:
    ea = {int(e["seed"]): e for e in eps_a}
    eb = {int(e["seed"]): e for e in eps_b}
    seeds = sorted(ea.keys())
    if seeds != sorted(eb.keys()):
        raise ValueError("Paired episodes seed mismatch")
    n = len(seeds)
    wa = sum(1 for s in seeds if ea[s]["heart_win"] and not eb[s]["heart_win"])
    wb = sum(1 for s in seeds if eb[s]["heart_win"] and not ea[s]["heart_win"])
    diff = wa - wb
    tot = wa + wb
    dp = diff / n
    se_p = math.sqrt(max(0.0, (wa + wb - diff * diff / n) / (n * n)))
    z_cc = (abs(diff) - 1.0) / math.sqrt(tot) * (1 if diff >= 0 else -1) if tot > 0 and abs(diff) > 1 else 0.0
    p_cc = math.erfc(abs(z_cc) / math.sqrt(2.0))
    return {
        "n": n,
        "diff": diff,
        "plus": wa,
        "minus": wb,
        "dp_pct": round(100.0 * dp, 3),
        "ci95_pct": [round(100.0 * (dp - 1.96 * se_p), 3), round(100.0 * (dp + 1.96 * se_p), 3)],
        "p_cc": round(p_cc, 5),
    }


def _parse_upper_screens(spec: str) -> tuple[int, ...]:
    s = spec.strip().lower()
    if s == "all":
        return tuple(SCREEN_NAME_TO_ID.values())
    if s == "det":
        return tuple(sorted(DETERMINISTIC_UPPER_SCREENS))
    out: list[int] = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if tok not in SCREEN_NAME_TO_ID:
            raise ValueError(f"Unknown screen {tok!r}; choices: {sorted(SCREEN_NAME_TO_ID)}")
        out.append(SCREEN_NAME_TO_ID[tok])
    return tuple(out)


def main() -> None:
    p = argparse.ArgumentParser(description="Rule-legal test-time search + ensemble evaluation for TeacherV2")
    p.add_argument("--ckpts", nargs="+", required=True, help="List of `path[:ema|raw[:w]]` or `soup:p1:ema,p2:raw`")
    p.add_argument("--fusion", default="log_prob", choices=["log_prob", "prob"])
    p.add_argument("--value-lcb-z", type=float, default=0.0)
    p.add_argument("--calibrator-json", type=str, default=None)
    p.add_argument("--games", type=int, default=512)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--seed", type=int, default=861234000001)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--no-bf16", action="store_true")

    # Combat search args
    p.add_argument("--search-engine", default="mcts", choices=["mcts", "crn_rollout", "hybrid"])
    p.add_argument("--rollout-top-k", type=int, default=6)
    p.add_argument("--rollout-depth", type=int, default=6)
    p.add_argument("--rollout-beam-width", type=int, default=1)
    p.add_argument("--boss-beam-width", type=int, default=0)
    p.add_argument("--rollout-min-prior", type=float, default=0.005)
    p.add_argument("--normal-worlds", type=int, default=0)
    p.add_argument("--normal-sims", type=int, default=0)
    p.add_argument("--hard-worlds", type=int, default=0)
    p.add_argument("--hard-sims", type=int, default=0)
    p.add_argument("--boss-worlds", type=int, default=0)
    p.add_argument("--boss-sims", type=int, default=0)
    p.add_argument("--heart-worlds", type=int, default=0)
    p.add_argument("--heart-sims", type=int, default=0)
    p.add_argument("--leaf-models", type=int, default=0)
    p.add_argument("--skip-prob", type=float, default=1.0)
    p.add_argument("--hard-prob", type=float, default=0.75)
    p.add_argument("--low-v-thresh", type=float, default=2.4)
    p.add_argument("--no-force-boss-elite", action="store_true")
    p.add_argument("--c-puct", type=float, default=1.25)
    p.add_argument("--fpu-reduction", type=float, default=0.03)
    p.add_argument("--root-fpu-reduction", type=float, default=0.01)
    p.add_argument("--root-prior-mix", type=float, default=0.05)
    p.add_argument("--vl-batch", type=int, default=4)
    p.add_argument("--vl-penalty", type=float, default=0.15)
    p.add_argument("--max-tree-depth", type=int, default=32)
    p.add_argument("--no-robust-q-norm", action="store_true")
    p.add_argument("--commit-rule", default="prior_q", choices=["prior_q", "q", "visits", "q_lcb"])
    p.add_argument("--prior-q-beta", type=float, default=25.0)
    p.add_argument("--lcb-z", type=float, default=0.0)
    p.add_argument("--min-visits-q", type=int, default=2)
    p.add_argument("--no-mcts-overlap", action="store_true")

    # Upper lookahead args
    p.add_argument("--upper-lookahead", action="store_true")
    p.add_argument("--upper-worlds", type=int, default=4)
    p.add_argument("--upper-det-worlds", type=int, default=1)
    p.add_argument("--upper-beta", type=float, default=25.0)
    p.add_argument("--upper-screens", type=str, default="det")
    p.add_argument("--upper-max-legal", type=int, default=24)
    p.add_argument("--upper-min-gap-skip", type=float, default=0.995)

    p.add_argument("--out-json", type=str, required=True)
    p.add_argument("--baseline-json", type=str, default=None, help="Optional baseline JSON for paired McNemar diff")
    p.add_argument("--baseline-head", type=str, default="no_search_ema")
    args = p.parse_args()

    rank, world_size, local_rank = _init_ddp()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    use_bf16 = (device.type == "cuda") and (not args.no_bf16)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.type == "cuda":
        torch.set_float32_matmul_precision("highest")

    try:
        cal = ValueCalibrator.from_json(args.calibrator_json)
        local_games = args.games // world_size + (1 if rank < args.games % world_size else 0)
        local_slots = min(args.slots, max(1, local_games))
        ensemble = TeacherEnsemble(
            args.ckpts,
            local_slots,
            device,
            fusion=args.fusion,
            value_lcb_z=args.value_lcb_z,
            calibrator=cal,
        )
        scfg = SearchPolicyConfig(
            search_engine=args.search_engine,
            rollout_top_k=args.rollout_top_k,
            rollout_depth=args.rollout_depth,
            rollout_beam_width=args.rollout_beam_width,
            boss_beam_width=args.boss_beam_width,
            rollout_min_prior=args.rollout_min_prior,
            normal_worlds=args.normal_worlds,
            normal_sims=args.normal_sims,
            hard_worlds=args.hard_worlds,
            hard_sims=args.hard_sims,
            boss_worlds=args.boss_worlds,
            boss_sims=args.boss_sims,
            heart_worlds=args.heart_worlds,
            heart_sims=args.heart_sims,
            leaf_models=args.leaf_models,
            skip_prob=args.skip_prob,
            hard_prob=args.hard_prob,
            low_v_thresh=args.low_v_thresh,
            force_boss_elite=not args.no_force_boss_elite,
            c_puct=args.c_puct,
            fpu_reduction=args.fpu_reduction,
            root_fpu_reduction=args.root_fpu_reduction,
            root_prior_mix=args.root_prior_mix,
            vl_batch=args.vl_batch,
            vl_penalty=args.vl_penalty,
            max_tree_depth=args.max_tree_depth,
            robust_q_norm=not args.no_robust_q_norm,
            commit_rule=args.commit_rule,
            prior_q_beta=args.prior_q_beta,
            lcb_z=args.lcb_z,
            min_visits_q=args.min_visits_q,
            mcts_overlap=not args.no_mcts_overlap,
            upper_lookahead=args.upper_lookahead,
            upper_worlds=args.upper_worlds,
            upper_det_worlds=args.upper_det_worlds,
            upper_beta=args.upper_beta,
            upper_screens=_parse_upper_screens(args.upper_screens),
            upper_max_legal=args.upper_max_legal,
            upper_min_gap_skip=args.upper_min_gap_skip,
        )

        res = evaluate_search_whole_game(
            ensemble,
            scfg,
            games=args.games,
            slots=args.slots,
            seed=args.seed,
            device=device,
            use_bf16=use_bf16,
            num_threads=args.num_threads,
            rank=rank,
            world_size=world_size,
            return_episodes=True,
        )

        if rank == 0:
            res["search_config"] = {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in scfg.__dict__.items()
            }
            if args.baseline_json and Path(args.baseline_json).exists():
                bd = json.loads(Path(args.baseline_json).read_text())
                base_eps = bd[args.baseline_head]["episodes"] if args.baseline_head in bd else bd["episodes"]
                res["paired_vs_baseline"] = compute_paired_stats(res["episodes"], base_eps)

            out_path = Path(args.out_json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(res, indent=2) + "\n")

            lba = res.get("losses_by_act", [-1, -1, -1, -1])
            line = (
                f"[EVAL] HW={res['heart_wins']}/{res['games']} ({100*res['wr']:.2f}% +/- {100*res['ci95_half']:.2f}%) "
                f"A1={res['act1_clears']} A2={res['act2_clears']} A3={res['act3_clears']} "
                f"A3->HW={100*res['a3_to_hw']:.2f}% fl={res['avg_floor']:.3f} rew={res['avg_reward']:.4f} "
                f"loss={lba[0]}/{lba[1]}/{lba[2]}/{lba[3]} | "
                f"c_srch={res['combat_search_pct']:.1f}% c_flip={res['combat_flip_pct']:.1f}% "
                f"u_la={res['upper_la_calls']} u_flip={res['upper_la_flip_pct']:.1f}% wall={res['wall_s']:.1f}s"
            )
            if "paired_vs_baseline" in res:
                ps = res["paired_vs_baseline"]
                line += (
                    f" | vs base: {ps['diff']:+d} ({ps['dp_pct']:+.2f}%, +{ps['plus']}/-{ps['minus']}, "
                    f"95%CI [{ps['ci95_pct'][0]:+.2f}%, {ps['ci95_pct'][1]:+.2f}%], p_cc={ps['p_cc']:.4f})"
                )
            print(line, flush=True)
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
