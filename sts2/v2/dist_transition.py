"""Training-only full-coverage distributional next-step numeric transition module (M3).

Strictly zero-search and zero-preview compliant:
- Uses only public visible combat observations (same visibility contract as the actor).
- Supervises exact public next-step numeric outcomes including terminal combat-ending
  victories (enemy HP -> 0 for single-remaining-enemy targeted kills, general victory flag),
  player deaths (player HP -> 0), and masks escapes/truncations cleanly.
- Optionally collects off-policy distinct alternative legal actions in a separate branch
  environment using a private RNG stream, strictly for training-only auxiliary supervision.
  Never alters live actions, main RNG, PPO returns, advantages, or evaluation outputs.
- Persistent head is training-only and never loaded or executed at inference time.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import sts_v2_native as C

TARGET_KEYS: tuple[str, ...] = (
    "p_hp_delta",
    "p_hp_valid",
    "p_blk_delta",
    "p_blk_next",
    "p_blk_valid",
    "t_hp_delta",
    "t_hp_next",
    "t_blk_delta",
    "t_valid",
    "term_y",
    "term_valid",
)


def _empty_targets(n: int) -> dict[str, np.ndarray]:
    return {
        "p_hp_delta": np.zeros(n, dtype=np.int16),
        "p_hp_valid": np.zeros(n, dtype=np.bool_),
        "p_blk_delta": np.zeros(n, dtype=np.int16),
        "p_blk_next": np.zeros(n, dtype=np.int16),
        "p_blk_valid": np.zeros(n, dtype=np.bool_),
        "t_hp_delta": np.zeros(n, dtype=np.int16),
        "t_hp_next": np.zeros(n, dtype=np.int16),
        "t_blk_delta": np.zeros(n, dtype=np.int16),
        "t_valid": np.zeros(n, dtype=np.bool_),
        "term_y": np.zeros(n, dtype=np.int8),
        "term_valid": np.zeros(n, dtype=np.bool_),
    }


def _extract_before_arrays(obs: dict[str, np.ndarray], act_idx: np.ndarray) -> dict[str, np.ndarray]:
    n = len(act_idx)
    if n == 0:
        return {
            "verb": np.zeros(0, dtype=np.int8),
            "tgt": np.zeros(0, dtype=np.int8),
            "p_hp_b": np.zeros(0, dtype=np.int16),
            "p_blk_b": np.zeros(0, dtype=np.int16),
            "n_alive_b": np.zeros(0, dtype=np.int8),
            "t_alive_b": np.zeros(0, dtype=np.bool_),
            "t_hp_b": np.zeros(0, dtype=np.int16),
            "t_blk_b": np.zeros(0, dtype=np.int16),
        }
    rows = np.arange(n, dtype=np.intp)
    n_leg = obs["n_legal"].astype(np.int32)
    safe_a = np.clip(act_idx, 0, max(0, obs["legal_verb"].shape[1] - 1))
    has_leg = (n_leg > 0) & (act_idx >= 0) & (act_idx < n_leg)
    verb = np.where(has_leg, obs["legal_verb"][rows, safe_a], -1).astype(np.int8)
    tgt = np.where(has_leg, obs["legal_tgt"][rows, safe_a], -1).astype(np.int8)

    p_hp_b = np.rint(obs["hp_cur_flt"][:, 0].astype(np.float32) * 100.0).astype(np.int16)
    p_blk_b = np.rint(obs["player_flt"][:, 0].astype(np.float32) * 50.0).astype(np.int16)

    ef = obs["enemy_flt"]
    ne = obs["n_enemies"].astype(np.int32)
    e_cap = ef.shape[1]
    slot_grid = np.arange(e_cap, dtype=np.int32)[None, :]
    in_bounds = slot_grid < ne[:, None]
    alive_grid = in_bounds & (ef[:, :, 0] > 0.5)
    n_alive_b = alive_grid.sum(axis=1).astype(np.int8)

    valid_tgt_slot = (tgt >= 0) & (tgt < ne) & (tgt < e_cap)
    safe_tgt = np.clip(tgt, 0, max(0, e_cap - 1))
    t_alive_b = valid_tgt_slot & alive_grid[rows, safe_tgt]
    t_hp_b = np.where(t_alive_b, np.rint(ef[rows, safe_tgt, 2].astype(np.float32) * 200.0), 0).astype(np.int16)
    t_blk_b = np.where(t_alive_b, np.rint(ef[rows, safe_tgt, 7].astype(np.float32) * 50.0), 0).astype(np.int16)

    return {
        "verb": verb,
        "tgt": tgt,
        "p_hp_b": p_hp_b,
        "p_blk_b": p_blk_b,
        "n_alive_b": n_alive_b,
        "t_alive_b": t_alive_b,
        "t_hp_b": t_hp_b,
        "t_blk_b": t_blk_b,
    }


def build_onpolicy_combat_targets(
    flat_combat_t: np.ndarray,
    flat_combat_s: np.ndarray,
    flat_combat_obs: dict[str, np.ndarray],
    flat_combat_act: np.ndarray,
    exit_records: list[dict[str, Any]],
    term_buf: np.ndarray,
    trunc_buf: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Build exact 5-category public numeric next-state targets for all rollout combat rows."""
    n = len(flat_combat_t)
    out = _empty_targets(n)
    counts = {
        "n_total": int(n),
        "n_same_combat": 0,
        "n_exit_victory": 0,
        "n_exit_victory_tgt1": 0,
        "n_exit_escape": 0,
        "n_player_death": 0,
        "n_dropped_trunc_or_edge": 0,
    }
    if n == 0:
        return out, counts

    H, B = term_buf.shape
    c_idx = np.full((H + 1, B), -1, dtype=np.int64)
    c_idx[flat_combat_t, flat_combat_s] = np.arange(n, dtype=np.int64)

    exit_vic = np.zeros((H + 1, B), dtype=np.bool_)
    exit_esc = np.zeros((H + 1, B), dtype=np.bool_)
    for rec in exit_records:
        t_e = int(rec["t"])
        sl_e = rec["slots"]
        res_f = rec["obs"]["res_flt"]
        exit_vic[t_e, sl_e] = res_f[:, 5] > 0.5
        exit_esc[t_e, sl_e] = res_f[:, 6] > 0.5

    bef = _extract_before_arrays(flat_combat_obs, flat_combat_act.astype(np.int64))
    t_arr = flat_combat_t.astype(np.int64)
    s_arr = flat_combat_s.astype(np.int64)
    has_leg = flat_combat_obs["n_legal"] > 0
    is_term = term_buf[t_arr, s_arr].astype(np.bool_)
    is_trunc = trunc_buf[t_arr, s_arr].astype(np.bool_)
    at_edge = (t_arr + 1) >= H

    # Mutually exclusive outcomes:
    # 1. Truncated or missing legal action -> drop (all False)
    # 2. Terminal (not truncated) -> player death in combat
    # 3. Not terminal, not truncated, not at_edge -> inspect next step (t+1, s)
    death_m = has_leg & is_term & (~is_trunc)
    alive_next = has_leg & (~is_term) & (~is_trunc) & (~at_edge)
    nxt_row = np.where(alive_next, c_idx[np.minimum(t_arr + 1, H), s_arr], -1)
    same_m = alive_next & (nxt_row >= 0)
    vic_m = alive_next & (nxt_row < 0) & exit_vic[np.minimum(t_arr + 1, H), s_arr]
    esc_m = alive_next & (nxt_row < 0) & exit_esc[np.minimum(t_arr + 1, H), s_arr]

    # Case 0: SAME_COMBAT
    if same_m.any():
        j = nxt_row[same_m]
        p_hp_a = np.rint(flat_combat_obs["hp_cur_flt"][j, 0].astype(np.float32) * 100.0).astype(np.int16)
        p_blk_a = np.rint(flat_combat_obs["player_flt"][j, 0].astype(np.float32) * 50.0).astype(np.int16)
        out["p_hp_delta"][same_m] = p_hp_a - bef["p_hp_b"][same_m]
        out["p_hp_valid"][same_m] = True
        out["p_blk_delta"][same_m] = p_blk_a - bef["p_blk_b"][same_m]
        out["p_blk_next"][same_m] = p_blk_a
        out["p_blk_valid"][same_m] = True

        tgt_s = bef["tgt"][same_m]
        ne_a = flat_combat_obs["n_enemies"][j].astype(np.int32)
        ef_a = flat_combat_obs["enemy_flt"][j]
        e_cap = ef_a.shape[1]
        in_b = (tgt_s >= 0) & (tgt_s < ne_a) & (tgt_s < e_cap)
        safe_t = np.clip(tgt_s, 0, max(0, e_cap - 1))
        loc_r = np.arange(len(j), dtype=np.intp)
        t_al_a = in_b & (ef_a[loc_r, safe_t, 0] > 0.5)
        t_hp_a = np.where(t_al_a, np.rint(ef_a[loc_r, safe_t, 2].astype(np.float32) * 200.0), 0).astype(np.int16)
        t_blk_a = np.where(t_al_a, np.rint(ef_a[loc_r, safe_t, 7].astype(np.float32) * 50.0), 0).astype(np.int16)

        t_val = (bef["verb"][same_m] == 2) & bef["t_alive_b"][same_m]
        out["t_hp_delta"][same_m] = np.where(t_val, t_hp_a - bef["t_hp_b"][same_m], 0).astype(np.int16)
        out["t_hp_next"][same_m] = np.where(t_val, t_hp_a, 0).astype(np.int16)
        out["t_blk_delta"][same_m] = np.where(t_val, t_blk_a - bef["t_blk_b"][same_m], 0).astype(np.int16)
        out["t_valid"][same_m] = t_val
        out["term_y"][same_m] = np.where(t_val & (~t_al_a), 1, 0).astype(np.int8)
        out["term_valid"][same_m] = True

    # Case 1: EXIT_VICTORY (mask player HP due to Burning Blood/exit heals;
    # assign tgt_hp_next=0 strictly when targeted attack on the single remaining alive enemy!)
    if vic_m.any():
        t_val_v = (bef["verb"][vic_m] == 2) & bef["t_alive_b"][vic_m] & (bef["n_alive_b"][vic_m] == 1)
        out["t_hp_delta"][vic_m] = np.where(t_val_v, -bef["t_hp_b"][vic_m], 0).astype(np.int16)
        out["t_hp_next"][vic_m] = 0
        out["t_blk_delta"][vic_m] = np.where(t_val_v, -bef["t_blk_b"][vic_m], 0).astype(np.int16)
        out["t_valid"][vic_m] = t_val_v
        out["term_y"][vic_m] = 1
        out["term_valid"][vic_m] = True
        counts["n_exit_victory_tgt1"] = int(t_val_v.sum())

    # Case 2: EXIT_ESCAPE -> all masks remain False!

    # Case 3: PLAYER_DEATH
    if death_m.any():
        out["p_hp_delta"][death_m] = -bef["p_hp_b"][death_m]
        out["p_hp_valid"][death_m] = True
        out["term_y"][death_m] = 2
        out["term_valid"][death_m] = True

    counts["n_same_combat"] = int(same_m.sum())
    counts["n_exit_victory"] = int(vic_m.sum())
    counts["n_exit_escape"] = int(esc_m.sum())
    counts["n_player_death"] = int(death_m.sum())
    counts["n_dropped_trunc_or_edge"] = int(n - counts["n_same_combat"] - counts["n_exit_victory"] - counts["n_exit_escape"] - counts["n_player_death"])
    return out, counts


class DistCombatBranches:
    """Private-RNG off-policy distinct alternative combat action collector for training-only M3 supervision.

    Guaranteed zero perturbation of live policy actions, main env, main RNG, PPO returns, or advantages.
    """

    def __init__(self, horizon: int, num_envs: int, rate: float, seed: int, rank: int, round_idx: int):
        if not (0.0 < rate <= 1.0):
            raise ValueError(f"invalid dist branch rate: {rate}")
        self.horizon = int(horizon)
        self.num_envs = int(num_envs)
        self.rate = float(rate)
        self.rng = np.random.default_rng([int(seed), int(rank), int(round_idx), 0xD157C0B])
        self.pos = np.arange(num_envs, dtype=np.int32)
        self.nonces = np.zeros(num_envs, dtype=np.uint64)

        self.alt_choice = np.full((horizon, num_envs), -1, dtype=np.int32)
        self.row_ptr = np.full((horizon, num_envs), -1, dtype=np.int64)
        self._chunks: list[dict[str, np.ndarray]] = []
        self._count = 0
        self.stats = {
            "eligible": 0,
            "drawn": 0,
            "same_combat": 0,
            "exit_victory": 0,
            "exit_victory_tgt1": 0,
            "exit_escape": 0,
            "player_death": 0,
            "dropped": 0,
        }

    def collect_step(
        self,
        t: int,
        env: Any,
        branch_env: Any,
        c_slots: np.ndarray,
        c_obs: dict[str, np.ndarray],
        c_choice_np: np.ndarray,
    ) -> None:
        if t + 1 >= self.horizon or len(c_slots) == 0:
            return
        if branch_env is env:
            raise ValueError("branch_env must be an independent VecStsEnv instance")
        n_leg = c_obs["n_legal"].astype(np.int32)
        in_sel = c_obs["player_flt"][:, 24] > 0.5
        eligible = (n_leg >= 2) & (~in_sel)
        self.stats["eligible"] += int(eligible.sum())
        if not eligible.any():
            return

        keep = np.flatnonzero(eligible & (self.rng.random(len(c_slots)) < self.rate))
        if len(keep) == 0:
            return

        chosen = c_choice_np[keep].astype(np.int32)
        nl_k = n_leg[keep]
        raw = self.rng.integers(nl_k - 1, dtype=np.int32)
        alt_i = raw + (raw >= chosen).astype(np.int32)
        src_slots = c_slots[keep].astype(np.int32)
        alt_aids = c_obs["legal_action_id"][keep, alt_i].astype(np.int32)

        k_n = len(keep)
        pos = self.pos[:k_n]
        _, done, trunc, after, _ = env.expand_upper_lookahead(
            branch_env, src_slots, alt_aids, self.nonces[:k_n], pos
        )

        # Slice pre-action obs for keep rows
        obs_k = {
            "n_legal": n_leg[keep],
            "legal_verb": c_obs["legal_verb"][keep],
            "legal_tgt": c_obs["legal_tgt"][keep],
            "hp_cur_flt": c_obs["hp_cur_flt"][keep],
            "player_flt": c_obs["player_flt"][keep],
            "enemy_flt": c_obs["enemy_flt"][keep],
            "n_enemies": c_obs["n_enemies"][keep],
        }
        bef = _extract_before_arrays(obs_k, alt_i.astype(np.int64))
        targ = _empty_targets(k_n)

        is_done = done != 0
        is_trunc = trunc != 0
        death_m = is_done & (~is_trunc)
        same_m = (~is_done) & (~is_trunc) & (after == C.PHASE_COMBAT)
        exit_m = (~is_done) & (~is_trunc) & (after == C.PHASE_EXIT_ANCHOR)

        if same_m.any():
            sp = pos[same_m]
            c1 = branch_env.encode_combat_batch(sp)
            p_hp_a = np.rint(c1["hp_cur_flt"][:, 0].astype(np.float32) * 100.0).astype(np.int16)
            p_blk_a = np.rint(c1["player_flt"][:, 0].astype(np.float32) * 50.0).astype(np.int16)
            targ["p_hp_delta"][same_m] = p_hp_a - bef["p_hp_b"][same_m]
            targ["p_hp_valid"][same_m] = True
            targ["p_blk_delta"][same_m] = p_blk_a - bef["p_blk_b"][same_m]
            targ["p_blk_next"][same_m] = p_blk_a
            targ["p_blk_valid"][same_m] = True

            tgt_s = bef["tgt"][same_m]
            ne_a = c1["n_enemies"].astype(np.int32)
            ef_a = c1["enemy_flt"]
            e_cap = ef_a.shape[1]
            in_b = (tgt_s >= 0) & (tgt_s < ne_a) & (tgt_s < e_cap)
            safe_t = np.clip(tgt_s, 0, max(0, e_cap - 1))
            loc_r = np.arange(len(sp), dtype=np.intp)
            t_al_a = in_b & (ef_a[loc_r, safe_t, 0] > 0.5)
            t_hp_a = np.where(t_al_a, np.rint(ef_a[loc_r, safe_t, 2].astype(np.float32) * 200.0), 0).astype(np.int16)
            t_blk_a = np.where(t_al_a, np.rint(ef_a[loc_r, safe_t, 7].astype(np.float32) * 50.0), 0).astype(np.int16)

            t_val = (bef["verb"][same_m] == 2) & bef["t_alive_b"][same_m]
            targ["t_hp_delta"][same_m] = np.where(t_val, t_hp_a - bef["t_hp_b"][same_m], 0).astype(np.int16)
            targ["t_hp_next"][same_m] = np.where(t_val, t_hp_a, 0).astype(np.int16)
            targ["t_blk_delta"][same_m] = np.where(t_val, t_blk_a - bef["t_blk_b"][same_m], 0).astype(np.int16)
            targ["t_valid"][same_m] = t_val
            targ["term_y"][same_m] = np.where(t_val & (~t_al_a), 1, 0).astype(np.int8)
            targ["term_valid"][same_m] = True

        n_vic = n_vic_tgt1 = n_esc = 0
        if exit_m.any():
            ep = pos[exit_m]
            e1 = branch_env.encode_exit_batch(ep)
            vic_local = e1["res_flt"][:, 5] > 0.5
            esc_local = e1["res_flt"][:, 6] > 0.5
            exit_indices = np.flatnonzero(exit_m)
            vic_idx = exit_indices[vic_local]
            n_vic = int(len(vic_idx))
            n_esc = int(esc_local.sum())
            if n_vic > 0:
                t_val_v = (bef["verb"][vic_idx] == 2) & bef["t_alive_b"][vic_idx] & (bef["n_alive_b"][vic_idx] == 1)
                targ["t_hp_delta"][vic_idx] = np.where(t_val_v, -bef["t_hp_b"][vic_idx], 0).astype(np.int16)
                targ["t_hp_next"][vic_idx] = 0
                targ["t_blk_delta"][vic_idx] = np.where(t_val_v, -bef["t_blk_b"][vic_idx], 0).astype(np.int16)
                targ["t_valid"][vic_idx] = t_val_v
                targ["term_y"][vic_idx] = 1
                targ["term_valid"][vic_idx] = True
                n_vic_tgt1 = int(t_val_v.sum())

        if death_m.any():
            targ["p_hp_delta"][death_m] = -bef["p_hp_b"][death_m]
            targ["p_hp_valid"][death_m] = True
            targ["term_y"][death_m] = 2
            targ["term_valid"][death_m] = True

        self.alt_choice[t, src_slots] = alt_i
        self.row_ptr[t, src_slots] = np.arange(self._count, self._count + k_n, dtype=np.int64)
        self._chunks.append(targ)
        self._count += k_n

        self.stats["drawn"] += k_n
        self.stats["same_combat"] += int(same_m.sum())
        self.stats["exit_victory"] += n_vic
        self.stats["exit_victory_tgt1"] += n_vic_tgt1
        self.stats["exit_escape"] += n_esc
        self.stats["player_death"] += int(death_m.sum())
        self.stats["dropped"] += int(k_n - int(same_m.sum()) - n_vic - n_esc - int(death_m.sum()))

    def align_to_flat(self, flat_combat_t: np.ndarray, flat_combat_s: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        n = len(flat_combat_t)
        if n == 0 or self._count == 0:
            return np.full(n, -1, dtype=np.int32), _empty_targets(n)
        t_arr = flat_combat_t.astype(np.int64)
        s_arr = flat_combat_s.astype(np.int64)
        alt_act = self.alt_choice[t_arr, s_arr].copy()
        ptrs = self.row_ptr[t_arr, s_arr]
        has_alt = ptrs >= 0
        cat_chunks = {k: np.concatenate([c[k] for c in self._chunks], axis=0) for k in TARGET_KEYS}
        out = _empty_targets(n)
        if has_alt.any():
            p_valid = ptrs[has_alt]
            for k in TARGET_KEYS:
                out[k][has_alt] = cat_chunks[k][p_valid]
        return alt_act, out


def _hl_gauss_ce(
    logits: torch.Tensor,
    target: torch.Tensor,
    vmin: float,
    vmax: float,
    mask: torch.Tensor,
    sigma: float = 0.75,
) -> torch.Tensor:
    denom = mask.float().sum()
    n_bins = logits.shape[-1]
    edges = torch.linspace(vmin - 0.5, vmax + 0.5, n_bins + 1, device=logits.device, dtype=torch.float32)
    y = target.float().clamp(vmin, vmax)[:, None]
    cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - y) / (sigma * math.sqrt(2.0))))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-8)
    probs = probs / probs.sum(dim=-1, keepdim=True)
    loss = -(probs * F.log_softmax(logits.float(), dim=-1)).sum(dim=-1)
    # Zero out masked rows cleanly; divide by clamp_min(1.0) so empty mask yields exact 0.0 without NaN or sync!
    return (loss * mask.float()).sum() / denom.clamp_min(1.0)


class DistTransitionHead(nn.Module):
    """Training-only persistent distributional next-step numeric predictor over L4 + L8 action hidden states.

    Uses a private initialization RNG so creating this head never perturbs TeacherV2's RNG stream.
    """

    def __init__(self, d_model: int = 384, hidden: int = 256, sigma: float = 0.75, init_seed: int = 20261220):
        super().__init__()
        self.d_model = int(d_model)
        self.sigma = float(sigma)
        # Preserve global CPU RNG so allocating this training-only head never shifts main/rollout RNG!
        saved_rng = torch.get_rng_state()
        try:
            self.fc1 = nn.Linear(d_model * 2, hidden)
            self.h_p_hp_d = nn.Linear(hidden, 61)    # [-40..+20]
            self.h_p_blk_d = nn.Linear(hidden, 101)  # [-50..+50]
            self.h_p_blk_n = nn.Linear(hidden, 81)   # [0..80]
            self.h_t_hp_d = nn.Linear(hidden, 56)    # [-50..+5]
            self.h_t_hp_n = nn.Linear(hidden, 61)    # [0..60]
            self.h_t_blk_d = nn.Linear(hidden, 61)   # [-30..+30]
            self.h_term = nn.Linear(hidden, 3)       # 0=continues, 1=target/combat kill, 2=player death
        finally:
            torch.set_rng_state(saved_rng)

        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        for mod in (self.fc1, self.h_p_hp_d, self.h_p_blk_d, self.h_p_blk_n, self.h_t_hp_d, self.h_t_hp_n, self.h_t_blk_d, self.h_term):
            bound = 1.0 / math.sqrt(mod.in_features)
            with torch.no_grad():
                mod.weight.uniform_(-bound, bound, generator=gen)
                if mod.bias is not None:
                    mod.bias.zero_()

    def forward(self, h_l4: torch.Tensor, h_l8: torch.Tensor) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=h_l8.device.type, enabled=False):
            z = F.silu(self.fc1(torch.cat([h_l4.float(), h_l8.float()], dim=-1)))
            return {
                "p_hp_d": self.h_p_hp_d(z),
                "p_blk_d": self.h_p_blk_d(z),
                "p_blk_n": self.h_p_blk_n(z),
                "t_hp_d": self.h_t_hp_d(z),
                "t_hp_n": self.h_t_hp_n(z),
                "t_blk_d": self.h_t_blk_d(z),
                "term": self.h_term(z),
            }

    def compute_loss(self, h_l4: torch.Tensor, h_l8: torch.Tensor, t: dict[str, torch.Tensor]) -> torch.Tensor:
        with torch.amp.autocast(device_type=h_l8.device.type, enabled=False):
            p = self.forward(h_l4, h_l8)
            s = self.sigma
            l_php = _hl_gauss_ce(p["p_hp_d"], t["p_hp_delta"], -40.0, 20.0, t["p_hp_valid"], sigma=s)
            l_pbd = _hl_gauss_ce(p["p_blk_d"], t["p_blk_delta"], -50.0, 50.0, t["p_blk_valid"], sigma=s)
            l_pbn = _hl_gauss_ce(p["p_blk_n"], t["p_blk_next"], 0.0, 80.0, t["p_blk_valid"], sigma=s)
            l_thd = _hl_gauss_ce(p["t_hp_d"], t["t_hp_delta"], -50.0, 5.0, t["t_valid"], sigma=s)
            l_thn = _hl_gauss_ce(p["t_hp_n"], t["t_hp_next"], 0.0, 60.0, t["t_valid"], sigma=s)
            l_tbd = _hl_gauss_ce(p["t_blk_d"], t["t_blk_delta"], -30.0, 30.0, t["t_valid"], sigma=s)

            tm = t["term_valid"].float()
            ce_term = F.cross_entropy(p["term"].float(), t["term_y"].long().clamp(0, 2), reduction="none")
            l_term = (ce_term * tm).sum() / tm.sum().clamp_min(1.0)
            return l_php + l_pbd + 0.5 * l_pbn + 1.5 * l_thd + 1.5 * l_thn + 0.5 * l_tbd + 1.0 * l_term


def gather_combat_actions(hidden: torch.Tensor, act_idx: torch.Tensor) -> torch.Tensor:
    """Gather [B, D] action vectors from [B, K, D] at indices act_idx (clamped safely for -1)."""
    safe_idx = act_idx.long().clamp(0, max(0, hidden.shape[1] - 1))
    return hidden.gather(1, safe_idx[:, None, None].expand(-1, 1, hidden.shape[-1])).squeeze(1)


def slice_targets_to_device(
    targets: dict[str, np.ndarray],
    idx: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Slice integer/bool numpy transition target dict at idx and move to device."""
    return {
        k: torch.from_numpy(np.ascontiguousarray(targets[k][idx])).to(device=device, non_blocking=True)
        for k in TARGET_KEYS
    }
