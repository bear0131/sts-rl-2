"""Detached next-step consequence predictor + zero-init Actor/Critic residual (Experiment D2).

Strictly zero-search and zero-preview compliant:
- Uses ONLY public visible combat observations (`obs_t`, identical visibility contract to TeacherV2)
  plus detached L5/L8 transformer action hidden states.
- `DetachedConseqPredictor.compute_loss()` structurally detaches `(h_l4, h_l8)` so the auxiliary
  numeric transition loss sends EXACT ZERO gradient into the shared TeacherV2 trunk (preventing
  Act-4 capacity crowding and EMA basis rotation observed in Phase C / D1).
- `DetachedConseqPredictor.summarize_detached()` runs inside `torch.no_grad()` and outputs a compact
  24-dim bounded summary of the learned neural next-step distributions (masking target-specific
  summaries when `legal_verb != 2` where target heads are not supervised).
- `ConseqActorCriticResidual` consumes `(h8_act, summary)` with exact zero-initialized output layers
  so step-0 behavior is bit-identical to the resumed checkpoint, and supports `mask_summary=True`
  for a matched-parameter causal control (`D2_MASKED`).
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dist_transition import _hl_gauss_ce

PUB_VERB_CLASSES: int = 8
PUB_ACT_FLT_DIM: int = 6
PUB_HP_CUR_DIM: int = 3
PUB_PLAYER_FLT_DIM: int = 228
PUB_HAND_FLT_DIM: int = 22
PUB_ENEMY_FLT_DIM: int = 63
PUB_RAW_DIM: int = (
    PUB_VERB_CLASSES
    + PUB_ACT_FLT_DIM
    + PUB_HP_CUR_DIM
    + PUB_PLAYER_FLT_DIM
    + PUB_HAND_FLT_DIM
    + PUB_ENEMY_FLT_DIM
)  # 330

CONSEQ_SUMMARY_DIM: int = 24


def extract_public_action_raw_features_torch(
    obs_t: dict[str, torch.Tensor],
    a_valid: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized pure-GPU extraction of 330-dim strictly public per-action features `[B, K, 330]`.

    Inputs come exclusively from the same public `obs_t` dictionary already passed to `TeacherV2`:
      - `legal_verb` (one-hot, 8)
      - `legal_act_flt` (6)
      - `hp_cur_flt` (3, broadcast over K)
      - `player_flt` (228, broadcast over K)
      - `hand_flt` gathered by `legal_src` when `verb in {1, 2}` (22, else 0)
      - `enemy_flt` gathered by `legal_tgt` when `verb in {2, 4}` (63, else 0)
    """
    lv = obs_t["legal_verb"].long()  # [B, K]
    B, K = lv.shape
    device = lv.device
    if K == 0:
        return torch.zeros((B, 0, PUB_RAW_DIM), device=device, dtype=torch.float32)

    if a_valid is None:
        n_leg = obs_t["n_legal"].long().unsqueeze(-1)
        a_valid = torch.arange(K, device=device).unsqueeze(0) < n_leg
    valid_f = a_valid.to(torch.float32).unsqueeze(-1)  # [B, K, 1]

    verb_clamped = lv.clamp(0, PUB_VERB_CLASSES - 1)
    verb_oh = F.one_hot(verb_clamped, num_classes=PUB_VERB_CLASSES).to(torch.float32)
    verb_oh = verb_oh * (lv >= 0).to(torch.float32).unsqueeze(-1)

    act_flt = obs_t["legal_act_flt"].to(torch.float32)
    if act_flt.shape[-1] != PUB_ACT_FLT_DIM:
        raise ValueError(f"Expected legal_act_flt dim {PUB_ACT_FLT_DIM}, got {act_flt.shape[-1]}")

    hp_cur = obs_t["hp_cur_flt"].to(torch.float32)
    if hp_cur.shape[-1] != PUB_HP_CUR_DIM:
        raise ValueError(f"Expected hp_cur_flt dim {PUB_HP_CUR_DIM}, got {hp_cur.shape[-1]}")
    hp_exp = hp_cur.unsqueeze(1).expand(B, K, PUB_HP_CUR_DIM)

    p_flt = obs_t["player_flt"].to(torch.float32)
    if p_flt.shape[-1] != PUB_PLAYER_FLT_DIM:
        raise ValueError(f"Expected player_flt dim {PUB_PLAYER_FLT_DIM}, got {p_flt.shape[-1]}")
    p_exp = p_flt.unsqueeze(1).expand(B, K, PUB_PLAYER_FLT_DIM)

    # Hand card floats gathered for PLAY_UNTARGETED (1) and PLAY_TARGETED (2)
    hand_flt = obs_t["hand_flt"].to(torch.float32)  # [B, H, 22]
    if hand_flt.shape[-1] != PUB_HAND_FLT_DIM:
        raise ValueError(f"Expected hand_flt dim {PUB_HAND_FLT_DIM}, got {hand_flt.shape[-1]}")
    H = hand_flt.shape[1]
    lsrc = obs_t["legal_src"].long()  # [B, K]
    is_hand = ((lv == 1) | (lv == 2)) & (lsrc >= 0) & (lsrc < H)
    if H > 0:
        safe_src = lsrc.clamp(0, H - 1).unsqueeze(-1).expand(B, K, PUB_HAND_FLT_DIM)
        h_gath = hand_flt.gather(1, safe_src) * is_hand.to(torch.float32).unsqueeze(-1)
    else:
        h_gath = torch.zeros((B, K, PUB_HAND_FLT_DIM), device=device, dtype=torch.float32)

    # Target enemy floats gathered for PLAY_TARGETED (2) and POTION_TARGETED (4)
    enemy_flt = obs_t["enemy_flt"].to(torch.float32)  # [B, E, 63]
    if enemy_flt.shape[-1] != PUB_ENEMY_FLT_DIM:
        raise ValueError(f"Expected enemy_flt dim {PUB_ENEMY_FLT_DIM}, got {enemy_flt.shape[-1]}")
    E = enemy_flt.shape[1]
    ltgt = obs_t["legal_tgt"].long()  # [B, K]
    n_en = obs_t["n_enemies"].long().unsqueeze(-1)
    is_tgt = ((lv == 2) | (lv == 4)) & (ltgt >= 0) & (ltgt < n_en) & (ltgt < E)
    if E > 0:
        safe_tgt = ltgt.clamp(0, E - 1).unsqueeze(-1).expand(B, K, PUB_ENEMY_FLT_DIM)
        e_gath = enemy_flt.gather(1, safe_tgt) * is_tgt.to(torch.float32).unsqueeze(-1)
    else:
        e_gath = torch.zeros((B, K, PUB_ENEMY_FLT_DIM), device=device, dtype=torch.float32)

    feats = torch.cat([verb_oh, act_flt, hp_exp, p_exp, h_gath, e_gath], dim=-1)
    return feats * valid_f


class DetachedConseqPredictor(nn.Module):
    """Detached distributional next-step numeric predictor over `(h_l4, h_l8, pub_raw)`.

    Structurally detaches `(h_l4, h_l8)` inside `compute_loss` and runs `summarize_detached` under
    `torch.no_grad()`, ensuring 0.00% auxiliary gradient into TeacherV2 and 0.00% PPO gradient into
    the predictor weights.
    """

    def __init__(
        self,
        d_model: int = 384,
        raw_dim: int = PUB_RAW_DIM,
        hidden: int = 512,
        depth: int = 2,
        sigma: float = 0.75,
        init_seed: int = 20261221,
    ):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.d_model = int(d_model)
        self.raw_dim = int(raw_dim)
        self.hidden = int(hidden)
        self.depth = int(depth)
        self.sigma = float(sigma)

        in_dim = self.d_model * 2 + self.raw_dim
        saved_rng = torch.get_rng_state()
        try:
            self.raw_norm = nn.LayerNorm(self.raw_dim)
            layers: list[nn.Module] = []
            cur = in_dim
            for _ in range(self.depth):
                layers.append(nn.Linear(cur, self.hidden))
                layers.append(nn.LayerNorm(self.hidden))
                layers.append(nn.SiLU())
                cur = self.hidden
            self.trunk = nn.Sequential(*layers)

            self.h_p_hp_d = nn.Linear(self.hidden, 61)    # [-40..+20]
            self.h_p_blk_d = nn.Linear(self.hidden, 101)  # [-50..+50]
            self.h_p_blk_n = nn.Linear(self.hidden, 81)   # [0..80]
            self.h_t_hp_d = nn.Linear(self.hidden, 56)    # [-50..+5]
            self.h_t_hp_n = nn.Linear(self.hidden, 61)    # [0..60]
            self.h_t_blk_d = nn.Linear(self.hidden, 61)   # [-30..+30]
            self.h_term = nn.Linear(self.hidden, 3)       # 0=cont, 1=kill/win, 2=player death
        finally:
            torch.set_rng_state(saved_rng)

        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        with torch.no_grad():
            for mod in self.modules():
                if isinstance(mod, nn.Linear):
                    bound = 1.0 / math.sqrt(mod.in_features)
                    mod.weight.uniform_(-bound, bound, generator=gen)
                    if mod.bias is not None:
                        mod.bias.zero_()

        self.register_buffer("_grid_p_hp_d", torch.arange(-40, 21, dtype=torch.float32), persistent=False)
        self.register_buffer("_grid_p_blk_d", torch.arange(-50, 51, dtype=torch.float32), persistent=False)
        self.register_buffer("_grid_p_blk_n", torch.arange(0, 81, dtype=torch.float32), persistent=False)
        self.register_buffer("_grid_t_hp_d", torch.arange(-50, 6, dtype=torch.float32), persistent=False)
        self.register_buffer("_grid_t_hp_n", torch.arange(0, 61, dtype=torch.float32), persistent=False)
        self.register_buffer("_grid_t_blk_d", torch.arange(-30, 31, dtype=torch.float32), persistent=False)

    def forward(
        self,
        h_l4: torch.Tensor,
        h_l8: torch.Tensor,
        pub_raw: torch.Tensor,
        *,
        use_bf16: bool = False,
    ) -> dict[str, torch.Tensor]:
        # Always detach trunk states so predictor forward can never backprop into TeacherV2.
        h4_d = h_l4.detach()
        h8_d = h_l8.detach()
        raw_d = pub_raw.detach().float()
        amp_on = bool(use_bf16 and h8_d.is_cuda)
        with torch.amp.autocast(device_type=h8_d.device.type, dtype=torch.bfloat16, enabled=amp_on):
            r_norm = self.raw_norm(raw_d)
            x = torch.cat([h4_d.float(), h8_d.float(), r_norm], dim=-1)
            z = self.trunk(x)
        with torch.amp.autocast(device_type=h8_d.device.type, enabled=False):
            zf = z.float()
            return {
                "p_hp_d": self.h_p_hp_d(zf),
                "p_blk_d": self.h_p_blk_d(zf),
                "p_blk_n": self.h_p_blk_n(zf),
                "t_hp_d": self.h_t_hp_d(zf),
                "t_hp_n": self.h_t_hp_n(zf),
                "t_blk_d": self.h_t_blk_d(zf),
                "term": self.h_term(zf),
            }

    def compute_loss(
        self,
        h_l4: torch.Tensor,
        h_l8: torch.Tensor,
        pub_raw: torch.Tensor,
        targets: dict[str, torch.Tensor],
        *,
        use_bf16: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute detached next-step HL-Gauss + terminal CE loss on flat `[N, ...]` rows."""
        logits = self.forward(h_l4, h_l8, pub_raw, use_bf16=use_bf16)
        with torch.amp.autocast(device_type=h_l8.device.type, enabled=False):
            p_hp_m = targets["p_hp_valid"].bool()
            p_blk_m = targets["p_blk_valid"].bool()
            t_m = targets["t_valid"].bool()
            term_m = targets["term_valid"].bool()

            l_p_hp = _hl_gauss_ce(logits["p_hp_d"], targets["p_hp_delta"], -40.0, 20.0, p_hp_m, self.sigma)
            l_p_blkd = _hl_gauss_ce(logits["p_blk_d"], targets["p_blk_delta"], -50.0, 50.0, p_blk_m, self.sigma)
            l_p_blkn = _hl_gauss_ce(logits["p_blk_n"], targets["p_blk_next"], 0.0, 80.0, p_blk_m, self.sigma)
            l_t_hpd = _hl_gauss_ce(logits["t_hp_d"], targets["t_hp_delta"], -50.0, 5.0, t_m, self.sigma)
            l_t_hpn = _hl_gauss_ce(logits["t_hp_n"], targets["t_hp_next"], 0.0, 60.0, t_m, self.sigma)
            l_t_blkd = _hl_gauss_ce(logits["t_blk_d"], targets["t_blk_delta"], -30.0, 30.0, t_m, self.sigma)

            term_y = targets["term_y"].long().clamp(0, 2)
            term_ce = F.cross_entropy(logits["term"].float(), term_y, reduction="none")
            l_term = (term_ce * term_m.float()).sum() / term_m.float().sum().clamp_min(1.0)

            total = l_p_hp + 0.5 * (l_p_blkd + l_p_blkn) + l_t_hpd + l_t_hpn + 0.5 * l_t_blkd + l_term
            parts = {
                "total": total.detach(),
                "p_hp_d": l_p_hp.detach(),
                "p_blk_d": l_p_blkd.detach(),
                "p_blk_n": l_p_blkn.detach(),
                "t_hp_d": l_t_hpd.detach(),
                "t_hp_n": l_t_hpn.detach(),
                "t_blk_d": l_t_blkd.detach(),
                "term": l_term.detach(),
            }
            return total, parts

    @torch.no_grad()
    def summarize_detached(
        self,
        h_l4: torch.Tensor,
        h_l8: torch.Tensor,
        pub_raw: torch.Tensor,
        legal_verb: torch.Tensor,
        a_valid: torch.Tensor,
        *,
        use_bf16: bool = True,
    ) -> torch.Tensor:
        """Compute bounded 24-dim learned forecast summary `[B, K, 24]` under `torch.no_grad()`.

        Target-specific summaries (indices 9..20) are cleanly masked to 0 when `legal_verb != 2`
        (non-targeted actions where target HP/block heads are not supervised).
        Invalid padding slots (`~a_valid`) are guaranteed exact 0.0.
        """
        B, K = a_valid.shape
        device = a_valid.device
        if K == 0:
            return torch.zeros((B, 0, CONSEQ_SUMMARY_DIM), device=device, dtype=torch.float32)

        logits = self.forward(h_l4, h_l8, pub_raw, use_bf16=use_bf16)

        def _probs_and_ent(lg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            log_p = F.log_softmax(lg.float(), dim=-1)
            p = log_p.exp()
            ent = -(p * log_p).sum(dim=-1) / math.log(lg.shape[-1])
            return p, ent

        p_p_hp, ent_p_hp = _probs_and_ent(logits["p_hp_d"])          # [-40..+20], idx 40 is 0, idx <=30 is <=-10
        p_p_blkd = F.softmax(logits["p_blk_d"].float(), dim=-1)      # [-50..+50], idx 50 is 0
        p_p_blkn, ent_p_blkn = _probs_and_ent(logits["p_blk_n"])     # [0..80]
        p_t_hpd, ent_t_hpd = _probs_and_ent(logits["t_hp_d"])        # [-50..+5], idx 50 is 0, idx <=35 is <=-15
        p_t_hpn, ent_t_hpn = _probs_and_ent(logits["t_hp_n"])        # [0..60]
        p_t_blkd = F.softmax(logits["t_blk_d"].float(), dim=-1)      # [-30..+30]
        p_term = F.softmax(logits["term"].float(), dim=-1)           # [3]

        e_p_hp = (p_p_hp * self._grid_p_hp_d).sum(dim=-1) / 20.0
        pr_p_dmg = p_p_hp[..., :40].sum(dim=-1)
        pr_p_heavy = p_p_hp[..., :31].sum(dim=-1)

        e_p_blkd = (p_p_blkd * self._grid_p_blk_d).sum(dim=-1) / 25.0
        pr_p_blkgain = p_p_blkd[..., 51:].sum(dim=-1)

        e_p_blkn = (p_p_blkn * self._grid_p_blk_n).sum(dim=-1) / 40.0
        pr_p_blk0 = p_p_blkn[..., 0]

        tgt_m = (legal_verb == 2).to(torch.float32)

        e_t_hpd = ((p_t_hpd * self._grid_t_hp_d).sum(dim=-1) / 25.0) * tgt_m
        pr_t_dmg = p_t_hpd[..., :50].sum(dim=-1) * tgt_m
        pr_t_heavy = p_t_hpd[..., :36].sum(dim=-1) * tgt_m
        ent_t_hpd_m = ent_t_hpd * tgt_m

        e_t_hpn = ((p_t_hpn * self._grid_t_hp_n).sum(dim=-1) / 30.0) * tgt_m
        pr_t_hp0 = p_t_hpn[..., 0] * tgt_m
        pr_t_hp_le1 = p_t_hpn[..., :2].sum(dim=-1) * tgt_m
        pr_t_hp_le3 = p_t_hpn[..., :4].sum(dim=-1) * tgt_m
        pr_t_hp_le6 = p_t_hpn[..., :7].sum(dim=-1) * tgt_m
        pr_t_hp_le12 = p_t_hpn[..., :13].sum(dim=-1) * tgt_m
        ent_t_hpn_m = ent_t_hpn * tgt_m

        e_t_blkd = ((p_t_blkd * self._grid_t_blk_d).sum(dim=-1) / 15.0) * tgt_m

        summary = torch.stack(
            [
                e_p_hp,
                pr_p_dmg,
                pr_p_heavy,
                ent_p_hp,
                e_p_blkd,
                pr_p_blkgain,
                e_p_blkn,
                pr_p_blk0,
                ent_p_blkn,
                e_t_hpd,
                pr_t_dmg,
                pr_t_heavy,
                ent_t_hpd_m,
                e_t_hpn,
                pr_t_hp0,
                pr_t_hp_le1,
                pr_t_hp_le3,
                pr_t_hp_le6,
                pr_t_hp_le12,
                ent_t_hpn_m,
                e_t_blkd,
                p_term[..., 0],
                p_term[..., 1],
                p_term[..., 2],
            ],
            dim=-1,
        )
        return summary * a_valid.to(torch.float32).unsqueeze(-1)


class ConseqActorCriticResidual(nn.Module):
    """Zero-initialized context-dependent Actor and Critic residuals consuming `(h8_act, summary)`.

    At initialization (step 0):
      - `actor_out`, `actor_summary_skip`, and `critic_out` weights & biases are EXACT ZERO,
        so `actor_delta == 0` and `critic_delta == 0` identically (bit-exact resume parity).
    Matched control (`mask_summary=True`):
      - Zeros `summary` before entering both the MLP and direct skip, keeping identical parameters,
        optimizer, and `h8_act` residual capacity to causally isolate the forecast summary.
    """

    def __init__(
        self,
        d_model: int = 384,
        summary_dim: int = CONSEQ_SUMMARY_DIM,
        hidden: int = 128,
        n_v_bins: int = 128,
        init_seed: int = 20261222,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.summary_dim = int(summary_dim)
        self.hidden = int(hidden)
        self.n_v_bins = int(n_v_bins)

        saved_rng = torch.get_rng_state()
        try:
            self.summary_norm = nn.LayerNorm(self.summary_dim)

            # Actor residual pathway
            self.a_h_proj = nn.Linear(self.d_model, self.hidden)
            self.a_s_proj = nn.Linear(self.summary_dim, self.hidden, bias=False)
            self.a_fc2 = nn.Linear(self.hidden, self.hidden)
            self.a_out = nn.Linear(self.hidden, 1)
            self.a_s_skip = nn.Linear(self.summary_dim, 1, bias=False)

            # Critic residual pathway (masked mean + max pool across legal actions)
            self.c_h_proj = nn.Linear(self.d_model, self.hidden)
            self.c_s_proj = nn.Linear(self.summary_dim, self.hidden, bias=False)
            self.c_out = nn.Linear(self.hidden * 2, self.n_v_bins)
        finally:
            torch.set_rng_state(saved_rng)

        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        with torch.no_grad():
            for mod in (self.a_h_proj, self.a_s_proj, self.a_fc2, self.c_h_proj, self.c_s_proj):
                bound = 1.0 / math.sqrt(mod.in_features)
                mod.weight.uniform_(-bound, bound, generator=gen)
                if mod.bias is not None:
                    mod.bias.zero_()
            # Exact zero-initialization for all output projections
            for out_mod in (self.a_out, self.a_s_skip, self.c_out):
                out_mod.weight.zero_()
                if out_mod.bias is not None:
                    out_mod.bias.zero_()

    def forward(
        self,
        h8_act: torch.Tensor,
        summary: torch.Tensor,
        a_valid: torch.Tensor,
        *,
        mask_summary: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(actor_delta [B, K], critic_delta [B, n_v_bins])` in float32."""
        B, K = a_valid.shape
        device = h8_act.device
        if K == 0:
            return (
                torch.zeros((B, 0), device=device, dtype=torch.float32),
                torch.zeros((B, self.n_v_bins), device=device, dtype=torch.float32),
            )

        with torch.amp.autocast(device_type=device.type, enabled=False):
            h8_f = h8_act.float()
            valid_f = a_valid.to(torch.float32)  # [B, K]
            valid_f3 = valid_f.unsqueeze(-1)     # [B, K, 1]

            if mask_summary:
                s_in = torch.zeros_like(summary, dtype=torch.float32)
            else:
                # LayerNorm only on valid actions, zeroing invalid slots cleanly
                s_in = self.summary_norm(summary.float()) * valid_f3

            # Actor residual
            za = F.silu(self.a_h_proj(h8_f) + self.a_s_proj(s_in))
            za = F.silu(self.a_fc2(za))
            a_delta = (self.a_out(za) + self.a_s_skip(s_in)).squeeze(-1) * valid_f

            # Critic residual: masked mean-pool + masked max-pool over legal actions
            zc = F.silu(self.c_h_proj(h8_f) + self.c_s_proj(s_in)) * valid_f3
            denom = valid_f.sum(dim=1, keepdim=True).clamp_min(1.0)
            z_mean = zc.sum(dim=1) / denom
            has_any = a_valid.any(dim=1)  # [B]
            z_max = zc.masked_fill(~a_valid.unsqueeze(-1), -1e4).max(dim=1).values
            z_max = z_max * has_any.to(torch.float32).unsqueeze(-1)
            c_delta = self.c_out(torch.cat([z_mean, z_max], dim=-1)) * has_any.to(torch.float32).unsqueeze(-1)
            return a_delta, c_delta


def apply_conseq_residual_to_combat_out(
    teacher: Any,
    predictor: DetachedConseqPredictor,
    ac_res: ConseqActorCriticResidual,
    out: dict[str, torch.Tensor],
    obs_t: dict[str, torch.Tensor],
    *,
    mask_summary: bool = False,
    use_bf16: bool = True,
    return_pub_raw: bool = False,
) -> dict[str, torch.Tensor]:
    """Single canonical application path shared by rollout, PPO training, bootstrap, and eval.

    Updates `out["prior_logits"]`, `out["value_logits"]`, and (when present) `out["value"]`,
    `out["value_probs"]`, `out["value_std"]`. Returns diagnostic detached scalars in a small dict.
    """
    a_valid = out["legal_mask"]
    h_l4 = out["transition_hidden"]
    h_l8 = out["action_hidden"]

    with torch.no_grad():
        pub_raw = extract_public_action_raw_features_torch(obs_t, a_valid=a_valid)
        summary = predictor.summarize_detached(
            h_l4, h_l8, pub_raw, obs_t["legal_verb"], a_valid, use_bf16=use_bf16
        )

    a_delta, c_delta = ac_res(h_l8, summary, a_valid, mask_summary=mask_summary)

    # Preserve exact -1e9 mask on illegal actions while adding residual cleanly in fp32
    new_prior = (out["prior_logits"].float() + a_delta).masked_fill(~a_valid, -1e9)
    new_v_logits = out["value_logits"].float() + c_delta

    out["prior_logits"] = new_prior
    out["value_logits"] = new_v_logits
    if "value" in out:
        v_pred, v_std, v_probs = teacher.value_head.expectation_std_and_probs(new_v_logits)
        out["value"] = v_pred
        out["value_probs"] = v_probs
        out["value_std"] = v_std

    with torch.no_grad():
        v_cnt = a_valid.float().sum().clamp_min(1.0)
        a_mean_sq = ((a_delta.detach() ** 2) * a_valid.float()).sum() / v_cnt
        a_max = (a_delta.detach().abs() * a_valid.float()).amax() if a_delta.numel() > 0 else a_delta.new_zeros(())
        c_rms = (c_delta.detach() ** 2).mean().sqrt() if c_delta.numel() > 0 else c_delta.new_zeros(())
    info: dict[str, torch.Tensor] = {
        "actor_delta_rms": a_mean_sq.sqrt(),
        "actor_delta_absmax": a_max,
        "critic_delta_rms": c_rms,
    }
    if return_pub_raw:
        info["pub_raw"] = pub_raw
    return info
