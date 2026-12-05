"""Upgraded Whole-Game TeacherV2 + Fast Static-KV Dual-Head SearchNetV2."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

import sts_v2_native as C
from .config import ModelConfig
from .hl_gauss import HLGaussHead
from .prefix_attn import indexed_prefix_sdpa


@dataclass
class PrefixCache:
    """Cached per-layer Static Prefix (S) K/V + final hidden states + validity mask."""
    s_hidden: torch.Tensor              # [B, S, d_model]
    k_layers: list[torch.Tensor]        # list of [B, H, S, hd]
    v_layers: list[torch.Tensor]        # list of [B, H, S, hd]
    s_valid: torch.Tensor               # [B, S] bool

    def gather(self, indices: torch.Tensor) -> "PrefixCache":
        return PrefixCache(
            s_hidden=self.s_hidden.index_select(0, indices),
            k_layers=[k.index_select(0, indices) for k in self.k_layers],
            v_layers=[v.index_select(0, indices) for v in self.v_layers],
            s_valid=self.s_valid.index_select(0, indices),
        )


@dataclass
class StudentPrefixCache:
    """Cached per-layer projected Static Prefix K/V for fast SearchNetV2."""
    k_layers: list[torch.Tensor]        # list of [B, Hs, S, hds]
    v_layers: list[torch.Tensor]        # list of [B, Hs, S, hds]
    s_valid: torch.Tensor               # [B, S] bool

    def gather(self, indices: torch.Tensor) -> "StudentPrefixCache":
        return StudentPrefixCache(
            k_layers=[k.index_select(0, indices) for k in self.k_layers],
            v_layers=[v.index_select(0, indices) for v in self.v_layers],
            s_valid=self.s_valid.index_select(0, indices),
        )


@dataclass
class IndexedStudentPrefix:
    """Zero-copy view into RoomPrefixBank.s_kv for Triton Indexed-Prefix FlashAttention."""
    kv_bank: torch.Tensor               # [N_bank, 2*Ls, Hs, S_cap, hds]
    s_valid_bank: torch.Tensor          # [N_bank, S_cap] bool
    slot_idx: torch.Tensor              # [B] int32
    slot_s_len: torch.Tensor            # [N_bank] int32


class FastRMSNorm(nn.Module):
    """BF16-autocast-friendly RMSNorm that matches weight dtype to input so PyTorch
    always dispatches to the fused CUDA RMSNorm kernel without fallback warnings.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.normalized_shape = (int(dim),)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, self.normalized_shape, self.weight.to(dtype=x.dtype), self.eps).to(dtype=x.dtype)


class FloatHighwayAdapter(nn.Module):
    """Zero-initialized norm-matched residual highway for float features buried beside
    high-norm N(0,1) entity embeddings (Alpha Factor: Token Signal Attenuation Fix).

    - Output projection is zero-initialized -> EXACT 0.0 delta at step 0 when warm-resuming
      legacy checkpoints (100% bit-for-bit identical forward pass!).
    - Applies FastRMSNorm to optional entity embeddings and hidden activations so sparse or
      small-amplitude floats (deck upgrade/bottle flags, enemy HP/intent/powers, hand
      cost/damage/block/upgraded, relic counters, shop prices) flow into the ~22-norm token
      stream at matched scale (`out_scale`) with learned per-entity interaction.
    """

    def __init__(
        self,
        flt_dim: int,
        d_model: int,
        hidden: int = 128,
        ent_dim: int = 0,
        out_scale: float = 10.0,
    ):
        super().__init__()
        self.ent_dim = ent_dim
        self.out_scale = float(out_scale)
        self.flt_in = nn.Linear(flt_dim, hidden)
        if ent_dim > 0:
            self.ent_norm = FastRMSNorm(ent_dim)
            self.ent_proj = nn.Linear(ent_dim, hidden)
        self.hid_norm = FastRMSNorm(hidden)
        self.out = nn.Linear(hidden, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, flt: torch.Tensor, ent: torch.Tensor | None = None) -> torch.Tensor:
        h = self.flt_in(flt)
        if self.ent_dim > 0 and ent is not None:
            e_gate = F.silu(self.ent_proj(self.ent_norm(ent)))
            h = h + 0.5 * (h * e_gate)
        h = F.silu(self.hid_norm(h))
        return self.out(h) * self.out_scale


class ModernBlock(nn.Module):
    """Pre-RMSNorm Transformer block with QK-Norm, SwiGLU FFN, and Prefix KV caching."""

    def __init__(self, d_model: int, n_heads: int, ffn_dim: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = FastRMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.q_norm = FastRMSNorm(self.head_dim)
        self.k_norm = FastRMSNorm(self.head_dim)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = FastRMSNorm(d_model)
        self.w13 = nn.Linear(d_model, 2 * ffn_dim, bias=False)
        self.w2 = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
        indexed_prefix: tuple[
            torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
        ] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(k.view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        k_out, v_out = k, v
        if indexed_prefix is not None:
            pk_b, pv_b, pval_b, slot_idx, slot_s_len, dyn_valid, row_q_len = indexed_prefix
            y = indexed_prefix_sdpa(
                q, k, v, pk_b, pv_b, pval_b, slot_idx, slot_s_len, dyn_valid, row_q_len
            )
        else:
            if prefix_kv is not None:
                pk, pv = prefix_kv
                k = torch.cat([pk.to(dtype=k.dtype), k], dim=2)
                v = torch.cat([pv.to(dtype=v.dtype), v], dim=2)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(y.transpose(1, 2).contiguous().view(B, T, D))

        u, g = self.w13(self.norm2(x)).chunk(2, dim=-1)
        x = x + self.w2(F.silu(u) * g)
        if return_kv:
            return x, k_out, v_out
        return x


class MapDAGEncoderV2(nn.Module):
    """Fast BF16-friendly bidirectional DAG encoder over the 15x7 Slay the Spire map.

    Propagates downstream room/burning-elite summaries upward (row 14 -> 0) and
    upstream path context downward (row 0 -> 14) along actual map edges.
    """

    def __init__(self, room_emb: nn.Embedding, d_model: int, d_hidden: int | None = None, clean_arch_init: bool = False):
        super().__init__()
        self.room_emb = room_emb
        dh = d_hidden or max(64, d_model // 2)
        self.dh = dh
        # Non-edge features: x,y,cur,choice,reach (5) + burning, 4 buffs (5) = 10
        node_first: nn.Module = (
            SplitTokenProj(room_emb.embedding_dim, 10, dh)
            if clean_arch_init
            else nn.Linear(room_emb.embedding_dim + 10, dh)
        )
        self.node_in = nn.Sequential(
            node_first,
            FastRMSNorm(dh),
            nn.SiLU(),
            nn.Linear(dh, dh),
        )
        self.up_msg = nn.Linear(dh, dh, bias=False)
        self.up_upd = nn.Linear(dh * 2, dh)
        self.up_norm = FastRMSNorm(dh)

        self.dn_msg = nn.Linear(dh, dh, bias=False)
        self.dn_upd = nn.Linear(dh * 2, dh)
        self.dn_norm = FastRMSNorm(dh)

        self.out_proj = nn.Sequential(
            nn.Linear(dh * 3, d_model),
            FastRMSNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, map_room: torch.Tensor, map_flt: torch.Tensor) -> torch.Tensor:
        # map_room: [B, 105], map_flt: [B, 105, 17]
        B = map_room.shape[0]
        r_emb = self.room_emb(map_room.long().clamp(0, C.ROOM_VOCAB - 1))
        node_scalars = torch.cat([map_flt[..., :5], map_flt[..., 12:17]], dim=-1)
        active = (map_room > 0).to(map_flt.dtype).unsqueeze(-1)  # [B, 105, 1]
        base = (self.node_in(torch.cat([r_emb, node_scalars], dim=-1)) * active).view(B, 15, 7, self.dh)
        edges = map_flt[..., 5:12].view(B, 15, 7, 7).to(base.dtype)
        active_grid = active.view(B, 15, 7, 1).to(base.dtype)

        # Reverse topological pass: row 14 -> 0
        fut_rows: list[torch.Tensor] = [base[:, 14]]
        for row in range(13, -1, -1):
            deg = edges[:, row].sum(dim=-1, keepdim=True).clamp_min(1.0)
            child = torch.bmm(edges[:, row], fut_rows[-1]) / deg
            h = self.up_norm(F.silu(self.up_upd(torch.cat([base[:, row], self.up_msg(child)], dim=-1))))
            fut_rows.append((base[:, row] + h) * active_grid[:, row])
        fut_rows.reverse()
        future = torch.stack(fut_rows, dim=1)

        # Forward reachability pass: row 0 -> 14
        dn_rows: list[torch.Tensor] = [base[:, 0]]
        for row in range(14):
            e_t = edges[:, row].transpose(1, 2)
            deg_in = e_t.sum(dim=-1, keepdim=True).clamp_min(1.0)
            parent = torch.bmm(e_t, dn_rows[-1]) / deg_in
            h = self.dn_norm(F.silu(self.dn_upd(torch.cat([base[:, row + 1], self.dn_msg(parent)], dim=-1))))
            dn_rows.append((base[:, row + 1] + h) * active_grid[:, row + 1])
        down = torch.stack(dn_rows, dim=1)

        merged = torch.cat([base, future, down], dim=-1).view(B, 105, self.dh * 3)
        return self.out_proj(merged) * active.to(merged.dtype)


def _pack_active_tokens(
    tokens: torch.Tensor,
    valid: torch.Tensor,
    max_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack valid tokens to the front of each batch row up to max valid count in batch."""
    B, T, D = tokens.shape
    if max_len is None:
        counts = valid.sum(dim=1)
        max_len = max(1, int(counts.max().item()))
    else:
        max_len = max(1, min(T, int(max_len)))
    if max_len >= T:
        return tokens, valid
    # Stable sort puts True before False while preserving original order
    order = torch.argsort(valid.to(torch.int8), dim=1, descending=True, stable=True)[:, :max_len]
    packed = tokens.gather(1, order.unsqueeze(-1).expand(B, max_len, D))
    packed_valid = valid.gather(1, order)
    return packed, packed_valid


def _idx_valid(counts: torch.Tensor, max_len: int) -> torch.Tensor:
    ar = torch.arange(max_len, device=counts.device).unsqueeze(0)
    return ar < counts.unsqueeze(1)


class SplitTokenProj(nn.Module):
    """Drop-in replacement for nn.Linear(d_emb + d_flt, d_out) with matched-scale zero-bias
    discrete-embedding and continuous/boolean-float branches (plus optional explicit is_upgraded).
    """

    def __init__(
        self,
        d_emb: int,
        d_flt: int,
        d_out: int,
        *,
        upg_idx: int | None = None,
        flt_target_std: float = 0.06,
    ):
        super().__init__()
        self.d_emb = d_emb
        self.d_flt = d_flt
        self.upg_idx = upg_idx
        self.emb_proj = nn.Linear(d_emb, d_out, bias=False)
        d_flt_eff = d_flt + (1 if upg_idx is not None else 0)
        self.flt_proj = nn.Linear(d_flt_eff, d_out, bias=False)
        nn.init.normal_(self.emb_proj.weight, mean=0.0, std=1.0 / math.sqrt(max(1, d_emb)))
        nn.init.normal_(self.flt_proj.weight, mean=0.0, std=flt_target_std / math.sqrt(max(1, d_flt_eff)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb, flt = x.split([self.d_emb, self.d_flt], dim=-1)
        if self.upg_idx is not None:
            is_upg = (flt[..., self.upg_idx : self.upg_idx + 1] > 0.01).to(flt.dtype)
            flt = torch.cat([flt, is_upg], dim=-1)
        return self.emb_proj(emb) + self.flt_proj(flt)


def _apply_clean_embed_and_proj_init(
    module: nn.Module,
    pure_emb_projs: tuple[nn.Linear, ...],
    pure_flt_projs: tuple[nn.Linear, ...],
    *,
    embed_std: float = 0.02,
    flt_target_std: float = 0.06,
) -> None:
    """Apply V2-ARCH-INIT small-variance embeddings and zero-bias matched-scale projections."""
    for mod in module.modules():
        if isinstance(mod, nn.Embedding):
            nn.init.normal_(mod.weight, mean=0.0, std=embed_std)
    for lin in pure_emb_projs:
        nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(max(1, lin.in_features)))
        if lin.bias is not None:
            nn.init.zeros_(lin.bias)
    for lin in pure_flt_projs:
        nn.init.normal_(lin.weight, mean=0.0, std=flt_target_std / math.sqrt(max(1, lin.in_features)))
        if lin.bias is not None:
            nn.init.zeros_(lin.bias)


def _make_safe_mask(allow: torch.Tensor) -> torch.Tensor:
    """Guarantee every query row attends to at least key 0 (prevents all-False NaN in SDPA)."""
    # allow: [B, 1, Q, K] bool
    allow = allow.clone()
    allow[:, :, :, 0] = True
    return allow


def _make_safe_key_mask(key_valid: torch.Tensor) -> torch.Tensor:
    """Broadcastable [B, 1, 1, K] safe key mask (avoids Q-fold expand+clone in query-invariant attention)."""
    safe = key_valid.clone()
    safe[:, 0] = True
    return safe[:, None, None, :]


def _build_upper_canon_aid(num_actions: int = C.NUM_UPPER_ACTIONS) -> torch.Tensor:
    """Map permutation-invariant upper slot action IDs to a single canonical action-type ID.

    Eliminates arbitrary list-index symmetry breaking in CARD_SELECT (kUpperGridPick 69..164),
    card rewards (17..21), boss relics (46..48), shop slots (49..61), sequential reward items
    (7..16), and upper potion slots (64..68), while keeping semantically meaningful index ranges
    (Map col 0..6, Campfire 24..29, Event 30..39, Neow 40..43, Chest 44..45) strictly distinct.
    """
    canon = torch.arange(num_actions, dtype=torch.long)
    for start, end in (
        (7, 9),    # kUpperRewardGold (7..8)
        (9, 12),   # kUpperRewardRelic (9..11)
        (12, 17),  # kUpperRewardPotion (12..16)
        (17, 22),  # kUpperRewardCard (17..21)
        (46, 49),  # kUpperBossRelic (46..48)
        (49, 56),  # kUpperShopCard (49..55)
        (56, 59),  # kUpperShopRelic (56..58)
        (59, 62),  # kUpperShopPotion (59..61)
        (64, 69),  # kUpperPotion (64..68)
        (C.UPPER_GRID_PICK, num_actions),  # kUpperGridPick / CARD_SELECT (69..164)
    ):
        if start < num_actions:
            canon[start : min(end, num_actions)] = start
    return canon


class TeacherV2(nn.Module):
    """Unified Whole-Game Ironclad A20+Heart Teacher with Static Prefix KV caching,
    HL-Gauss distributional value, decoupled Combat/Upper heads, Dual-Path Prior +
    Search-Fusion combat policy, and Adaptive Search-Budget Controller.
    """

    # Role token indices
    ROLE_RUN = 0
    ROLE_DECK = 1
    ROLE_RELIC = 2
    ROLE_MAP = 3
    ROLE_HP_CUR = 4
    ROLE_HP_MAX = 5
    ROLE_RES = 6
    ROLE_RCOUNTER = 7
    ROLE_POTION = 8
    ROLE_PLAYER = 9
    ROLE_HAND = 10
    ROLE_ENEMY = 11
    ROLE_KNOWN_TOP = 12
    ROLE_STASIS = 13
    ROLE_PILE = 14
    ROLE_SELECT = 15
    ROLE_UPPER_OBJ = 16
    ROLE_ACTION = 17
    NUM_ROLES = 18

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model

        # Shared semantic entity embeddings
        self.card_emb = nn.Embedding(C.CARD_VOCAB, 128)
        self.relic_emb = nn.Embedding(C.RELIC_VOCAB, 64)
        self.potion_emb = nn.Embedding(C.POTION_VOCAB, 64)
        self.monster_emb = nn.Embedding(C.MONSTER_VOCAB, 64)
        self.move_emb = nn.Embedding(C.MOVE_VOCAB, 48)
        self.intent_emb = nn.Embedding(C.INTENT_VOCAB, 16)
        self.encounter_emb = nn.Embedding(C.ENCOUNTER_VOCAB, 48)
        self.event_emb = nn.Embedding(C.EVENT_VOCAB, 48)
        self.room_emb = nn.Embedding(C.ROOM_VOCAB, 32)
        self.player_flt_dim = int(cfg.player_flt_dim) if getattr(cfg, "player_flt_dim", None) is not None else int(C.PLAYER_FLT_DIM)
        self.select_task_vocab = int(cfg.select_task_vocab) if getattr(cfg, "select_task_vocab", None) is not None else int(C.SELECT_TASK_VOCAB)
        self.select_task_emb = nn.Embedding(self.select_task_vocab, 32)
        self.neow_bonus_emb = nn.Embedding(C.NEOW_BONUS_VOCAB, 32)
        self.neow_drawback_emb = nn.Embedding(C.NEOW_DRAWBACK_VOCAB, 16)
        self.role_emb = nn.Embedding(self.NUM_ROLES, d)

        # Static S encoders
        self.clean_arch_init = bool(getattr(cfg, "clean_arch_init", False))
        self.student_nonlinear_entity_heads = bool(getattr(cfg, "student_nonlinear_entity_heads", False))
        self.phase_emb = nn.Embedding(4, 16)
        self.char_emb = nn.Embedding(6, 16)
        self.screen_emb = nn.Embedding(12, 24)
        self.rstage_emb = nn.Embedding(8, 16)
        self.seltype_emb = nn.Embedding(12, 16)
        run_emb_dim = 16 + 16 + 48 + 24 + 48 + 16 + 16
        run_in = run_emb_dim + C.RUN_FLT_DIM
        if self.clean_arch_init:
            self.run_proj = SplitTokenProj(run_emb_dim, C.RUN_FLT_DIM, d)
            self.deck_proj = SplitTokenProj(128, C.DECK_FLT_DIM, d, upg_idx=0)
        else:
            self.run_proj = nn.Linear(run_in, d)
            self.deck_proj = nn.Linear(128 + C.DECK_FLT_DIM, d)
        self.relic_proj = nn.Linear(64, d)

        self.use_map_dag = cfg.use_map_dag
        if self.use_map_dag:
            self.map_dag = MapDAGEncoderV2(self.room_emb, d, clean_arch_init=self.clean_arch_init)
        else:
            self.map_flat = nn.Linear(32 + C.MAP_FLT_DIM, d)

        # Dynamic Resource R encoders (shared identically across Upper, Combat, Exit!)
        self.hp_cur_proj = nn.Linear(3, d)
        self.hp_max_proj = nn.Linear(3, d)
        self.res_proj = nn.Linear(C.RES_FLT_DIM, d)
        self.rcounter_proj = SplitTokenProj(64, C.RCOUNTER_FLT_DIM, d) if self.clean_arch_init else nn.Linear(64 + C.RCOUNTER_FLT_DIM, d)
        self.potion_res_proj = nn.Linear(64, d)  # NO slot position -> OBS-1015.6 invariant!

        # Combat Board B encoders
        if self.clean_arch_init:
            self.select_zone_emb = nn.Embedding(8, 16)
            self.player_proj = SplitTokenProj(32 + 16, self.player_flt_dim + 3, d)
        else:
            self.player_proj = nn.Linear(self.player_flt_dim + 32 + 3, d)  # +select_task_emb + pile_totals
        self.hand_proj = SplitTokenProj(128, C.HAND_FLT_DIM, d, upg_idx=0) if self.clean_arch_init else nn.Linear(128 + C.HAND_FLT_DIM, d)
        self.enemy_slot_emb = nn.Embedding(5, d)
        en_emb_dim = 64 + 48 * 3 + 16
        self.enemy_proj = SplitTokenProj(en_emb_dim, C.ENEMY_FLT_DIM, d) if self.clean_arch_init else nn.Linear(en_emb_dim + C.ENEMY_FLT_DIM, d)
        self.known_top_pos_emb = nn.Embedding(8, d)  # Exact order of known draw pile top!
        self.known_top_proj = SplitTokenProj(128, C.KNOWN_TOP_FLT_DIM, d, upg_idx=0) if self.clean_arch_init else nn.Linear(128 + C.KNOWN_TOP_FLT_DIM, d)
        self.stasis_proj = SplitTokenProj(128, C.STASIS_FLT_DIM, d, upg_idx=0) if self.clean_arch_init else nn.Linear(128 + C.STASIS_FLT_DIM, d)
        self.pile_zone_emb = nn.Embedding(3, 16)
        self.pile_proj = SplitTokenProj(128 + 16, C.PILE_FLT_DIM, d, upg_idx=1) if self.clean_arch_init else nn.Linear(128 + 16 + C.PILE_FLT_DIM, d)
        self.select_proj = SplitTokenProj(128, C.SELECT_FLT_DIM, d, upg_idx=0) if self.clean_arch_init else nn.Linear(128 + C.SELECT_FLT_DIM, d)

        # Combat Action A_raw encoders
        self.combat_verb_emb = nn.Embedding(8, d)
        self.pot_act_proj = nn.Linear(64, d)
        self.pot_slot_act_emb = nn.Embedding(5, d)

        # Upper Screen Objects & Actions encoders
        self.upper_kind_emb = nn.Embedding(24, 32)
        self.upper_obj_ent1_card = nn.Linear(128, d, bias=False)
        self.upper_obj_ent1_relic = nn.Linear(64, d, bias=False)
        self.upper_obj_ent1_pot = nn.Linear(64, d, bias=False)
        self.upper_obj_ent1_misc = nn.Embedding(64, d)
        self.upper_obj_ent2_misc = nn.Embedding(64, 32)
        if self.clean_arch_init:
            # Semantic event/neow & event-sacrifice (FALLING/NLOTH/WE_MEET_AGAIN/NOTE_FOR_YOURSELF) routing!
            self.upper_obj_ent1_event = nn.Linear(48, d, bias=False)
            self.upper_obj_neow_bonus = nn.Linear(32, d, bias=False)
            self.upper_obj_neow_drawback = nn.Linear(16, d, bias=False)
            self.upper_obj_ent2_card = nn.Linear(128, d, bias=False)
            self.upper_obj_ent2_relic = nn.Linear(64, d, bias=False)
            self.upper_obj_ent2_pot = nn.Linear(64, d, bias=False)
            # +1 explicit card-upgrade boolean for CARD_REWARD / SHOP_CARD / CARD_SELECT / card-event options
            self.upper_obj_base = SplitTokenProj(32 + 32, C.UPPER_OBJ_FLT_DIM + 1, d)
        else:
            self.upper_obj_base = nn.Linear(32 + 32 + C.UPPER_OBJ_FLT_DIM, d)
        self.upper_act_id_emb = nn.Embedding(C.NUM_UPPER_ACTIONS, d)
        self.upper_slot_invariant = bool(getattr(cfg, "upper_slot_invariant", False))
        self.register_buffer("_upper_canon_aid", _build_upper_canon_aid(C.NUM_UPPER_ACTIONS), persistent=False)

        # Learned value readout token (isolated from action block A!)
        self.value_token = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # Main Transformer backbone
        self.blocks = nn.ModuleList([
            ModernBlock(d, cfg.n_heads, cfg.ffn_dim) for _ in range(cfg.n_layers)
        ])
        self.final_norm = FastRMSNorm(d)

        # Decoupled Policy Heads (prevents Combat <-> Upper head collision!)
        self.upper_policy_head = nn.Sequential(
            FastRMSNorm(d),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )
        self.combat_prior_head = nn.Sequential(
            FastRMSNorm(d),
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )
        nn.init.normal_(self.upper_policy_head[-1].weight, std=0.01)
        nn.init.zeros_(self.upper_policy_head[-1].bias)
        nn.init.normal_(self.combat_prior_head[-1].weight, std=0.01)
        nn.init.zeros_(self.combat_prior_head[-1].bias)

        # Calibrated Cross-Action Search-Fusion Head (residual gated on seen!)
        self.search_feat_proj = nn.Linear(C.SEARCH_FEAT_DIM, d, bias=False)
        self.fusion_blocks = nn.ModuleList([
            ModernBlock(d, cfg.n_heads, d * 2) for _ in range(cfg.fusion_layers)
        ])
        self.fusion_head = nn.Sequential(
            FastRMSNorm(d),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.fusion_head[-1].weight)
        nn.init.zeros_(self.fusion_head[-1].bias)

        # HL-Gauss Distributional Value Head
        self.value_head = HLGaussHead(
            d_in=d,
            d_hidden=d,
            n_bins=cfg.value_bins,
            v_min=cfg.value_min,
            v_max=cfg.value_max,
            sigma_ratio=cfg.hl_gauss_sigma_ratio,
        )

        # Learned Adaptive Search-Budget Controller (Wish 1, detached from game backbone!)
        self.num_budget_tiers = len(cfg.budget_tiers)
        self.budget_head = nn.Sequential(
            FastRMSNorm(d + 8),
            nn.Linear(d + 8, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, self.num_budget_tiers),
        )
        nn.init.zeros_(self.budget_head[-1].weight)
        nn.init.zeros_(self.budget_head[-1].bias)

        # Optional zero-init norm-matched FloatHighwayAdapters (Alpha Factor: Token Signal Attenuation Fix)
        self.use_flt_adapters = bool(cfg.use_flt_adapters)
        self.flt_adapter_scope = str(getattr(cfg, "flt_adapter_scope", "all"))
        self.use_deck_flt_adapter = self.use_flt_adapters and self.flt_adapter_scope in ("all", "deck", "upper_deck")
        self.use_upper_obj_flt_adapter = self.use_flt_adapters and self.flt_adapter_scope in ("all", "upper_deck")
        self.use_full_flt_adapters = self.use_flt_adapters and self.flt_adapter_scope == "all"
        if self.use_deck_flt_adapter:
            h_a = min(128, max(64, d // 3))
            deck_scale = 3.0 if self.flt_adapter_scope == "deck" else (8.0 if self.flt_adapter_scope == "upper_deck" else 10.0)
            self.deck_flt_adapter = FloatHighwayAdapter(C.DECK_FLT_DIM + 1, d, hidden=h_a, ent_dim=128, out_scale=deck_scale)
        if self.use_upper_obj_flt_adapter:
            h_a = min(128, max(64, d // 3))
            uobj_scale = 8.0 if self.flt_adapter_scope == "upper_deck" else 10.0
            self.upper_obj_flt_adapter = FloatHighwayAdapter(C.UPPER_OBJ_FLT_DIM, d, hidden=h_a, ent_dim=32, out_scale=uobj_scale)
        if self.use_full_flt_adapters:
            h_a = min(128, max(64, d // 3))
            self.hand_flt_adapter = FloatHighwayAdapter(C.HAND_FLT_DIM, d, hidden=h_a, ent_dim=128, out_scale=10.0)
            self.enemy_flt_adapter = FloatHighwayAdapter(C.ENEMY_FLT_DIM, d, hidden=h_a, ent_dim=64 + 16, out_scale=10.0)
            self.rcounter_flt_adapter = FloatHighwayAdapter(C.RCOUNTER_FLT_DIM, d, hidden=h_a, ent_dim=64, out_scale=10.0)
            self.run_flt_adapter = FloatHighwayAdapter(C.RUN_FLT_DIM, d, hidden=h_a, ent_dim=0, out_scale=10.0)

        # Optional direct Map-DAG node -> MAP action binding (zero-init for warm-attach; 0.02-matched from scratch under clean_arch_init!)
        self.bind_map_action_dag = bool(getattr(cfg, "bind_map_action_dag", False))
        if self.bind_map_action_dag:
            self.map_act_norm = FastRMSNorm(d)
            self.map_act_proj = nn.Linear(d, d, bias=False)
            if self.clean_arch_init:
                nn.init.normal_(self.map_act_proj.weight, mean=0.0, std=0.02 / math.sqrt(d))
            else:
                nn.init.zeros_(self.map_act_proj.weight)

        # Optional direct selectScreenType -> CARD_SELECT (kind==16) object/action binding
        self.bind_card_select_task = bool(getattr(cfg, "bind_card_select_task", False))
        if self.bind_card_select_task:
            self.card_sel_task_emb = nn.Embedding(12, d)
            nn.init.zeros_(self.card_sel_task_emb.weight)

        if self.clean_arch_init:
            _apply_clean_embed_and_proj_init(
                self,
                pure_emb_projs=(
                    self.relic_proj,
                    self.potion_res_proj,
                    self.pot_act_proj,
                    self.upper_obj_ent1_card,
                    self.upper_obj_ent1_relic,
                    self.upper_obj_ent1_pot,
                    self.upper_obj_ent1_event,
                    self.upper_obj_neow_bonus,
                    self.upper_obj_neow_drawback,
                    self.upper_obj_ent2_card,
                    self.upper_obj_ent2_relic,
                    self.upper_obj_ent2_pot,
                ),
                pure_flt_projs=(
                    self.hp_cur_proj,
                    self.hp_max_proj,
                    self.res_proj,
                ),
            )
            if self.use_map_dag and isinstance(self.map_dag.node_in[0], nn.Linear) and self.map_dag.node_in[0].bias is not None:
                nn.init.zeros_(self.map_dag.node_in[0].bias)

    def _role(self, idx: int, device: torch.device) -> torch.Tensor:
        return self.role_emb.weight[idx].to(device=device)

    def _build_static_tokens(
        self,
        obs: dict[str, torch.Tensor],
        return_map_grid: bool = False,
        map_max_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ri = obs["run_int"].long()
        rf = obs["run_flt"].float()
        B = ri.shape[0]
        dev = ri.device

        run_vec = torch.cat([
            self.phase_emb(ri[:, 0].clamp(0, 3)),
            self.char_emb(ri[:, 1].clamp(0, 5)),
            self.encounter_emb(ri[:, 2].clamp(0, C.ENCOUNTER_VOCAB - 1)),
            self.screen_emb(ri[:, 3].clamp(0, 11)),
            self.event_emb(ri[:, 4].clamp(0, C.EVENT_VOCAB - 1)),
            self.rstage_emb(ri[:, 5].clamp(0, 7)),
            self.seltype_emb(ri[:, 6].clamp(0, 11)),
            rf,
        ], dim=-1)
        run_tok = (self.run_proj(run_vec) + self._role(self.ROLE_RUN, dev)).unsqueeze(1)
        if self.use_full_flt_adapters:
            run_tok = run_tok + self.run_flt_adapter(rf).unsqueeze(1)
        run_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        deck_id = obs["deck_id"].long().clamp(0, C.CARD_VOCAB - 1)
        deck_flt = obs["deck_flt"].float()
        deck_ce = self.card_emb(deck_id)
        deck_tok = self.deck_proj(torch.cat([deck_ce, deck_flt], dim=-1)) + self._role(self.ROLE_DECK, dev)
        if self.use_deck_flt_adapter:
            is_upg = (deck_flt[..., :1] > 0.01).float()
            deck_tok = deck_tok + self.deck_flt_adapter(torch.cat([is_upg, deck_flt], dim=-1), deck_ce)
        deck_valid = _idx_valid(obs["n_deck"].long(), deck_id.shape[1])

        relic_id = obs["relic_id"].long().clamp(0, C.RELIC_VOCAB - 1)
        relic_tok = self.relic_proj(self.relic_emb(relic_id)) + self._role(self.ROLE_RELIC, dev)
        relic_valid = _idx_valid(obs["n_relics"].long(), relic_id.shape[1])

        map_room = obs["map_room"].long().clamp(0, C.ROOM_VOCAB - 1)
        map_flt = obs["map_flt"].float()
        if self.use_map_dag:
            if B >= 2:
                if self.training:
                    comp_dag = self.__dict__.get("_compiled_train_map_dag")
                    warmed = self.__dict__.get("_compiled_train_warmed")
                    wkey = "_compiled_train_map_dag"
                else:
                    comp_dag = self.__dict__.get("_compiled_map_dag")
                    warmed = self.__dict__.get("_compiled_warmed")
                    wkey = "_compiled_map_dag"
            else:
                comp_dag = None
                warmed = None
                wkey = ""
            if comp_dag is not None:
                if warmed is not None and wkey not in warmed:
                    import torch._dynamo as _dynamo
                    _dynamo.mark_dynamic(map_room, 0)
                    _dynamo.mark_dynamic(map_flt, 0)
                    warmed.add(wkey)
                map_tok_full = comp_dag(map_room, map_flt) + self._role(self.ROLE_MAP, dev)
            else:
                map_tok_full = self.map_dag(map_room, map_flt) + self._role(self.ROLE_MAP, dev)
        else:
            map_tok_full = self.map_flat(torch.cat([self.room_emb(map_room), map_flt], dim=-1)) + self._role(self.ROLE_MAP, dev)
        map_valid_full = map_room > 0
        map_tok, map_valid = _pack_active_tokens(map_tok_full, map_valid_full, max_len=map_max_len)

        s_tok = torch.cat([run_tok, deck_tok, relic_tok, map_tok], dim=1)
        s_valid = torch.cat([run_valid, deck_valid, relic_valid, map_valid], dim=1)
        if return_map_grid:
            return s_tok, s_valid, map_tok_full
        return s_tok, s_valid

    def _build_resource_tokens(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs["hp_cur_flt"].shape[0]
        dev = obs["hp_cur_flt"].device

        # OBS-1015.1: independent cur_hp and max_hp tokens!
        hp_cur = (self.hp_cur_proj(obs["hp_cur_flt"].float()) + self._role(self.ROLE_HP_CUR, dev)).unsqueeze(1)
        hp_max = (self.hp_max_proj(obs["hp_max_flt"].float()) + self._role(self.ROLE_HP_MAX, dev)).unsqueeze(1)
        res_base = (self.res_proj(obs["res_flt"].float()) + self._role(self.ROLE_RES, dev)).unsqueeze(1)
        base_valid = torch.ones((B, 3), dtype=torch.bool, device=dev)

        # OBS-1015.2: persistent relic counters (including 0-stack tokens!)
        rc_id = obs["rcounter_id"].long().clamp(0, C.RELIC_VOCAB - 1)
        rc_flt = obs["rcounter_flt"].float()
        rc_re = self.relic_emb(rc_id)
        rc_tok = self.rcounter_proj(torch.cat([rc_re, rc_flt], dim=-1)) + self._role(self.ROLE_RCOUNTER, dev)
        if self.use_full_flt_adapters:
            rc_tok = rc_tok + self.rcounter_flt_adapter(rc_flt, rc_re)
        rc_valid = _idx_valid(obs["n_rcounters"].long(), rc_id.shape[1])

        # OBS-1015.6: slot-invariant sorted potion set!
        pot_id = obs["potion_set_id"].long().clamp(0, C.POTION_VOCAB - 1)
        pot_tok = self.potion_res_proj(self.potion_emb(pot_id)) + self._role(self.ROLE_POTION, dev)
        pot_valid = _idx_valid(obs["n_potions"].long(), pot_id.shape[1])

        r_tok = torch.cat([hp_cur, hp_max, res_base, rc_tok, pot_tok], dim=1)
        r_valid = torch.cat([base_valid, rc_valid, pot_valid], dim=1)
        return r_tok, r_valid

    def encode_prefix(
        self,
        prefix_obs: dict[str, torch.Tensor],
        map_max_len: int | None = None,
    ) -> PrefixCache:
        """Encode Static Prefix S once per combat room and cache K/V across all layers."""
        x, s_valid = self._build_static_tokens(prefix_obs, map_max_len=map_max_len)
        # Bidirectional attention within S, broadcastable [B, 1, 1, S] mask
        allow = _make_safe_key_mask(s_valid)

        if x.shape[0] >= 2:
            if self.training:
                comp_pb = self.__dict__.get("_compiled_train_prefix_blocks")
                warmed = self.__dict__.get("_compiled_train_warmed")
                wkey = "_compiled_train_prefix_blocks"
            else:
                comp_pb = self.__dict__.get("_compiled_prefix_blocks")
                warmed = self.__dict__.get("_compiled_warmed")
                wkey = "_compiled_prefix_blocks"
        else:
            comp_pb = None
            warmed = None
            wkey = ""
        if comp_pb is not None:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(x, 0)
                _dynamo.mark_dynamic(x, 1)
                _dynamo.mark_dynamic(allow, 0)
                _dynamo.mark_dynamic(allow, 3)
                warmed.add(wkey)
            out = comp_pb(x, allow)
            n = len(self.blocks)
            return PrefixCache(
                s_hidden=out[0],
                k_layers=list(out[1 : 1 + n]),
                v_layers=list(out[1 + n :]),
                s_valid=s_valid,
            )

        k_layers: list[torch.Tensor] = []
        v_layers: list[torch.Tensor] = []
        for blk in self.blocks:
            x, k, v = blk(x, attn_mask=allow, return_kv=True)
            k_layers.append(k)
            v_layers.append(v)
        return PrefixCache(s_hidden=x, k_layers=k_layers, v_layers=v_layers, s_valid=s_valid)

    def forward_exit(
        self,
        prefix: PrefixCache,
        res_obs: dict[str, torch.Tensor],
        return_hidden: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """Evaluate post-combat exit anchor value reusing cached Static S KV."""
        r_tok, r_valid = self._build_resource_tokens(res_obs)
        B, R, D = r_tok.shape
        dev = r_tok.device
        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        x = torch.cat([r_tok, v_tok], dim=1)  # [B, R+1, D]
        Q = R + 1
        S = prefix.s_valid.shape[1]

        # Keys are [S, R, V]; R attends to [S, R], V attends to [S, R, V]
        key_valid = torch.cat([prefix.s_valid, r_valid, v_valid], dim=1)  # [B, S+R+1]
        allow = key_valid[:, None, None, :].expand(B, 1, Q, S + Q).clone()
        allow[:, :, :R, S + R] = False  # R does not attend to value_token
        allow = _make_safe_mask(allow)

        for i, blk in enumerate(self.blocks):
            x = blk(x, attn_mask=allow, prefix_kv=(prefix.k_layers[i], prefix.v_layers[i]))
        h_val = self.final_norm(x[:, -1])
        v_logits = self.value_head.forward_logits(h_val)
        v_mean, v_std = self.value_head.expectation_and_std(v_logits)
        if return_hidden:
            return v_logits, v_mean, v_std, h_val
        return v_logits, v_mean, v_std

    def _build_upper_objects(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        kind = obs["obj_kind"].long().clamp(0, 23)
        ent1 = obs["obj_ent1"].long()
        ent2 = obs["obj_ent2"].long()
        flt = obs["obj_flt"].float()
        dev = kind.device

        # Route ent1 through matching semantic embedding by object kind
        is_card = (kind == 5) | (kind == 12) | (kind == 16)
        is_relic = (kind == 3) | (kind == 11) | (kind == 13)
        is_pot = (kind == 4) | (kind == 14) | (kind == 17)

        e1_card = self.upper_obj_ent1_card(self.card_emb(ent1.clamp(0, C.CARD_VOCAB - 1)))
        e1_relic = self.upper_obj_ent1_relic(self.relic_emb(ent1.clamp(0, C.RELIC_VOCAB - 1)))
        e1_pot = self.upper_obj_ent1_pot(self.potion_emb(ent1.clamp(0, C.POTION_VOCAB - 1)))
        e1_misc = self.upper_obj_ent1_misc(ent1.clamp(0, 63))

        kind_e = self.upper_kind_emb(kind)
        if self.clean_arch_init:
            is_event = kind == 8
            is_neow = kind == 9
            is_misc = ~(is_card | is_relic | is_pot | is_event | is_neow)
            e1_event = self.upper_obj_ent1_event(self.event_emb(ent1.clamp(0, C.EVENT_VOCAB - 1)))
            e1_neow = self.upper_obj_neow_bonus(self.neow_bonus_emb(ent1.clamp(0, C.NEOW_BONUS_VOCAB - 1)))
            e1 = (
                e1_card * is_card.unsqueeze(-1)
                + e1_relic * is_relic.unsqueeze(-1)
                + e1_pot * is_pot.unsqueeze(-1)
                + e1_event * is_event.unsqueeze(-1)
                + e1_neow * is_neow.unsqueeze(-1)
                + e1_misc * is_misc.unsqueeze(-1)
            )
            # Route ent2 semantically for Event card/relic/potion options (FALLING, NLOTH,
            # WE_MEET_AGAIN, NOTE_FOR_YOURSELF) & Neow drawbacks — avoiding ent2.clamp(0, 63)!
            ev_tag = flt[..., 3]
            is_ev_card = is_event & (ev_tag > 0.5) & (ev_tag < 1.5)
            is_ev_relic = is_event & (ev_tag > 1.5) & (ev_tag < 2.5)
            is_ev_pot = is_event & (ev_tag > 2.5)
            is_ent2_semantic = is_neow | is_ev_card | is_ev_relic | is_ev_pot
            e2_sem = (
                self.upper_obj_neow_drawback(self.neow_drawback_emb(ent2.clamp(0, C.NEOW_DRAWBACK_VOCAB - 1))) * is_neow.unsqueeze(-1)
                + self.upper_obj_ent2_card(self.card_emb(ent2.clamp(0, C.CARD_VOCAB - 1))) * is_ev_card.unsqueeze(-1)
                + self.upper_obj_ent2_relic(self.relic_emb(ent2.clamp(0, C.RELIC_VOCAB - 1))) * is_ev_relic.unsqueeze(-1)
                + self.upper_obj_ent2_pot(self.potion_emb(ent2.clamp(0, C.POTION_VOCAB - 1))) * is_ev_pot.unsqueeze(-1)
            )
            ent2_misc_idx = torch.where(is_ent2_semantic, torch.zeros_like(ent2), ent2.clamp(0, 63))
            is_card_upg = ((is_card & (flt[..., 1] > 0.01)) | (is_ev_card & (flt[..., 4] > 0.01))).to(flt.dtype).unsqueeze(-1)
            base = self.upper_obj_base(torch.cat([
                kind_e,
                self.upper_obj_ent2_misc(ent2_misc_idx),
                flt,
                is_card_upg,
            ], dim=-1)) + e2_sem
        else:
            is_misc = ~(is_card | is_relic | is_pot)
            e1 = (
                e1_card * is_card.unsqueeze(-1)
                + e1_relic * is_relic.unsqueeze(-1)
                + e1_pot * is_pot.unsqueeze(-1)
                + e1_misc * is_misc.unsqueeze(-1)
            )
            base = self.upper_obj_base(torch.cat([
                kind_e,
                self.upper_obj_ent2_misc(ent2.clamp(0, 63)),
                flt,
            ], dim=-1))
        obj_tok = base + e1 + self._role(self.ROLE_UPPER_OBJ, dev)
        if self.use_upper_obj_flt_adapter:
            obj_tok = obj_tok + self.upper_obj_flt_adapter(flt, kind_e)
        if self.bind_card_select_task:
            seltype = obs["run_int"][:, 6].long().clamp(0, 11)
            is_cs = (kind == 16).to(obj_tok.dtype).unsqueeze(-1)
            cs_scale = 1.0 if self.clean_arch_init else 8.0
            obj_tok = obj_tok + (cs_scale * self.card_sel_task_emb(seltype)).unsqueeze(1) * is_cs
        obj_valid = _idx_valid(obs["n_obj"].long(), kind.shape[1])
        return obj_tok, obj_valid

    def forward_upper(
        self,
        upper_obs: dict[str, torch.Tensor],
        map_max_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full forward for upper (overworld) screens."""
        map_tok_full: torch.Tensor | None = None
        if self.bind_map_action_dag:
            s_tok, s_valid, map_tok_full = self._build_static_tokens(upper_obs, return_map_grid=True, map_max_len=map_max_len)
        else:
            s_tok, s_valid = self._build_static_tokens(upper_obs, map_max_len=map_max_len)
        r_tok, r_valid = self._build_resource_tokens(upper_obs)
        o_tok, o_valid = self._build_upper_objects(upper_obs)

        B, S, D = s_tok.shape
        R = r_tok.shape[1]
        O = o_tok.shape[1]
        dev = s_tok.device

        # Legal actions gather their corresponding screen object token + action id embedding
        legal_aid = upper_obs["legal_action_id"].long().clamp(0, C.NUM_UPPER_ACTIONS - 1)
        legal_oidx = upper_obs["legal_obj_idx"].long().clamp(0, max(0, O - 1))
        K = legal_aid.shape[1]
        a_valid = _idx_valid(upper_obs["n_legal"].long(), K)
        gathered_obj = o_tok.gather(1, legal_oidx.unsqueeze(-1).expand(B, K, D))
        emb_aid = self._upper_canon_aid[legal_aid] if self.upper_slot_invariant else legal_aid
        a_tok = gathered_obj + self.upper_act_id_emb(emb_aid) + self._role(self.ROLE_ACTION, dev)
        if self.bind_map_action_dag and map_tok_full is not None and O > 0:
            g_kind = upper_obs["obj_kind"].long().gather(1, legal_oidx)
            g_ent1 = upper_obs["obj_ent1"].long().gather(1, legal_oidx)
            g_y_flt = upper_obs["obj_flt"][..., 1].float().gather(1, legal_oidx)
            # kind==1 is MAP node, legal_aid in 0..6 is col, ent1==7 is Act Boss (outside 15x7 grid)
            is_map_node = (g_kind == 1) & (legal_aid < 7) & (g_ent1 != 7) & a_valid
            map_y = torch.round(g_y_flt * 14.0).long().clamp(0, 14)
            map_idx = map_y * 7 + legal_aid.clamp(0, 6)
            node_h = map_tok_full.gather(1, map_idx.unsqueeze(-1).expand(B, K, D))
            a_tok = a_tok + self.map_act_proj(self.map_act_norm(node_h)) * is_map_node.to(a_tok.dtype).unsqueeze(-1)

        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        x = torch.cat([s_tok, r_tok, o_tok, a_tok, v_tok], dim=1)
        all_valid = torch.cat([s_valid, r_valid, o_valid, a_valid, v_valid], dim=1)
        T = S + R + O + K + 1

        # Block-causal mask with strict critic isolation (V never attends to A!)
        q_pos = torch.arange(T, device=dev)
        # Assign block ids: S=0, R=1, O=2, A=3, V=4
        blk_id = torch.empty(T, dtype=torch.long, device=dev)
        blk_id[:S] = 0
        blk_id[S : S + R] = 1
        blk_id[S + R : S + R + O] = 2
        blk_id[S + R + O : S + R + O + K] = 3
        blk_id[S + R + O + K :] = 4

        causal = blk_id.unsqueeze(1) >= blk_id.unsqueeze(0)  # [T, T]
        # Value token (block 4) MUST NOT attend to Action tokens (block 3)!
        causal[S + R + O + K :, S + R + O : S + R + O + K] = False

        allow = causal[None, None, :, :] & all_valid[:, None, None, :]
        allow = _make_safe_mask(allow)

        if B >= 2:
            if self.training:
                comp_ub = self.__dict__.get("_compiled_train_upper_blocks")
                warmed = self.__dict__.get("_compiled_train_warmed")
                wkey = "_compiled_train_upper_blocks"
            else:
                comp_ub = self.__dict__.get("_compiled_upper_blocks")
                warmed = self.__dict__.get("_compiled_warmed")
                wkey = "_compiled_upper_blocks"
        else:
            comp_ub = None
            warmed = None
            wkey = ""
        if comp_ub is not None:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(x, 0)
                _dynamo.mark_dynamic(x, 1)
                _dynamo.mark_dynamic(allow, 0)
                _dynamo.mark_dynamic(allow, 2)
                _dynamo.mark_dynamic(allow, 3)
                warmed.add(wkey)
            x = comp_ub(x, allow)
        else:
            for blk in self.blocks:
                x = blk(x, attn_mask=allow)
            x = self.final_norm(x)

        h_act = x[:, S + R + O : S + R + O + K]
        h_val = x[:, -1]

        logits = self.upper_policy_head(h_act).squeeze(-1).float()
        logits = logits.masked_fill(~a_valid, -1e9)
        v_logits = self.value_head.forward_logits(h_val)
        v_mean, v_std = self.value_head.expectation_and_std(v_logits)
        return {
            "logits": logits,
            "legal_mask": a_valid,
            "value_logits": v_logits,
            "value": v_mean,
            "value_std": v_std,
        }

    def _build_combat_board_tokens(
        self,
        obs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs["player_flt"].shape[0]
        dev = obs["player_flt"].device

        task_e = self.select_task_emb(obs["select_task"].long().clamp(0, self.select_task_vocab - 1))
        pf_t = obs["player_flt"][..., :self.player_flt_dim].float()
        if self.clean_arch_init:
            zone_t = obs.get("select_zone")
            if zone_t is None:
                zone_idx = torch.zeros(B, dtype=torch.long, device=dev)
            else:
                zone_idx = zone_t.long().clamp(0, 7)
            zone_e = self.select_zone_emb(zone_idx)
            p_vec = torch.cat([task_e, zone_e, pf_t, obs["pile_totals"].float()], dim=-1)
        else:
            p_vec = torch.cat([pf_t, task_e, obs["pile_totals"].float()], dim=-1)
        p_tok = (self.player_proj(p_vec) + self._role(self.ROLE_PLAYER, dev)).unsqueeze(1)
        p_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        hand_id = obs["hand_id"].long().clamp(0, C.CARD_VOCAB - 1)
        hand_flt = obs["hand_flt"].float()
        hand_ce = self.card_emb(hand_id)
        hand_tok = self.hand_proj(torch.cat([hand_ce, hand_flt], dim=-1)) + self._role(self.ROLE_HAND, dev)
        if self.use_full_flt_adapters:
            hand_tok = hand_tok + self.hand_flt_adapter(hand_flt, hand_ce)
        hand_valid = _idx_valid(obs["n_hand"].long(), hand_id.shape[1])

        en_int = obs["enemy_int"].long()
        E = en_int.shape[1]
        en_me = self.monster_emb(en_int[..., 0].clamp(0, C.MONSTER_VOCAB - 1))
        en_ie = self.intent_emb(en_int[..., 4].clamp(0, C.INTENT_VOCAB - 1))
        en_flt = obs["enemy_flt"].float()
        en_vec = torch.cat([
            en_me,
            self.move_emb(en_int[..., 1].clamp(0, C.MOVE_VOCAB - 1)),
            self.move_emb(en_int[..., 2].clamp(0, C.MOVE_VOCAB - 1)),
            self.move_emb(en_int[..., 3].clamp(0, C.MOVE_VOCAB - 1)),
            en_ie,
            en_flt,
        ], dim=-1)
        en_slots = torch.arange(E, device=dev).clamp(0, 4)
        enemy_tok = self.enemy_proj(en_vec) + self.enemy_slot_emb(en_slots).unsqueeze(0) + self._role(self.ROLE_ENEMY, dev)
        if self.use_full_flt_adapters:
            enemy_tok = enemy_tok + self.enemy_flt_adapter(en_flt, torch.cat([en_me, en_ie], dim=-1))
        enemy_valid = _idx_valid(obs["n_enemies"].long(), E)

        top_id = obs["known_top_id"].long().clamp(0, C.CARD_VOCAB - 1)
        KT = top_id.shape[1]
        top_pos = torch.arange(KT, device=dev).clamp(0, 7)
        top_tok = (
            self.known_top_proj(torch.cat([self.card_emb(top_id), obs["known_top_flt"].float()], dim=-1))
            + self.known_top_pos_emb(top_pos).unsqueeze(0)
            + self._role(self.ROLE_KNOWN_TOP, dev)
        )
        top_valid = _idx_valid(obs["n_known_top"].long(), KT)

        st_id = obs["stasis_id"].long().clamp(0, C.CARD_VOCAB - 1)
        st_tok = self.stasis_proj(torch.cat([self.card_emb(st_id), obs["stasis_flt"].float()], dim=-1)) + self._role(self.ROLE_STASIS, dev)
        st_valid = _idx_valid(obs["n_stasis"].long(), st_id.shape[1])

        pile_id = obs["pile_card_id"].long().clamp(0, C.CARD_VOCAB - 1)
        pile_z = self.pile_zone_emb(obs["pile_zone"].long().clamp(0, 2))
        pile_tok = self.pile_proj(torch.cat([self.card_emb(pile_id), pile_z, obs["pile_flt"].float()], dim=-1)) + self._role(self.ROLE_PILE, dev)
        pile_valid = _idx_valid(obs["n_pile_entries"].long(), pile_id.shape[1])

        sel_id = obs["select_id"].long().clamp(0, C.CARD_VOCAB - 1)
        sel_tok = self.select_proj(torch.cat([self.card_emb(sel_id), obs["select_flt"].float()], dim=-1)) + self._role(self.ROLE_SELECT, dev)
        sel_valid = _idx_valid(obs["n_select"].long(), sel_id.shape[1])

        b_tok = torch.cat([p_tok, hand_tok, enemy_tok, top_tok, st_tok, pile_tok, sel_tok], dim=1)
        b_valid = torch.cat([p_valid, hand_valid, enemy_valid, top_valid, st_valid, pile_valid, sel_valid], dim=1)
        return b_tok, b_valid, hand_tok, enemy_tok, sel_tok

    def forward_combat_prior(
        self,
        prefix: PrefixCache,
        combat_obs: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Combat forward WITHOUT search features -> produces strong prior_logits + V + action_hidden."""
        b_tok, b_valid, hand_tok, enemy_tok, sel_tok = self._build_combat_board_tokens(combat_obs)
        r_tok, r_valid = self._build_resource_tokens(combat_obs)

        B, NB, D = b_tok.shape
        NR = r_tok.shape[1]
        S = prefix.s_valid.shape[1]
        dev = b_tok.device

        # Build atomic combat action tokens A_raw (no search features!)
        verb = combat_obs["legal_verb"].long().clamp(0, 7)
        src = combat_obs["legal_src"].long()
        tgt = combat_obs["legal_tgt"].long()
        K = verb.shape[1]
        a_valid = _idx_valid(combat_obs["n_legal"].long(), K)

        a_tok = self.combat_verb_emb(verb) + self._role(self.ROLE_ACTION, dev)

        is_play = (verb == 1) | (verb == 2)
        is_pot = (verb == 3) | (verb == 4)
        is_pick = (verb == 5)
        has_tgt = (verb == 2) | (verb == 4)

        h_idx = src.clamp(0, max(0, hand_tok.shape[1] - 1))
        h_g = hand_tok.gather(1, h_idx.unsqueeze(-1).expand(B, K, D))
        a_tok = a_tok + h_g * is_play.unsqueeze(-1)

        p_slot = src.clamp(0, 4)
        p_id = combat_obs["pot_phys_id"].long().clamp(0, C.POTION_VOCAB - 1).gather(1, p_slot)
        p_g = self.pot_act_proj(self.potion_emb(p_id)) + self.pot_slot_act_emb(p_slot)
        a_tok = a_tok + p_g * is_pot.unsqueeze(-1)

        s_idx = src.clamp(0, max(0, sel_tok.shape[1] - 1))
        s_g = sel_tok.gather(1, s_idx.unsqueeze(-1).expand(B, K, D))
        a_tok = a_tok + s_g * is_pick.unsqueeze(-1)

        e_idx = tgt.clamp(0, max(0, enemy_tok.shape[1] - 1))
        e_g = enemy_tok.gather(1, e_idx.unsqueeze(-1).expand(B, K, D))
        a_tok = a_tok + e_g * has_tgt.unsqueeze(-1)

        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        x = torch.cat([b_tok, r_tok, a_tok, v_tok], dim=1)
        Q = NB + NR + K + 1
        key_valid = torch.cat([prefix.s_valid, b_valid, r_valid, a_valid, v_valid], dim=1)

        # Block mask over queries [B, R, A, V] attending to keys [S, B, R, A, V]
        # [B, R] -> attend to [S, B, R]
        # [A]    -> attend to [S, B, R, A]
        # [V]    -> attend to [S, B, R, V] (NEVER A!)
        q_blk = torch.empty(Q, dtype=torch.long, device=dev)
        q_blk[: NB + NR] = 1
        q_blk[NB + NR : NB + NR + K] = 2
        q_blk[NB + NR + K :] = 3

        k_blk = torch.empty(S + Q, dtype=torch.long, device=dev)
        k_blk[:S] = 0
        k_blk[S : S + NB + NR] = 1
        k_blk[S + NB + NR : S + NB + NR + K] = 2
        k_blk[S + NB + NR + K :] = 3

        causal = q_blk.unsqueeze(1) >= k_blk.unsqueeze(0)
        causal[NB + NR + K :, S + NB + NR : S + NB + NR + K] = False  # V never sees A!
        allow = causal[None, None, :, :] & key_valid[:, None, None, :]
        allow = _make_safe_mask(allow)

        if B >= 2:
            if self.training:
                comp_cb = self.__dict__.get("_compiled_train_combat_blocks")
                warmed = self.__dict__.get("_compiled_train_warmed")
                wkey = "_compiled_train_combat_blocks"
            else:
                comp_cb = self.__dict__.get("_compiled_combat_blocks")
                warmed = self.__dict__.get("_compiled_warmed")
                wkey = "_compiled_combat_blocks"
        else:
            comp_cb = None
            warmed = None
            wkey = ""
        if comp_cb is not None:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(x, 0)
                _dynamo.mark_dynamic(x, 1)
                _dynamo.mark_dynamic(allow, 0)
                _dynamo.mark_dynamic(allow, 2)
                _dynamo.mark_dynamic(allow, 3)
                for t in prefix.k_layers:
                    _dynamo.mark_dynamic(t, 0)
                    _dynamo.mark_dynamic(t, 2)
                for t in prefix.v_layers:
                    _dynamo.mark_dynamic(t, 0)
                    _dynamo.mark_dynamic(t, 2)
                warmed.add(wkey)
            x = comp_cb(x, allow, *prefix.k_layers, *prefix.v_layers)
        else:
            for i, blk in enumerate(self.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(prefix.k_layers[i], prefix.v_layers[i]))
            x = self.final_norm(x)

        root_summary = x[:, 0]  # player token
        action_hidden = x[:, NB + NR : NB + NR + K]
        h_val = x[:, -1]

        prior_logits = self.combat_prior_head(action_hidden).squeeze(-1).float()
        prior_logits = prior_logits.masked_fill(~a_valid, -1e9)
        v_logits = self.value_head.forward_logits(h_val)
        v_mean, v_std = self.value_head.expectation_and_std(v_logits)
        return {
            "prior_logits": prior_logits,
            "action_hidden": action_hidden,
            "root_summary": root_summary,
            "legal_mask": a_valid,
            "value_logits": v_logits,
            "value": v_mean,
            "value_std": v_std,
        }

    def forward_combat_fusion(
        self,
        action_hidden: torch.Tensor,
        prior_logits: torch.Tensor,
        root_summary: torch.Tensor,
        search_feats: torch.Tensor,
        legal_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse calibrated 8-dim MCTS stats with prior_logits via residual gated attention.

        Strictly reduces to prior_logits when no search stats are present (seen == 0).
        """
        B, K, D = action_hidden.shape
        dev = action_hidden.device
        any_seen = (search_feats[..., 7].amax(dim=-1, keepdim=True) > 0.5).float()  # [B, 1]

        s_emb = self.search_feat_proj(search_feats.to(dtype=action_hidden.dtype))
        seq = torch.cat([root_summary.unsqueeze(1), action_hidden + s_emb], dim=1)  # [B, 1+K, D]
        valid = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=dev), legal_mask], dim=1)
        allow = _make_safe_key_mask(valid)

        if B >= 2:
            if self.training:
                comp_fb = self.__dict__.get("_compiled_train_fusion_blocks")
                warmed = self.__dict__.get("_compiled_train_warmed")
                wkey = "_compiled_train_fusion_blocks"
            else:
                comp_fb = self.__dict__.get("_compiled_fusion_blocks")
                warmed = self.__dict__.get("_compiled_warmed")
                wkey = "_compiled_fusion_blocks"
        else:
            comp_fb = None
            warmed = None
            wkey = ""
        if comp_fb is not None:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(seq, 0)
                _dynamo.mark_dynamic(seq, 1)
                _dynamo.mark_dynamic(allow, 0)
                _dynamo.mark_dynamic(allow, 3)
                warmed.add(wkey)
            seq = comp_fb(seq, allow)
        else:
            for blk in self.fusion_blocks:
                seq = blk(seq, attn_mask=allow)
        delta = self.fusion_head(seq[:, 1:]).squeeze(-1).float()
        post_logits = prior_logits + any_seen * delta
        return post_logits.masked_fill(~legal_mask, -1e9)

    def forward_budget(
        self,
        root_summary: torch.Tensor,
        prior_logits: torch.Tensor,
        legal_mask: torch.Tensor,
        value: torch.Tensor,
        value_std: torch.Tensor,
        is_boss: torch.Tensor,
        is_elite: torch.Tensor,
    ) -> torch.Tensor:
        """Predict adaptive search-budget tier logits (detached from game backbone)."""
        with torch.amp.autocast(device_type=root_summary.device.type, enabled=False):
            lp = F.log_softmax(prior_logits.detach().float(), dim=-1)
            probs = lp.exp() * legal_mask.float()
            ent = -(probs * lp.clamp_min(-50.0)).sum(dim=-1)
            top2_vals, _ = torch.topk(probs, k=min(2, probs.shape[1]), dim=-1)
            top1 = top2_vals[:, 0]
            margin = top1 - (top2_vals[:, 1] if top2_vals.shape[1] >= 2 else torch.zeros_like(top1))
            n_leg = legal_mask.sum(dim=-1).float().clamp_min(1.0)
            feats = torch.stack([
                ent,
                top1,
                margin,
                torch.log1p(n_leg) / 4.0,
                value.detach().float(),
                value_std.detach().float(),
                is_boss.float(),
                is_elite.float(),
            ], dim=-1)
            inp = torch.cat([root_summary.detach().float(), feats], dim=-1)
            return self.budget_head(inp)

    def enable_compiled_inference(self) -> None:
        """Attach inference-only torch.compile(dynamic=True) block runners for TeacherV2
        (upper blocks, combat prior prefix-KV blocks, fusion blocks) outside state_dict.
        """
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(32, int(_dynamo.config.cache_size_limit))
        comp_opts = {"shape_padding": False}
        n = len(self.blocks)

        def _prefix_blocks(x: torch.Tensor, allow: torch.Tensor):
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            for blk in self.blocks:
                x, k, v = blk(x, attn_mask=allow, return_kv=True)
                ks.append(k)
                vs.append(v)
            return (x, *ks, *vs)

        def _upper_blocks(x: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                x = blk(x, attn_mask=allow)
            return self.final_norm(x)

        def _combat_blocks(x: torch.Tensor, allow: torch.Tensor, *kv_flat: torch.Tensor) -> torch.Tensor:
            for i, blk in enumerate(self.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self.final_norm(x)

        def _fusion_blocks(seq: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
            for blk in self.fusion_blocks:
                seq = blk(seq, attn_mask=allow)
            return seq

        if self.use_map_dag:
            self.__dict__["_compiled_map_dag"] = torch.compile(self.map_dag, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_prefix_blocks"] = torch.compile(_prefix_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_upper_blocks"] = torch.compile(_upper_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_combat_blocks"] = torch.compile(_combat_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_fusion_blocks"] = torch.compile(_fusion_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_warmed"] = set()

    def disable_compiled_inference(self) -> None:
        self.__dict__.pop("_compiled_map_dag", None)
        self.__dict__.pop("_compiled_prefix_blocks", None)
        self.__dict__.pop("_compiled_upper_blocks", None)
        self.__dict__.pop("_compiled_combat_blocks", None)
        self.__dict__.pop("_compiled_fusion_blocks", None)
        self.__dict__.pop("_compiled_warmed", None)

    def enable_compiled_training(self) -> None:
        """Attach training-mode torch.compile(dynamic=True) runners for MapDAGEncoderV2 and
        TeacherV2 block loops (prefix, upper, combat, fusion) outside state_dict.
        """
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(64, int(_dynamo.config.cache_size_limit))
        comp_opts = {"shape_padding": False}
        n = len(self.blocks)

        def _prefix_blocks(x: torch.Tensor, allow: torch.Tensor):
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            for blk in self.blocks:
                x, k, v = blk(x, attn_mask=allow, return_kv=True)
                ks.append(k)
                vs.append(v)
            return (x, *ks, *vs)

        def _upper_blocks(x: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
            for blk in self.blocks:
                x = blk(x, attn_mask=allow)
            return self.final_norm(x)

        def _combat_blocks(x: torch.Tensor, allow: torch.Tensor, *kv_flat: torch.Tensor) -> torch.Tensor:
            for i, blk in enumerate(self.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self.final_norm(x)

        def _fusion_blocks(seq: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
            for blk in self.fusion_blocks:
                seq = blk(seq, attn_mask=allow)
            return seq

        if self.use_map_dag:
            self.__dict__["_compiled_train_map_dag"] = torch.compile(
                self.map_dag, dynamic=True, options=comp_opts,
            )
        self.__dict__["_compiled_train_prefix_blocks"] = torch.compile(
            _prefix_blocks, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_upper_blocks"] = torch.compile(
            _upper_blocks, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_combat_blocks"] = torch.compile(
            _combat_blocks, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_fusion_blocks"] = torch.compile(
            _fusion_blocks, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_warmed"] = set()

    def disable_compiled_training(self) -> None:
        self.__dict__.pop("_compiled_train_map_dag", None)
        self.__dict__.pop("_compiled_train_prefix_blocks", None)
        self.__dict__.pop("_compiled_train_upper_blocks", None)
        self.__dict__.pop("_compiled_train_combat_blocks", None)
        self.__dict__.pop("_compiled_train_fusion_blocks", None)
        self.__dict__.pop("_compiled_train_warmed", None)

    def split_combat_only_parameters(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Partition trainable parameters into `(combat_only, rest)` for pipelined grad-sync overlap.

        `combat_only` parameters are exclusively consumed by `forward_combat_prior`,
        `forward_combat_fusion`, and `forward_budget` (never by `forward_upper`, `encode_prefix`,
        or `forward_exit`), so their gradients can enter background WAN AllReduce as soon as
        combat microbatches finish while the GPU runs upper + exit backward concurrently.
        """
        combat_only_attrs = (
            "monster_emb", "move_emb", "intent_emb", "select_task_emb", "select_zone_emb",
            "player_proj", "hand_proj", "enemy_slot_emb", "enemy_proj",
            "known_top_pos_emb", "known_top_proj", "stasis_proj",
            "pile_zone_emb", "pile_proj", "select_proj",
            "combat_verb_emb", "pot_act_proj", "pot_slot_act_emb",
            "combat_prior_head", "search_feat_proj", "fusion_blocks", "fusion_head", "budget_head",
            "hand_flt_adapter", "enemy_flt_adapter",
        )
        combat_ids: set[int] = set()
        for attr in combat_only_attrs:
            mod = getattr(self, attr, None)
            if isinstance(mod, nn.Module):
                for p in mod.parameters():
                    combat_ids.add(id(p))
        combat_params: list[nn.Parameter] = []
        rest_params: list[nn.Parameter] = []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in combat_ids:
                combat_params.append(p)
            else:
                rest_params.append(p)
        return combat_params, rest_params


class SearchNetV2(nn.Module):
    """Fast Static-KV Dual-Head Combat Network (Policy + Live-Combat HL-Gauss Value)
    for intermediate-state MCTS evaluation.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        ds = cfg.student_d
        self.n_layers = cfg.student_layers
        self.n_heads = cfg.student_heads
        self.head_dim = ds // cfg.student_heads

        # Project Teacher's cached Static S hidden states -> per-layer Student KV once per room!
        self.prefix_kv_projs = nn.ModuleList([
            nn.Linear(cfg.d_model, 2 * ds, bias=False) for _ in range(self.n_layers)
        ])
        self.prefix_k_norms = nn.ModuleList([
            FastRMSNorm(self.head_dim) for _ in range(self.n_layers)
        ])

        # Own lightweight entity embeddings
        self.card_emb = nn.Embedding(C.CARD_VOCAB, 64)
        self.relic_emb = nn.Embedding(C.RELIC_VOCAB, 32)
        self.potion_emb = nn.Embedding(C.POTION_VOCAB, 32)
        self.monster_emb = nn.Embedding(C.MONSTER_VOCAB, 32)
        self.move_emb = nn.Embedding(C.MOVE_VOCAB, 24)
        self.intent_emb = nn.Embedding(C.INTENT_VOCAB, 8)
        self.player_flt_dim = int(cfg.player_flt_dim) if getattr(cfg, "player_flt_dim", None) is not None else int(C.PLAYER_FLT_DIM)
        self.select_task_vocab = int(cfg.select_task_vocab) if getattr(cfg, "select_task_vocab", None) is not None else int(C.SELECT_TASK_VOCAB)
        self.select_task_emb = nn.Embedding(self.select_task_vocab, 16)
        self.role_emb = nn.Embedding(14, ds)

        # Compact dynamic board projections (~22-28 tokens on normal combat turns!)
        self.clean_arch_init = bool(getattr(cfg, "clean_arch_init", False))
        self.student_nonlinear_entity_heads = bool(getattr(cfg, "student_nonlinear_entity_heads", False))
        if self.clean_arch_init:
            self.select_zone_emb = nn.Embedding(8, 8)
            self.player_proj = SplitTokenProj(16 + 8, self.player_flt_dim + 3, ds)
        else:
            self.player_proj = nn.Linear(self.player_flt_dim + 16 + 3, ds)
        self.hp_cur_proj = nn.Linear(3, ds)
        self.hp_max_proj = nn.Linear(3, ds)
        self.res_proj = nn.Linear(C.RES_FLT_DIM, ds)
        self.rcounter_proj = SplitTokenProj(32, C.RCOUNTER_FLT_DIM, ds) if self.clean_arch_init else nn.Linear(32 + C.RCOUNTER_FLT_DIM, ds)
        self.potion_sum_proj = nn.Linear(32, ds)
        self.pile_entry_proj = SplitTokenProj(64, C.PILE_FLT_DIM, ds, upg_idx=1) if self.clean_arch_init else nn.Linear(64 + C.PILE_FLT_DIM, ds)
        if self.student_nonlinear_entity_heads:
            # Per-entity nonlinear binding before additive reduction (fixes V2-MRI-STURELICDROP & V2-MRI-STUPILEDROP)
            self.rcounter_act = nn.Sequential(FastRMSNorm(ds), nn.SiLU(), nn.Linear(ds, ds))
            self.pile_entry_act = nn.Sequential(FastRMSNorm(ds), nn.SiLU(), nn.Linear(ds, ds))
        self.hand_proj = SplitTokenProj(64, C.HAND_FLT_DIM, ds, upg_idx=0) if self.clean_arch_init else nn.Linear(64 + C.HAND_FLT_DIM, ds)
        self.enemy_slot_emb = nn.Embedding(5, ds)
        s_en_emb = 32 + 24 * 3 + 8
        self.enemy_proj = SplitTokenProj(s_en_emb, C.ENEMY_FLT_DIM, ds) if self.clean_arch_init else nn.Linear(s_en_emb + C.ENEMY_FLT_DIM, ds)
        self.known_top_pos_emb = nn.Embedding(8, ds)
        self.known_top_proj = SplitTokenProj(64, C.KNOWN_TOP_FLT_DIM, ds, upg_idx=0) if self.clean_arch_init else nn.Linear(64 + C.KNOWN_TOP_FLT_DIM, ds)
        self.stasis_proj = SplitTokenProj(64, C.STASIS_FLT_DIM, ds, upg_idx=0) if self.clean_arch_init else nn.Linear(64 + C.STASIS_FLT_DIM, ds)
        self.select_proj = SplitTokenProj(64, C.SELECT_FLT_DIM, ds, upg_idx=0) if self.clean_arch_init else nn.Linear(64 + C.SELECT_FLT_DIM, ds)

        self.blocks = nn.ModuleList([
            ModernBlock(ds, cfg.student_heads, cfg.student_ffn) for _ in range(self.n_layers)
        ])
        self.final_norm = FastRMSNorm(ds)

        # Live-Combat HL-Gauss Value Head (same scale [v_min, v_max] as Teacher!)
        self.value_head = HLGaussHead(
            d_in=ds * 2,
            d_hidden=ds,
            n_bins=cfg.value_bins,
            v_min=cfg.value_min,
            v_max=cfg.value_max,
            sigma_ratio=cfg.hl_gauss_sigma_ratio,
        )
        # Fast Post-Combat Exit HL-Gauss Value Head (distilled from Teacher.forward_exit!)
        self.exit_value_head = HLGaussHead(
            d_in=ds * 2,
            d_hidden=ds,
            n_bins=cfg.value_bins,
            v_min=cfg.value_min,
            v_max=cfg.value_max,
            sigma_ratio=cfg.hl_gauss_sigma_ratio,
        )

        # Factorized Atomic Action Policy Head (scores ALL atomic (h,t)/(p,t) in 1 pass!)
        self.end_head = nn.Linear(ds, 1)
        self.confirm_head = nn.Linear(ds, 1)
        self.play_untargeted_head = nn.Linear(ds, 1)
        self.play_src_head = nn.Linear(ds, 1)
        self.play_tgt_head = nn.Linear(ds, 1)
        self.play_q = nn.Linear(ds, ds, bias=False)
        self.play_k = nn.Linear(ds, ds, bias=False)

        self.pot_act_enc: nn.Module = (
            SplitTokenProj(32, ds, ds, flt_target_std=0.03)
            if self.clean_arch_init
            else nn.Linear(32 + ds, ds)
        )
        if self.student_nonlinear_entity_heads:
            # State x Potion nonlinear interaction before linear potion heads (fixes V2-MRI-STUPOT)
            self.pot_act_mlp = nn.Sequential(FastRMSNorm(ds), nn.SiLU(), nn.Linear(ds, ds))
        self.pot_untargeted_head = nn.Linear(ds, 1)
        self.pot_src_head = nn.Linear(ds, 1)
        self.pot_tgt_head = nn.Linear(ds, 1)
        self.pot_q = nn.Linear(ds, ds, bias=False)
        self.pot_k = nn.Linear(ds, ds, bias=False)

        self.select_head = nn.Linear(ds, 1)
        self.inv_sqrt_d = 1.0 / math.sqrt(ds)

        self.use_flt_adapters = bool(cfg.use_flt_adapters) and (str(getattr(cfg, "flt_adapter_scope", "all")) == "all")
        if self.use_flt_adapters:
            hs = min(64, max(32, ds // 2))
            self.hand_flt_adapter = FloatHighwayAdapter(C.HAND_FLT_DIM, ds, hidden=hs, ent_dim=64, out_scale=6.0)
            self.enemy_flt_adapter = FloatHighwayAdapter(C.ENEMY_FLT_DIM, ds, hidden=hs, ent_dim=32 + 8, out_scale=6.0)
            self.rcounter_flt_adapter = FloatHighwayAdapter(C.RCOUNTER_FLT_DIM, ds, hidden=hs, ent_dim=32, out_scale=6.0)

        if self.clean_arch_init:
            _apply_clean_embed_and_proj_init(
                self,
                pure_emb_projs=(self.potion_sum_proj,),
                pure_flt_projs=(self.hp_cur_proj, self.hp_max_proj, self.res_proj),
            )
        # Non-persistent arange cache (zero state_dict footprint!)
        self.register_buffer("_arange", torch.arange(512, dtype=torch.long), persistent=False)

    def _fast_idx_valid(self, counts: torch.Tensor, max_len: int) -> torch.Tensor:
        if max_len <= self._arange.shape[0]:
            ar = self._arange[:max_len].unsqueeze(0)
        else:
            ar = torch.arange(max_len, device=counts.device).unsqueeze(0)
        return ar < counts.unsqueeze(1)

    def enable_compiled_inference(self) -> None:
        """Attach full-graph torch.compile(dynamic=True) inference runners for SearchNetV2
        (mid has_sel=False, mid has_sel=True, and exit) strictly outside nn.Module state_dict
        so checkpoints, optimizers, and weights_sha256 stay 100% invariant.
        """
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(32, int(_dynamo.config.cache_size_limit))
        n = self.n_layers
        # Disable pad_mm shape_padding guards (which otherwise recompile at B<123, B*H<15, etc.!)
        comp_opts = {"shape_padding": False}

        def _mid_nosel(s_valid: torch.Tensor, obs: dict[str, torch.Tensor], *kv_flat: torch.Tensor):
            sp = StudentPrefixCache(k_layers=list(kv_flat[:n]), v_layers=list(kv_flat[n:]), s_valid=s_valid)
            o = self.forward(sp, obs, has_sel=False)
            return o["value"], F.softmax(o["logits"], dim=-1) * o["legal_mask"].float()

        def _mid_sel(s_valid: torch.Tensor, obs: dict[str, torch.Tensor], *kv_flat: torch.Tensor):
            sp = StudentPrefixCache(k_layers=list(kv_flat[:n]), v_layers=list(kv_flat[n:]), s_valid=s_valid)
            o = self.forward(sp, obs, has_sel=True)
            return o["value"], F.softmax(o["logits"], dim=-1) * o["legal_mask"].float()

        def _exit_val(s_valid: torch.Tensor, obs: dict[str, torch.Tensor], *kv_flat: torch.Tensor):
            sp = StudentPrefixCache(k_layers=list(kv_flat[:n]), v_layers=list(kv_flat[n:]), s_valid=s_valid)
            _, v_mean = self.forward_exit(sp, obs)
            return v_mean

        def _mid_nosel_idx(
            kv_bank: torch.Tensor,
            s_valid_bank: torch.Tensor,
            slot_idx: torch.Tensor,
            slot_s_len: torch.Tensor,
            obs: dict[str, torch.Tensor],
        ):
            sp = IndexedStudentPrefix(kv_bank=kv_bank, s_valid_bank=s_valid_bank, slot_idx=slot_idx, slot_s_len=slot_s_len)
            o = self.forward(sp, obs, has_sel=False)
            return o["value"], F.softmax(o["logits"], dim=-1) * o["legal_mask"].float()

        def _mid_sel_idx(
            kv_bank: torch.Tensor,
            s_valid_bank: torch.Tensor,
            slot_idx: torch.Tensor,
            slot_s_len: torch.Tensor,
            obs: dict[str, torch.Tensor],
        ):
            sp = IndexedStudentPrefix(kv_bank=kv_bank, s_valid_bank=s_valid_bank, slot_idx=slot_idx, slot_s_len=slot_s_len)
            o = self.forward(sp, obs, has_sel=True)
            return o["value"], F.softmax(o["logits"], dim=-1) * o["legal_mask"].float()

        def _exit_val_idx(
            kv_bank: torch.Tensor,
            s_valid_bank: torch.Tensor,
            slot_idx: torch.Tensor,
            slot_s_len: torch.Tensor,
            obs: dict[str, torch.Tensor],
        ):
            sp = IndexedStudentPrefix(kv_bank=kv_bank, s_valid_bank=s_valid_bank, slot_idx=slot_idx, slot_s_len=slot_s_len)
            _, v_mean = self.forward_exit(sp, obs)
            return v_mean

        self.__dict__["_compiled_mid_nosel"] = torch.compile(_mid_nosel, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_mid_sel"] = torch.compile(_mid_sel, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_exit_val"] = torch.compile(_exit_val, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_mid_nosel_idx"] = torch.compile(_mid_nosel_idx, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_mid_sel_idx"] = torch.compile(_mid_sel_idx, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_exit_val_idx"] = torch.compile(_exit_val_idx, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_warmed"] = set()

    def disable_compiled_inference(self) -> None:
        self.__dict__.pop("_compiled_mid_nosel", None)
        self.__dict__.pop("_compiled_mid_sel", None)
        self.__dict__.pop("_compiled_exit_val", None)
        self.__dict__.pop("_compiled_mid_nosel_idx", None)
        self.__dict__.pop("_compiled_mid_sel_idx", None)
        self.__dict__.pop("_compiled_exit_val_idx", None)
        self.__dict__.pop("_compiled_warmed", None)

    def enable_compiled_training(self) -> None:
        """Attach lightweight training-mode torch.compile(dynamic=True) runner for SearchNetV2's
        Transformer block loop + final_norm only (avoids 30-key dict AOTAutograd compile stalls)
        strictly outside state_dict.
        """
        import torch._dynamo as _dynamo

        _dynamo.config.cache_size_limit = max(64, int(_dynamo.config.cache_size_limit))
        n = self.n_layers
        comp_opts = {"shape_padding": False}

        def _train_blocks(x: torch.Tensor, allow: torch.Tensor, *kv_flat: torch.Tensor) -> torch.Tensor:
            for i, blk in enumerate(self.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self.final_norm(x)

        self.__dict__["_compiled_train_blocks"] = torch.compile(_train_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_train_warmed"] = set()

    def disable_compiled_training(self) -> None:
        self.__dict__.pop("_compiled_train_blocks", None)
        self.__dict__.pop("_compiled_train_warmed", None)

    @staticmethod
    def _mark_dynamic_obs_dict(obs: dict[str, torch.Tensor]) -> None:
        import torch._dynamo as _dynamo

        _var_d1 = (
            "rcounter_id", "rcounter_flt", "potion_set_id",
            "hand_id", "hand_flt", "enemy_int", "enemy_flt",
            "known_top_id", "known_top_flt", "stasis_id", "stasis_flt",
            "pile_zone", "pile_card_id", "pile_flt",
            "select_id", "select_flt",
            "legal_action_id", "legal_verb", "legal_src", "legal_tgt",
        )
        for k, t in obs.items():
            _dynamo.mark_dynamic(t, 0)
            if k in _var_d1 and t.ndim >= 2:
                _dynamo.mark_dynamic(t, 1)

    @staticmethod
    def _mark_dynamic_obs(
        s_valid: torch.Tensor,
        obs: dict[str, torch.Tensor],
        k_layers: list[torch.Tensor],
        v_layers: list[torch.Tensor],
    ) -> None:
        import torch._dynamo as _dynamo

        _dynamo.mark_dynamic(s_valid, 0)
        _dynamo.mark_dynamic(s_valid, 1)
        for t in k_layers:
            _dynamo.mark_dynamic(t, 0)
            _dynamo.mark_dynamic(t, 2)
        for t in v_layers:
            _dynamo.mark_dynamic(t, 0)
            _dynamo.mark_dynamic(t, 2)
        SearchNetV2._mark_dynamic_obs_dict(obs)

    @staticmethod
    def _mark_dynamic_obs_indexed(
        sp: IndexedStudentPrefix,
        obs: dict[str, torch.Tensor],
    ) -> None:
        import torch._dynamo as _dynamo

        _dynamo.mark_dynamic(sp.kv_bank, 0)
        _dynamo.mark_dynamic(sp.kv_bank, 3)
        _dynamo.mark_dynamic(sp.s_valid_bank, 0)
        _dynamo.mark_dynamic(sp.s_valid_bank, 1)
        _dynamo.mark_dynamic(sp.slot_idx, 0)
        _dynamo.mark_dynamic(sp.slot_s_len, 0)
        SearchNetV2._mark_dynamic_obs_dict(obs)

    def infer_mid_probs(
        self,
        student_prefix: StudentPrefixCache | IndexedStudentPrefix,
        obs: dict[str, torch.Tensor],
        has_sel: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = obs["player_flt"].shape[0]
        if isinstance(student_prefix, IndexedStudentPrefix):
            if not self.training and B >= 2:
                key = "_compiled_mid_sel_idx" if has_sel else "_compiled_mid_nosel_idx"
                fn = self.__dict__.get(key)
                if fn is not None:
                    warmed = self.__dict__.get("_compiled_warmed")
                    if warmed is not None and key not in warmed:
                        self._mark_dynamic_obs_indexed(student_prefix, obs)
                        warmed.add(key)
                    return fn(
                        student_prefix.kv_bank,
                        student_prefix.s_valid_bank,
                        student_prefix.slot_idx,
                        student_prefix.slot_s_len,
                        obs,
                    )
            o = self.forward(student_prefix, obs, has_sel=has_sel)
            return o["value"], F.softmax(o["logits"], dim=-1) * o["legal_mask"].float()
        if not self.training and B >= 2:
            key = "_compiled_mid_sel" if has_sel else "_compiled_mid_nosel"
            fn = self.__dict__.get(key)
            if fn is not None:
                warmed = self.__dict__.get("_compiled_warmed")
                if warmed is not None and key not in warmed:
                    self._mark_dynamic_obs(student_prefix.s_valid, obs, student_prefix.k_layers, student_prefix.v_layers)
                    warmed.add(key)
                return fn(student_prefix.s_valid, obs, *student_prefix.k_layers, *student_prefix.v_layers)
        o = self.forward(student_prefix, obs, has_sel=has_sel)
        return o["value"], F.softmax(o["logits"], dim=-1) * o["legal_mask"].float()

    def infer_exit_value(
        self,
        student_prefix: StudentPrefixCache | IndexedStudentPrefix,
        obs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        B = obs["hp_cur_flt"].shape[0]
        if isinstance(student_prefix, IndexedStudentPrefix):
            if not self.training and B >= 2:
                key = "_compiled_exit_val_idx"
                fn = self.__dict__.get(key)
                if fn is not None:
                    warmed = self.__dict__.get("_compiled_warmed")
                    if warmed is not None and key not in warmed:
                        self._mark_dynamic_obs_indexed(student_prefix, obs)
                        warmed.add(key)
                    return fn(
                        student_prefix.kv_bank,
                        student_prefix.s_valid_bank,
                        student_prefix.slot_idx,
                        student_prefix.slot_s_len,
                        obs,
                    )
            _, v_mean = self.forward_exit(student_prefix, obs)
            return v_mean
        if not self.training and B >= 2:
            key = "_compiled_exit_val"
            fn = self.__dict__.get(key)
            if fn is not None:
                warmed = self.__dict__.get("_compiled_warmed")
                if warmed is not None and key not in warmed:
                    self._mark_dynamic_obs(student_prefix.s_valid, obs, student_prefix.k_layers, student_prefix.v_layers)
                    warmed.add(key)
                return fn(student_prefix.s_valid, obs, *student_prefix.k_layers, *student_prefix.v_layers)
        _, v_mean = self.forward_exit(student_prefix, obs)
        return v_mean

    def project_static_kv(self, prefix: PrefixCache) -> StudentPrefixCache:
        """Project Teacher's detached Static S hidden states once per combat room."""
        s_h = prefix.s_hidden.detach()
        B, S, _ = s_h.shape
        k_layers: list[torch.Tensor] = []
        v_layers: list[torch.Tensor] = []
        for i in range(self.n_layers):
            kv = self.prefix_kv_projs[i](s_h)
            k, v = kv.chunk(2, dim=-1)
            k = self.prefix_k_norms[i](k.view(B, S, self.n_heads, self.head_dim)).to(dtype=v.dtype).transpose(1, 2)
            v = v.view(B, S, self.n_heads, self.head_dim).transpose(1, 2)
            k_layers.append(k)
            v_layers.append(v)
        return StudentPrefixCache(k_layers=k_layers, v_layers=v_layers, s_valid=prefix.s_valid)

    def forward_exit(
        self,
        student_prefix: StudentPrefixCache | IndexedStudentPrefix,
        obs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fast 2-layer Static-KV post-combat exit value (distilled from Teacher.forward_exit)."""
        B = obs["hp_cur_flt"].shape[0]
        dev = obs["hp_cur_flt"].device

        hc_tok = (self.hp_cur_proj(obs["hp_cur_flt"].float()) + self.role_emb.weight[1]).unsqueeze(1)
        hm_tok = (self.hp_max_proj(obs["hp_max_flt"].float()) + self.role_emb.weight[2]).unsqueeze(1)
        res_tok = (self.res_proj(obs["res_flt"].float()) + self.role_emb.weight[3]).unsqueeze(1)

        rc_id = obs["rcounter_id"].long().clamp(0, C.RELIC_VOCAB - 1)
        rc_valid = self._fast_idx_valid(obs["n_rcounters"].long(), rc_id.shape[1]).unsqueeze(-1)
        rc_re = self.relic_emb(rc_id)
        rc_flt = obs["rcounter_flt"].float()
        rc_e = self.rcounter_proj(torch.cat([rc_re, rc_flt], dim=-1))
        if self.use_flt_adapters:
            rc_e = rc_e + self.rcounter_flt_adapter(rc_flt, rc_re)
        if self.student_nonlinear_entity_heads:
            rc_e = self.rcounter_act(rc_e)
        rc_sum = ((rc_e * rc_valid).sum(dim=1) + self.role_emb.weight[4]).unsqueeze(1)

        pot_id = obs["potion_set_id"].long().clamp(0, C.POTION_VOCAB - 1)
        pot_valid = self._fast_idx_valid(obs["n_potions"].long(), pot_id.shape[1]).unsqueeze(-1)
        pot_e = self.potion_sum_proj(self.potion_emb(pot_id))
        pot_sum = ((pot_e * pot_valid).sum(dim=1) + self.role_emb.weight[5]).unsqueeze(1)

        x = torch.cat([hc_tok, hm_tok, res_tok, rc_sum, pot_sum], dim=1)  # [B, 5, ds]
        Q = 5
        dyn_valid = torch.ones((B, Q), dtype=torch.bool, device=dev)

        if isinstance(student_prefix, IndexedStudentPrefix):
            n = self.n_layers
            for i, blk in enumerate(self.blocks):
                x = blk(
                    x,
                    indexed_prefix=(
                        student_prefix.kv_bank[:, i],
                        student_prefix.kv_bank[:, n + i],
                        student_prefix.s_valid_bank,
                        student_prefix.slot_idx,
                        student_prefix.slot_s_len,
                        dyn_valid,
                        None,
                    ),
                )
            x = self.final_norm(x)
        else:
            key_valid = torch.cat([student_prefix.s_valid, dyn_valid], dim=1)
            allow = _make_safe_key_mask(key_valid)

            comp_sb = self.__dict__.get("_compiled_train_blocks") if (self.training and B >= 2) else None
            if comp_sb is not None:
                warmed = self.__dict__.get("_compiled_train_warmed")
                if warmed is not None and "_compiled_train_blocks" not in warmed:
                    import torch._dynamo as _dynamo
                    _dynamo.mark_dynamic(x, 0)
                    _dynamo.mark_dynamic(x, 1)
                    _dynamo.mark_dynamic(allow, 0)
                    _dynamo.mark_dynamic(allow, 3)
                    for t in student_prefix.k_layers:
                        _dynamo.mark_dynamic(t, 0)
                        _dynamo.mark_dynamic(t, 2)
                    for t in student_prefix.v_layers:
                        _dynamo.mark_dynamic(t, 0)
                        _dynamo.mark_dynamic(t, 2)
                    warmed.add("_compiled_train_blocks")
                x = comp_sb(x, allow, *student_prefix.k_layers, *student_prefix.v_layers)
            else:
                for i, blk in enumerate(self.blocks):
                    x = blk(x, attn_mask=allow, prefix_kv=(student_prefix.k_layers[i], student_prefix.v_layers[i]))
                x = self.final_norm(x)

        v_logits = self.exit_value_head.forward_logits(torch.cat([x[:, 0], x[:, 2]], dim=-1))
        v_mean, _ = self.exit_value_head.expectation_and_std(v_logits)
        return v_logits, v_mean

    def forward(
        self,
        student_prefix: StudentPrefixCache | IndexedStudentPrefix,
        obs: dict[str, torch.Tensor],
        has_sel: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        B = obs["player_flt"].shape[0]
        dev = obs["player_flt"].device
        ds = self.cfg.student_d

        # Fixed 9 summary/global tokens: player, hp_cur, hp_max, res, rc_sum, pot_sum, 3 pile_sums
        task_e = self.select_task_emb(obs["select_task"].long().clamp(0, self.select_task_vocab - 1))
        pf_t = obs["player_flt"][..., :self.player_flt_dim].float()
        if self.clean_arch_init:
            zone_t = obs.get("select_zone")
            zone_idx = torch.zeros(B, dtype=torch.long, device=dev) if zone_t is None else zone_t.long().clamp(0, 7)
            zone_e = self.select_zone_emb(zone_idx)
            p_in = torch.cat([task_e, zone_e, pf_t, obs["pile_totals"].float()], dim=-1)
        else:
            p_in = torch.cat([pf_t, task_e, obs["pile_totals"].float()], dim=-1)
        p_tok = (self.player_proj(p_in) + self.role_emb.weight[0]).unsqueeze(1)
        hc_tok = (self.hp_cur_proj(obs["hp_cur_flt"].float()) + self.role_emb.weight[1]).unsqueeze(1)
        hm_tok = (self.hp_max_proj(obs["hp_max_flt"].float()) + self.role_emb.weight[2]).unsqueeze(1)
        res_tok = (self.res_proj(obs["res_flt"].float()) + self.role_emb.weight[3]).unsqueeze(1)

        # Additive summary over relic counters (permutation-invariant, includes 0-stack!)
        rc_id = obs["rcounter_id"].long().clamp(0, C.RELIC_VOCAB - 1)
        rc_valid = self._fast_idx_valid(obs["n_rcounters"].long(), rc_id.shape[1]).unsqueeze(-1)
        rc_re = self.relic_emb(rc_id)
        rc_flt = obs["rcounter_flt"].float()
        rc_e = self.rcounter_proj(torch.cat([rc_re, rc_flt], dim=-1))
        if self.use_flt_adapters:
            rc_e = rc_e + self.rcounter_flt_adapter(rc_flt, rc_re)
        if self.student_nonlinear_entity_heads:
            rc_e = self.rcounter_act(rc_e)
        rc_sum = ((rc_e * rc_valid).sum(dim=1) + self.role_emb.weight[4]).unsqueeze(1)

        # Additive summary over sorted held potions (OBS-1015.6 invariant!)
        pot_id = obs["potion_set_id"].long().clamp(0, C.POTION_VOCAB - 1)
        pot_valid = self._fast_idx_valid(obs["n_potions"].long(), pot_id.shape[1]).unsqueeze(-1)
        pot_e = self.potion_sum_proj(self.potion_emb(pot_id))
        pot_sum = ((pot_e * pot_valid).sum(dim=1) + self.role_emb.weight[5]).unsqueeze(1)

        # Vectorized additive 3-zone pile summaries (hidden draw, discard, exhaust) via single bmm
        pe_id = obs["pile_card_id"].long().clamp(0, C.CARD_VOCAB - 1)
        pe_z = obs["pile_zone"].long().clamp(0, 2)
        pe_valid = self._fast_idx_valid(obs["n_pile_entries"].long(), pe_id.shape[1])
        pe_emb = self.pile_entry_proj(torch.cat([self.card_emb(pe_id), obs["pile_flt"].float()], dim=-1))
        if self.student_nonlinear_entity_heads:
            pe_emb = self.pile_entry_act(pe_emb)
        z_oh = F.one_hot(pe_z, 3).to(dtype=pe_emb.dtype) * pe_valid.unsqueeze(-1).to(dtype=pe_emb.dtype)
        pile_sum3 = torch.bmm(z_oh.transpose(1, 2), pe_emb) + self.role_emb.weight[6:9].unsqueeze(0)

        fixed_tok = torch.cat([p_tok, hc_tok, hm_tok, res_tok, rc_sum, pot_sum, pile_sum3], dim=1)  # [B, 9, ds]
        fixed_valid = torch.ones((B, 9), dtype=torch.bool, device=dev)

        # Dynamic entity tokens: hand, enemies, known_top, stasis, select
        hand_id = obs["hand_id"].long().clamp(0, C.CARD_VOCAB - 1)
        H = hand_id.shape[1]
        hand_ce = self.card_emb(hand_id)
        hand_flt = obs["hand_flt"].float()
        hand_tok = self.hand_proj(torch.cat([hand_ce, hand_flt], dim=-1)) + self.role_emb.weight[9]
        if self.use_flt_adapters:
            hand_tok = hand_tok + self.hand_flt_adapter(hand_flt, hand_ce)
        hand_valid = self._fast_idx_valid(obs["n_hand"].long(), H)

        en_int = obs["enemy_int"].long()
        E = en_int.shape[1]
        en_me = self.monster_emb(en_int[..., 0].clamp(0, C.MONSTER_VOCAB - 1))
        en_ie = self.intent_emb(en_int[..., 4].clamp(0, C.INTENT_VOCAB - 1))
        en_flt = obs["enemy_flt"].float()
        en_vec = torch.cat([
            en_me,
            self.move_emb(en_int[..., 1].clamp(0, C.MOVE_VOCAB - 1)),
            self.move_emb(en_int[..., 2].clamp(0, C.MOVE_VOCAB - 1)),
            self.move_emb(en_int[..., 3].clamp(0, C.MOVE_VOCAB - 1)),
            en_ie,
            en_flt,
        ], dim=-1)
        en_slots = self._arange[:E].clamp(0, 4)
        en_tok = self.enemy_proj(en_vec) + self.enemy_slot_emb(en_slots).unsqueeze(0) + self.role_emb.weight[10]
        if self.use_flt_adapters:
            en_tok = en_tok + self.enemy_flt_adapter(en_flt, torch.cat([en_me, en_ie], dim=-1))
        en_valid = self._fast_idx_valid(obs["n_enemies"].long(), E)

        top_id = obs["known_top_id"].long().clamp(0, C.CARD_VOCAB - 1)
        KT = top_id.shape[1]
        top_pos = self._arange[:KT].clamp(0, 7)
        top_tok = (
            self.known_top_proj(torch.cat([self.card_emb(top_id), obs["known_top_flt"].float()], dim=-1))
            + self.known_top_pos_emb(top_pos).unsqueeze(0)
            + self.role_emb.weight[11]
        )
        top_valid = self._fast_idx_valid(obs["n_known_top"].long(), KT)

        st_id = obs["stasis_id"].long().clamp(0, C.CARD_VOCAB - 1)
        ST = st_id.shape[1]
        st_tok = self.stasis_proj(torch.cat([self.card_emb(st_id), obs["stasis_flt"].float()], dim=-1)) + self.role_emb.weight[12]
        st_valid = self._fast_idx_valid(obs["n_stasis"].long(), ST)

        # Only append select tokens if any row in the batch is in CARD_SELECT!
        if has_sel is None:
            has_sel = bool((obs["n_select"] > 0).any().item())
        if has_sel:
            sel_id = obs["select_id"].long().clamp(0, C.CARD_VOCAB - 1)
            SL = sel_id.shape[1]
            sel_tok = self.select_proj(torch.cat([self.card_emb(sel_id), obs["select_flt"].float()], dim=-1)) + self.role_emb.weight[13]
            sel_valid = self._fast_idx_valid(obs["n_select"].long(), SL)
            x = torch.cat([fixed_tok, hand_tok, en_tok, top_tok, st_tok, sel_tok], dim=1)
            dyn_valid = torch.cat([fixed_valid, hand_valid, en_valid, top_valid, st_valid, sel_valid], dim=1)
        else:
            SL = 0
            x = torch.cat([fixed_tok, hand_tok, en_tok, top_tok, st_tok], dim=1)
            dyn_valid = torch.cat([fixed_valid, hand_valid, en_valid, top_valid, st_valid], dim=1)

        if isinstance(student_prefix, IndexedStudentPrefix):
            n = self.n_layers
            row_q_len = ((9 + H + E + KT + ST) + obs["n_select"].to(torch.int32)) if has_sel else None
            for i, blk in enumerate(self.blocks):
                x = blk(
                    x,
                    indexed_prefix=(
                        student_prefix.kv_bank[:, i],
                        student_prefix.kv_bank[:, n + i],
                        student_prefix.s_valid_bank,
                        student_prefix.slot_idx,
                        student_prefix.slot_s_len,
                        dyn_valid,
                        row_q_len,
                    ),
                )
            x = self.final_norm(x)
        else:
            key_valid = torch.cat([student_prefix.s_valid, dyn_valid], dim=1)
            allow = _make_safe_key_mask(key_valid)

            comp_sb = self.__dict__.get("_compiled_train_blocks") if (self.training and B >= 2) else None
            if comp_sb is not None:
                warmed = self.__dict__.get("_compiled_train_warmed")
                if warmed is not None and "_compiled_train_blocks" not in warmed:
                    import torch._dynamo as _dynamo
                    _dynamo.mark_dynamic(x, 0)
                    _dynamo.mark_dynamic(x, 1)
                    _dynamo.mark_dynamic(allow, 0)
                    _dynamo.mark_dynamic(allow, 3)
                    for t in student_prefix.k_layers:
                        _dynamo.mark_dynamic(t, 0)
                        _dynamo.mark_dynamic(t, 2)
                    for t in student_prefix.v_layers:
                        _dynamo.mark_dynamic(t, 0)
                        _dynamo.mark_dynamic(t, 2)
                    warmed.add("_compiled_train_blocks")
                x = comp_sb(x, allow, *student_prefix.k_layers, *student_prefix.v_layers)
            else:
                for i, blk in enumerate(self.blocks):
                    x = blk(x, attn_mask=allow, prefix_kv=(student_prefix.k_layers[i], student_prefix.v_layers[i]))
                x = self.final_norm(x)

        p_out = x[:, 0]
        res_out = x[:, 3]
        h_out = x[:, 9 : 9 + H]
        e_out = x[:, 9 + H : 9 + H + E]
        sel_out = x[:, 9 + H + E + KT + ST :] if has_sel else None

        # Value head (FP32 HL-Gauss)
        v_logits = self.value_head.forward_logits(torch.cat([p_out, res_out], dim=-1))
        v_mean, _ = self.value_head.expectation_and_std(v_logits)

        # Factorized atomic action policy head (pre-projected on H/E/5 slots before gathering [B, K] scalars!)
        verb = obs["legal_verb"].long().clamp(0, 7)
        src = obs["legal_src"].long()
        tgt = obs["legal_tgt"].long()
        K = verb.shape[1]
        a_valid = self._fast_idx_valid(obs["n_legal"].long(), K)

        end_sc = self.end_head(p_out).float()          # [B, 1]
        conf_sc = self.confirm_head(p_out).float()     # [B, 1]

        h_idx = src.clamp(0, max(0, H - 1))
        e_idx = tgt.clamp(0, max(0, E - 1))

        play_u_h = self.play_untargeted_head(h_out).squeeze(-1).float()   # [B, H]
        play_src_h = self.play_src_head(h_out).squeeze(-1).float()        # [B, H]
        play_tgt_e = self.play_tgt_head(e_out).squeeze(-1).float()        # [B, E]
        play_bilin = torch.bmm(self.play_q(h_out).float(), self.play_k(e_out).float().transpose(1, 2)) * self.inv_sqrt_d  # [B, H, E]
        play_u = play_u_h.gather(1, h_idx)
        play_t = (
            play_src_h.gather(1, h_idx)
            + play_tgt_e.gather(1, e_idx)
            + play_bilin.reshape(B, H * E).gather(1, h_idx * E + e_idx)
        )

        pot_ids = obs["pot_phys_id"].long().clamp(0, C.POTION_VOCAB - 1)  # [B, P_slots]
        P_slots = pot_ids.shape[1]
        p_slot = src.clamp(0, max(0, P_slots - 1))
        p_feat_s = self.pot_act_enc(torch.cat([self.potion_emb(pot_ids), p_out.unsqueeze(1).expand(B, P_slots, ds)], dim=-1))
        if self.student_nonlinear_entity_heads:
            p_feat_s = self.pot_act_mlp(p_feat_s)
        pot_u_s = self.pot_untargeted_head(p_feat_s).squeeze(-1).float()  # [B, P_slots]
        pot_src_s = self.pot_src_head(p_feat_s).squeeze(-1).float()       # [B, P_slots]
        pot_tgt_e = self.pot_tgt_head(e_out).squeeze(-1).float()          # [B, E]
        pot_bilin = torch.bmm(self.pot_q(p_feat_s).float(), self.pot_k(e_out).float().transpose(1, 2)) * self.inv_sqrt_d  # [B, P_slots, E]
        pot_u = pot_u_s.gather(1, p_slot)
        pot_t = (
            pot_src_s.gather(1, p_slot)
            + pot_tgt_e.gather(1, e_idx)
            + pot_bilin.reshape(B, P_slots * E).gather(1, p_slot * E + e_idx)
        )

        if has_sel and sel_out is not None and SL > 0:
            s_idx = src.clamp(0, SL - 1)
            sel_sc = self.select_head(sel_out).squeeze(-1).float().gather(1, s_idx)
        else:
            sel_sc = torch.zeros((B, K), dtype=torch.float32, device=dev)

        logits = torch.zeros((B, K), dtype=torch.float32, device=dev)
        logits = torch.where(verb == 0, end_sc.expand(B, K), logits)
        logits = torch.where(verb == 1, play_u, logits)
        logits = torch.where(verb == 2, play_t, logits)
        logits = torch.where(verb == 3, pot_u, logits)
        logits = torch.where(verb == 4, pot_t, logits)
        logits = torch.where(verb == 5, sel_sc, logits)
        logits = torch.where(verb == 6, conf_sc.expand(B, K), logits)
        logits = logits.masked_fill(~a_valid, -1e9)

        return {
            "logits": logits,
            "legal_mask": a_valid,
            "value_logits": v_logits,
            "value": v_mean,
        }


class AgentV2(nn.Module):
    """Combined Whole-Game TeacherV2 + Static-KV SearchNetV2."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.teacher = TeacherV2(cfg)
        self.student = SearchNetV2(cfg)

    def split_param_groups(
        self,
    ) -> tuple[list[nn.Parameter], list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]]:
        """Split params into (teacher_muon, student_muon, teacher_adam, student_adam)."""
        t_muon: list[nn.Parameter] = []
        s_muon: list[nn.Parameter] = []
        muon_ids: set[int] = set()
        for blocks in (self.teacher.blocks, self.teacher.fusion_blocks):
            for blk in blocks:
                for p in (blk.qkv.weight, blk.proj.weight, blk.w13.weight, blk.w2.weight):
                    muon_ids.add(id(p))
                    t_muon.append(p)
        for blk in self.student.blocks:
            for p in (blk.qkv.weight, blk.proj.weight, blk.w13.weight, blk.w2.weight):
                muon_ids.add(id(p))
                s_muon.append(p)
        t_adam = [p for p in self.teacher.parameters() if p.requires_grad and id(p) not in muon_ids]
        s_adam = [p for p in self.student.parameters() if p.requires_grad and id(p) not in muon_ids]
        return t_muon, s_muon, t_adam, s_adam

    def muon_and_adam_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Split 2D Transformer block matrices for Float32Muon vs remaining params for AdamW."""
        t_muon, s_muon, t_adam, s_adam = self.split_param_groups()
        return t_muon + s_muon, t_adam + s_adam


def load_v2_checkpoint_agent(
    ckpt_path: str | object,
    device: torch.device,
    *,
    character: str | None = None,
    override_upper_slot_invariant: bool | None = None,
) -> tuple[AgentV2, dict, ModelConfig, str]:
    """Unified V2 checkpoint loader with automatic legacy v21 (120/22) shape inference.

    Returns `(agent, ckpt, mcfg, resolved_character)` in eval mode.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    char = (character or str(ckpt.get("config", {}).get("character", "ironclad"))).lower()
    m_raw = dict(ckpt.get("config", {}).get("model", {}))
    if "budget_tiers" in m_raw:
        m_raw["budget_tiers"] = tuple(tuple(x) for x in m_raw["budget_tiers"])
    m_raw = {k: v for k, v in m_raw.items() if k in ModelConfig.__dataclass_fields__}
    sd = ckpt["agent"] if "agent" in ckpt else ckpt["model"]
    if m_raw.get("select_task_vocab") is None and "teacher.select_task_emb.weight" in sd:
        m_raw["select_task_vocab"] = int(sd["teacher.select_task_emb.weight"].shape[0])
    if m_raw.get("player_flt_dim") is None:
        if "teacher.player_proj.flt_proj.weight" in sd:
            m_raw["player_flt_dim"] = int(sd["teacher.player_proj.flt_proj.weight"].shape[1]) - 3
        elif "teacher.player_proj.weight" in sd:
            m_raw["player_flt_dim"] = int(sd["teacher.player_proj.weight"].shape[1]) - 35
    if override_upper_slot_invariant is not None:
        m_raw["upper_slot_invariant"] = bool(override_upper_slot_invariant)
    mcfg = ModelConfig(**m_raw)
    agent = AgentV2(mcfg).to(device)
    agent.load_state_dict(sd)
    agent.eval()
    return agent, ckpt, mcfg, char
