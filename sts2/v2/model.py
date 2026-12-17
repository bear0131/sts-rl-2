"""Upgraded Whole-Game TeacherV2 + Fast Static-KV Dual-Head SearchNetV2."""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
from torch import nn
import torch.nn.functional as F

import sts_v2_native as C
from .config import ModelConfig
from .prefix_attn import indexed_prefix_sdpa
from .varlen_attn import VarlenAttnMeta, VarlenPrefixCache, build_prefix_csr, varlen_block_attn
from .hl_gauss import HLGaussHead


def _to_autocast_dtype(x: torch.Tensor) -> torch.Tensor:
    """Keep the residual stream in the active CUDA autocast dtype (e.g. BF16) instead of FP32."""
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return x.to(dtype=torch.get_autocast_dtype("cuda"))
    return x


@dataclass
class PrefixCache:
    """Cached per-layer Static Prefix (S) K/V + optional final hidden states + validity mask."""
    s_hidden: torch.Tensor | None       # [B, S, d_model] or None when Student is unused
    k_layers: list[torch.Tensor]        # list of [B, H, S, hd]
    v_layers: list[torch.Tensor]        # list of [B, H, S, hd]
    s_valid: torch.Tensor               # [B, S] bool

    def gather(self, indices: torch.Tensor) -> "PrefixCache":
        return PrefixCache(
            s_hidden=None if self.s_hidden is None else self.s_hidden.index_select(0, indices),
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

    def forward_varlen(
        self,
        x_1d: torch.Tensor,
        meta: VarlenAttnMeta,
        prefix_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        return_kv: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """1D ragged (unpadded) forward over `[N_tok, D]` active tokens using 5-block varlen attention."""
        N_tok, D = x_1d.shape
        q, k, v = self.qkv(self.norm1(x_1d)).chunk(3, dim=-1)
        q = self.q_norm(q.view(N_tok, self.n_heads, self.head_dim))
        k = self.k_norm(k.view(N_tok, self.n_heads, self.head_dim))
        v = v.view(N_tok, self.n_heads, self.head_dim)

        pk = prefix_kv[0].to(dtype=k.dtype) if prefix_kv is not None else None
        pv = prefix_kv[1].to(dtype=v.dtype) if prefix_kv is not None else None
        y = varlen_block_attn(q, k, v, meta, pk=pk, pv=pv)
        x_1d = x_1d + self.proj(y.reshape(N_tok, D))

        u, g = self.w13(self.norm2(x_1d)).chunk(2, dim=-1)
        x_1d = x_1d + self.w2(F.silu(u) * g)
        if return_kv:
            return x_1d, k, v
        return x_1d


class MapDAGEncoderV2(nn.Module):
    """Fast BF16-friendly bidirectional DAG encoder over the 15x7 Slay the Spire map.

    Propagates downstream room/burning-elite summaries upward (row 14 -> 0) and
    upstream path context downward (row 0 -> 14) along actual map edges.
    """

    def __init__(self, room_emb: nn.Embedding, d_model: int, d_hidden: int | None = None):
        super().__init__()
        self.room_emb = room_emb
        dh = d_hidden or max(64, d_model // 2)
        self.dh = dh
        # Non-edge features: x,y,cur,choice,reach (5) + burning, 4 buffs (5) = 10
        self.node_in = nn.Sequential(
            SplitTokenProj(room_emb.embedding_dim, 10, dh),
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
        # Keep MapDAGEncoderV2 out of BF16 autocast on both CUDA and CPU (USER-fbcb65b1):
        # avoids 14-step cast churn while fusing upward (13->0) and downward (0->13) sweeps.
        dev_type = "cuda" if map_room.is_cuda else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            B = map_room.shape[0]
            dh = self.dh
            r_emb = self.room_emb(map_room.long().clamp(0, C.ROOM_VOCAB - 1))
            node_scalars = torch.cat([map_flt[..., :5], map_flt[..., 12:17]], dim=-1).float()
            node_out = self.node_in(torch.cat([r_emb, node_scalars], dim=-1))
            dt = node_out.dtype
            active = (map_room > 0).to(dt).unsqueeze(-1)  # [B, 105, 1]
            base = (node_out * active).view(B, 15, 7, dh)
            edges = map_flt[..., 5:12].view(B, 15, 7, 7).to(dt)
            active_grid = active.view(B, 15, 7, 1)

            e_up = edges / edges.sum(dim=-1, keepdim=True).clamp_min(1.0)
            e_t = edges.transpose(2, 3)
            e_dn = e_t / e_t.sum(dim=-1, keepdim=True).clamp_min(1.0)

            w_up_base = self.up_upd.weight[:, :dh].to(dt)
            w_up_msg = self.up_upd.weight[:, dh:].to(dt) @ self.up_msg.weight.to(dt)
            b_up = self.up_upd.bias.to(dt) if self.up_upd.bias is not None else None
            base_up = F.linear(base, w_up_base, b_up)

            w_dn_base = self.dn_upd.weight[:, :dh].to(dt)
            w_dn_msg = self.dn_upd.weight[:, dh:].to(dt) @ self.dn_msg.weight.to(dt)
            b_dn = self.dn_upd.bias.to(dt) if self.dn_upd.bias is not None else None
            base_dn = F.linear(base, w_dn_base, b_dn)

            w_msg_both = torch.stack([w_up_msg.t(), w_dn_msg.t()], dim=0)  # [2, dh, dh]
            nw_both = torch.stack([self.up_norm.weight.to(dt), self.dn_norm.weight.to(dt)], dim=0).view(2, 1, 1, dh)
            eps = self.up_norm.eps

            fut_rows: list[torch.Tensor] = [base[:, 14]] * 15
            dn_rows: list[torch.Tensor] = [base[:, 0]] * 15
            cur = torch.stack([base[:, 14], base[:, 0]], dim=0)  # [2, B, 7, dh]
            for k in range(14):
                r_up = 13 - k
                r_dn = k + 1
                e_step = torch.stack([e_up[:, r_up], e_dn[:, k]], dim=0).reshape(2 * B, 7, 7)
                agg = torch.bmm(e_step, cur.reshape(2 * B, 7, dh)).view(2, B * 7, dh)
                msg = torch.bmm(agg, w_msg_both).view(2, B, 7, dh)
                b_proj = torch.stack([base_up[:, r_up], base_dn[:, r_dn]], dim=0)
                pre = F.silu(b_proj + msg)
                h = F.rms_norm(pre, (dh,), None, eps).to(dt) * nw_both
                b_cur = torch.stack([base[:, r_up], base[:, r_dn]], dim=0)
                a_cur = torch.stack([active_grid[:, r_up], active_grid[:, r_dn]], dim=0)
                cur = (b_cur + h) * a_cur
                fut_rows[r_up] = cur[0]
                dn_rows[r_dn] = cur[1]
            future = torch.stack(fut_rows, dim=1)
            down = torch.stack(dn_rows, dim=1)

            merged = torch.cat([base, future, down], dim=-1).view(B, 105, dh * 3)
            return self.out_proj(merged) * active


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
        flt_target_std: float = 0.75,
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
    embed_std: float = 0.25,
    flt_target_std: float = 0.75,
) -> None:
    """Apply V2-ARCH-INIT / V2-MRI-RESCALE O(1) matched-scale embeddings and zero-bias projections."""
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


def _make_safe_mask(allow: torch.Tensor, *, inplace: bool = False) -> torch.Tensor:
    """Guarantee every query row attends to at least key 0 (prevents all-False NaN in SDPA)."""
    # allow: [B, 1, Q, K] bool
    if not inplace:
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


def _pad_dim1_min2(t: torch.Tensor) -> torch.Tensor:
    """Ensure dim 1 has size >= 2 so Dynamo dynamic=True compiles once without 0/1 specialization."""
    if t.shape[1] >= 2:
        return t
    pad = [0, 0] * (t.ndim - 2) + [0, 2 - t.shape[1]]
    return F.pad(t, pad)


class TeacherV2(nn.Module):
    """Unified Whole-Game A20+Heart Teacher with Static Prefix KV caching,
    unbiased scalar value head, decoupled Combat/Upper heads, Dual-Path Prior +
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
        self.compact_map_prefix = bool(getattr(cfg, "compact_map_prefix", False))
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
        native_meta_dim = int(getattr(C, "CARD_META_DIM", 0))
        self.card_meta_dim = int(cfg.card_meta_dim) if getattr(cfg, "card_meta_dim", None) is not None else native_meta_dim
        if self.card_meta_dim > 0:
            if not hasattr(C, "card_static_meta_table"):
                raise RuntimeError(
                    f"TeacherV2 requires card_meta_dim={self.card_meta_dim} but native module lacks card_static_meta_table(); rebuild sts_v2_native."
                )
            meta_tbl = torch.from_numpy(C.card_static_meta_table()).float()
            if meta_tbl.shape[-1] != self.card_meta_dim:
                raise RuntimeError(f"CARD_META_DIM mismatch: table has {meta_tbl.shape[-1]}, config wants {self.card_meta_dim}")
            self.register_buffer("_card_meta_table", meta_tbl, persistent=False)
        else:
            self._card_meta_table = None
        self.select_task_emb = nn.Embedding(self.select_task_vocab, 32)
        self.neow_bonus_emb = nn.Embedding(C.NEOW_BONUS_VOCAB, 32)
        self.neow_drawback_emb = nn.Embedding(C.NEOW_DRAWBACK_VOCAB, 16)
        self.role_emb = nn.Embedding(self.NUM_ROLES, d)

        # Static S encoders (all internal-medicine fixes built in directly, no switches)
        self.phase_emb = nn.Embedding(4, 16)
        self.char_emb = nn.Embedding(6, 16)
        self.screen_emb = nn.Embedding(12, 24)
        self.rstage_emb = nn.Embedding(8, 16)
        self.seltype_emb = nn.Embedding(12, 16)
        run_emb_dim = 16 + 16 + 48 + 24 + 48 + 16 + 16
        self.run_proj = SplitTokenProj(run_emb_dim, C.RUN_FLT_DIM, d)
        self.deck_proj = SplitTokenProj(128, C.DECK_FLT_DIM + self.card_meta_dim, d, upg_idx=0)
        self.relic_proj = nn.Linear(64, d)
        self.map_dag = MapDAGEncoderV2(self.room_emb, d)

        # Dynamic Resource R encoders (shared identically across Upper, Combat, Exit!)
        self.hp_cur_proj = nn.Linear(3, d)
        self.hp_max_proj = nn.Linear(3, d)
        self.res_proj = nn.Linear(C.RES_FLT_DIM, d)
        self.rcounter_proj = SplitTokenProj(64, C.RCOUNTER_FLT_DIM, d)
        self.potion_res_proj = nn.Linear(64, d)  # NO slot position -> OBS-1015.6 invariant!

        # Combat Board B encoders
        self.select_zone_emb = nn.Embedding(8, 16)
        self.player_proj = SplitTokenProj(32 + 16, self.player_flt_dim + 3, d, flt_target_std=1.80)
        self.hand_proj = SplitTokenProj(128, C.HAND_FLT_DIM, d, upg_idx=0)
        self.enemy_slot_emb = nn.Embedding(5, d)
        en_emb_dim = 64 + 48 * 3 + 16
        self.enemy_proj = SplitTokenProj(en_emb_dim, C.ENEMY_FLT_DIM, d)
        self.known_top_pos_emb = nn.Embedding(C.MAX_KNOWN_TOP, d)  # Exact order of known draw pile top!
        self.known_top_proj = SplitTokenProj(128, C.KNOWN_TOP_FLT_DIM, d, upg_idx=0)
        self.stasis_proj = SplitTokenProj(128, C.STASIS_FLT_DIM, d, upg_idx=0)
        self.pile_zone_emb = nn.Embedding(3, 16)
        self.pile_proj = SplitTokenProj(128 + 16, C.PILE_FLT_DIM, d, upg_idx=1)
        self.select_proj = SplitTokenProj(128, C.SELECT_FLT_DIM, d, upg_idx=0)

        # Combat Action A_raw encoders (verb + entity gather + engine-computed action consequences)
        self.combat_verb_emb = nn.Embedding(8, d)
        self.combat_act_flt_proj = nn.Linear(C.COMBAT_ACT_FLT_DIM, d)
        self.pot_act_proj = nn.Linear(64, d)
        self.pot_slot_act_emb = nn.Embedding(5, d)

        # Upper Screen Objects & Actions encoders
        self.upper_kind_emb = nn.Embedding(24, 32)
        self.upper_obj_ent1_card = nn.Linear(128, d, bias=False)
        self.upper_obj_ent1_relic = nn.Linear(64, d, bias=False)
        self.upper_obj_ent1_pot = nn.Linear(64, d, bias=False)
        self.upper_obj_ent1_misc = nn.Embedding(64, d)
        self.upper_obj_ent2_misc = nn.Embedding(64, 32)
        self.upper_obj_ent1_event = nn.Linear(48, d, bias=False)
        self.upper_obj_neow_bonus = nn.Linear(32, d, bias=False)
        self.upper_obj_neow_drawback = nn.Linear(16, d, bias=False)
        self.upper_obj_ent2_card = nn.Linear(128, d, bias=False)
        self.upper_obj_ent2_relic = nn.Linear(64, d, bias=False)
        self.upper_obj_ent2_pot = nn.Linear(64, d, bias=False)
        if self.card_meta_dim > 0:
            self.upper_obj_card_meta_proj = nn.Linear(self.card_meta_dim, d, bias=False)
            self.combat_card_meta_proj = nn.Linear(self.card_meta_dim, d, bias=False)
        else:
            self.upper_obj_card_meta_proj = None
            self.combat_card_meta_proj = None
        # +1 explicit card-upgrade boolean for CARD_REWARD / SHOP_CARD / CARD_SELECT / card-event options
        self.upper_obj_base = SplitTokenProj(32 + 32, C.UPPER_OBJ_FLT_DIM + 1, d)
        self.upper_act_id_emb = nn.Embedding(C.NUM_UPPER_ACTIONS, d)
        self.register_buffer("_upper_canon_aid", _build_upper_canon_aid(C.NUM_UPPER_ACTIONS), persistent=False)

        # Learned value readout token (isolated from action block A, O(1) RMS matching input tokens)
        self.value_token = nn.Parameter(torch.randn(1, 1, d) * 0.50)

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

        # Distributional HL-Gauss Value Head (FP32, Farebrother et al., ICML 2024)
        self.value_head = HLGaussHead(
            d_in=d,
            d_hidden=d,
            n_bins=int(getattr(cfg, "value_n_bins", 64)),
            v_min=float(getattr(cfg, "value_v_min", -0.05)),
            v_max=float(getattr(cfg, "value_v_max", 1.85)),
            sigma_ratio=float(getattr(cfg, "value_sigma_ratio", 0.75)),
            symlog_scale=float(getattr(cfg, "value_symlog_scale", 0.0)),
        )

        # Optional AlphaDefect-style training-only combat outcome head: [fight_won_logit, post_fight_hp_frac]
        self.combat_aux_head: nn.Module | None = None
        if bool(getattr(cfg, "combat_aux_head", False)):
            self.combat_aux_head = nn.Sequential(
                FastRMSNorm(d),
                nn.Linear(d, d // 2),
                nn.SiLU(),
                nn.Linear(d // 2, 2),
            )
            nn.init.normal_(self.combat_aux_head[-1].weight, std=0.02)
            nn.init.zeros_(self.combat_aux_head[-1].bias)

        # Learned Adaptive Search-Budget Controller (detached from game backbone)
        self.num_budget_tiers = len(cfg.budget_tiers)
        self.budget_head = nn.Sequential(
            FastRMSNorm(d + 7),
            nn.Linear(d + 7, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, self.num_budget_tiers),
        )
        nn.init.zeros_(self.budget_head[-1].weight)
        nn.init.zeros_(self.budget_head[-1].bias)

        # Direct Map-DAG node -> MAP action binding (matched to O(1) ~0.50 token RMS after FastRMSNorm)
        self.map_act_norm = FastRMSNorm(d)
        self.map_act_proj = nn.Linear(d, d, bias=False)
        nn.init.normal_(self.map_act_proj.weight, mean=0.0, std=0.50 / math.sqrt(d))

        # Direct selectScreenType -> CARD_SELECT (kind==16) object/action binding
        self.card_sel_task_emb = nn.Embedding(12, d)

        # V2-MRI-RESCALE: scale Pre-Norm residual output projections by 1/sqrt(2*L)
        res_scale = 1.0 / math.sqrt(2.0 * max(1, cfg.n_layers))
        for blk in self.blocks:
            with torch.no_grad():
                blk.proj.weight.mul_(res_scale)
                blk.w2.weight.mul_(res_scale)
        if len(self.fusion_blocks) > 0:
            fusion_res_scale = 1.0 / math.sqrt(2.0 * len(self.fusion_blocks))
            for blk in self.fusion_blocks:
                with torch.no_grad():
                    blk.proj.weight.mul_(fusion_res_scale)
                    blk.w2.weight.mul_(fusion_res_scale)
        # Match MapDAGEncoderV2 output scale to O(1) deck/relic token projections (~0.50 RMS)
        nn.init.normal_(self.map_dag.out_proj[-1].weight, mean=0.0, std=0.50 / math.sqrt(d))
        if self.map_dag.out_proj[-1].bias is not None:
            nn.init.zeros_(self.map_dag.out_proj[-1].bias)

        flt_projs: list[nn.Linear] = [
            self.hp_cur_proj,
            self.hp_max_proj,
            self.res_proj,
            self.combat_act_flt_proj,
        ]
        if self.upper_obj_card_meta_proj is not None:
            flt_projs.append(self.upper_obj_card_meta_proj)
        if self.combat_card_meta_proj is not None:
            flt_projs.append(self.combat_card_meta_proj)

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
            pure_flt_projs=tuple(flt_projs),
        )

    def _role(self, idx: int, device: torch.device) -> torch.Tensor:
        return self.role_emb.weight[idx].to(device=device)

    def _run_fp32_head(self, head: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Run a non-bottleneck output/projection head in full FP32 (forward and backward)."""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return head(x.float())

    def _final_norm_fp32(self, x: torch.Tensor) -> torch.Tensor:
        """Run final readout normalization in full FP32 before entering output heads."""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return self.final_norm(x.float())

    def _build_static_tokens(
        self,
        obs: dict[str, torch.Tensor],
        return_map_grid: bool = False,
        map_max_len: int | None = None,
        *,
        _inline_map_dag: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=obs["run_int"].device.type, enabled=False):
            return self._build_static_tokens_fp32(
                obs, return_map_grid=return_map_grid, map_max_len=map_max_len, _inline_map_dag=_inline_map_dag
            )

    def _build_static_tokens_fp32(
        self,
        obs: dict[str, torch.Tensor],
        return_map_grid: bool = False,
        map_max_len: int | None = None,
        *,
        _inline_map_dag: bool = False,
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
        run_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        deck_id = obs["deck_id"].long().clamp(0, C.CARD_VOCAB - 1)
        deck_flt = obs["deck_flt"].float()
        deck_ce = self.card_emb(deck_id)
        if self._card_meta_table is not None:
            deck_upg = (deck_flt[..., 0] > 0.01).long()
            deck_meta = self._card_meta_table[deck_id, deck_upg]
            deck_flt_in = torch.cat([deck_flt, deck_meta], dim=-1)
        else:
            deck_flt_in = deck_flt
        deck_tok = self.deck_proj(torch.cat([deck_ce, deck_flt_in], dim=-1)) + self._role(self.ROLE_DECK, dev)
        deck_valid = _idx_valid(obs["n_deck"].long(), deck_id.shape[1])

        relic_id = obs["relic_id"].long().clamp(0, C.RELIC_VOCAB - 1)
        relic_tok = self.relic_proj(self.relic_emb(relic_id)) + self._role(self.ROLE_RELIC, dev)
        relic_valid = _idx_valid(obs["n_relics"].long(), relic_id.shape[1])

        map_room = obs["map_room"].long().clamp(0, C.ROOM_VOCAB - 1)
        map_flt = obs["map_flt"].float()
        map_valid_full = map_room > 0
        if self.compact_map_prefix:
            cur_m = map_valid_full & (map_flt[..., 2] > 0.5)
            choice_m = map_valid_full & (map_flt[..., 3] > 0.5)
            reach_m = map_valid_full & (map_flt[..., 4] > 0.5)
            rel_m = cur_m | choice_m | reach_m
            # Zero out unreachable/already-passed map nodes BEFORE MapDAGEncoderV2 so neither
            # the upward nor downward message-passing path can leak dead-branch run-ID barcodes.
            map_room_in = torch.where(rel_m, map_room, torch.zeros_like(map_room))
            map_flt_in = map_flt * rel_m.to(map_flt.dtype).unsqueeze(-1)
        else:
            map_room_in = map_room
            map_flt_in = map_flt
        if _inline_map_dag:
            comp_dag = None
            warmed = None
            wkey = ""
        elif self.training:
            comp_dag = self.__dict__.get("_compiled_train_map_dag")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_map_dag"
        else:
            comp_dag = self.__dict__.get("_compiled_map_dag")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_map_dag"
        if B < 2:
            comp_dag = None
        if comp_dag is not None:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(map_room_in, 0)
                _dynamo.mark_dynamic(map_flt_in, 0)
                warmed.add(wkey)
            map_tok_full = comp_dag(map_room_in, map_flt_in) + self._role(self.ROLE_MAP, dev)
        else:
            map_tok_full = self.map_dag(map_room_in, map_flt_in) + self._role(self.ROLE_MAP, dev)
        if self.compact_map_prefix:
            has_cur = cur_m.any(dim=1, keepdim=True)
            has_choice = choice_m.any(dim=1, keepdim=True)
            has_reach = reach_m.any(dim=1, keepdim=True)
            # Token 1: current node DAG summary (or row-0 legal choices at floor 0, or reach)
            m1 = torch.where(has_cur, cur_m, torch.where(has_choice, choice_m, reach_m))
            v1 = m1.any(dim=1, keepdim=True)
            # Token 2: strictly remaining reachable subgraph (NEVER falls back to whole-map barcode at Row 14 / Boss!)
            m2 = reach_m
            v2 = has_reach
            mf = map_tok_full.float()
            w1 = m1.float().unsqueeze(-1)
            w2 = m2.float().unsqueeze(-1)
            tok1 = ((mf * w1).sum(dim=1) / w1.sum(dim=1).clamp_min(1.0)).to(map_tok_full.dtype)
            tok2 = ((mf * w2).sum(dim=1) / w2.sum(dim=1).clamp_min(1.0)).to(map_tok_full.dtype)
            map_tok = torch.stack([tok1, tok2], dim=1)
            map_valid = torch.cat([v1, v2], dim=1)
        else:
            map_tok, map_valid = _pack_active_tokens(map_tok_full, map_valid_full, max_len=map_max_len)

        s_tok = torch.cat([run_tok, deck_tok, relic_tok, map_tok], dim=1)
        s_valid = torch.cat([run_valid, deck_valid, relic_valid, map_valid], dim=1)
        if return_map_grid:
            return s_tok, s_valid, map_tok_full
        return s_tok, s_valid

    def _build_resource_tokens(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=obs["hp_cur_flt"].device.type, enabled=False):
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
            rc_valid = _idx_valid(obs["n_rcounters"].long(), rc_id.shape[1])

            # OBS-1015.6: slot-invariant sorted potion set!
            pot_id = obs["potion_set_id"].long().clamp(0, C.POTION_VOCAB - 1)
            pot_tok = self.potion_res_proj(self.potion_emb(pot_id)) + self._role(self.ROLE_POTION, dev)
            pot_valid = _idx_valid(obs["n_potions"].long(), pot_id.shape[1])

            r_tok = torch.cat([hp_cur, hp_max, res_base, rc_tok, pot_tok], dim=1)
            r_valid = torch.cat([base_valid, rc_valid, pot_valid], dim=1)
            return r_tok, r_valid

    def _build_resource_tokens_core(
        self,
        hp_cur_flt: torch.Tensor,
        hp_max_flt: torch.Tensor,
        res_flt: torch.Tensor,
        rcounter_id: torch.Tensor,
        rcounter_flt: torch.Tensor,
        n_rcounters: torch.Tensor,
        potion_set_id: torch.Tensor,
        n_potions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        obs = {
            "hp_cur_flt": hp_cur_flt,
            "hp_max_flt": hp_max_flt,
            "res_flt": res_flt,
            "rcounter_id": rcounter_id,
            "rcounter_flt": rcounter_flt,
            "n_rcounters": n_rcounters,
            "potion_set_id": potion_set_id,
            "n_potions": n_potions,
        }
        return self._build_resource_tokens(obs)

    def _build_resource_tokens_fast(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=obs["hp_cur_flt"].device.type, enabled=False):
            comp_rt = self.__dict__.get("_compiled_train_res_tok" if self.training else "_compiled_res_tok")
            if (
                comp_rt is not None
                and obs["hp_cur_flt"].shape[0] >= 2
                and obs["rcounter_id"].shape[1] >= 1
                and obs["potion_set_id"].shape[1] >= 1
            ):
                warmed = self.__dict__.get("_compiled_train_warmed" if self.training else "_compiled_warmed")
                wkey = "_compiled_train_res_tok" if self.training else "_compiled_res_tok"
                args = (
                    obs["hp_cur_flt"],
                    obs["hp_max_flt"],
                    obs["res_flt"],
                    _pad_dim1_min2(obs["rcounter_id"]),
                    _pad_dim1_min2(obs["rcounter_flt"]),
                    obs["n_rcounters"],
                    _pad_dim1_min2(obs["potion_set_id"]),
                    obs["n_potions"],
                )
                if warmed is not None and wkey not in warmed:
                    import torch._dynamo as _dynamo
                    for a in args:
                        _dynamo.mark_dynamic(a, 0)
                    for idx_d1 in (3, 4, 6):
                        _dynamo.mark_dynamic(args[idx_d1], 1)
                    warmed.add(wkey)
                return comp_rt(*args)
            return self._build_resource_tokens(obs)

    def _build_static_tokens_compact_core(
        self,
        run_int: torch.Tensor,
        run_flt: torch.Tensor,
        deck_id: torch.Tensor,
        deck_flt: torch.Tensor,
        n_deck: torch.Tensor,
        relic_id: torch.Tensor,
        n_relics: torch.Tensor,
        map_room: torch.Tensor,
        map_flt: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs = {
            "run_int": run_int, "run_flt": run_flt,
            "deck_id": deck_id, "deck_flt": deck_flt, "n_deck": n_deck,
            "relic_id": relic_id, "n_relics": n_relics,
            "map_room": map_room, "map_flt": map_flt,
        }
        return self._build_static_tokens(obs, return_map_grid=True, _inline_map_dag=True)

    def _build_static_tokens_fast(
        self,
        obs: dict[str, torch.Tensor],
        *,
        return_map_grid: bool = False,
        map_max_len: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=obs["run_int"].device.type, enabled=False):
            if self.compact_map_prefix:
                comp_st = self.__dict__.get("_compiled_train_static_tok" if self.training else "_compiled_static_tok")
                if (
                    comp_st is not None
                    and obs["run_int"].shape[0] >= 2
                    and obs["deck_id"].shape[1] >= 1
                    and obs["relic_id"].shape[1] >= 1
                ):
                    warmed = self.__dict__.get("_compiled_train_warmed" if self.training else "_compiled_warmed")
                    wkey = "_compiled_train_static_tok" if self.training else "_compiled_static_tok"
                    args = (
                        obs["run_int"], obs["run_flt"],
                        _pad_dim1_min2(obs["deck_id"]), _pad_dim1_min2(obs["deck_flt"]), obs["n_deck"],
                        _pad_dim1_min2(obs["relic_id"]), obs["n_relics"],
                        obs["map_room"], obs["map_flt"],
                    )
                    if warmed is not None and wkey not in warmed:
                        import torch._dynamo as _dynamo
                        for a in args:
                            _dynamo.mark_dynamic(a, 0)
                        _dynamo.mark_dynamic(args[2], 1)
                        _dynamo.mark_dynamic(args[3], 1)
                        _dynamo.mark_dynamic(args[5], 1)
                        warmed.add(wkey)
                    s_tok, s_valid, map_tok_full = comp_st(*args)
                    if return_map_grid:
                        return s_tok, s_valid, map_tok_full
                    return s_tok, s_valid
            return self._build_static_tokens(obs, return_map_grid=return_map_grid, map_max_len=map_max_len)

    def encode_prefix(
        self,
        prefix_obs: dict[str, torch.Tensor],
        map_max_len: int | None = None,
        *,
        need_hidden: bool = True,
        s_max_len: int | None = None,
    ) -> PrefixCache:
        """Encode Static Prefix S once per combat room and cache K/V across all layers."""
        x, s_valid = self._build_static_tokens_fast(prefix_obs, map_max_len=map_max_len)
        # Pack active static tokens (block 0 set; run_tok at idx 0 is always valid and preserved by stable sort).
        if x.shape[1] > 2:
            s_max = (
                max(2, int(s_valid.sum(dim=1).max().item()))
                if s_max_len is None
                else max(2, int(s_max_len))
            )
            if s_max < x.shape[1]:
                x, s_valid = _pack_active_tokens(x, s_valid, max_len=s_max)
        x = _to_autocast_dtype(x)
        # Bidirectional attention within S, broadcastable [B, 1, 1, S] mask
        allow = _make_safe_key_mask(s_valid)

        if self.training:
            comp_pb = self.__dict__.get("_compiled_train_prefix_blocks")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_prefix_blocks"
        else:
            comp_pb = self.__dict__.get("_compiled_prefix_blocks")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_prefix_blocks"
        if x.shape[0] < 2:
            comp_pb = None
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
                s_hidden=out[0] if need_hidden else None,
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
        return PrefixCache(s_hidden=x if need_hidden else None, k_layers=k_layers, v_layers=v_layers, s_valid=s_valid)

    def forward_exit(
        self,
        prefix: PrefixCache,
        res_obs: dict[str, torch.Tensor],
        return_hidden: bool = False,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """Evaluate post-combat exit anchor value reusing cached Static S KV."""
        r_tok, r_valid = self._build_resource_tokens(res_obs)
        B, R, D = r_tok.shape
        dev = r_tok.device
        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        x = _to_autocast_dtype(torch.cat([r_tok, v_tok], dim=1))  # [B, R+1, D]
        Q = R + 1
        S = prefix.s_valid.shape[1]

        # Keys are [S, R, V]; R attends to [S, R], V attends to [S, R, V]
        key_valid = torch.cat([prefix.s_valid, r_valid, v_valid], dim=1)  # [B, S+R+1]
        allow = key_valid[:, None, None, :].expand(B, 1, Q, S + Q).clone()
        allow[:, :, :R, S + R] = False  # R does not attend to value_token
        allow = _make_safe_mask(allow, inplace=True)

        if self.training:
            comp_cb = self.__dict__.get("_compiled_train_combat_blocks")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_combat_blocks"
        else:
            comp_cb = self.__dict__.get("_compiled_combat_blocks")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_combat_blocks"
        if B < 2:
            comp_cb = None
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
            h_val = x[:, -1]
        else:
            for i, blk in enumerate(self.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(prefix.k_layers[i], prefix.v_layers[i]))
            h_val = self.final_norm(x[:, -1])
        v_logits = self.value_head.forward_logits(h_val)
        v_pred, _ = self.value_head.expectation_and_std(v_logits)
        if return_hidden and return_logits:
            return v_pred, h_val, v_logits
        if return_hidden:
            return v_pred, h_val
        if return_logits:
            return v_pred, v_logits
        return v_pred

    def _build_upper_objects(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=obs["obj_kind"].device.type, enabled=False):
            return self._build_upper_objects_fp32(obs)

    def _build_upper_objects_fp32(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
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
        if self._card_meta_table is not None and self.upper_obj_card_meta_proj is not None:
            e1_upg = (flt[..., 1] > 0.01).long()
            e1_card = e1_card + self.upper_obj_card_meta_proj(self._card_meta_table[ent1.clamp(0, C.CARD_VOCAB - 1), e1_upg])
        e1_relic = self.upper_obj_ent1_relic(self.relic_emb(ent1.clamp(0, C.RELIC_VOCAB - 1)))
        e1_pot = self.upper_obj_ent1_pot(self.potion_emb(ent1.clamp(0, C.POTION_VOCAB - 1)))
        e1_misc = self.upper_obj_ent1_misc(ent1.clamp(0, 63))

        kind_e = self.upper_kind_emb(kind)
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
        # Route ent2 semantically for Event card/relic/potion options & Neow drawbacks
        ev_tag = flt[..., 3]
        is_ev_card = is_event & (ev_tag > 0.5) & (ev_tag < 1.5)
        is_ev_relic = is_event & (ev_tag > 1.5) & (ev_tag < 2.5)
        is_ev_pot = is_event & (ev_tag > 2.5)
        is_ent2_semantic = is_neow | is_ev_card | is_ev_relic | is_ev_pot
        e2_card = self.upper_obj_ent2_card(self.card_emb(ent2.clamp(0, C.CARD_VOCAB - 1)))
        if self._card_meta_table is not None and self.upper_obj_card_meta_proj is not None:
            e2_upg = (flt[..., 4] > 0.01).long()
            e2_card = e2_card + self.upper_obj_card_meta_proj(self._card_meta_table[ent2.clamp(0, C.CARD_VOCAB - 1), e2_upg])
        e2_sem = (
            self.upper_obj_neow_drawback(self.neow_drawback_emb(ent2.clamp(0, C.NEOW_DRAWBACK_VOCAB - 1))) * is_neow.unsqueeze(-1)
            + e2_card * is_ev_card.unsqueeze(-1)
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
        obj_tok = base + e1 + self._role(self.ROLE_UPPER_OBJ, dev)
        seltype = obs["run_int"][:, 6].long().clamp(0, 11)
        is_cs = (kind == 16).to(obj_tok.dtype).unsqueeze(-1)
        obj_tok = obj_tok + self.card_sel_task_emb(seltype).unsqueeze(1) * is_cs
        obj_valid = _idx_valid(obs["n_obj"].long(), kind.shape[1])
        return obj_tok, obj_valid

    def _build_upper_dyn_core(
        self,
        map_tok_full: torch.Tensor,
        run_int: torch.Tensor,
        hp_cur_flt: torch.Tensor, hp_max_flt: torch.Tensor, res_flt: torch.Tensor,
        rcounter_id: torch.Tensor, rcounter_flt: torch.Tensor, n_rcounters: torch.Tensor,
        potion_set_id: torch.Tensor, n_potions: torch.Tensor,
        obj_kind: torch.Tensor, obj_ent1: torch.Tensor, obj_ent2: torch.Tensor, obj_flt: torch.Tensor, n_obj: torch.Tensor,
        legal_action_id: torch.Tensor, legal_obj_idx: torch.Tensor, n_legal: torch.Tensor,
    ):
        with torch.amp.autocast(device_type=run_int.device.type, enabled=False):
            obs = {
                "run_int": run_int,
                "hp_cur_flt": hp_cur_flt, "hp_max_flt": hp_max_flt, "res_flt": res_flt,
                "rcounter_id": rcounter_id, "rcounter_flt": rcounter_flt, "n_rcounters": n_rcounters,
                "potion_set_id": potion_set_id, "n_potions": n_potions,
                "obj_kind": obj_kind, "obj_ent1": obj_ent1, "obj_ent2": obj_ent2, "obj_flt": obj_flt, "n_obj": n_obj,
            }
            r_tok, r_valid = self._build_resource_tokens(obs)
            o_tok, o_valid = self._build_upper_objects(obs)
            B, O, D = o_tok.shape
            dev = o_tok.device
            legal_aid = legal_action_id.long().clamp(0, C.NUM_UPPER_ACTIONS - 1)
            legal_oidx = legal_obj_idx.long().clamp(0, O - 1)
            K = legal_aid.shape[1]
            a_valid = _idx_valid(n_legal.long(), K)
            gathered_obj = o_tok.gather(1, legal_oidx.unsqueeze(-1).expand(B, K, D))
            emb_aid = self._upper_canon_aid[legal_aid]
            a_tok = gathered_obj + self.upper_act_id_emb(emb_aid) + self._role(self.ROLE_ACTION, dev)
            g_kind = obj_kind.long().gather(1, legal_oidx)
            g_ent1 = obj_ent1.long().gather(1, legal_oidx)
            g_y_flt = obj_flt[..., 1].float().gather(1, legal_oidx)
            is_map_node = (g_kind == 1) & (legal_aid < 7) & (g_ent1 != 7) & a_valid
            map_y = torch.round(g_y_flt * 14.0).long().clamp(0, 14)
            map_idx = map_y * 7 + legal_aid.clamp(0, 6)
            node_h = map_tok_full.gather(1, map_idx.unsqueeze(-1).expand(B, K, D))
            a_tok = a_tok + self.map_act_proj(self.map_act_norm(node_h.float())) * is_map_node.to(a_tok.dtype).unsqueeze(-1)
            return r_tok, r_valid, o_tok, o_valid, a_tok, a_valid

    def forward_upper(
        self,
        upper_obs: dict[str, torch.Tensor],
        map_max_len: int | None = None,
        *,
        s_max_len: int | None = None,
        r_max_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full forward for upper (overworld) screens."""
        s_tok, s_valid, map_tok_full = self._build_static_tokens_fast(upper_obs, return_map_grid=True, map_max_len=map_max_len)
        if s_tok.shape[1] > 2:
            s_max = (
                max(2, int(s_valid.sum(dim=1).max().item()))
                if s_max_len is None
                else max(2, int(s_max_len))
            )
            if s_max < s_tok.shape[1]:
                s_tok, s_valid = _pack_active_tokens(s_tok, s_valid, max_len=s_max)
        B, S, D = s_tok.shape
        dev = s_tok.device

        comp_ut = self.__dict__.get("_compiled_train_upper_tok" if self.training else "_compiled_upper_tok")
        if (
            comp_ut is not None
            and B >= 2
            and upper_obs["obj_kind"].shape[1] >= 1
            and upper_obs["legal_action_id"].shape[1] >= 1
            and upper_obs["rcounter_id"].shape[1] >= 1
            and upper_obs["potion_set_id"].shape[1] >= 1
        ):
            warmed = self.__dict__.get("_compiled_train_warmed" if self.training else "_compiled_warmed")
            wkey = "_compiled_train_upper_tok" if self.training else "_compiled_upper_tok"
            u_args = (
                map_tok_full, upper_obs["run_int"],
                upper_obs["hp_cur_flt"], upper_obs["hp_max_flt"], upper_obs["res_flt"],
                _pad_dim1_min2(upper_obs["rcounter_id"]), _pad_dim1_min2(upper_obs["rcounter_flt"]), upper_obs["n_rcounters"],
                _pad_dim1_min2(upper_obs["potion_set_id"]), upper_obs["n_potions"],
                _pad_dim1_min2(upper_obs["obj_kind"]), _pad_dim1_min2(upper_obs["obj_ent1"]), _pad_dim1_min2(upper_obs["obj_ent2"]), _pad_dim1_min2(upper_obs["obj_flt"]), upper_obs["n_obj"],
                _pad_dim1_min2(upper_obs["legal_action_id"]), _pad_dim1_min2(upper_obs["legal_obj_idx"]), upper_obs["n_legal"],
            )
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                for a in u_args:
                    _dynamo.mark_dynamic(a, 0)
                for idx_d1 in (5, 6, 8, 10, 11, 12, 13, 15, 16):
                    _dynamo.mark_dynamic(u_args[idx_d1], 1)
                warmed.add(wkey)
            r_tok, r_valid, o_tok, o_valid, a_tok, a_valid = comp_ut(*u_args)
            orig_k = upper_obs["legal_action_id"].shape[1]
            if a_tok.shape[1] != orig_k:
                a_tok = a_tok[:, :orig_k]
                a_valid = a_valid[:, :orig_k]
            R = r_tok.shape[1]
            O = o_tok.shape[1]
            K = a_tok.shape[1]
        else:
            r_tok, r_valid = self._build_resource_tokens(upper_obs)
            o_tok, o_valid = self._build_upper_objects(upper_obs)
            R = r_tok.shape[1]
            O = o_tok.shape[1]
            legal_aid = upper_obs["legal_action_id"].long().clamp(0, C.NUM_UPPER_ACTIONS - 1)
            legal_oidx = upper_obs["legal_obj_idx"].long().clamp(0, max(0, O - 1))
            K = legal_aid.shape[1]
            a_valid = _idx_valid(upper_obs["n_legal"].long(), K)
            gathered_obj = o_tok.gather(1, legal_oidx.unsqueeze(-1).expand(B, K, D))
            emb_aid = self._upper_canon_aid[legal_aid]
            a_tok = gathered_obj + self.upper_act_id_emb(emb_aid) + self._role(self.ROLE_ACTION, dev)
            if O > 0:
                g_kind = upper_obs["obj_kind"].long().gather(1, legal_oidx)
                g_ent1 = upper_obs["obj_ent1"].long().gather(1, legal_oidx)
                g_y_flt = upper_obs["obj_flt"][..., 1].float().gather(1, legal_oidx)
                is_map_node = (g_kind == 1) & (legal_aid < 7) & (g_ent1 != 7) & a_valid
                map_y = torch.round(g_y_flt * 14.0).long().clamp(0, 14)
                map_idx = map_y * 7 + legal_aid.clamp(0, 6)
                node_h = map_tok_full.gather(1, map_idx.unsqueeze(-1).expand(B, K, D))
                a_tok = a_tok + self.map_act_proj(self.map_act_norm(node_h)) * is_map_node.to(a_tok.dtype).unsqueeze(-1)

        if r_tok.shape[1] > 3:
            r_max = (
                max(3, int(r_valid.sum(dim=1).max().item()))
                if r_max_len is None
                else max(3, int(r_max_len))
            )
            if r_max < r_tok.shape[1]:
                r_tok, r_valid = _pack_active_tokens(r_tok, r_valid, max_len=r_max)
                R = r_tok.shape[1]

        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        x = _to_autocast_dtype(torch.cat([s_tok, r_tok, o_tok, a_tok, v_tok], dim=1))
        all_valid = torch.cat([s_valid, r_valid, o_valid, a_valid, v_valid], dim=1)
        T = S + R + O + K + 1

        # Block-causal mask with strict critic isolation (V never attends to A!)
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
        allow = _make_safe_mask(allow, inplace=True)

        if self.training:
            comp_ub = self.__dict__.get("_compiled_train_upper_blocks")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_upper_blocks"
        else:
            comp_ub = self.__dict__.get("_compiled_upper_blocks")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_upper_blocks"
        if B < 2:
            comp_ub = None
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

        logits = self._run_fp32_head(self.upper_policy_head, h_act).squeeze(-1)
        logits = logits.masked_fill(~a_valid, -1e9)
        v_logits = self.value_head.forward_logits(h_val)
        v_pred, v_std, v_probs = self.value_head.expectation_std_and_probs(v_logits)
        return {
            "logits": logits,
            "legal_mask": a_valid,
            "value": v_pred,
            "value_logits": v_logits,
            "value_probs": v_probs,
            "value_std": v_std,
        }

    def _build_combat_board_tokens(
        self,
        obs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=obs["player_flt"].device.type, enabled=False):
            return self._build_combat_board_tokens_fp32(obs)

    def _build_combat_board_tokens_fp32(
        self,
        obs: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = obs["player_flt"].shape[0]
        dev = obs["player_flt"].device

        task_e = self.select_task_emb(obs["select_task"].long().clamp(0, self.select_task_vocab - 1))
        pf_t = obs["player_flt"][..., :self.player_flt_dim].float()
        zone_t = obs.get("select_zone")
        zone_idx = torch.zeros(B, dtype=torch.long, device=dev) if zone_t is None else zone_t.long().clamp(0, 7)
        zone_e = self.select_zone_emb(zone_idx)
        p_vec = torch.cat([task_e, zone_e, pf_t, obs["pile_totals"].float()], dim=-1)
        p_tok = (self.player_proj(p_vec) + self._role(self.ROLE_PLAYER, dev)).unsqueeze(1)
        p_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        hand_id = obs["hand_id"].long().clamp(0, C.CARD_VOCAB - 1)
        hand_flt = obs["hand_flt"].float()
        hand_ce = self.card_emb(hand_id)
        hand_tok = self.hand_proj(torch.cat([hand_ce, hand_flt], dim=-1)) + self._role(self.ROLE_HAND, dev)
        if self._card_meta_table is not None and self.combat_card_meta_proj is not None:
            hand_upg = (hand_flt[..., 0] > 0.01).long()
            hand_tok = hand_tok + self.combat_card_meta_proj(self._card_meta_table[hand_id, hand_upg])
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
        enemy_valid = _idx_valid(obs["n_enemies"].long(), E)

        top_id = obs["known_top_id"].long().clamp(0, C.CARD_VOCAB - 1)
        top_flt = obs["known_top_flt"].float()
        KT = top_id.shape[1]
        top_pos = torch.arange(KT, device=dev).clamp(0, C.MAX_KNOWN_TOP - 1)
        top_tok = (
            self.known_top_proj(torch.cat([self.card_emb(top_id), top_flt], dim=-1))
            + self.known_top_pos_emb(top_pos).unsqueeze(0)
            + self._role(self.ROLE_KNOWN_TOP, dev)
        )
        if self._card_meta_table is not None and self.combat_card_meta_proj is not None:
            top_tok = top_tok + self.combat_card_meta_proj(self._card_meta_table[top_id, (top_flt[..., 0] > 0.01).long()])
        top_valid = _idx_valid(obs["n_known_top"].long(), KT)

        st_id = obs["stasis_id"].long().clamp(0, C.CARD_VOCAB - 1)
        st_flt = obs["stasis_flt"].float()
        st_tok = self.stasis_proj(torch.cat([self.card_emb(st_id), st_flt], dim=-1)) + self._role(self.ROLE_STASIS, dev)
        if self._card_meta_table is not None and self.combat_card_meta_proj is not None:
            st_tok = st_tok + self.combat_card_meta_proj(self._card_meta_table[st_id, (st_flt[..., 0] > 0.01).long()])
        st_valid = _idx_valid(obs["n_stasis"].long(), st_id.shape[1])

        pile_id = obs["pile_card_id"].long().clamp(0, C.CARD_VOCAB - 1)
        pile_flt = obs["pile_flt"].float()
        pile_z = self.pile_zone_emb(obs["pile_zone"].long().clamp(0, 2))
        pile_tok = self.pile_proj(torch.cat([self.card_emb(pile_id), pile_z, pile_flt], dim=-1)) + self._role(self.ROLE_PILE, dev)
        if self._card_meta_table is not None and self.combat_card_meta_proj is not None:
            pile_tok = pile_tok + self.combat_card_meta_proj(self._card_meta_table[pile_id, (pile_flt[..., 1] > 0.01).long()])
        pile_valid = _idx_valid(obs["n_pile_entries"].long(), pile_id.shape[1])

        sel_id = obs["select_id"].long().clamp(0, C.CARD_VOCAB - 1)
        sel_flt = obs["select_flt"].float()
        sel_tok = self.select_proj(torch.cat([self.card_emb(sel_id), sel_flt], dim=-1)) + self._role(self.ROLE_SELECT, dev)
        if self._card_meta_table is not None and self.combat_card_meta_proj is not None:
            sel_not_skip = (sel_flt[..., 3] < 0.5).to(sel_tok.dtype).unsqueeze(-1)
            sel_tok = sel_tok + self.combat_card_meta_proj(self._card_meta_table[sel_id, (sel_flt[..., 0] > 0.01).long()]) * sel_not_skip
        sel_valid = _idx_valid(obs["n_select"].long(), sel_id.shape[1])

        b_tok = torch.cat([p_tok, hand_tok, enemy_tok, top_tok, st_tok, pile_tok, sel_tok], dim=1)
        b_valid = torch.cat([p_valid, hand_valid, enemy_valid, top_valid, st_valid, pile_valid, sel_valid], dim=1)
        return b_tok, b_valid, hand_tok, enemy_tok, sel_tok

    def _build_combat_dyn_core(
        self,
        player_flt: torch.Tensor, pile_totals: torch.Tensor, select_task: torch.Tensor, select_zone: torch.Tensor,
        hand_id: torch.Tensor, hand_flt: torch.Tensor, n_hand: torch.Tensor,
        enemy_int: torch.Tensor, enemy_flt: torch.Tensor, n_enemies: torch.Tensor,
        known_top_id: torch.Tensor, known_top_flt: torch.Tensor, n_known_top: torch.Tensor,
        stasis_id: torch.Tensor, stasis_flt: torch.Tensor, n_stasis: torch.Tensor,
        pile_card_id: torch.Tensor, pile_zone: torch.Tensor, pile_flt: torch.Tensor, n_pile_entries: torch.Tensor,
        select_id: torch.Tensor, select_flt: torch.Tensor, n_select: torch.Tensor,
        hp_cur_flt: torch.Tensor, hp_max_flt: torch.Tensor, res_flt: torch.Tensor,
        rcounter_id: torch.Tensor, rcounter_flt: torch.Tensor, n_rcounters: torch.Tensor,
        potion_set_id: torch.Tensor, n_potions: torch.Tensor,
        legal_verb: torch.Tensor, legal_src: torch.Tensor, legal_tgt: torch.Tensor, n_legal: torch.Tensor,
        pot_phys_id: torch.Tensor, legal_act_flt: torch.Tensor,
    ):
        with torch.amp.autocast(device_type=player_flt.device.type, enabled=False):
            obs = {
                "player_flt": player_flt, "pile_totals": pile_totals, "select_task": select_task, "select_zone": select_zone,
                "hand_id": hand_id, "hand_flt": hand_flt, "n_hand": n_hand,
                "enemy_int": enemy_int, "enemy_flt": enemy_flt, "n_enemies": n_enemies,
                "known_top_id": known_top_id, "known_top_flt": known_top_flt, "n_known_top": n_known_top,
                "stasis_id": stasis_id, "stasis_flt": stasis_flt, "n_stasis": n_stasis,
                "pile_card_id": pile_card_id, "pile_zone": pile_zone, "pile_flt": pile_flt, "n_pile_entries": n_pile_entries,
                "select_id": select_id, "select_flt": select_flt, "n_select": n_select,
                "hp_cur_flt": hp_cur_flt, "hp_max_flt": hp_max_flt, "res_flt": res_flt,
                "rcounter_id": rcounter_id, "rcounter_flt": rcounter_flt, "n_rcounters": n_rcounters,
                "potion_set_id": potion_set_id, "n_potions": n_potions,
            }
            b_tok, b_valid, hand_tok, enemy_tok, sel_tok = self._build_combat_board_tokens(obs)
            r_tok, r_valid = self._build_resource_tokens(obs)
            B, _, D = b_tok.shape
            dev = b_tok.device

            verb = legal_verb.long().clamp(0, 7)
            src = legal_src.long()
            tgt = legal_tgt.long()
            K = verb.shape[1]
            a_valid = _idx_valid(n_legal.long(), K)

            a_tok = self.combat_verb_emb(verb) + self._role(self.ROLE_ACTION, dev)
            is_play = (verb == 1) | (verb == 2)
            is_pot = (verb == 3) | (verb == 4)
            is_pick = (verb == 5)
            has_tgt = (verb == 2) | (verb == 4)

            h_idx = src.clamp(0, hand_tok.shape[1] - 1)
            a_tok = a_tok + hand_tok.gather(1, h_idx.unsqueeze(-1).expand(B, K, D)) * is_play.unsqueeze(-1)
            p_slot = src.clamp(0, 4)
            p_id = pot_phys_id.long().clamp(0, C.POTION_VOCAB - 1).gather(1, p_slot)
            a_tok = a_tok + (self.pot_act_proj(self.potion_emb(p_id)) + self.pot_slot_act_emb(p_slot)) * is_pot.unsqueeze(-1)
            s_idx = src.clamp(0, sel_tok.shape[1] - 1)
            a_tok = a_tok + sel_tok.gather(1, s_idx.unsqueeze(-1).expand(B, K, D)) * is_pick.unsqueeze(-1)
            e_idx = tgt.clamp(0, enemy_tok.shape[1] - 1)
            a_tok = a_tok + enemy_tok.gather(1, e_idx.unsqueeze(-1).expand(B, K, D)) * has_tgt.unsqueeze(-1)
            a_tok = a_tok + self.combat_act_flt_proj(legal_act_flt.float())
            return b_tok, b_valid, r_tok, r_valid, a_tok, a_valid

    def forward_combat_prior(
        self,
        prefix: PrefixCache,
        combat_obs: dict[str, torch.Tensor],
        *,
        return_combat_aux: bool = False,
        br_max_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Combat forward WITHOUT search features -> produces strong prior_logits + V + action_hidden."""
        comp_ct = self.__dict__.get("_compiled_train_combat_tok" if self.training else "_compiled_combat_tok")
        if (
            comp_ct is not None
            and combat_obs["player_flt"].shape[0] >= 2
            and combat_obs["hand_id"].shape[1] >= 1
            and combat_obs["enemy_int"].shape[1] >= 1
            and combat_obs["known_top_id"].shape[1] >= 1
            and combat_obs["stasis_id"].shape[1] >= 1
            and combat_obs["pile_card_id"].shape[1] >= 1
            and combat_obs["select_id"].shape[1] >= 1
            and combat_obs["rcounter_id"].shape[1] >= 1
            and combat_obs["potion_set_id"].shape[1] >= 1
            and combat_obs["legal_verb"].shape[1] >= 1
        ):
            warmed = self.__dict__.get("_compiled_train_warmed" if self.training else "_compiled_warmed")
            wkey = "_compiled_train_combat_tok" if self.training else "_compiled_combat_tok"
            B_c = combat_obs["player_flt"].shape[0]
            dev = combat_obs["player_flt"].device
            sel_z = combat_obs.get("select_zone")
            if sel_z is None:
                sel_z = torch.zeros(B_c, dtype=torch.long, device=dev)
            c_args = (
                combat_obs["player_flt"], combat_obs["pile_totals"], combat_obs["select_task"], sel_z,
                _pad_dim1_min2(combat_obs["hand_id"]), _pad_dim1_min2(combat_obs["hand_flt"]), combat_obs["n_hand"],
                _pad_dim1_min2(combat_obs["enemy_int"]), _pad_dim1_min2(combat_obs["enemy_flt"]), combat_obs["n_enemies"],
                _pad_dim1_min2(combat_obs["known_top_id"]), _pad_dim1_min2(combat_obs["known_top_flt"]), combat_obs["n_known_top"],
                _pad_dim1_min2(combat_obs["stasis_id"]), _pad_dim1_min2(combat_obs["stasis_flt"]), combat_obs["n_stasis"],
                _pad_dim1_min2(combat_obs["pile_card_id"]), _pad_dim1_min2(combat_obs["pile_zone"]), _pad_dim1_min2(combat_obs["pile_flt"]), combat_obs["n_pile_entries"],
                _pad_dim1_min2(combat_obs["select_id"]), _pad_dim1_min2(combat_obs["select_flt"]), combat_obs["n_select"],
                combat_obs["hp_cur_flt"], combat_obs["hp_max_flt"], combat_obs["res_flt"],
                _pad_dim1_min2(combat_obs["rcounter_id"]), _pad_dim1_min2(combat_obs["rcounter_flt"]), combat_obs["n_rcounters"],
                _pad_dim1_min2(combat_obs["potion_set_id"]), combat_obs["n_potions"],
                _pad_dim1_min2(combat_obs["legal_verb"]), _pad_dim1_min2(combat_obs["legal_src"]), _pad_dim1_min2(combat_obs["legal_tgt"]), combat_obs["n_legal"],
                combat_obs["pot_phys_id"], _pad_dim1_min2(combat_obs["legal_act_flt"]),
            )
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                for a in c_args:
                    _dynamo.mark_dynamic(a, 0)
                for idx_d1 in (4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 18, 20, 21, 26, 27, 29, 31, 32, 33, 36):
                    _dynamo.mark_dynamic(c_args[idx_d1], 1)
                warmed.add(wkey)
            b_tok, b_valid, r_tok, r_valid, a_tok, a_valid = comp_ct(*c_args)
            orig_k = combat_obs["legal_verb"].shape[1]
            if a_tok.shape[1] != orig_k:
                a_tok = a_tok[:, :orig_k]
                a_valid = a_valid[:, :orig_k]
            B, NB, D = b_tok.shape
            NR = r_tok.shape[1]
            S = prefix.s_valid.shape[1]
            K = a_tok.shape[1]
        else:
            b_tok, b_valid, hand_tok, enemy_tok, sel_tok = self._build_combat_board_tokens(combat_obs)
            r_tok, r_valid = self._build_resource_tokens(combat_obs)
            B, NB, D = b_tok.shape
            NR = r_tok.shape[1]
            S = prefix.s_valid.shape[1]
            dev = b_tok.device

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
            a_tok = a_tok + hand_tok.gather(1, h_idx.unsqueeze(-1).expand(B, K, D)) * is_play.unsqueeze(-1)
            p_slot = src.clamp(0, 4)
            p_id = combat_obs["pot_phys_id"].long().clamp(0, C.POTION_VOCAB - 1).gather(1, p_slot)
            a_tok = a_tok + (self.pot_act_proj(self.potion_emb(p_id)) + self.pot_slot_act_emb(p_slot)) * is_pot.unsqueeze(-1)
            s_idx = src.clamp(0, max(0, sel_tok.shape[1] - 1))
            a_tok = a_tok + sel_tok.gather(1, s_idx.unsqueeze(-1).expand(B, K, D)) * is_pick.unsqueeze(-1)
            e_idx = tgt.clamp(0, max(0, enemy_tok.shape[1] - 1))
            a_tok = a_tok + enemy_tok.gather(1, e_idx.unsqueeze(-1).expand(B, K, D)) * has_tgt.unsqueeze(-1)
            a_tok = a_tok + self.combat_act_flt_proj(combat_obs["legal_act_flt"].float())

        # Pack active [b_tok, r_tok] tokens (all in attention block 1, no seq-position dependence;
        # player token at idx 0 is always valid and strictly preserved at idx 0 by stable=True).
        br_tok = torch.cat([b_tok, r_tok], dim=1)
        br_valid = torch.cat([b_valid, r_valid], dim=1)
        br_max = (
            max(4, int(br_valid.sum(dim=1).max().item()))
            if br_max_len is None
            else max(4, int(br_max_len))
        )
        if br_max < br_tok.shape[1]:
            br_tok, br_valid = _pack_active_tokens(br_tok, br_valid, max_len=br_max)
        NBR = br_tok.shape[1]

        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        x = _to_autocast_dtype(torch.cat([br_tok, a_tok, v_tok], dim=1))
        Q = NBR + K + 1
        key_valid = torch.cat([prefix.s_valid, br_valid, a_valid, v_valid], dim=1)

        # Block mask over queries [BR, A, V] attending to keys [S, BR, A, V]
        # [BR]   -> attend to [S, BR]
        # [A]    -> attend to [S, BR, A]
        # [V]    -> attend to [S, BR, V] (NEVER A!)
        q_blk = torch.empty(Q, dtype=torch.long, device=dev)
        q_blk[:NBR] = 1
        q_blk[NBR : NBR + K] = 2
        q_blk[NBR + K :] = 3

        k_blk = torch.empty(S + Q, dtype=torch.long, device=dev)
        k_blk[:S] = 0
        k_blk[S : S + NBR] = 1
        k_blk[S + NBR : S + NBR + K] = 2
        k_blk[S + NBR + K :] = 3

        causal = q_blk.unsqueeze(1) >= k_blk.unsqueeze(0)
        causal[NBR + K :, S + NBR : S + NBR + K] = False  # V never sees A!
        allow = causal[None, None, :, :] & key_valid[:, None, None, :]
        allow = _make_safe_mask(allow, inplace=True)

        if self.training:
            comp_cb = self.__dict__.get("_compiled_train_combat_blocks")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_combat_blocks"
        else:
            comp_cb = self.__dict__.get("_compiled_combat_blocks")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_combat_blocks"
        if B < 2:
            comp_cb = None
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
        action_hidden = x[:, NBR : NBR + K]
        h_val = x[:, -1]

        prior_logits = self._run_fp32_head(self.combat_prior_head, action_hidden).squeeze(-1)
        prior_logits = prior_logits.masked_fill(~a_valid, -1e9)
        v_logits = self.value_head.forward_logits(h_val)
        v_pred, v_std, v_probs = self.value_head.expectation_std_and_probs(v_logits)
        out: dict[str, torch.Tensor] = {
            "prior_logits": prior_logits,
            "action_hidden": action_hidden,
            "root_summary": root_summary,
            "legal_mask": a_valid,
            "value": v_pred,
            "value_logits": v_logits,
            "value_probs": v_probs,
            "value_std": v_std,
        }
        if return_combat_aux and self.combat_aux_head is not None:
            with torch.amp.autocast(device_type=h_val.device.type, enabled=False):
                out["combat_aux_out"] = self.combat_aux_head(h_val.float())
        return out

    def encode_prefix_varlen(
        self,
        prefix_obs: dict[str, torch.Tensor],
        map_max_len: int | None = None,
        *,
        need_hidden: bool = False,
        s_max_len: int | None = None,
    ) -> VarlenPrefixCache:
        """Encode Static Prefix S into 1D ragged (unpadded) K/V across all layers."""
        s_tok, s_valid = self._build_static_tokens_fast(prefix_obs, map_max_len=map_max_len)
        U, T_s, D = s_tok.shape
        dev = s_tok.device
        s_lens = s_valid.sum(dim=1, dtype=torch.int32)
        cu_s = torch.zeros(U + 1, dtype=torch.int32, device=dev)
        if U > 0:
            cu_s[1:] = torch.cumsum(s_lens, dim=0, dtype=torch.int32)
        flat_idx = torch.nonzero(s_valid.reshape(-1), as_tuple=False).squeeze(-1)
        x_1d = _to_autocast_dtype(s_tok.reshape(U * T_s, D).index_select(0, flat_idx))
        max_s = T_s if s_max_len is None else min(T_s, max(1, int(s_max_len)))
        max_s_aligned = ((max_s + 31) // 32) * 32 if max_s > 0 else 0

        if self.training:
            comp_vp = self.__dict__.get("_compiled_train_varlen_prefix_blocks")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_varlen_prefix_blocks"
        else:
            comp_vp = self.__dict__.get("_compiled_varlen_prefix_blocks")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_varlen_prefix_blocks"

        if comp_vp is not None and U >= 2 and x_1d.shape[0] >= 2:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(x_1d, 0)
                _dynamo.mark_dynamic(cu_s, 0)
                _dynamo.mark_dynamic(s_lens, 0)
                warmed.add(wkey)
            out = comp_vp(x_1d, cu_s, s_lens, s_lens, s_lens, s_lens, max_s_aligned)
            n = len(self.blocks)
            return VarlenPrefixCache(
                s_hidden=out[0] if need_hidden else None,
                k_layers=list(out[1 : 1 + n]),
                v_layers=list(out[1 + n :]),
                cu_s=cu_s,
                max_s_len=max_s,
            )

        meta = VarlenAttnMeta(
            cu_q=cu_s, b0=s_lens, b1=s_lens, b2=s_lens, b3=s_lens,
            max_q_len=max_s, has_prefix=False,
        )
        k_layers: list[torch.Tensor] = []
        v_layers: list[torch.Tensor] = []
        for blk in self.blocks:
            x_1d, k, v = blk.forward_varlen(x_1d, meta, return_kv=True)
            k_layers.append(k)
            v_layers.append(v)
        return VarlenPrefixCache(
            s_hidden=x_1d if need_hidden else None,
            k_layers=k_layers,
            v_layers=v_layers,
            cu_s=cu_s,
            max_s_len=max_s,
        )

    def forward_upper_varlen(
        self,
        upper_obs: dict[str, torch.Tensor],
        map_max_len: int | None = None,
        *,
        s_max_len: int | None = None,
        r_max_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """1D ragged (unpadded) forward for upper screens; mathematically identical to `forward_upper`."""
        s_tok, s_valid, map_tok_full = self._build_static_tokens_fast(
            upper_obs, return_map_grid=True, map_max_len=map_max_len
        )
        B, S, D = s_tok.shape
        dev = s_tok.device

        comp_ut = self.__dict__.get("_compiled_train_upper_tok" if self.training else "_compiled_upper_tok")
        if (
            comp_ut is not None
            and B >= 2
            and upper_obs["obj_kind"].shape[1] >= 1
            and upper_obs["legal_action_id"].shape[1] >= 1
            and upper_obs["rcounter_id"].shape[1] >= 1
            and upper_obs["potion_set_id"].shape[1] >= 1
        ):
            warmed = self.__dict__.get("_compiled_train_warmed" if self.training else "_compiled_warmed")
            wkey = "_compiled_train_upper_tok" if self.training else "_compiled_upper_tok"
            u_args = (
                map_tok_full, upper_obs["run_int"],
                upper_obs["hp_cur_flt"], upper_obs["hp_max_flt"], upper_obs["res_flt"],
                _pad_dim1_min2(upper_obs["rcounter_id"]), _pad_dim1_min2(upper_obs["rcounter_flt"]), upper_obs["n_rcounters"],
                _pad_dim1_min2(upper_obs["potion_set_id"]), upper_obs["n_potions"],
                _pad_dim1_min2(upper_obs["obj_kind"]), _pad_dim1_min2(upper_obs["obj_ent1"]), _pad_dim1_min2(upper_obs["obj_ent2"]), _pad_dim1_min2(upper_obs["obj_flt"]), upper_obs["n_obj"],
                _pad_dim1_min2(upper_obs["legal_action_id"]), _pad_dim1_min2(upper_obs["legal_obj_idx"]), upper_obs["n_legal"],
            )
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                for a in u_args:
                    _dynamo.mark_dynamic(a, 0)
                for idx_d1 in (5, 6, 8, 10, 11, 12, 13, 15, 16):
                    _dynamo.mark_dynamic(u_args[idx_d1], 1)
                warmed.add(wkey)
            r_tok, r_valid, o_tok, o_valid, a_tok, a_valid = comp_ut(*u_args)
            orig_k = upper_obs["legal_action_id"].shape[1]
            if a_tok.shape[1] != orig_k:
                a_tok = a_tok[:, :orig_k]
                a_valid = a_valid[:, :orig_k]
            R, O, K = r_tok.shape[1], o_tok.shape[1], a_tok.shape[1]
        else:
            r_tok, r_valid = self._build_resource_tokens(upper_obs)
            o_tok, o_valid = self._build_upper_objects(upper_obs)
            R, O = r_tok.shape[1], o_tok.shape[1]
            legal_aid = upper_obs["legal_action_id"].long().clamp(0, C.NUM_UPPER_ACTIONS - 1)
            legal_oidx = upper_obs["legal_obj_idx"].long().clamp(0, max(0, O - 1))
            K = legal_aid.shape[1]
            a_valid = _idx_valid(upper_obs["n_legal"].long(), K)
            gathered_obj = o_tok.gather(1, legal_oidx.unsqueeze(-1).expand(B, K, D))
            emb_aid = self._upper_canon_aid[legal_aid]
            a_tok = gathered_obj + self.upper_act_id_emb(emb_aid) + self._role(self.ROLE_ACTION, dev)
            if O > 0:
                g_kind = upper_obs["obj_kind"].long().gather(1, legal_oidx)
                g_ent1 = upper_obs["obj_ent1"].long().gather(1, legal_oidx)
                g_y_flt = upper_obs["obj_flt"][..., 1].float().gather(1, legal_oidx)
                is_map_node = (g_kind == 1) & (legal_aid < 7) & (g_ent1 != 7) & a_valid
                map_y = torch.round(g_y_flt * 14.0).long().clamp(0, 14)
                map_idx = map_y * 7 + legal_aid.clamp(0, 6)
                node_h = map_tok_full.gather(1, map_idx.unsqueeze(-1).expand(B, K, D))
                a_tok = a_tok + self.map_act_proj(self.map_act_norm(node_h)) * is_map_node.to(a_tok.dtype).unsqueeze(-1)

        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)
        x_cat = torch.cat([s_tok, r_tok, o_tok, a_tok, v_tok], dim=1)
        all_valid = torch.cat([s_valid, r_valid, o_valid, a_valid, v_valid], dim=1)
        T = S + R + O + K + 1

        s_lens = s_valid.sum(dim=1, dtype=torch.int32)
        r_lens = r_valid.sum(dim=1, dtype=torch.int32)
        o_lens = o_valid.sum(dim=1, dtype=torch.int32)
        a_lens = a_valid.sum(dim=1, dtype=torch.int32)
        b0 = s_lens
        b1 = b0 + r_lens
        b2 = b1 + o_lens
        b3 = b2 + a_lens
        q_lens = b3 + 1
        cu_q = torch.zeros(B + 1, dtype=torch.int32, device=dev)
        if B > 0:
            cu_q[1:] = torch.cumsum(q_lens, dim=0, dtype=torch.int32)
        flat_idx = torch.nonzero(all_valid.reshape(-1), as_tuple=False).squeeze(-1)
        x_1d = _to_autocast_dtype(x_cat.reshape(B * T, D).index_select(0, flat_idx))

        s_ub = S if s_max_len is None else min(S, max(1, int(s_max_len)))
        r_ub = R if r_max_len is None else min(R, max(1, int(r_max_len)))
        max_q = s_ub + r_ub + O + K + 1
        max_q_aligned = ((max_q + 31) // 32) * 32 if max_q > 0 else 0

        if self.training:
            comp_vu = self.__dict__.get("_compiled_train_varlen_upper_blocks")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_varlen_upper_blocks"
        else:
            comp_vu = self.__dict__.get("_compiled_varlen_upper_blocks")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_varlen_upper_blocks"

        if comp_vu is not None and B >= 2 and x_1d.shape[0] >= 2:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(x_1d, 0)
                _dynamo.mark_dynamic(cu_q, 0)
                for bt in (b0, b1, b2, b3):
                    _dynamo.mark_dynamic(bt, 0)
                warmed.add(wkey)
            x_1d = comp_vu(x_1d, cu_q, b0, b1, b2, b3, max_q_aligned)
        else:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q, has_prefix=False,
            )
            for blk in self.blocks:
                x_1d = blk.forward_varlen(x_1d, meta)
            x_1d = self._final_norm_fp32(x_1d)

        N_q = x_1d.shape[0]
        h_val = x_1d[(cu_q[1:] - 1).long()]
        if K > 0:
            ar_k = torch.arange(K, dtype=torch.int32, device=dev).unsqueeze(0)
            a_idx = ((cu_q[:-1] + b2).unsqueeze(1) + ar_k).clamp(0, max(0, N_q - 1)).long()
            h_act = x_1d[a_idx] * a_valid.to(x_1d.dtype).unsqueeze(-1)
        else:
            h_act = x_1d.new_zeros((B, 0, D))

        logits = self._run_fp32_head(self.upper_policy_head, h_act).squeeze(-1)
        logits = logits.masked_fill(~a_valid, -1e9)
        v_logits = self.value_head.forward_logits(h_val)
        v_pred, v_std, v_probs = self.value_head.expectation_std_and_probs(v_logits)
        return {
            "logits": logits,
            "legal_mask": a_valid,
            "value": v_pred,
            "value_logits": v_logits,
            "value_probs": v_probs,
            "value_std": v_std,
        }

    def forward_combat_prior_varlen(
        self,
        prefix: VarlenPrefixCache,
        inv_idx: torch.Tensor,
        combat_obs: dict[str, torch.Tensor],
        *,
        return_combat_aux: bool = False,
        br_max_len: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """1D ragged (unpadded) + zero-copy prefix-indexed combat forward; identical to `forward_combat_prior`."""
        comp_ct = self.__dict__.get("_compiled_train_combat_tok" if self.training else "_compiled_combat_tok")
        if (
            comp_ct is not None
            and combat_obs["player_flt"].shape[0] >= 2
            and combat_obs["hand_id"].shape[1] >= 1
            and combat_obs["enemy_int"].shape[1] >= 1
            and combat_obs["known_top_id"].shape[1] >= 1
            and combat_obs["stasis_id"].shape[1] >= 1
            and combat_obs["pile_card_id"].shape[1] >= 1
            and combat_obs["select_id"].shape[1] >= 1
            and combat_obs["rcounter_id"].shape[1] >= 1
            and combat_obs["potion_set_id"].shape[1] >= 1
            and combat_obs["legal_verb"].shape[1] >= 1
        ):
            warmed = self.__dict__.get("_compiled_train_warmed" if self.training else "_compiled_warmed")
            wkey = "_compiled_train_combat_tok" if self.training else "_compiled_combat_tok"
            B_c = combat_obs["player_flt"].shape[0]
            dev = combat_obs["player_flt"].device
            sel_z = combat_obs.get("select_zone")
            if sel_z is None:
                sel_z = torch.zeros(B_c, dtype=torch.long, device=dev)
            c_args = (
                combat_obs["player_flt"], combat_obs["pile_totals"], combat_obs["select_task"], sel_z,
                _pad_dim1_min2(combat_obs["hand_id"]), _pad_dim1_min2(combat_obs["hand_flt"]), combat_obs["n_hand"],
                _pad_dim1_min2(combat_obs["enemy_int"]), _pad_dim1_min2(combat_obs["enemy_flt"]), combat_obs["n_enemies"],
                _pad_dim1_min2(combat_obs["known_top_id"]), _pad_dim1_min2(combat_obs["known_top_flt"]), combat_obs["n_known_top"],
                _pad_dim1_min2(combat_obs["stasis_id"]), _pad_dim1_min2(combat_obs["stasis_flt"]), combat_obs["n_stasis"],
                _pad_dim1_min2(combat_obs["pile_card_id"]), _pad_dim1_min2(combat_obs["pile_zone"]), _pad_dim1_min2(combat_obs["pile_flt"]), combat_obs["n_pile_entries"],
                _pad_dim1_min2(combat_obs["select_id"]), _pad_dim1_min2(combat_obs["select_flt"]), combat_obs["n_select"],
                combat_obs["hp_cur_flt"], combat_obs["hp_max_flt"], combat_obs["res_flt"],
                _pad_dim1_min2(combat_obs["rcounter_id"]), _pad_dim1_min2(combat_obs["rcounter_flt"]), combat_obs["n_rcounters"],
                _pad_dim1_min2(combat_obs["potion_set_id"]), combat_obs["n_potions"],
                _pad_dim1_min2(combat_obs["legal_verb"]), _pad_dim1_min2(combat_obs["legal_src"]), _pad_dim1_min2(combat_obs["legal_tgt"]), combat_obs["n_legal"],
                combat_obs["pot_phys_id"], _pad_dim1_min2(combat_obs["legal_act_flt"]),
            )
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                for a in c_args:
                    _dynamo.mark_dynamic(a, 0)
                for idx_d1 in (4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 18, 20, 21, 26, 27, 29, 31, 32, 33, 36):
                    _dynamo.mark_dynamic(c_args[idx_d1], 1)
                warmed.add(wkey)
            b_tok, b_valid, r_tok, r_valid, a_tok, a_valid = comp_ct(*c_args)
            orig_k = combat_obs["legal_verb"].shape[1]
            if a_tok.shape[1] != orig_k:
                a_tok = a_tok[:, :orig_k]
                a_valid = a_valid[:, :orig_k]
            B, NB, D = b_tok.shape
            NR = r_tok.shape[1]
            K = a_tok.shape[1]
        else:
            b_tok, b_valid, hand_tok, enemy_tok, sel_tok = self._build_combat_board_tokens(combat_obs)
            r_tok, r_valid = self._build_resource_tokens(combat_obs)
            B, NB, D = b_tok.shape
            NR = r_tok.shape[1]
            dev = b_tok.device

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
            a_tok = a_tok + hand_tok.gather(1, h_idx.unsqueeze(-1).expand(B, K, D)) * is_play.unsqueeze(-1)
            p_slot = src.clamp(0, 4)
            p_id = combat_obs["pot_phys_id"].long().clamp(0, C.POTION_VOCAB - 1).gather(1, p_slot)
            a_tok = a_tok + (self.pot_act_proj(self.potion_emb(p_id)) + self.pot_slot_act_emb(p_slot)) * is_pot.unsqueeze(-1)
            s_idx = src.clamp(0, max(0, sel_tok.shape[1] - 1))
            a_tok = a_tok + sel_tok.gather(1, s_idx.unsqueeze(-1).expand(B, K, D)) * is_pick.unsqueeze(-1)
            e_idx = tgt.clamp(0, max(0, enemy_tok.shape[1] - 1))
            a_tok = a_tok + enemy_tok.gather(1, e_idx.unsqueeze(-1).expand(B, K, D)) * has_tgt.unsqueeze(-1)
            a_tok = a_tok + self.combat_act_flt_proj(combat_obs["legal_act_flt"].float())

        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)
        x_cat = torch.cat([b_tok, r_tok, a_tok, v_tok], dim=1)
        all_valid = torch.cat([b_valid, r_valid, a_valid, v_valid], dim=1)
        T = NB + NR + K + 1

        br_lens = b_valid.sum(dim=1, dtype=torch.int32) + r_valid.sum(dim=1, dtype=torch.int32)
        a_lens = a_valid.sum(dim=1, dtype=torch.int32)
        zeros_b = torch.zeros(B, dtype=torch.int32, device=dev)
        b0 = zeros_b
        b1 = zeros_b
        b2 = br_lens
        b3 = br_lens + a_lens
        q_lens = b3 + 1
        cu_q = torch.zeros(B + 1, dtype=torch.int32, device=dev)
        if B > 0:
            cu_q[1:] = torch.cumsum(q_lens, dim=0, dtype=torch.int32)
        flat_idx = torch.nonzero(all_valid.reshape(-1), as_tuple=False).squeeze(-1)
        x_1d = _to_autocast_dtype(x_cat.reshape(B * T, D).index_select(0, flat_idx))

        inv_i32 = inv_idx.to(dtype=torch.int32).contiguous()
        U = int(prefix.cu_s.shape[0]) - 1
        u_off, u_ids = build_prefix_csr(inv_i32, U)

        br_ub = (NB + NR) if br_max_len is None else min(NB + NR, max(4, int(br_max_len)))
        max_q = br_ub + K + 1
        max_q_aligned = ((max_q + 31) // 32) * 32 if max_q > 0 else 0
        max_s_aligned = ((prefix.max_s_len + 31) // 32) * 32 if prefix.max_s_len > 0 else 0

        if self.training:
            comp_vc = self.__dict__.get("_compiled_train_varlen_combat_blocks")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_varlen_combat_blocks"
        else:
            comp_vc = self.__dict__.get("_compiled_varlen_combat_blocks")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_varlen_combat_blocks"

        n_s_tok = prefix.k_layers[0].shape[0]
        if comp_vc is not None and B >= 2 and U >= 2 and x_1d.shape[0] >= 2 and n_s_tok >= 2:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(x_1d, 0)
                _dynamo.mark_dynamic(cu_q, 0)
                _dynamo.mark_dynamic(zeros_b, 0)
                _dynamo.mark_dynamic(b2, 0)
                _dynamo.mark_dynamic(b3, 0)
                _dynamo.mark_dynamic(prefix.cu_s, 0)
                _dynamo.mark_dynamic(inv_i32, 0)
                _dynamo.mark_dynamic(u_off, 0)
                _dynamo.mark_dynamic(u_ids, 0)
                for t in prefix.k_layers:
                    _dynamo.mark_dynamic(t, 0)
                for t in prefix.v_layers:
                    _dynamo.mark_dynamic(t, 0)
                warmed.add(wkey)
            x_1d = comp_vc(
                x_1d, cu_q, b0, b1, b2, b3,
                prefix.cu_s, inv_i32, u_off, u_ids,
                max_q_aligned, max_s_aligned,
                *prefix.k_layers, *prefix.v_layers,
            )
        else:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q, has_prefix=True,
                cu_s=prefix.cu_s, inv_idx=inv_i32,
                u_row_offsets=u_off, u_row_ids=u_ids,
                max_s_len=prefix.max_s_len,
            )
            for i, blk in enumerate(self.blocks):
                x_1d = blk.forward_varlen(x_1d, meta, prefix_kv=(prefix.k_layers[i], prefix.v_layers[i]))
            x_1d = self._final_norm_fp32(x_1d)

        N_q = x_1d.shape[0]
        root_summary = x_1d[cu_q[:-1].long()]
        h_val = x_1d[(cu_q[1:] - 1).long()]
        if K > 0:
            ar_k = torch.arange(K, dtype=torch.int32, device=dev).unsqueeze(0)
            a_idx = ((cu_q[:-1] + b2).unsqueeze(1) + ar_k).clamp(0, max(0, N_q - 1)).long()
            action_hidden = x_1d[a_idx] * a_valid.to(x_1d.dtype).unsqueeze(-1)
        else:
            action_hidden = x_1d.new_zeros((B, 0, D))

        prior_logits = self._run_fp32_head(self.combat_prior_head, action_hidden).squeeze(-1)
        prior_logits = prior_logits.masked_fill(~a_valid, -1e9)
        v_logits = self.value_head.forward_logits(h_val)
        v_pred, v_std, v_probs = self.value_head.expectation_std_and_probs(v_logits)
        out: dict[str, torch.Tensor] = {
            "prior_logits": prior_logits,
            "action_hidden": action_hidden,
            "root_summary": root_summary,
            "legal_mask": a_valid,
            "value": v_pred,
            "value_logits": v_logits,
            "value_probs": v_probs,
            "value_std": v_std,
        }
        if return_combat_aux and self.combat_aux_head is not None:
            with torch.amp.autocast(device_type=h_val.device.type, enabled=False):
                out["combat_aux_out"] = self.combat_aux_head(h_val.float())
        return out

    def forward_exit_varlen(
        self,
        prefix: VarlenPrefixCache,
        inv_idx: torch.Tensor,
        res_obs: dict[str, torch.Tensor],
        return_hidden: bool = False,
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        """1D ragged (unpadded) + zero-copy prefix-indexed post-combat exit anchor evaluation."""
        r_tok, r_valid = self._build_resource_tokens_fast(res_obs)
        B, R, D = r_tok.shape
        dev = r_tok.device
        v_tok = self.value_token.expand(B, 1, D)
        v_valid = torch.ones((B, 1), dtype=torch.bool, device=dev)

        x_cat = torch.cat([r_tok, v_tok], dim=1)
        all_valid = torch.cat([r_valid, v_valid], dim=1)
        T = R + 1

        r_lens = r_valid.sum(dim=1, dtype=torch.int32)
        zeros_b = torch.zeros(B, dtype=torch.int32, device=dev)
        b0 = zeros_b
        b1 = zeros_b
        b2 = r_lens
        b3 = r_lens
        q_lens = r_lens + 1
        cu_q = torch.zeros(B + 1, dtype=torch.int32, device=dev)
        if B > 0:
            cu_q[1:] = torch.cumsum(q_lens, dim=0, dtype=torch.int32)
        flat_idx = torch.nonzero(all_valid.reshape(-1), as_tuple=False).squeeze(-1)
        x_1d = _to_autocast_dtype(x_cat.reshape(B * T, D).index_select(0, flat_idx))

        inv_i32 = inv_idx.to(dtype=torch.int32).contiguous()
        U = int(prefix.cu_s.shape[0]) - 1
        u_off, u_ids = build_prefix_csr(inv_i32, U)

        max_q = R + 1
        max_q_aligned = ((max_q + 31) // 32) * 32 if max_q > 0 else 0
        max_s_aligned = ((prefix.max_s_len + 31) // 32) * 32 if prefix.max_s_len > 0 else 0

        if self.training:
            comp_ve = self.__dict__.get("_compiled_train_varlen_exit_blocks")
            warmed = self.__dict__.get("_compiled_train_warmed")
            wkey = "_compiled_train_varlen_exit_blocks"
        else:
            comp_ve = self.__dict__.get("_compiled_varlen_exit_blocks")
            warmed = self.__dict__.get("_compiled_warmed")
            wkey = "_compiled_varlen_exit_blocks"

        n_s_tok = prefix.k_layers[0].shape[0]
        if comp_ve is not None and B >= 2 and U >= 2 and x_1d.shape[0] >= 2 and n_s_tok >= 2:
            if warmed is not None and wkey not in warmed:
                import torch._dynamo as _dynamo
                _dynamo.mark_dynamic(x_1d, 0)
                _dynamo.mark_dynamic(cu_q, 0)
                _dynamo.mark_dynamic(zeros_b, 0)
                _dynamo.mark_dynamic(r_lens, 0)
                _dynamo.mark_dynamic(prefix.cu_s, 0)
                _dynamo.mark_dynamic(inv_i32, 0)
                _dynamo.mark_dynamic(u_off, 0)
                _dynamo.mark_dynamic(u_ids, 0)
                for t in prefix.k_layers:
                    _dynamo.mark_dynamic(t, 0)
                for t in prefix.v_layers:
                    _dynamo.mark_dynamic(t, 0)
                warmed.add(wkey)
            x_1d = comp_ve(
                x_1d, cu_q, zeros_b, r_lens,
                prefix.cu_s, inv_i32, u_off, u_ids,
                max_q_aligned, max_s_aligned,
                *prefix.k_layers, *prefix.v_layers,
            )
        else:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q, has_prefix=True,
                cu_s=prefix.cu_s, inv_idx=inv_i32,
                u_row_offsets=u_off, u_row_ids=u_ids,
                max_s_len=prefix.max_s_len,
            )
            for i, blk in enumerate(self.blocks):
                x_1d = blk.forward_varlen(x_1d, meta, prefix_kv=(prefix.k_layers[i], prefix.v_layers[i]))
            x_1d = self._final_norm_fp32(x_1d)

        h_val = x_1d[(cu_q[1:] - 1).long()]
        v_logits = self.value_head.forward_logits(h_val)
        v_pred, _ = self.value_head.expectation_and_std(v_logits)
        if return_hidden and return_logits:
            return v_pred, h_val, v_logits
        if return_hidden:
            return v_pred, h_val
        if return_logits:
            return v_pred, v_logits
        return v_pred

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

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_emb = self.search_feat_proj(search_feats.float())
            seq_fp32 = torch.cat([root_summary.float().unsqueeze(1), action_hidden.float() + s_emb], dim=1)
        seq = _to_autocast_dtype(seq_fp32)  # [B, 1+K, D]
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
        delta = self._run_fp32_head(self.fusion_head, seq[:, 1:]).squeeze(-1)
        post_logits = prior_logits + any_seen * delta
        return post_logits.masked_fill(~legal_mask, -1e9)

    def forward_budget(
        self,
        root_summary: torch.Tensor,
        prior_logits: torch.Tensor,
        legal_mask: torch.Tensor,
        value: torch.Tensor,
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
        import torch._inductor.config as _inductor_cfg

        _dynamo.config.cache_size_limit = max(128, int(_dynamo.config.cache_size_limit))
        # Work around PyTorch 2.8 Inductor tiling_utils.analyze_memory_coalescing PowByNatural assertion crash
        if hasattr(_inductor_cfg.triton, "coalesce_tiling_analysis"):
            _inductor_cfg.triton.coalesce_tiling_analysis = False
        is_cuda = any(p.is_cuda for p in self.parameters())
        comp_opts: dict[str, object] = {"shape_padding": False}
        if is_cuda and hasattr(_inductor_cfg, "cpp_wrapper"):
            comp_opts["cpp_wrapper"] = True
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
            return self._final_norm_fp32(x)

        def _combat_blocks(x: torch.Tensor, allow: torch.Tensor, *kv_flat: torch.Tensor) -> torch.Tensor:
            for i, blk in enumerate(self.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self._final_norm_fp32(x)

        def _fusion_blocks(seq: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
            for blk in self.fusion_blocks:
                seq = blk(seq, attn_mask=allow)
            return seq

        def _varlen_prefix_blocks(
            x_1d: torch.Tensor,
            cu_q: torch.Tensor,
            b0: torch.Tensor,
            b1: torch.Tensor,
            b2: torch.Tensor,
            b3: torch.Tensor,
            max_q_aligned: int,
        ):
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q_aligned, has_prefix=False,
            )
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            for blk in self.blocks:
                x_1d, k, v = blk.forward_varlen(x_1d, meta, return_kv=True)
                ks.append(k)
                vs.append(v)
            return (x_1d, *ks, *vs)

        def _varlen_upper_blocks(
            x_1d: torch.Tensor,
            cu_q: torch.Tensor,
            b0: torch.Tensor,
            b1: torch.Tensor,
            b2: torch.Tensor,
            b3: torch.Tensor,
            max_q_aligned: int,
        ) -> torch.Tensor:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q_aligned, has_prefix=False,
            )
            for blk in self.blocks:
                x_1d = blk.forward_varlen(x_1d, meta)
            return self._final_norm_fp32(x_1d)

        def _varlen_combat_blocks(
            x_1d: torch.Tensor,
            cu_q: torch.Tensor,
            b0: torch.Tensor,
            b1: torch.Tensor,
            b2: torch.Tensor,
            b3: torch.Tensor,
            cu_s: torch.Tensor,
            inv_idx: torch.Tensor,
            u_row_offsets: torch.Tensor,
            u_row_ids: torch.Tensor,
            max_q_aligned: int,
            max_s_aligned: int,
            *kv_flat: torch.Tensor,
        ) -> torch.Tensor:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q_aligned, has_prefix=True,
                cu_s=cu_s, inv_idx=inv_idx,
                u_row_offsets=u_row_offsets, u_row_ids=u_row_ids,
                max_s_len=max_s_aligned,
            )
            for i, blk in enumerate(self.blocks):
                x_1d = blk.forward_varlen(x_1d, meta, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self._final_norm_fp32(x_1d)

        def _varlen_exit_blocks(
            x_1d: torch.Tensor,
            cu_q: torch.Tensor,
            zeros_b: torch.Tensor,
            r_lens: torch.Tensor,
            cu_s: torch.Tensor,
            inv_idx: torch.Tensor,
            u_row_offsets: torch.Tensor,
            u_row_ids: torch.Tensor,
            max_q_aligned: int,
            max_s_aligned: int,
            *kv_flat: torch.Tensor,
        ) -> torch.Tensor:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=zeros_b, b1=zeros_b, b2=r_lens, b3=r_lens,
                max_q_len=max_q_aligned, has_prefix=True,
                cu_s=cu_s, inv_idx=inv_idx,
                u_row_offsets=u_row_offsets, u_row_ids=u_row_ids,
                max_s_len=max_s_aligned,
            )
            for i, blk in enumerate(self.blocks):
                x_1d = blk.forward_varlen(x_1d, meta, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self._final_norm_fp32(x_1d)

        self.__dict__["_compiled_map_dag"] = torch.compile(self.map_dag, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_prefix_blocks"] = torch.compile(_prefix_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_upper_blocks"] = torch.compile(_upper_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_combat_blocks"] = torch.compile(_combat_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_fusion_blocks"] = torch.compile(_fusion_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_varlen_prefix_blocks"] = torch.compile(_varlen_prefix_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_varlen_upper_blocks"] = torch.compile(_varlen_upper_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_varlen_combat_blocks"] = torch.compile(_varlen_combat_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_varlen_exit_blocks"] = torch.compile(_varlen_exit_blocks, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_static_tok"] = torch.compile(self._build_static_tokens_compact_core, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_res_tok"] = torch.compile(self._build_resource_tokens_core, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_upper_tok"] = torch.compile(self._build_upper_dyn_core, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_combat_tok"] = torch.compile(self._build_combat_dyn_core, dynamic=True, options=comp_opts)
        self.__dict__["_compiled_warmed"] = set()

    def disable_compiled_inference(self) -> None:
        self.__dict__.pop("_compiled_map_dag", None)
        self.__dict__.pop("_compiled_prefix_blocks", None)
        self.__dict__.pop("_compiled_upper_blocks", None)
        self.__dict__.pop("_compiled_combat_blocks", None)
        self.__dict__.pop("_compiled_fusion_blocks", None)
        self.__dict__.pop("_compiled_varlen_prefix_blocks", None)
        self.__dict__.pop("_compiled_varlen_upper_blocks", None)
        self.__dict__.pop("_compiled_varlen_combat_blocks", None)
        self.__dict__.pop("_compiled_varlen_exit_blocks", None)
        self.__dict__.pop("_compiled_static_tok", None)
        self.__dict__.pop("_compiled_res_tok", None)
        self.__dict__.pop("_compiled_upper_tok", None)
        self.__dict__.pop("_compiled_combat_tok", None)
        self.__dict__.pop("_compiled_warmed", None)

    def enable_compiled_training(self) -> None:
        """Attach training-mode torch.compile(dynamic=True) runners for MapDAGEncoderV2 and
        TeacherV2 full forward cores (prefix, upper, combat) + block loops outside state_dict.
        """
        import torch._dynamo as _dynamo
        import torch._inductor.config as _inductor_cfg

        _dynamo.config.cache_size_limit = max(128, int(_dynamo.config.cache_size_limit))
        if hasattr(_inductor_cfg.triton, "coalesce_tiling_analysis"):
            _inductor_cfg.triton.coalesce_tiling_analysis = False
        is_cuda = any(p.is_cuda for p in self.parameters())
        comp_opts: dict[str, object] = {"shape_padding": False}
        if is_cuda and hasattr(_inductor_cfg, "cpp_wrapper"):
            comp_opts["cpp_wrapper"] = True
        block_opts: dict[str, object] = dict(comp_opts)
        if is_cuda:
            block_opts["max_autotune"] = True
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
            return self._final_norm_fp32(x)

        def _combat_blocks(x: torch.Tensor, allow: torch.Tensor, *kv_flat: torch.Tensor) -> torch.Tensor:
            for i, blk in enumerate(self.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self._final_norm_fp32(x)

        def _fusion_blocks(seq: torch.Tensor, allow: torch.Tensor) -> torch.Tensor:
            for blk in self.fusion_blocks:
                seq = blk(seq, attn_mask=allow)
            return seq

        def _varlen_prefix_blocks(
            x_1d: torch.Tensor,
            cu_q: torch.Tensor,
            b0: torch.Tensor,
            b1: torch.Tensor,
            b2: torch.Tensor,
            b3: torch.Tensor,
            max_q_aligned: int,
        ):
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q_aligned, has_prefix=False,
            )
            ks: list[torch.Tensor] = []
            vs: list[torch.Tensor] = []
            for blk in self.blocks:
                x_1d, k, v = blk.forward_varlen(x_1d, meta, return_kv=True)
                ks.append(k)
                vs.append(v)
            return (x_1d, *ks, *vs)

        def _varlen_upper_blocks(
            x_1d: torch.Tensor,
            cu_q: torch.Tensor,
            b0: torch.Tensor,
            b1: torch.Tensor,
            b2: torch.Tensor,
            b3: torch.Tensor,
            max_q_aligned: int,
        ) -> torch.Tensor:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q_aligned, has_prefix=False,
            )
            for blk in self.blocks:
                x_1d = blk.forward_varlen(x_1d, meta)
            return self._final_norm_fp32(x_1d)

        def _varlen_combat_blocks(
            x_1d: torch.Tensor,
            cu_q: torch.Tensor,
            b0: torch.Tensor,
            b1: torch.Tensor,
            b2: torch.Tensor,
            b3: torch.Tensor,
            cu_s: torch.Tensor,
            inv_idx: torch.Tensor,
            u_row_offsets: torch.Tensor,
            u_row_ids: torch.Tensor,
            max_q_aligned: int,
            max_s_aligned: int,
            *kv_flat: torch.Tensor,
        ) -> torch.Tensor:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=b0, b1=b1, b2=b2, b3=b3,
                max_q_len=max_q_aligned, has_prefix=True,
                cu_s=cu_s, inv_idx=inv_idx,
                u_row_offsets=u_row_offsets, u_row_ids=u_row_ids,
                max_s_len=max_s_aligned,
            )
            for i, blk in enumerate(self.blocks):
                x_1d = blk.forward_varlen(x_1d, meta, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self._final_norm_fp32(x_1d)

        def _varlen_exit_blocks(
            x_1d: torch.Tensor,
            cu_q: torch.Tensor,
            zeros_b: torch.Tensor,
            r_lens: torch.Tensor,
            cu_s: torch.Tensor,
            inv_idx: torch.Tensor,
            u_row_offsets: torch.Tensor,
            u_row_ids: torch.Tensor,
            max_q_aligned: int,
            max_s_aligned: int,
            *kv_flat: torch.Tensor,
        ) -> torch.Tensor:
            meta = VarlenAttnMeta(
                cu_q=cu_q, b0=zeros_b, b1=zeros_b, b2=r_lens, b3=r_lens,
                max_q_len=max_q_aligned, has_prefix=True,
                cu_s=cu_s, inv_idx=inv_idx,
                u_row_offsets=u_row_offsets, u_row_ids=u_row_ids,
                max_s_len=max_s_aligned,
            )
            for i, blk in enumerate(self.blocks):
                x_1d = blk.forward_varlen(x_1d, meta, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self._final_norm_fp32(x_1d)

        self.__dict__["_compiled_train_map_dag"] = torch.compile(
            self.map_dag, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_prefix_blocks"] = torch.compile(
            _prefix_blocks, dynamic=True, options=block_opts,
        )
        self.__dict__["_compiled_train_upper_blocks"] = torch.compile(
            _upper_blocks, dynamic=True, options=block_opts,
        )
        self.__dict__["_compiled_train_combat_blocks"] = torch.compile(
            _combat_blocks, dynamic=True, options=block_opts,
        )
        self.__dict__["_compiled_train_fusion_blocks"] = torch.compile(
            _fusion_blocks, dynamic=True, options=comp_opts,
        )
        # Varlen ragged blocks use comp_opts (cpp_wrapper without max_autotune) so cuBLASLt picks
        # optimal SM120 GEMMs dynamically across variable M instead of baking stale small-M kernels.
        self.__dict__["_compiled_train_varlen_prefix_blocks"] = torch.compile(
            _varlen_prefix_blocks, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_varlen_upper_blocks"] = torch.compile(
            _varlen_upper_blocks, dynamic=True, options=comp_opts,
        )
        # Combat varlen blocks always run on large M (~100k-212k tokens) and are isolated from
        # exit blocks, so max_autotune safely tunes SM120 GEMMs without small-M cache poisoning.
        comp_opts_combat = {**comp_opts, "max_autotune": True}
        self.__dict__["_compiled_train_varlen_combat_blocks"] = torch.compile(
            _varlen_combat_blocks, dynamic=True, options=comp_opts_combat,
        )
        self.__dict__["_compiled_train_varlen_exit_blocks"] = torch.compile(
            _varlen_exit_blocks, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_static_tok"] = torch.compile(
            self._build_static_tokens_compact_core, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_res_tok"] = torch.compile(
            self._build_resource_tokens_core, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_upper_tok"] = torch.compile(
            self._build_upper_dyn_core, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_combat_tok"] = torch.compile(
            self._build_combat_dyn_core, dynamic=True, options=comp_opts,
        )
        self.__dict__["_compiled_train_warmed"] = set()

    def disable_compiled_training(self) -> None:
        self.__dict__.pop("_compiled_train_map_dag", None)
        self.__dict__.pop("_compiled_train_prefix_blocks", None)
        self.__dict__.pop("_compiled_train_upper_blocks", None)
        self.__dict__.pop("_compiled_train_combat_blocks", None)
        self.__dict__.pop("_compiled_train_fusion_blocks", None)
        self.__dict__.pop("_compiled_train_varlen_prefix_blocks", None)
        self.__dict__.pop("_compiled_train_varlen_upper_blocks", None)
        self.__dict__.pop("_compiled_train_varlen_combat_blocks", None)
        self.__dict__.pop("_compiled_train_varlen_exit_blocks", None)
        self.__dict__.pop("_compiled_train_static_tok", None)
        self.__dict__.pop("_compiled_train_res_tok", None)
        self.__dict__.pop("_compiled_train_upper_tok", None)
        self.__dict__.pop("_compiled_train_combat_tok", None)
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
            "combat_card_meta_proj",
            "combat_verb_emb", "combat_act_flt_proj", "pot_act_proj", "pot_slot_act_emb",
            "combat_prior_head", "combat_aux_head", "search_feat_proj", "fusion_blocks", "fusion_head", "budget_head",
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
    """Fast Static-KV Dual-Head Combat Network (Policy + Scalar Value)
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
        self.select_zone_emb = nn.Embedding(8, 8)
        self.player_proj = SplitTokenProj(16 + 8, self.player_flt_dim + 3, ds, flt_target_std=1.80)
        self.hp_cur_proj = nn.Linear(3, ds)
        self.hp_max_proj = nn.Linear(3, ds)
        self.res_proj = nn.Linear(C.RES_FLT_DIM, ds)
        self.rcounter_proj = SplitTokenProj(32, C.RCOUNTER_FLT_DIM, ds)
        self.potion_sum_proj = nn.Linear(32, ds)
        self.pile_entry_proj = SplitTokenProj(64, C.PILE_FLT_DIM, ds, upg_idx=1)
        # Per-entity nonlinear binding before additive reduction (fixes V2-MRI-STURELICDROP & V2-MRI-STUPILEDROP)
        self.rcounter_act = nn.Sequential(FastRMSNorm(ds), nn.SiLU(), nn.Linear(ds, ds))
        self.pile_entry_act = nn.Sequential(FastRMSNorm(ds), nn.SiLU(), nn.Linear(ds, ds))
        self.hand_proj = SplitTokenProj(64, C.HAND_FLT_DIM, ds, upg_idx=0)
        self.enemy_slot_emb = nn.Embedding(5, ds)
        s_en_emb = 32 + 24 * 3 + 8
        self.enemy_proj = SplitTokenProj(s_en_emb, C.ENEMY_FLT_DIM, ds)
        self.known_top_pos_emb = nn.Embedding(C.MAX_KNOWN_TOP, ds)
        self.known_top_proj = SplitTokenProj(64, C.KNOWN_TOP_FLT_DIM, ds, upg_idx=0)
        self.stasis_proj = SplitTokenProj(64, C.STASIS_FLT_DIM, ds, upg_idx=0)
        self.select_proj = SplitTokenProj(64, C.SELECT_FLT_DIM, ds, upg_idx=0)

        self.blocks = nn.ModuleList([
            ModernBlock(ds, cfg.student_heads, cfg.student_ffn) for _ in range(self.n_layers)
        ])
        self.final_norm = FastRMSNorm(ds)

        # Live-Combat & Post-Combat Exit Scalar Value Heads (strictly aligned to TeacherV2 HL-Gauss schema!)
        v_n_bins = int(getattr(cfg, "value_n_bins", 64))
        v_min = float(getattr(cfg, "value_v_min", -0.05))
        v_max = float(getattr(cfg, "value_v_max", 1.85))
        v_sigma_ratio = float(getattr(cfg, "value_sigma_ratio", 0.75))
        v_symlog = float(getattr(cfg, "value_symlog_scale", 0.0))
        self.value_head = HLGaussHead(
            d_in=ds * 2,
            d_hidden=ds,
            n_bins=v_n_bins,
            v_min=v_min,
            v_max=v_max,
            sigma_ratio=v_sigma_ratio,
            symlog_scale=v_symlog,
        )
        self.exit_value_head = HLGaussHead(
            d_in=ds * 2,
            d_hidden=ds,
            n_bins=v_n_bins,
            v_min=v_min,
            v_max=v_max,
            sigma_ratio=v_sigma_ratio,
            symlog_scale=v_symlog,
        )

        # Factorized Atomic Action Policy Head (scores ALL atomic (h,t)/(p,t) in 1 pass!)
        self.end_head = nn.Linear(ds, 1)
        self.confirm_head = nn.Linear(ds, 1)
        self.play_untargeted_head = nn.Linear(ds, 1)
        self.play_src_head = nn.Linear(ds, 1)
        self.play_tgt_head = nn.Linear(ds, 1)
        self.play_q = nn.Linear(ds, ds, bias=False)
        self.play_k = nn.Linear(ds, ds, bias=False)
        self.combat_act_flt_head = nn.Sequential(
            nn.Linear(C.COMBAT_ACT_FLT_DIM, ds),
            nn.SiLU(),
            nn.Linear(ds, 1),
        )

        self.pot_act_enc = SplitTokenProj(32, ds, ds, flt_target_std=0.25)
        # State x Potion nonlinear interaction before linear potion heads (fixes V2-MRI-STUPOT)
        self.pot_act_mlp = nn.Sequential(FastRMSNorm(ds), nn.SiLU(), nn.Linear(ds, ds))
        self.pot_untargeted_head = nn.Linear(ds, 1)
        self.pot_src_head = nn.Linear(ds, 1)
        self.pot_tgt_head = nn.Linear(ds, 1)
        self.pot_q = nn.Linear(ds, ds, bias=False)
        self.pot_k = nn.Linear(ds, ds, bias=False)

        self.select_head = nn.Linear(ds, 1)
        self.inv_sqrt_d = 1.0 / math.sqrt(ds)

        # V2-MRI-RESCALE: scale Pre-Norm residual output projections by 1/sqrt(2*L)
        stu_res_scale = 1.0 / math.sqrt(2.0 * max(1, self.n_layers))
        for blk in self.blocks:
            with torch.no_grad():
                blk.proj.weight.mul_(stu_res_scale)
                blk.w2.weight.mul_(stu_res_scale)

        _apply_clean_embed_and_proj_init(
            self,
            pure_emb_projs=(self.potion_sum_proj,),
            pure_flt_projs=(self.hp_cur_proj, self.hp_max_proj, self.res_proj),
        )
        # Non-persistent arange cache (zero state_dict footprint!)
        self.register_buffer("_arange", torch.arange(512, dtype=torch.long), persistent=False)

    def _final_norm_fp32(self, x: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return self.final_norm(x.float())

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
        import torch._inductor.config as _inductor_cfg

        _dynamo.config.cache_size_limit = max(32, int(_dynamo.config.cache_size_limit))
        # Work around PyTorch 2.8 Inductor tiling_utils.analyze_memory_coalescing PowByNatural assertion crash
        if hasattr(_inductor_cfg.triton, "coalesce_tiling_analysis"):
            _inductor_cfg.triton.coalesce_tiling_analysis = False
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
            return self.forward_exit(sp, obs)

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
            return self.forward_exit(sp, obs)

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
        import torch._inductor.config as _inductor_cfg

        _dynamo.config.cache_size_limit = max(64, int(_dynamo.config.cache_size_limit))
        if hasattr(_inductor_cfg.triton, "coalesce_tiling_analysis"):
            _inductor_cfg.triton.coalesce_tiling_analysis = False
        n = self.n_layers
        comp_opts = {"shape_padding": False}

        def _train_blocks(x: torch.Tensor, allow: torch.Tensor, *kv_flat: torch.Tensor) -> torch.Tensor:
            for i, blk in enumerate(self.blocks):
                x = blk(x, attn_mask=allow, prefix_kv=(kv_flat[i], kv_flat[n + i]))
            return self._final_norm_fp32(x)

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
            "legal_action_id", "legal_verb", "legal_src", "legal_tgt", "legal_act_flt",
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
            return self.forward_exit(student_prefix, obs)
        if not self.training and B >= 2:
            key = "_compiled_exit_val"
            fn = self.__dict__.get(key)
            if fn is not None:
                warmed = self.__dict__.get("_compiled_warmed")
                if warmed is not None and key not in warmed:
                    self._mark_dynamic_obs(student_prefix.s_valid, obs, student_prefix.k_layers, student_prefix.v_layers)
                    warmed.add(key)
                return fn(student_prefix.s_valid, obs, *student_prefix.k_layers, *student_prefix.v_layers)
        return self.forward_exit(student_prefix, obs)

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
        return_logits: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Fast 2-layer Static-KV post-combat exit value (distilled from Teacher.forward_exit)."""
        B = obs["hp_cur_flt"].shape[0]
        dev = obs["hp_cur_flt"].device

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hc_tok = (self.hp_cur_proj(obs["hp_cur_flt"].float()) + self.role_emb.weight[1]).unsqueeze(1)
            hm_tok = (self.hp_max_proj(obs["hp_max_flt"].float()) + self.role_emb.weight[2]).unsqueeze(1)
            res_tok = (self.res_proj(obs["res_flt"].float()) + self.role_emb.weight[3]).unsqueeze(1)

            rc_id = obs["rcounter_id"].long().clamp(0, C.RELIC_VOCAB - 1)
            rc_valid = self._fast_idx_valid(obs["n_rcounters"].long(), rc_id.shape[1]).unsqueeze(-1)
            rc_re = self.relic_emb(rc_id)
            rc_flt = obs["rcounter_flt"].float()
            rc_e = self.rcounter_act(self.rcounter_proj(torch.cat([rc_re, rc_flt], dim=-1)))
            rc_sum = ((rc_e * rc_valid).sum(dim=1) + self.role_emb.weight[4]).unsqueeze(1)

            pot_id = obs["potion_set_id"].long().clamp(0, C.POTION_VOCAB - 1)
            pot_valid = self._fast_idx_valid(obs["n_potions"].long(), pot_id.shape[1]).unsqueeze(-1)
            pot_e = self.potion_sum_proj(self.potion_emb(pot_id))
            pot_sum = ((pot_e * pot_valid).sum(dim=1) + self.role_emb.weight[5]).unsqueeze(1)

        x = _to_autocast_dtype(torch.cat([hc_tok, hm_tok, res_tok, rc_sum, pot_sum], dim=1))  # [B, 5, ds]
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
            x = self._final_norm_fp32(x)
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
                x = self._final_norm_fp32(x)

        ex_logits = self.exit_value_head.forward_logits(torch.cat([x[:, 0], x[:, 2]], dim=-1))
        ex_mean, _ = self.exit_value_head.expectation_and_std(ex_logits)
        if return_logits:
            return ex_mean, ex_logits
        return ex_mean

    def forward(
        self,
        student_prefix: StudentPrefixCache | IndexedStudentPrefix,
        obs: dict[str, torch.Tensor],
        has_sel: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        B = obs["player_flt"].shape[0]
        dev = obs["player_flt"].device
        ds = self.cfg.student_d

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Fixed 9 summary/global tokens: player, hp_cur, hp_max, res, rc_sum, pot_sum, 3 pile_sums
            task_e = self.select_task_emb(obs["select_task"].long().clamp(0, self.select_task_vocab - 1))
            pf_t = obs["player_flt"][..., :self.player_flt_dim].float()
            zone_t = obs.get("select_zone")
            zone_idx = torch.zeros(B, dtype=torch.long, device=dev) if zone_t is None else zone_t.long().clamp(0, 7)
            zone_e = self.select_zone_emb(zone_idx)
            p_in = torch.cat([task_e, zone_e, pf_t, obs["pile_totals"].float()], dim=-1)
            p_tok = (self.player_proj(p_in) + self.role_emb.weight[0]).unsqueeze(1)
            hc_tok = (self.hp_cur_proj(obs["hp_cur_flt"].float()) + self.role_emb.weight[1]).unsqueeze(1)
            hm_tok = (self.hp_max_proj(obs["hp_max_flt"].float()) + self.role_emb.weight[2]).unsqueeze(1)
            res_tok = (self.res_proj(obs["res_flt"].float()) + self.role_emb.weight[3]).unsqueeze(1)

            # Additive summary over relic counters (permutation-invariant, includes 0-stack!)
            rc_id = obs["rcounter_id"].long().clamp(0, C.RELIC_VOCAB - 1)
            rc_valid = self._fast_idx_valid(obs["n_rcounters"].long(), rc_id.shape[1]).unsqueeze(-1)
            rc_re = self.relic_emb(rc_id)
            rc_flt = obs["rcounter_flt"].float()
            rc_e = self.rcounter_act(self.rcounter_proj(torch.cat([rc_re, rc_flt], dim=-1)))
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
            pe_emb = self.pile_entry_act(self.pile_entry_proj(torch.cat([self.card_emb(pe_id), obs["pile_flt"].float()], dim=-1)))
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
            en_valid = self._fast_idx_valid(obs["n_enemies"].long(), E)

            top_id = obs["known_top_id"].long().clamp(0, C.CARD_VOCAB - 1)
            KT = top_id.shape[1]
            top_pos = self._arange[:KT].clamp(0, C.MAX_KNOWN_TOP - 1)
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
            else:
                SL = 0
                sel_tok = None
                sel_valid = None

        if has_sel:
            assert sel_tok is not None and sel_valid is not None
            x = _to_autocast_dtype(torch.cat([fixed_tok, hand_tok, en_tok, top_tok, st_tok, sel_tok], dim=1))
            dyn_valid = torch.cat([fixed_valid, hand_valid, en_valid, top_valid, st_valid, sel_valid], dim=1)
        else:
            x = _to_autocast_dtype(torch.cat([fixed_tok, hand_tok, en_tok, top_tok, st_tok], dim=1))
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
            x = self._final_norm_fp32(x)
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
                x = self._final_norm_fp32(x)

        p_out = x[:, 0]
        res_out = x[:, 3]
        h_out = x[:, 9 : 9 + H]
        e_out = x[:, 9 + H : 9 + H + E]
        sel_out = x[:, 9 + H + E + KT + ST :] if has_sel else None

        # HL-Gauss Value head (FP32)
        v_logits = self.value_head.forward_logits(torch.cat([p_out, res_out], dim=-1))
        v_pred, v_std = self.value_head.expectation_and_std(v_logits)

        # Factorized atomic action policy head (pre-projected on H/E/5 slots before gathering [B, K] scalars!)
        verb = obs["legal_verb"].long().clamp(0, 7)
        src = obs["legal_src"].long()
        tgt = obs["legal_tgt"].long()
        K = verb.shape[1]
        a_valid = self._fast_idx_valid(obs["n_legal"].long(), K)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            p_out_f = p_out.float()
            h_out_f = h_out.float()
            e_out_f = e_out.float()
            sel_out_f = sel_out.float() if sel_out is not None else None

            end_sc = self.end_head(p_out_f)          # [B, 1]
            conf_sc = self.confirm_head(p_out_f)     # [B, 1]

            h_idx = src.clamp(0, max(0, H - 1))
            e_idx = tgt.clamp(0, max(0, E - 1))

            play_u_h = self.play_untargeted_head(h_out_f).squeeze(-1)   # [B, H]
            play_src_h = self.play_src_head(h_out_f).squeeze(-1)        # [B, H]
            play_tgt_e = self.play_tgt_head(e_out_f).squeeze(-1)        # [B, E]
            play_bilin = torch.bmm(self.play_q(h_out_f), self.play_k(e_out_f).transpose(1, 2)) * self.inv_sqrt_d  # [B, H, E]
            act_flt_sc = self.combat_act_flt_head(obs["legal_act_flt"].float()).squeeze(-1)
            play_u = play_u_h.gather(1, h_idx) + act_flt_sc
            play_t = (
                play_src_h.gather(1, h_idx)
                + play_tgt_e.gather(1, e_idx)
                + play_bilin.reshape(B, H * E).gather(1, h_idx * E + e_idx)
                + act_flt_sc
            )

            pot_ids = obs["pot_phys_id"].long().clamp(0, C.POTION_VOCAB - 1)  # [B, P_slots]
            P_slots = pot_ids.shape[1]
            p_slot = src.clamp(0, max(0, P_slots - 1))
            p_feat_s = self.pot_act_mlp(
                self.pot_act_enc(torch.cat([self.potion_emb(pot_ids), p_out_f.unsqueeze(1).expand(B, P_slots, ds)], dim=-1))
            )
            pot_u_s = self.pot_untargeted_head(p_feat_s).squeeze(-1)  # [B, P_slots]
            pot_src_s = self.pot_src_head(p_feat_s).squeeze(-1)       # [B, P_slots]
            pot_tgt_e = self.pot_tgt_head(e_out_f).squeeze(-1)        # [B, E]
            pot_bilin = torch.bmm(self.pot_q(p_feat_s), self.pot_k(e_out_f).transpose(1, 2)) * self.inv_sqrt_d  # [B, P_slots, E]
            pot_u = pot_u_s.gather(1, p_slot)
            pot_t = (
                pot_src_s.gather(1, p_slot)
                + pot_tgt_e.gather(1, e_idx)
                + pot_bilin.reshape(B, P_slots * E).gather(1, p_slot * E + e_idx)
            )

            if has_sel and sel_out_f is not None and SL > 0:
                s_idx = src.clamp(0, SL - 1)
                sel_sc = self.select_head(sel_out_f).squeeze(-1).gather(1, s_idx)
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
            "value": v_pred,
            "value_logits": v_logits,
            "value_std": v_std,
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
    allow_teacher_only: bool = False,
) -> tuple[AgentV2, dict, ModelConfig, str]:
    """Unified V2 checkpoint loader (supports AgentV2 and optional Stage-2 Teacher-only checkpoints).

    Returns `(agent, ckpt, mcfg, resolved_character)` in eval mode. Stage-2 Teacher-only
    checkpoints (`"teacher"` without `"agent"`/`"model"`) require `allow_teacher_only=True`,
    set `ckpt["_teacher_only"] = True`, and leave `agent.student` untrained.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_obs_v = ckpt.get("obs_version")
    if ck_obs_v is not None and int(ck_obs_v) != int(C.OBS_VERSION):
        raise RuntimeError(
            f"Checkpoint schema mismatch for {ckpt_path}: checkpoint has obs_version=v{ck_obs_v}, "
            f"native is v{int(C.OBS_VERSION)}. Use the pinned v{ck_obs_v} commit for legacy checkpoints."
        )
    teacher_only = ("agent" not in ckpt) and ("model" not in ckpt) and ("teacher" in ckpt)
    if teacher_only:
        if not allow_teacher_only:
            raise RuntimeError(
                f"Checkpoint {ckpt_path} is a Stage-2 Teacher-only checkpoint without a trained SearchNetV2 student; "
                f"pass allow_teacher_only=True only for Teacher-only paths (e.g. no-search eval / upper_eval)."
            )
        if ckpt.get("critic") is not None:
            raise RuntimeError(
                f"Checkpoint {ckpt_path} is a decoupled-critic Stage-2 checkpoint whose actor value_head is frozen; "
                f"use the Stage-2 decoupled critic loader instead of load_v2_checkpoint_agent."
            )
        t_sd = ckpt["teacher"]
        vh_w = t_sd.get("value_head.fc2.weight")
        if "value_head.bin_centers" in t_sd or vh_w is None or vh_w.ndim != 2 or int(vh_w.shape[0]) <= 0:
            raise RuntimeError(
                f"Checkpoint schema mismatch for {ckpt_path}: incompatible TeacherV2 value head "
                f"(expected v{int(C.OBS_VERSION)} HLGaussHead)."
            )
        if "combat_act_flt_proj.weight" not in t_sd:
            raise RuntimeError(
                f"Checkpoint schema mismatch for {ckpt_path}: missing v{int(C.OBS_VERSION)} combat_act_flt_proj. "
                f"Use the pinned v22 commit for legacy checkpoints."
            )
        char = (character or str(ckpt.get("character") or ckpt.get("config", {}).get("character", "ironclad"))).lower()
        m_raw = dict(ckpt.get("mcfg") or ckpt.get("config", {}).get("model", {}))
        if "budget_tiers" in m_raw:
            m_raw["budget_tiers"] = tuple(tuple(x) for x in m_raw["budget_tiers"])
        unknown_keys = sorted(k for k in m_raw if k not in ModelConfig.__dataclass_fields__)
        if unknown_keys:
            raise RuntimeError(
                f"Checkpoint schema mismatch for {ckpt_path}: obsolete ModelConfig keys {unknown_keys}."
            )
        if m_raw.get("select_task_vocab") is None and "select_task_emb.weight" in t_sd:
            m_raw["select_task_vocab"] = int(t_sd["select_task_emb.weight"].shape[0])
        if m_raw.get("player_flt_dim") is None and "player_proj.flt_proj.weight" in t_sd:
            m_raw["player_flt_dim"] = int(t_sd["player_proj.flt_proj.weight"].shape[1]) - 3
        if m_raw.get("card_meta_dim") is None:
            m_raw["card_meta_dim"] = (
                int(t_sd["upper_obj_card_meta_proj.weight"].shape[1])
                if "upper_obj_card_meta_proj.weight" in t_sd
                else 0
            )
        if "value_n_bins" not in m_raw:
            m_raw["value_n_bins"] = int(vh_w.shape[0])
        elif int(m_raw["value_n_bins"]) != int(vh_w.shape[0]):
            raise RuntimeError(
                f"Checkpoint schema mismatch for {ckpt_path}: mcfg.value_n_bins={m_raw['value_n_bins']} "
                f"!= weight rows {int(vh_w.shape[0])}."
            )
        # Match wmt_stage2.py legacy defaults when older Stage-2 mcfg omitted value support fields
        if "value_symlog_scale" not in m_raw:
            m_raw["value_symlog_scale"] = 0.20
        if "value_v_min" not in m_raw:
            m_raw["value_v_min"] = -0.05
        if "value_v_max" not in m_raw:
            m_raw["value_v_max"] = 2.05
        if "value_sigma_ratio" not in m_raw:
            m_raw["value_sigma_ratio"] = 0.75
        mcfg = ModelConfig(**m_raw)
        agent = AgentV2(mcfg).to(device)
        agent.teacher.load_state_dict(t_sd, strict=True)
        agent.eval()
        ckpt["_teacher_only"] = True
        return agent, ckpt, mcfg, char

    sd = ckpt["agent"] if "agent" in ckpt else ckpt["model"]
    vh_w = sd.get("teacher.value_head.fc2.weight")
    if "teacher.value_head.bin_centers" in sd or vh_w is None or vh_w.ndim != 2 or int(vh_w.shape[0]) <= 0:
        raise RuntimeError(
            f"Checkpoint schema mismatch for {ckpt_path}: incompatible value head "
            f"(expected v{int(C.OBS_VERSION)} HLGaussHead). Use the matching pinned commit for legacy checkpoints."
        )
    s_vh_w = sd.get("student.value_head.fc2.weight")
    if s_vh_w is not None and int(s_vh_w.shape[0]) != int(vh_w.shape[0]):
        raise RuntimeError(
            f"Checkpoint schema mismatch for {ckpt_path}: teacher value_n_bins={int(vh_w.shape[0])} "
            f"!= student value_n_bins={int(s_vh_w.shape[0])}. Use the pinned commit for legacy checkpoints."
        )
    if "teacher.combat_act_flt_proj.weight" not in sd:
        raise RuntimeError(
            f"Checkpoint schema mismatch for {ckpt_path}: missing v{int(C.OBS_VERSION)} combat_act_flt_proj. "
            f"Use the pinned v22 commit for legacy checkpoints."
        )
    char = (character or str(ckpt.get("config", {}).get("character", "ironclad"))).lower()
    m_raw = dict(ckpt.get("config", {}).get("model", {}))
    if "budget_tiers" in m_raw:
        m_raw["budget_tiers"] = tuple(tuple(x) for x in m_raw["budget_tiers"])
    unknown_keys = sorted(k for k in m_raw if k not in ModelConfig.__dataclass_fields__)
    if unknown_keys:
        raise RuntimeError(
            f"Checkpoint schema mismatch for {ckpt_path}: obsolete ModelConfig keys {unknown_keys}. "
            f"Use the pinned v22 commit for legacy checkpoints."
        )
    if m_raw.get("select_task_vocab") is None and "teacher.select_task_emb.weight" in sd:
        m_raw["select_task_vocab"] = int(sd["teacher.select_task_emb.weight"].shape[0])
    if m_raw.get("player_flt_dim") is None and "teacher.player_proj.flt_proj.weight" in sd:
        m_raw["player_flt_dim"] = int(sd["teacher.player_proj.flt_proj.weight"].shape[1]) - 3
    if m_raw.get("card_meta_dim") is None:
        m_raw["card_meta_dim"] = (
            int(sd["teacher.upper_obj_card_meta_proj.weight"].shape[1])
            if "teacher.upper_obj_card_meta_proj.weight" in sd
            else 0
        )
    if "value_n_bins" not in m_raw:
        m_raw["value_n_bins"] = int(vh_w.shape[0])
    elif int(m_raw["value_n_bins"]) != int(vh_w.shape[0]):
        raise RuntimeError(
            f"Checkpoint schema mismatch for {ckpt_path}: model.value_n_bins={m_raw['value_n_bins']} "
            f"!= weight rows {int(vh_w.shape[0])}."
        )
    if "value_symlog_scale" not in m_raw:
        m_raw["value_symlog_scale"] = 0.20
    if "value_v_min" not in m_raw:
        m_raw["value_v_min"] = -0.05
    if "value_v_max" not in m_raw:
        m_raw["value_v_max"] = 2.05
    if "value_sigma_ratio" not in m_raw:
        m_raw["value_sigma_ratio"] = 0.75
    mcfg = ModelConfig(**m_raw)
    # Fail closed if a pre-alignment train.py AgentV2 checkpoint had non-symlog Teacher paired with
    # hardcoded symlog(0.20, v_max=2.05) Student (cannot decode Student logits on linear bin centers).
    if "student_value_schema" not in ckpt and ckpt.get("format") == "sts2-v2-checkpoint-v1":
        is_legacy_student_support = (
            int(mcfg.value_n_bins) == 64
            and abs(float(mcfg.value_symlog_scale) - 0.20) < 1e-6
            and abs(float(mcfg.value_v_min) - (-0.05)) < 1e-6
            and abs(float(mcfg.value_v_max) - 2.05) < 1e-6
            and abs(float(mcfg.value_sigma_ratio) - 0.75) < 1e-6
        )
        if not is_legacy_student_support:
            raise RuntimeError(
                f"Checkpoint schema mismatch for {ckpt_path}: AgentV2 checkpoint uses non-legacy value support "
                f"(bins={mcfg.value_n_bins}, symlog={mcfg.value_symlog_scale}, v_max={mcfg.value_v_max}, "
                f"sigma_ratio={mcfg.value_sigma_ratio}) without 'student_value_schema' attestation; "
                f"cannot safely decode legacy SearchNetV2 logits on mismatched bin centers."
            )
    agent = AgentV2(mcfg).to(device)
    if "student_value_schema" in ckpt and str(ckpt["student_value_schema"]) != agent.student.value_head.schema_id:
        raise RuntimeError(
            f"Checkpoint schema mismatch for {ckpt_path}: student_value_schema={ckpt['student_value_schema']!r} "
            f"!= constructed {agent.student.value_head.schema_id!r}."
        )
    agent.load_state_dict(sd, strict=True)
    agent.eval()
    return agent, ckpt, mcfg, char
