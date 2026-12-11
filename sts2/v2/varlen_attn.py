"""1D Ragged (Unpadded) Prefix-Indexed 4-Block FlashAttention (Triton fwd+bwd + PyTorch ref).

Eliminates three structural bottlenecks across all four TeacherV2 Transformer paths
(`encode_prefix`, `forward_upper`, `forward_combat_prior`, `forward_exit`) while
remaining 100% mathematically equivalent to dense `F.scaled_dot_product_attention`:

  1. Zero padding tokens inside all 6 `ModernBlock` linear/norm/SwiGLU projections
     (packs valid tokens into contiguous 1D `[N_tok, D]` streams).
  2. Zero 4D `[B, 1, Q, S+Q]` boolean mask allocations or padded SDPA tiles:
     per-row `(b0, b1, b2, b3)` boundaries evaluate the exact 5-block mask
     (`blk_q >= blk_k` and `not (blk_q == 4 and blk_k == 3)`) in registers:
       - `encode_prefix`        : `HAS_PREFIX=False, b0=b1=b2=b3=q_len` (bidirectional S)
       - `forward_upper`        : `HAS_PREFIX=False, b0=s, b1=s+r, b2=s+r+o, b3=s+r+o+a, q_len=b3+1`
       - `forward_combat_prior` : `HAS_PREFIX=True,  b0=0, b1=0, b2=br, b3=br+a, q_len=b3+1`
       - `forward_exit`         : `HAS_PREFIX=True,  b0=0, b1=0, b2=r,  b3=r,    q_len=r+1`
  3. Zero `prefix.gather(inv_t)` and zero per-layer `torch.cat([pk, k])` copies:
     combat/exit rows directly index 1D packed unique-prefix KV `[N_s, H, D]`, and
     backward uses a prefix-centric CSR loop (`u_row_offsets`, `u_row_ids`) for
     zero-atomic, deterministic `dPK / dPV` accumulation in SRAM registers.

Registered via `torch.library.custom_op` so `torch.compile(dynamic=True)` fuses
every surrounding `RMSNorm / QKV / QK-Norm / Proj / SwiGLU` without graph breaks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_RCP_LN2 = 1.4426950408889634


@dataclass
class VarlenPrefixCache:
    """1D ragged (unpadded) cached Static Prefix K/V across all Transformer layers."""

    s_hidden: torch.Tensor | None  # [N_s, D] if requested
    k_layers: list[torch.Tensor]  # each [N_s, H, D]
    v_layers: list[torch.Tensor]  # each [N_s, H, D]
    cu_s: torch.Tensor  # [U + 1] int32 cumulative valid static token lengths
    max_s_len: int


@dataclass
class VarlenAttnMeta:
    """Reusable per-forward 1D ragged layout metadata shared across all 6 layers."""

    cu_q: torch.Tensor  # [B + 1] int32
    b0: torch.Tensor  # [B] int32
    b1: torch.Tensor  # [B] int32
    b2: torch.Tensor  # [B] int32
    b3: torch.Tensor  # [B] int32
    max_q_len: int
    has_prefix: bool = False
    cu_s: torch.Tensor | None = None  # [U + 1] int32
    inv_idx: torch.Tensor | None = None  # [B] int32
    u_row_offsets: torch.Tensor | None = None  # [U + 1] int32 CSR offsets for zero-atomic dPK/dPV
    u_row_ids: torch.Tensor | None = None  # [B] int32 CSR row indices
    max_s_len: int = 0


def build_prefix_csr(inv_idx: torch.Tensor, num_unique: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CSR mapping `unique prefix u -> combat/exit row indices` for zero-atomic backward."""
    inv_i32 = inv_idx.to(dtype=torch.int32).contiguous()
    if inv_i32.numel() == 0:
        offsets = torch.zeros(num_unique + 1, dtype=torch.int32, device=inv_idx.device)
        return offsets, torch.empty(0, dtype=torch.int32, device=inv_idx.device)
    order = torch.argsort(inv_i32, stable=True).to(dtype=torch.int32)
    counts = torch.bincount(inv_i32.long(), minlength=num_unique).to(dtype=torch.int32)
    offsets = torch.zeros(num_unique + 1, dtype=torch.int32, device=inv_idx.device)
    offsets[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)
    return offsets, order


def pack_padded_1d(
    x: torch.Tensor,
    lengths: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack left-aligned `[B, T, ...]` tensor into 1D `[N_tok, ...]` using valid counts `lengths`.

    Returns `(x_packed, cu_seqlens, flat_indices)` where `flat_indices` are the 1D offsets
    into `x.reshape(B * T, ...)` (usable for zero-overhead gather/scatter).
    """
    B, T = x.shape[0], x.shape[1]
    dev = x.device
    lens_i32 = lengths.to(dtype=torch.int32)
    if cu_seqlens is None:
        cu_seqlens = torch.zeros(B + 1, dtype=torch.int32, device=dev)
        if B > 0:
            cu_seqlens[1:] = torch.cumsum(lens_i32, dim=0, dtype=torch.int32)
    ar = torch.arange(T, dtype=torch.int32, device=dev).unsqueeze(0)
    mask = ar < lens_i32.unsqueeze(1)  # [B, T]
    flat_idx = torch.nonzero(mask.reshape(-1), as_tuple=False).squeeze(-1)
    x_packed = x.reshape(B * T, *x.shape[2:]).index_select(0, flat_idx)
    return x_packed, cu_seqlens, flat_idx


def varlen_block_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    pk: torch.Tensor | None = None,
    pv: torch.Tensor | None = None,
    cu_s: torch.Tensor | None = None,
    inv_idx: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference for 1D ragged 5-block (+ optional prefix-indexed) attention.

    Supports CPU/CUDA and exact autograd backward for parity tests and fallback.
    Shapes:
      q, k, v     : [N_q, H, D]
      cu_q        : [B + 1] int32
      b0,b1,b2,b3 : [B] int32
      pk, pv      : [N_s, H, D] (optional)
      cu_s        : [U + 1] int32 (optional)
      inv_idx     : [B] int32 (optional)
    """
    N_q, H, D = q.shape
    B = cu_q.shape[0] - 1
    if B <= 0 or N_q == 0:
        return q * 0.0
    sm_scale = 1.0 / math.sqrt(D)
    has_pref = pk is not None and pv is not None and cu_s is not None and inv_idx is not None
    if has_pref and cu_s is not None and (cu_s.shape[0] - 1) <= 0:
        raise ValueError("varlen_block_attn_ref: has_prefix=True requires at least one prefix when batch is non-empty")
    out_chunks: list[torch.Tensor] = []

    cu_q_cpu = cu_q.tolist()
    b0_cpu = b0.tolist()
    b1_cpu = b1.tolist()
    b2_cpu = b2.tolist()
    b3_cpu = b3.tolist()
    cu_s_cpu = cu_s.tolist() if has_pref and cu_s is not None else None
    inv_cpu = inv_idx.tolist() if has_pref and inv_idx is not None else None

    for b in range(B):
        qs, qe = cu_q_cpu[b], cu_q_cpu[b + 1]
        ql = qe - qs
        if ql <= 0:
            continue
        qb = q[qs:qe].transpose(0, 1).float()  # [H, ql, D]
        kb = k[qs:qe].transpose(0, 1).float()  # [H, ql, D]
        vb = v[qs:qe].transpose(0, 1).float()  # [H, ql, D]

        qi = torch.arange(ql, device=q.device)
        q_blk = (
            (qi >= b0_cpu[b]).long()
            + (qi >= b1_cpu[b]).long()
            + (qi >= b2_cpu[b]).long()
            + (qi >= b3_cpu[b]).long()
        )
        k_blk = q_blk
        allow_dyn = (q_blk[:, None] >= k_blk[None, :]) & ~((q_blk[:, None] == 4) & (k_blk[None, :] == 3))

        if has_pref and pk is not None and pv is not None and cu_s_cpu is not None and inv_cpu is not None:
            u = inv_cpu[b]
            ss, se = cu_s_cpu[u], cu_s_cpu[u + 1]
            sl = se - ss
            if sl > 0:
                pkb = pk[ss:se].transpose(0, 1).float()
                pvb = pv[ss:se].transpose(0, 1).float()
                k_all = torch.cat([pkb, kb], dim=1)
                v_all = torch.cat([pvb, vb], dim=1)
                allow_pref = torch.ones((ql, sl), dtype=torch.bool, device=q.device)
                allow = torch.cat([allow_pref, allow_dyn], dim=1)
            else:
                k_all, v_all, allow = kb, vb, allow_dyn
        else:
            k_all, v_all, allow = kb, vb, allow_dyn

        scores = torch.matmul(qb, k_all.transpose(-2, -1)) * sm_scale
        scores = scores.masked_fill(~allow.unsqueeze(0), float("-inf"))
        has_any = allow.any(dim=-1, keepdim=True).unsqueeze(0)
        safe_scores = torch.where(has_any, scores, torch.zeros_like(scores))
        probs = torch.softmax(safe_scores, dim=-1)
        probs = torch.where(has_any, probs, torch.zeros_like(probs))
        ob = torch.matmul(probs, v_all).transpose(0, 1).to(dtype=q.dtype)  # [ql, H, D]
        out_chunks.append(ob)

    if not out_chunks:
        return torch.zeros_like(q)
    return torch.cat(out_chunks, dim=0)


if _HAS_TRITON:

    @triton.jit
    def _varlen_block_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        PK_ptr,
        PV_ptr,
        CU_Q_ptr,
        B0_ptr,
        B1_ptr,
        B2_ptr,
        B3_ptr,
        CU_S_ptr,
        INV_ptr,
        OUT_ptr,
        LSE_ptr,
        stride_qn,
        stride_qh,
        stride_qd,
        stride_kn,
        stride_kh,
        stride_kd,
        stride_vn,
        stride_vh,
        stride_vd,
        stride_pkn,
        stride_pkh,
        stride_pkd,
        stride_pvn,
        stride_pvh,
        stride_pvd,
        stride_on,
        stride_oh,
        stride_od,
        stride_ln,
        stride_lh,
        H: tl.constexpr,
        sm_scale_log2,
        HAS_PREFIX: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_q = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        b_i64 = b.to(tl.int64)
        h_i64 = h.to(tl.int64)

        q_start = tl.load(CU_Q_ptr + b_i64).to(tl.int64)
        q_end = tl.load(CU_Q_ptr + b_i64 + 1).to(tl.int64)
        q_len = (q_end - q_start).to(tl.int32)

        start_q = pid_q * BLOCK_Q
        if start_q >= q_len:
            return

        offs_q = start_q + tl.arange(0, BLOCK_Q)
        offs_d = tl.arange(0, HEAD_DIM)
        q_mask = offs_q < q_len

        b0 = tl.load(B0_ptr + b_i64)
        b1 = tl.load(B1_ptr + b_i64)
        b2 = tl.load(B2_ptr + b_i64)
        b3 = tl.load(B3_ptr + b_i64)

        q_blk = (
            (offs_q >= b0).to(tl.int32)
            + (offs_q >= b1).to(tl.int32)
            + (offs_q >= b2).to(tl.int32)
            + (offs_q >= b3).to(tl.int32)
        )

        q_row = q_start + offs_q.to(tl.int64)
        q_ptrs = Q_ptr + q_row[:, None] * stride_qn + h_i64 * stride_qh + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

        m_i = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
        acc = tl.zeros([BLOCK_Q, HEAD_DIM], dtype=tl.float32)

        offs_k = tl.arange(0, BLOCK_K)
        neg_inf = float("-inf")

        # Phase 1: External shared prefix S (all dynamic blocks BR/A/V attend to all S!)
        if HAS_PREFIX:
            u = tl.load(INV_ptr + b_i64).to(tl.int64)
            s_start = tl.load(CU_S_ptr + u).to(tl.int64)
            s_end = tl.load(CU_S_ptr + u + 1).to(tl.int64)
            s_len = (s_end - s_start).to(tl.int32)

            start_s = 0
            while start_s < s_len:
                ks = start_s + offs_k
                s_inb = ks < s_len
                s_row = s_start + ks.to(tl.int64)
                pk_ptrs = PK_ptr + s_row[:, None] * stride_pkn + h_i64 * stride_pkh + offs_d[None, :] * stride_pkd
                pv_ptrs = PV_ptr + s_row[:, None] * stride_pvn + h_i64 * stride_pvh + offs_d[None, :] * stride_pvd
                pk = tl.load(pk_ptrs, mask=s_inb[:, None], other=0.0).to(q.dtype)
                pv = tl.load(pv_ptrs, mask=s_inb[:, None], other=0.0).to(q.dtype)

                qk = tl.dot(q, tl.trans(pk), input_precision=DOT_PREC) * sm_scale_log2
                qk = tl.where(s_inb[None, :], qk, neg_inf)

                m_ij = tl.maximum(m_i, tl.max(qk, 1))
                m_safe = tl.where(m_ij == neg_inf, 0.0, m_ij)
                p = tl.math.exp2(qk - m_safe[:, None])
                alpha = tl.where(m_i == neg_inf, 0.0, tl.math.exp2(m_i - m_safe))
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), pv, input_precision=DOT_PREC)
                m_i = m_ij
                start_s += BLOCK_K

        # Phase 2: Local dynamic keys/values with exact 5-block asymmetric mask
        # Exact upper key bound for this Q-tile: skip trailing key blocks invisible to all queries in tile
        q_tile_end = start_q + BLOCK_Q
        k_limit = tl.where(
            q_tile_end <= b0, b0,
            tl.where(
                q_tile_end <= b1, b1,
                tl.where(q_tile_end <= b2, b2, tl.where(q_tile_end <= b3, b3, q_len)),
            ),
        )
        start_k = 0
        while start_k < k_limit:
            kk = start_k + offs_k
            k_inb = kk < q_len
            k_blk = (
                (kk >= b0).to(tl.int32)
                + (kk >= b1).to(tl.int32)
                + (kk >= b2).to(tl.int32)
                + (kk >= b3).to(tl.int32)
            )
            allow = k_inb[None, :] & (q_blk[:, None] >= k_blk[None, :]) & ~((q_blk[:, None] == 4) & (k_blk[None, :] == 3))

            k_row = q_start + kk.to(tl.int64)
            k_ptrs = K_ptr + k_row[:, None] * stride_kn + h_i64 * stride_kh + offs_d[None, :] * stride_kd
            v_ptrs = V_ptr + k_row[:, None] * stride_vn + h_i64 * stride_vh + offs_d[None, :] * stride_vd
            k = tl.load(k_ptrs, mask=k_inb[:, None], other=0.0).to(q.dtype)
            v = tl.load(v_ptrs, mask=k_inb[:, None], other=0.0).to(q.dtype)

            qk = tl.dot(q, tl.trans(k), input_precision=DOT_PREC) * sm_scale_log2
            qk = tl.where(allow, qk, neg_inf)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            m_safe = tl.where(m_ij == neg_inf, 0.0, m_ij)
            p = tl.math.exp2(qk - m_safe[:, None])
            alpha = tl.where(m_i == neg_inf, 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v, input_precision=DOT_PREC)
            m_i = m_ij
            start_k += BLOCK_K

        has_mass = l_i > 0.0
        l_safe = tl.where(has_mass, l_i, 1.0)
        out = tl.where(has_mass[:, None] & q_mask[:, None], acc / l_safe[:, None], 0.0)
        lse = tl.where(has_mass, m_i + tl.math.log2(l_safe), 0.0)

        out_ptrs = OUT_ptr + q_row[:, None] * stride_on + h_i64 * stride_oh + offs_d[None, :] * stride_od
        tl.store(out_ptrs, out.to(OUT_ptr.dtype.element_ty), mask=q_mask[:, None])
        lse_ptrs = LSE_ptr + q_row * stride_ln + h_i64 * stride_lh
        tl.store(lse_ptrs, lse, mask=q_mask)

    @triton.jit
    def _varlen_block_attn_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        PK_ptr,
        PV_ptr,
        DO_ptr,
        LSE_ptr,
        DELTA_ptr,
        CU_Q_ptr,
        B0_ptr,
        B1_ptr,
        B2_ptr,
        B3_ptr,
        CU_S_ptr,
        INV_ptr,
        DQ_ptr,
        stride_qn,
        stride_qh,
        stride_qd,
        stride_kn,
        stride_kh,
        stride_kd,
        stride_vn,
        stride_vh,
        stride_vd,
        stride_pkn,
        stride_pkh,
        stride_pkd,
        stride_pvn,
        stride_pvh,
        stride_pvd,
        stride_don,
        stride_doh,
        stride_dod,
        stride_ln,
        stride_lh,
        stride_dn,
        stride_dh,
        stride_dqn,
        stride_dqh,
        stride_dqd,
        H: tl.constexpr,
        sm_scale,
        sm_scale_log2,
        HAS_PREFIX: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_q = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        b_i64 = b.to(tl.int64)
        h_i64 = h.to(tl.int64)

        q_start = tl.load(CU_Q_ptr + b_i64).to(tl.int64)
        q_end = tl.load(CU_Q_ptr + b_i64 + 1).to(tl.int64)
        q_len = (q_end - q_start).to(tl.int32)

        start_q = pid_q * BLOCK_Q
        if start_q >= q_len:
            return

        offs_q = start_q + tl.arange(0, BLOCK_Q)
        offs_d = tl.arange(0, HEAD_DIM)
        q_mask = offs_q < q_len

        b0 = tl.load(B0_ptr + b_i64)
        b1 = tl.load(B1_ptr + b_i64)
        b2 = tl.load(B2_ptr + b_i64)
        b3 = tl.load(B3_ptr + b_i64)
        q_blk = (
            (offs_q >= b0).to(tl.int32)
            + (offs_q >= b1).to(tl.int32)
            + (offs_q >= b2).to(tl.int32)
            + (offs_q >= b3).to(tl.int32)
        )

        q_row = q_start + offs_q.to(tl.int64)
        q = tl.load(Q_ptr + q_row[:, None] * stride_qn + h_i64 * stride_qh + offs_d[None, :] * stride_qd, mask=q_mask[:, None], other=0.0)
        do = tl.load(DO_ptr + q_row[:, None] * stride_don + h_i64 * stride_doh + offs_d[None, :] * stride_dod, mask=q_mask[:, None], other=0.0).to(q.dtype)
        lse = tl.load(LSE_ptr + q_row * stride_ln + h_i64 * stride_lh, mask=q_mask, other=0.0)
        delta = tl.load(DELTA_ptr + q_row * stride_dn + h_i64 * stride_dh, mask=q_mask, other=0.0)

        dq = tl.zeros([BLOCK_Q, HEAD_DIM], dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K)

        if HAS_PREFIX:
            u = tl.load(INV_ptr + b_i64).to(tl.int64)
            s_start = tl.load(CU_S_ptr + u).to(tl.int64)
            s_end = tl.load(CU_S_ptr + u + 1).to(tl.int64)
            s_len = (s_end - s_start).to(tl.int32)

            start_s = 0
            while start_s < s_len:
                ks = start_s + offs_k
                s_inb = ks < s_len
                s_row = s_start + ks.to(tl.int64)
                pk = tl.load(PK_ptr + s_row[:, None] * stride_pkn + h_i64 * stride_pkh + offs_d[None, :] * stride_pkd, mask=s_inb[:, None], other=0.0).to(q.dtype)
                pv = tl.load(PV_ptr + s_row[:, None] * stride_pvn + h_i64 * stride_pvh + offs_d[None, :] * stride_pvd, mask=s_inb[:, None], other=0.0).to(q.dtype)

                qk = tl.dot(q, tl.trans(pk), input_precision=DOT_PREC) * sm_scale_log2
                p = tl.where(q_mask[:, None] & s_inb[None, :], tl.math.exp2(qk - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(pv), input_precision=DOT_PREC)
                ds = p * (dp - delta[:, None]) * sm_scale
                dq += tl.dot(ds.to(q.dtype), pk, input_precision=DOT_PREC)
                start_s += BLOCK_K

        q_tile_end = start_q + BLOCK_Q
        k_limit = tl.where(
            q_tile_end <= b0, b0,
            tl.where(
                q_tile_end <= b1, b1,
                tl.where(q_tile_end <= b2, b2, tl.where(q_tile_end <= b3, b3, q_len)),
            ),
        )
        start_k = 0
        while start_k < k_limit:
            kk = start_k + offs_k
            k_inb = kk < q_len
            k_blk = (
                (kk >= b0).to(tl.int32)
                + (kk >= b1).to(tl.int32)
                + (kk >= b2).to(tl.int32)
                + (kk >= b3).to(tl.int32)
            )
            allow = q_mask[:, None] & k_inb[None, :] & (q_blk[:, None] >= k_blk[None, :]) & ~((q_blk[:, None] == 4) & (k_blk[None, :] == 3))

            k_row = q_start + kk.to(tl.int64)
            k = tl.load(K_ptr + k_row[:, None] * stride_kn + h_i64 * stride_kh + offs_d[None, :] * stride_kd, mask=k_inb[:, None], other=0.0).to(q.dtype)
            v = tl.load(V_ptr + k_row[:, None] * stride_vn + h_i64 * stride_vh + offs_d[None, :] * stride_vd, mask=k_inb[:, None], other=0.0).to(q.dtype)

            qk = tl.dot(q, tl.trans(k), input_precision=DOT_PREC) * sm_scale_log2
            p = tl.where(allow, tl.math.exp2(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v), input_precision=DOT_PREC)
            ds = p * (dp - delta[:, None]) * sm_scale
            dq += tl.dot(ds.to(q.dtype), k, input_precision=DOT_PREC)
            start_k += BLOCK_K

        dq_ptrs = DQ_ptr + q_row[:, None] * stride_dqn + h_i64 * stride_dqh + offs_d[None, :] * stride_dqd
        tl.store(dq_ptrs, dq.to(DQ_ptr.dtype.element_ty), mask=q_mask[:, None])

    @triton.jit
    def _varlen_block_attn_bwd_dkv_dyn_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DO_ptr,
        LSE_ptr,
        DELTA_ptr,
        CU_Q_ptr,
        B0_ptr,
        B1_ptr,
        B2_ptr,
        B3_ptr,
        DK_ptr,
        DV_ptr,
        stride_qn,
        stride_qh,
        stride_qd,
        stride_kn,
        stride_kh,
        stride_kd,
        stride_vn,
        stride_vh,
        stride_vd,
        stride_don,
        stride_doh,
        stride_dod,
        stride_ln,
        stride_lh,
        stride_dn,
        stride_dh,
        stride_dkn,
        stride_dkh,
        stride_dkd,
        stride_dvn,
        stride_dvh,
        stride_dvd,
        H: tl.constexpr,
        sm_scale,
        sm_scale_log2,
        HEAD_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_k = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        b_i64 = b.to(tl.int64)
        h_i64 = h.to(tl.int64)

        q_start = tl.load(CU_Q_ptr + b_i64).to(tl.int64)
        q_end = tl.load(CU_Q_ptr + b_i64 + 1).to(tl.int64)
        q_len = (q_end - q_start).to(tl.int32)

        start_k = pid_k * BLOCK_K
        if start_k >= q_len:
            return

        offs_k = start_k + tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, HEAD_DIM)
        k_mask = offs_k < q_len

        b0 = tl.load(B0_ptr + b_i64)
        b1 = tl.load(B1_ptr + b_i64)
        b2 = tl.load(B2_ptr + b_i64)
        b3 = tl.load(B3_ptr + b_i64)
        k_blk = (
            (offs_k >= b0).to(tl.int32)
            + (offs_k >= b1).to(tl.int32)
            + (offs_k >= b2).to(tl.int32)
            + (offs_k >= b3).to(tl.int32)
        )

        k_row = q_start + offs_k.to(tl.int64)
        k = tl.load(K_ptr + k_row[:, None] * stride_kn + h_i64 * stride_kh + offs_d[None, :] * stride_kd, mask=k_mask[:, None], other=0.0)
        v = tl.load(V_ptr + k_row[:, None] * stride_vn + h_i64 * stride_vh + offs_d[None, :] * stride_vd, mask=k_mask[:, None], other=0.0).to(k.dtype)

        dk = tl.zeros([BLOCK_K, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_K, HEAD_DIM], dtype=tl.float32)

        offs_q = tl.arange(0, BLOCK_Q)

        # Exact lower query bound for this K-tile: skip leading query blocks that cannot see start_k
        min_q = tl.where(
            start_k >= b3, b3,
            tl.where(
                start_k >= b2, b2,
                tl.where(start_k >= b1, b1, tl.where(start_k >= b0, b0, 0)),
            ),
        )
        start_q = (min_q // BLOCK_Q) * BLOCK_Q
        while start_q < q_len:
            qq = start_q + offs_q
            q_inb = qq < q_len
            q_blk = (
                (qq >= b0).to(tl.int32)
                + (qq >= b1).to(tl.int32)
                + (qq >= b2).to(tl.int32)
                + (qq >= b3).to(tl.int32)
            )
            # allow[q, k] -> transpose for [k, q] accumulation
            allow = q_inb[:, None] & k_mask[None, :] & (q_blk[:, None] >= k_blk[None, :]) & ~((q_blk[:, None] == 4) & (k_blk[None, :] == 3))

            q_row = q_start + qq.to(tl.int64)
            q = tl.load(Q_ptr + q_row[:, None] * stride_qn + h_i64 * stride_qh + offs_d[None, :] * stride_qd, mask=q_inb[:, None], other=0.0).to(k.dtype)
            do = tl.load(DO_ptr + q_row[:, None] * stride_don + h_i64 * stride_doh + offs_d[None, :] * stride_dod, mask=q_inb[:, None], other=0.0).to(k.dtype)
            lse = tl.load(LSE_ptr + q_row * stride_ln + h_i64 * stride_lh, mask=q_inb, other=0.0)
            delta = tl.load(DELTA_ptr + q_row * stride_dn + h_i64 * stride_dh, mask=q_inb, other=0.0)

            qk = tl.dot(q, tl.trans(k), input_precision=DOT_PREC) * sm_scale_log2
            p = tl.where(allow, tl.math.exp2(qk - lse[:, None]), 0.0)
            dv += tl.dot(tl.trans(p.to(k.dtype)), do, input_precision=DOT_PREC)
            dp = tl.dot(do, tl.trans(v), input_precision=DOT_PREC)
            ds = p * (dp - delta[:, None]) * sm_scale
            dk += tl.dot(tl.trans(ds.to(k.dtype)), q, input_precision=DOT_PREC)
            start_q += BLOCK_Q

        tl.store(DK_ptr + k_row[:, None] * stride_dkn + h_i64 * stride_dkh + offs_d[None, :] * stride_dkd, dk.to(DK_ptr.dtype.element_ty), mask=k_mask[:, None])
        tl.store(DV_ptr + k_row[:, None] * stride_dvn + h_i64 * stride_dvh + offs_d[None, :] * stride_dvd, dv.to(DV_ptr.dtype.element_ty), mask=k_mask[:, None])

    @triton.jit
    def _varlen_block_attn_bwd_dpkv_prefix_kernel(
        Q_ptr,
        PK_ptr,
        PV_ptr,
        DO_ptr,
        LSE_ptr,
        DELTA_ptr,
        CU_Q_ptr,
        CU_S_ptr,
        U_ROW_OFF_ptr,
        U_ROW_IDS_ptr,
        DPK_ptr,
        DPV_ptr,
        stride_qn,
        stride_qh,
        stride_qd,
        stride_pkn,
        stride_pkh,
        stride_pkd,
        stride_pvn,
        stride_pvh,
        stride_pvd,
        stride_don,
        stride_doh,
        stride_dod,
        stride_ln,
        stride_lh,
        stride_dn,
        stride_dh,
        stride_dpkn,
        stride_dpkh,
        stride_dpkd,
        stride_dpvn,
        stride_dpvh,
        stride_dpvd,
        H: tl.constexpr,
        sm_scale,
        sm_scale_log2,
        HEAD_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PREC: tl.constexpr,
    ):
        """Zero-atomic prefix-centric backward: each threadblock owns [BLOCK_K, D] of unique prefix (u, h)."""
        pid_uh = tl.program_id(0)
        pid_s = tl.program_id(1)
        u = pid_uh // H
        h = pid_uh % H
        u_i64 = u.to(tl.int64)
        h_i64 = h.to(tl.int64)

        s_start = tl.load(CU_S_ptr + u_i64).to(tl.int64)
        s_end = tl.load(CU_S_ptr + u_i64 + 1).to(tl.int64)
        s_len = (s_end - s_start).to(tl.int32)

        start_s = pid_s * BLOCK_K
        if start_s >= s_len:
            return

        offs_s = start_s + tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, HEAD_DIM)
        s_mask = offs_s < s_len
        s_row = s_start + offs_s.to(tl.int64)

        pk = tl.load(PK_ptr + s_row[:, None] * stride_pkn + h_i64 * stride_pkh + offs_d[None, :] * stride_pkd, mask=s_mask[:, None], other=0.0)
        pv = tl.load(PV_ptr + s_row[:, None] * stride_pvn + h_i64 * stride_pvh + offs_d[None, :] * stride_pvd, mask=s_mask[:, None], other=0.0).to(pk.dtype)

        dpk = tl.zeros([BLOCK_K, HEAD_DIM], dtype=tl.float32)
        dpv = tl.zeros([BLOCK_K, HEAD_DIM], dtype=tl.float32)

        row_beg = tl.load(U_ROW_OFF_ptr + u_i64)
        row_end = tl.load(U_ROW_OFF_ptr + u_i64 + 1)
        offs_q = tl.arange(0, BLOCK_Q)

        r_idx = row_beg
        while r_idx < row_end:
            b_i64 = tl.load(U_ROW_IDS_ptr + r_idx.to(tl.int64)).to(tl.int64)
            q_start = tl.load(CU_Q_ptr + b_i64).to(tl.int64)
            q_end = tl.load(CU_Q_ptr + b_i64 + 1).to(tl.int64)
            q_len = (q_end - q_start).to(tl.int32)

            start_q = 0
            while start_q < q_len:
                qq = start_q + offs_q
                q_inb = qq < q_len
                allow = q_inb[:, None] & s_mask[None, :]

                q_row = q_start + qq.to(tl.int64)
                q = tl.load(Q_ptr + q_row[:, None] * stride_qn + h_i64 * stride_qh + offs_d[None, :] * stride_qd, mask=q_inb[:, None], other=0.0).to(pk.dtype)
                do = tl.load(DO_ptr + q_row[:, None] * stride_don + h_i64 * stride_doh + offs_d[None, :] * stride_dod, mask=q_inb[:, None], other=0.0).to(pk.dtype)
                lse = tl.load(LSE_ptr + q_row * stride_ln + h_i64 * stride_lh, mask=q_inb, other=0.0)
                delta = tl.load(DELTA_ptr + q_row * stride_dn + h_i64 * stride_dh, mask=q_inb, other=0.0)

                qk = tl.dot(q, tl.trans(pk), input_precision=DOT_PREC) * sm_scale_log2
                p = tl.where(allow, tl.math.exp2(qk - lse[:, None]), 0.0)
                dpv += tl.dot(tl.trans(p.to(pk.dtype)), do, input_precision=DOT_PREC)
                dp = tl.dot(do, tl.trans(pv), input_precision=DOT_PREC)
                ds = p * (dp - delta[:, None]) * sm_scale
                dpk += tl.dot(tl.trans(ds.to(pk.dtype)), q, input_precision=DOT_PREC)
                start_q += BLOCK_Q
            r_idx += 1

        tl.store(DPK_ptr + s_row[:, None] * stride_dpkn + h_i64 * stride_dpkh + offs_d[None, :] * stride_dpkd, dpk.to(DPK_ptr.dtype.element_ty), mask=s_mask[:, None])
        tl.store(DPV_ptr + s_row[:, None] * stride_dpvn + h_i64 * stride_dpvh + offs_d[None, :] * stride_dpvd, dpv.to(DPV_ptr.dtype.element_ty), mask=s_mask[:, None])


    @triton.jit
    def _varlen_delta_kernel(
        DO_ptr, OUT_ptr, DELTA_ptr,
        stride_don, stride_doh, stride_dod,
        stride_on, stride_oh, stride_od,
        stride_dn, stride_dh,
        N_q, H,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_h = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        mask = offs_n < N_q
        n_i64 = offs_n.to(tl.int64)
        h_i64 = pid_h.to(tl.int64)
        do = tl.load(DO_ptr + n_i64[:, None] * stride_don + h_i64 * stride_doh + offs_d[None, :] * stride_dod, mask=mask[:, None], other=0.0).to(tl.float32)
        o = tl.load(OUT_ptr + n_i64[:, None] * stride_on + h_i64 * stride_oh + offs_d[None, :] * stride_od, mask=mask[:, None], other=0.0).to(tl.float32)
        d = tl.sum(do * o, axis=1)
        tl.store(DELTA_ptr + n_i64 * stride_dn + h_i64 * stride_dh, d, mask=mask)


def _as_i32_contig(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(dtype=torch.int32).contiguous()


def _triton_varlen_block_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    cu_s: torch.Tensor,
    inv_idx: torch.Tensor,
    max_q_len: int,
    has_prefix: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    N_q, H, D = q.shape
    B = cu_q.shape[0] - 1
    out = torch.empty_like(q)
    lse = torch.empty((N_q, H), dtype=torch.float32, device=q.device)
    if B <= 0 or N_q == 0 or max_q_len <= 0:
        out.zero_()
        lse.zero_()
        return out, lse

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    pk_c = pk.contiguous()
    pv_c = pv.contiguous()
    cu_q_c = _as_i32_contig(cu_q)
    b0_c = _as_i32_contig(b0)
    b1_c = _as_i32_contig(b1)
    b2_c = _as_i32_contig(b2)
    b3_c = _as_i32_contig(b3)
    cu_s_c = _as_i32_contig(cu_s)
    inv_c = _as_i32_contig(inv_idx)

    BLOCK_Q = 64
    BLOCK_K = 32
    grid = (B * H, triton.cdiv(max_q_len, BLOCK_Q))
    sm_scale_log2 = (1.0 / math.sqrt(D)) * _RCP_LN2
    is_fp32 = q_c.dtype == torch.float32
    _varlen_block_attn_fwd_kernel[grid](
        q_c, k_c, v_c, pk_c, pv_c,
        cu_q_c, b0_c, b1_c, b2_c, b3_c, cu_s_c, inv_c,
        out, lse,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2),
        v_c.stride(0), v_c.stride(1), v_c.stride(2),
        pk_c.stride(0) if pk_c.ndim == 3 else 0,
        pk_c.stride(1) if pk_c.ndim == 3 else 0,
        pk_c.stride(2) if pk_c.ndim == 3 else 0,
        pv_c.stride(0) if pv_c.ndim == 3 else 0,
        pv_c.stride(1) if pv_c.ndim == 3 else 0,
        pv_c.stride(2) if pv_c.ndim == 3 else 0,
        out.stride(0), out.stride(1), out.stride(2),
        lse.stride(0), lse.stride(1),
        H=H,
        sm_scale_log2=sm_scale_log2,
        HAS_PREFIX=has_prefix,
        HEAD_DIM=D,
        BLOCK_Q=BLOCK_Q,
        BLOCK_K=BLOCK_K,
        DOT_PREC="ieee" if is_fp32 else "tf32",
        num_warps=4,
        num_stages=2,
    )
    return out, lse


def _triton_varlen_block_bwd_impl(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_q: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    cu_s: torch.Tensor,
    inv_idx: torch.Tensor,
    u_row_offsets: torch.Tensor,
    u_row_ids: torch.Tensor,
    max_q_len: int,
    max_s_len: int,
    has_prefix: bool,
    need_pkv_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N_q, H, D = q.shape
    B = cu_q.shape[0] - 1
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    dpk = torch.zeros_like(pk) if (has_prefix and need_pkv_grad) else torch.empty(0, dtype=q.dtype, device=q.device)
    dpv = torch.zeros_like(pv) if (has_prefix and need_pkv_grad) else torch.empty(0, dtype=q.dtype, device=q.device)

    if B <= 0 or N_q == 0 or max_q_len <= 0:
        dq.zero_()
        dk.zero_()
        dv.zero_()
        if has_prefix and need_pkv_grad:
            dpk.zero_()
            dpv.zero_()
        return dq, dk, dv, dpk, dpv

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()
    do_c = do.contiguous()
    out_c = out.contiguous()
    lse_c = lse.contiguous()
    pk_c = pk.contiguous()
    pv_c = pv.contiguous()
    cu_q_c = _as_i32_contig(cu_q)
    b0_c = _as_i32_contig(b0)
    b1_c = _as_i32_contig(b1)
    b2_c = _as_i32_contig(b2)
    b3_c = _as_i32_contig(b3)
    cu_s_c = _as_i32_contig(cu_s)
    inv_c = _as_i32_contig(inv_idx)

    delta = torch.empty((N_q, H), dtype=torch.float32, device=q.device)
    _varlen_delta_kernel[(triton.cdiv(N_q, 64), H)](
        do_c, out_c, delta,
        do_c.stride(0), do_c.stride(1), do_c.stride(2),
        out_c.stride(0), out_c.stride(1), out_c.stride(2),
        delta.stride(0), delta.stride(1),
        N_q, H,
        BLOCK_N=64,
        HEAD_DIM=D,
        num_warps=4,
    )

    sm_scale = 1.0 / math.sqrt(D)
    sm_scale_log2 = sm_scale * _RCP_LN2
    is_fp32 = q_c.dtype == torch.float32

    BQ_DQ, BK_DQ = 64, 64
    grid_q = (B * H, triton.cdiv(max_q_len, BQ_DQ))
    _varlen_block_attn_bwd_dq_kernel[grid_q](
        q_c, k_c, v_c, pk_c, pv_c, do_c, lse_c, delta,
        cu_q_c, b0_c, b1_c, b2_c, b3_c, cu_s_c, inv_c, dq,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2),
        v_c.stride(0), v_c.stride(1), v_c.stride(2),
        pk_c.stride(0) if pk_c.ndim == 3 else 0,
        pk_c.stride(1) if pk_c.ndim == 3 else 0,
        pk_c.stride(2) if pk_c.ndim == 3 else 0,
        pv_c.stride(0) if pv_c.ndim == 3 else 0,
        pv_c.stride(1) if pv_c.ndim == 3 else 0,
        pv_c.stride(2) if pv_c.ndim == 3 else 0,
        do_c.stride(0), do_c.stride(1), do_c.stride(2),
        lse_c.stride(0), lse_c.stride(1),
        delta.stride(0), delta.stride(1),
        dq.stride(0), dq.stride(1), dq.stride(2),
        H=H,
        sm_scale=sm_scale,
        sm_scale_log2=sm_scale_log2,
        HAS_PREFIX=has_prefix,
        HEAD_DIM=D,
        BLOCK_Q=BQ_DQ,
        BLOCK_K=BK_DQ,
        DOT_PREC="ieee" if is_fp32 else "tf32",
        num_warps=4,
        num_stages=2,
    )

    BQ_DKV, BK_DKV = 64, 64
    grid_k = (B * H, triton.cdiv(max_q_len, BK_DKV))
    _varlen_block_attn_bwd_dkv_dyn_kernel[grid_k](
        q_c, k_c, v_c, do_c, lse_c, delta,
        cu_q_c, b0_c, b1_c, b2_c, b3_c, dk, dv,
        q_c.stride(0), q_c.stride(1), q_c.stride(2),
        k_c.stride(0), k_c.stride(1), k_c.stride(2),
        v_c.stride(0), v_c.stride(1), v_c.stride(2),
        do_c.stride(0), do_c.stride(1), do_c.stride(2),
        lse_c.stride(0), lse_c.stride(1),
        delta.stride(0), delta.stride(1),
        dk.stride(0), dk.stride(1), dk.stride(2),
        dv.stride(0), dv.stride(1), dv.stride(2),
        H=H,
        sm_scale=sm_scale,
        sm_scale_log2=sm_scale_log2,
        HEAD_DIM=D,
        BLOCK_Q=BQ_DKV,
        BLOCK_K=BK_DKV,
        DOT_PREC="ieee" if is_fp32 else "tf32",
        num_warps=4,
        num_stages=2,
    )

    if has_prefix and need_pkv_grad:
        U = cu_s_c.shape[0] - 1
        if U > 0 and max_s_len > 0 and pk_c.shape[0] > 0:
            u_off_c = _as_i32_contig(u_row_offsets)
            u_ids_c = _as_i32_contig(u_row_ids)
            grid_s = (U * H, triton.cdiv(max_s_len, BK_DKV))
            _varlen_block_attn_bwd_dpkv_prefix_kernel[grid_s](
                q_c, pk_c, pv_c, do_c, lse_c, delta,
                cu_q_c, cu_s_c, u_off_c, u_ids_c, dpk, dpv,
                q_c.stride(0), q_c.stride(1), q_c.stride(2),
                pk_c.stride(0), pk_c.stride(1), pk_c.stride(2),
                pv_c.stride(0), pv_c.stride(1), pv_c.stride(2),
                do_c.stride(0), do_c.stride(1), do_c.stride(2),
                lse_c.stride(0), lse_c.stride(1),
                delta.stride(0), delta.stride(1),
                dpk.stride(0), dpk.stride(1), dpk.stride(2),
                dpv.stride(0), dpv.stride(1), dpv.stride(2),
                H=H,
                sm_scale=sm_scale,
                sm_scale_log2=sm_scale_log2,
                HEAD_DIM=D,
                BLOCK_Q=BQ_DKV,
                BLOCK_K=BK_DKV,
                DOT_PREC="ieee" if is_fp32 else "tf32",
                num_warps=4,
                num_stages=2,
            )
        else:
            dpk.zero_()
            dpv.zero_()

    return dq, dk, dv, dpk, dpv


# Register custom ops for graph-break-free torch.compile(dynamic=True) integration
@torch.library.custom_op("sts2::varlen_block_attn_fwd", mutates_args=())
def _varlen_block_attn_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    cu_s: torch.Tensor,
    inv_idx: torch.Tensor,
    u_row_offsets: torch.Tensor,
    u_row_ids: torch.Tensor,
    max_q_len: int,
    max_s_len: int,
    has_prefix: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del u_row_offsets, u_row_ids, max_s_len
    return _triton_varlen_block_fwd_impl(
        q, k, v, cu_q, b0, b1, b2, b3, pk, pv, cu_s, inv_idx, max_q_len, has_prefix
    )


@_varlen_block_attn_fwd_op.register_fake
def _varlen_block_attn_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    cu_s: torch.Tensor,
    inv_idx: torch.Tensor,
    u_row_offsets: torch.Tensor,
    u_row_ids: torch.Tensor,
    max_q_len: int,
    max_s_len: int,
    has_prefix: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del k, v, cu_q, b0, b1, b2, b3, pk, pv, cu_s, inv_idx, u_row_offsets, u_row_ids, max_q_len, max_s_len, has_prefix
    return torch.empty_like(q), torch.empty((q.shape[0], q.shape[1]), dtype=torch.float32, device=q.device)


@torch.library.custom_op("sts2::varlen_block_attn_bwd", mutates_args=())
def _varlen_block_attn_bwd_op(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_q: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    cu_s: torch.Tensor,
    inv_idx: torch.Tensor,
    u_row_offsets: torch.Tensor,
    u_row_ids: torch.Tensor,
    max_q_len: int,
    max_s_len: int,
    has_prefix: bool,
    need_pkv_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _triton_varlen_block_bwd_impl(
        do, q, k, v, out, lse,
        cu_q, b0, b1, b2, b3, pk, pv, cu_s, inv_idx, u_row_offsets, u_row_ids,
        max_q_len, max_s_len, has_prefix, need_pkv_grad,
    )


@_varlen_block_attn_bwd_op.register_fake
def _varlen_block_attn_bwd_fake(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_q: torch.Tensor,
    b0: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    b3: torch.Tensor,
    pk: torch.Tensor,
    pv: torch.Tensor,
    cu_s: torch.Tensor,
    inv_idx: torch.Tensor,
    u_row_offsets: torch.Tensor,
    u_row_ids: torch.Tensor,
    max_q_len: int,
    max_s_len: int,
    has_prefix: bool,
    need_pkv_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    del do, out, lse, cu_q, b0, b1, b2, b3, cu_s, inv_idx, u_row_offsets, u_row_ids, max_q_len, max_s_len
    dpk = torch.empty_like(pk) if (has_prefix and need_pkv_grad) else torch.empty(0, dtype=q.dtype, device=q.device)
    dpv = torch.empty_like(pv) if (has_prefix and need_pkv_grad) else torch.empty(0, dtype=q.dtype, device=q.device)
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), dpk, dpv


def _varlen_setup_context(ctx, inputs, output):
    (
        q, k, v, cu_q, b0, b1, b2, b3,
        pk, pv, cu_s, inv_idx, u_row_offsets, u_row_ids,
        max_q_len, max_s_len, has_prefix,
    ) = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu_q, b0, b1, b2, b3, pk, pv, cu_s, inv_idx, u_row_offsets, u_row_ids)
    ctx.max_q_len = max_q_len
    ctx.max_s_len = max_s_len
    ctx.has_prefix = has_prefix
    ctx.need_pkv_grad = bool(has_prefix and (pk.requires_grad or pv.requires_grad))


def _varlen_backward(ctx, grad_out, grad_lse):
    del grad_lse
    (
        q, k, v, out, lse, cu_q, b0, b1, b2, b3,
        pk, pv, cu_s, inv_idx, u_row_offsets, u_row_ids,
    ) = ctx.saved_tensors
    dq, dk, dv, dpk, dpv = _varlen_block_attn_bwd_op(
        grad_out, q, k, v, out, lse,
        cu_q, b0, b1, b2, b3, pk, pv, cu_s, inv_idx, u_row_offsets, u_row_ids,
        ctx.max_q_len, ctx.max_s_len, ctx.has_prefix, ctx.need_pkv_grad,
    )
    return (
        dq, dk, dv,
        None, None, None, None, None,
        dpk if (ctx.has_prefix and ctx.need_pkv_grad) else None,
        dpv if (ctx.has_prefix and ctx.need_pkv_grad) else None,
        None, None, None, None,
        None, None, None,
    )


_varlen_block_attn_fwd_op.register_autograd(_varlen_backward, setup_context=_varlen_setup_context)


def varlen_block_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    meta: VarlenAttnMeta,
    pk: torch.Tensor | None = None,
    pv: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact 1D ragged 5-block (+ optional prefix-indexed) attention.

    Uses fused zero-atomic Triton FlashAttention (fwd+bwd) on CUDA when Triton is
    available and `D` is a power-of-two in `{16, 32, 64, 128}`, with exact PyTorch
    reference fallback on CPU or unsupported head dims.
    """
    D = q.shape[-1]
    use_triton = (
        _HAS_TRITON
        and q.is_cuda
        and D in (16, 32, 64, 128)
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )
    if not use_triton:
        return varlen_block_attn_ref(
            q, k, v, meta.cu_q, meta.b0, meta.b1, meta.b2, meta.b3,
            pk=pk if meta.has_prefix else None,
            pv=pv if meta.has_prefix else None,
            cu_s=meta.cu_s if meta.has_prefix else None,
            inv_idx=meta.inv_idx if meta.has_prefix else None,
        )

    dev = q.device
    if meta.has_prefix:
        assert pk is not None and pv is not None and meta.cu_s is not None and meta.inv_idx is not None
        U = int(meta.cu_s.shape[0]) - 1
        B_rows = int(meta.cu_q.shape[0]) - 1
        if U <= 0 and B_rows > 0 and q.shape[0] > 0:
            raise ValueError("varlen_block_attn: has_prefix=True requires at least one prefix when batch is non-empty")
        u_off = meta.u_row_offsets
        u_ids = meta.u_row_ids
        if u_off is None or u_ids is None:
            u_off, u_ids = build_prefix_csr(meta.inv_idx, U)
        pk_t, pv_t = pk, pv
        cu_s_t, inv_t = meta.cu_s, meta.inv_idx
        max_s = int(meta.max_s_len)
        if max_s <= 0 and pk_t.shape[0] > 0:
            raise ValueError("varlen_block_attn: meta.max_s_len must be > 0 when has_prefix=True and prefix KV is non-empty")
    else:
        pk_t = torch.empty((0, q.shape[1], D), dtype=q.dtype, device=dev)
        pv_t = torch.empty((0, q.shape[1], D), dtype=q.dtype, device=dev)
        cu_s_t = torch.empty(0, dtype=torch.int32, device=dev)
        inv_t = torch.empty(0, dtype=torch.int32, device=dev)
        u_off = torch.empty(0, dtype=torch.int32, device=dev)
        u_ids = torch.empty(0, dtype=torch.int32, device=dev)
        max_s = 0

    max_q_aligned = ((int(meta.max_q_len) + 31) // 32) * 32 if meta.max_q_len > 0 else 0
    max_s_aligned = ((int(max_s) + 31) // 32) * 32 if max_s > 0 else 0
    out, _ = _varlen_block_attn_fwd_op(
        q, k, v,
        meta.cu_q, meta.b0, meta.b1, meta.b2, meta.b3,
        pk_t, pv_t, cu_s_t, inv_t, u_off, u_ids,
        max_q_aligned, max_s_aligned, bool(meta.has_prefix),
    )
    return out
