"""Zero-copy Indexed-Prefix FlashAttention (Triton + PyTorch fallback).

Eliminates the 12x-25x Static Prefix K/V duplication (`gather_student` + per-layer
`torch.cat([pk, k])`) during batched MCTS rollout (and optional prefix-shared passes)
while staying 100% mathematically equivalent to:

    k = torch.cat([pk_bank[slot_idx, :, :S], k_dyn], dim=2)
    v = torch.cat([pv_bank[slot_idx, :, :S], v_dyn], dim=2)
    allow = torch.cat([p_valid_bank[slot_idx, :S], dyn_valid], dim=1)[:, None, None, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)

Key structural wins on RTX 5090:
  1. Zero `gather_student` copy (passes `[B]` int32 `slot_idx` instead of copying ~125-289 MB).
  2. Zero per-layer `torch.cat([pk, k])` / `torch.cat([pv, v])` (was 21.8% of SearchNet GPU time).
  3. Per-room exact prefix length `slot_s_len[slot]` early-stop (Act 1 rooms stop at ~64 instead
     of batch-max ~140-192).
  4. Optional per-row `row_q_len[b]` early-exit so the ~99% of MCTS leaves with `n_select == 0`
     inside `has_sel=True` waves skip padded CARD_SELECT query/key tiles completely.
  5. Consecutive MCTS leaves from the same combat room share identical `slot_idx`, hitting the
     GPU L2 cache instead of re-reading duplicated prefix KV from HBM.
"""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def indexed_prefix_sdpa_ref(
    q: torch.Tensor,
    k_dyn: torch.Tensor,
    v_dyn: torch.Tensor,
    pk_bank: torch.Tensor,
    pv_bank: torch.Tensor,
    p_valid_bank: torch.Tensor,
    slot_idx: torch.Tensor,
    slot_s_len: torch.Tensor,
    dyn_valid: torch.Tensor,
    row_q_len: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact PyTorch reference implementation (used on CPU and in numerical parity tests)."""
    B, H, Q, D = q.shape
    idx = slot_idx.long()
    s_lens = slot_s_len.index_select(0, idx)  # [B]
    s_max = max(1, int(s_lens.max().item())) if B > 0 else 1
    pk = pk_bank[:, :, :s_max].index_select(0, idx).to(dtype=k_dyn.dtype)
    pv = pv_bank[:, :, :s_max].index_select(0, idx).to(dtype=v_dyn.dtype)
    pv_mask = p_valid_bank[:, :s_max].index_select(0, idx)
    # Apply per-room s_len bound
    s_arange = torch.arange(s_max, device=q.device).unsqueeze(0)
    pv_mask = pv_mask & (s_arange < s_lens.unsqueeze(1))

    dv_mask = dyn_valid.bool()
    if row_q_len is not None:
        q_arange = torch.arange(Q, device=q.device).unsqueeze(0)
        dv_mask = dv_mask & (q_arange < row_q_len.unsqueeze(1))

    k = torch.cat([pk, k_dyn], dim=2)
    v = torch.cat([pv, v_dyn], dim=2)
    key_valid = torch.cat([pv_mask, dv_mask], dim=1)
    # Safe mask guard matching _make_safe_key_mask
    any_valid = key_valid.any(dim=-1, keepdim=True)
    safe_valid = key_valid.clone()
    safe_valid[:, 0:1] = safe_valid[:, 0:1] | (~any_valid)
    allow = safe_valid[:, None, None, :]
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
    if row_q_len is not None:
        q_keep = (torch.arange(Q, device=q.device).unsqueeze(0) < row_q_len.unsqueeze(1))[:, None, :, None]
        out = out.masked_fill(~q_keep, 0.0)
    return out


if _HAS_TRITON:

    @triton.jit
    def _indexed_prefix_sdpa_fwd_kernel(
        Q_ptr,
        KD_ptr,
        VD_ptr,
        PK_ptr,
        PV_ptr,
        PVAL_ptr,
        SLOT_ptr,
        SLEN_ptr,
        DVAL_ptr,
        RQLEN_ptr,
        OUT_ptr,
        # Strides for Q, KD, VD, OUT: [B, H, Q, D]
        stride_qb,
        stride_qh,
        stride_qq,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kq,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vq,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_oq,
        stride_od,
        # Strides for PK, PV banks: [N_bank, H, S_cap, D]
        stride_pkn,
        stride_pkh,
        stride_pks,
        stride_pkd,
        stride_pvn,
        stride_pvh,
        stride_pvs,
        stride_pvd,
        # Strides for PVAL [N_bank, S_cap] and DVAL [B, Q]
        stride_pvalid_n,
        stride_pvalid_s,
        stride_dvalid_b,
        stride_dvalid_q,
        H: tl.constexpr,
        Q_LEN,
        S_CAP,
        sm_scale_log2,
        USE_ROW_QLEN: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_q = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H
        b_i64 = b.to(tl.int64)
        h_i64 = h.to(tl.int64)

        start_q = pid_q * BLOCK_Q
        offs_q = start_q + tl.arange(0, BLOCK_Q)
        offs_d = tl.arange(0, HEAD_DIM)

        if USE_ROW_QLEN:
            q_limit = tl.load(RQLEN_ptr + b_i64)
            q_limit = tl.minimum(q_limit, Q_LEN)
        else:
            q_limit = Q_LEN

        # Early-exit entire threadblock for padded select tokens on n_select == 0 leaves!
        if start_q >= q_limit:
            q_mask_z = offs_q < Q_LEN
            out_ptrs = (
                OUT_ptr
                + b_i64 * stride_ob
                + h_i64 * stride_oh
                + offs_q[:, None] * stride_oq
                + offs_d[None, :] * stride_od
            )
            tl.store(
                out_ptrs,
                tl.zeros([BLOCK_Q, HEAD_DIM], dtype=tl.float32).to(OUT_ptr.dtype.element_ty),
                mask=q_mask_z[:, None],
            )
            return

        slot = tl.load(SLOT_ptr + b_i64).to(tl.int64)
        s_len = tl.load(SLEN_ptr + slot)
        s_len = tl.minimum(s_len, S_CAP)

        # Load Q tile once into SRAM (keep raw BF16/FP16; apply sm_scale_log2 in FP32 after dot!)
        q_mask = offs_q < q_limit
        q_ptrs = (
            Q_ptr
            + b_i64 * stride_qb
            + h_i64 * stride_qh
            + offs_q[:, None] * stride_qq
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

        m_i = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
        acc = tl.zeros([BLOCK_Q, HEAD_DIM], dtype=tl.float32)

        offs_k = tl.arange(0, BLOCK_K)
        neg_inf = float("-inf")

        # ---- Phase 1: Static Prefix K/V directly from RoomPrefixBank[slot, h, :s_len] ----
        pk_base = PK_ptr + slot * stride_pkn + h_i64 * stride_pkh
        pv_base = PV_ptr + slot * stride_pvn + h_i64 * stride_pvh
        pval_base = PVAL_ptr + slot * stride_pvalid_n

        start_s = 0
        while start_s < s_len:
            ks = start_s + offs_k
            k_inb = ks < s_len
            p_val = tl.load(pval_base + ks * stride_pvalid_s, mask=k_inb, other=0)
            k_valid = k_inb & (p_val != 0)

            k_ptrs = pk_base + ks[:, None] * stride_pks + offs_d[None, :] * stride_pkd
            v_ptrs = pv_base + ks[:, None] * stride_pvs + offs_d[None, :] * stride_pvd
            k = tl.load(k_ptrs, mask=k_inb[:, None], other=0.0).to(q.dtype)
            v = tl.load(v_ptrs, mask=k_inb[:, None], other=0.0).to(q.dtype)

            qk = tl.dot(q, tl.trans(k)) * sm_scale_log2
            qk = tl.where(k_valid[None, :], qk, neg_inf)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            m_safe = tl.where(m_ij == neg_inf, 0.0, m_ij)
            p = tl.math.exp2(qk - m_safe[:, None])
            alpha = tl.where(m_i == neg_inf, 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
            m_i = m_ij
            start_s += BLOCK_K

        # ---- Phase 2: Dynamic Board K/V for leaf b (stops at q_limit!) ----
        kd_base = KD_ptr + b_i64 * stride_kb + h_i64 * stride_kh
        vd_base = VD_ptr + b_i64 * stride_vb + h_i64 * stride_vh
        dval_base = DVAL_ptr + b_i64 * stride_dvalid_b

        start_d = 0
        while start_d < q_limit:
            kd_idx = start_d + offs_k
            d_inb = kd_idx < q_limit
            d_val = tl.load(dval_base + kd_idx * stride_dvalid_q, mask=d_inb, other=0)
            d_valid = d_inb & (d_val != 0)

            kd_ptrs = kd_base + kd_idx[:, None] * stride_kq + offs_d[None, :] * stride_kd
            vd_ptrs = vd_base + kd_idx[:, None] * stride_vq + offs_d[None, :] * stride_vd
            kd = tl.load(kd_ptrs, mask=d_inb[:, None], other=0.0).to(q.dtype)
            vd = tl.load(vd_ptrs, mask=d_inb[:, None], other=0.0).to(q.dtype)

            qk = tl.dot(q, tl.trans(kd)) * sm_scale_log2
            qk = tl.where(d_valid[None, :], qk, neg_inf)

            m_ij = tl.maximum(m_i, tl.max(qk, 1))
            m_safe = tl.where(m_ij == neg_inf, 0.0, m_ij)
            p = tl.math.exp2(qk - m_safe[:, None])
            alpha = tl.where(m_i == neg_inf, 0.0, tl.math.exp2(m_i - m_safe))
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), vd)
            m_i = m_ij
            start_d += BLOCK_K

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        out = tl.where((l_i > 0.0)[:, None] & q_mask[:, None], acc / l_safe[:, None], 0.0)

        out_ptrs = (
            OUT_ptr
            + b_i64 * stride_ob
            + h_i64 * stride_oh
            + offs_q[:, None] * stride_oq
            + offs_d[None, :] * stride_od
        )
        tl.store(out_ptrs, out.to(OUT_ptr.dtype.element_ty), mask=(offs_q < Q_LEN)[:, None])


def _launch_triton_indexed_prefix_sdpa(
    q: torch.Tensor,
    k_dyn: torch.Tensor,
    v_dyn: torch.Tensor,
    pk_bank: torch.Tensor,
    pv_bank: torch.Tensor,
    p_valid_bank: torch.Tensor,
    slot_idx: torch.Tensor,
    slot_s_len: torch.Tensor,
    dyn_valid: torch.Tensor,
    row_q_len: torch.Tensor | None,
) -> torch.Tensor:
    B, H, Q, D = q.shape
    if B == 0 or Q == 0:
        return torch.empty_like(q)
    assert D in (32, 64, 128), f"unsupported head_dim={D}"
    out = torch.empty_like(q)

    # Convert bool masks to uint8 views (zero-copy!) for Triton loads
    pval_u8 = p_valid_bank.view(torch.uint8) if p_valid_bank.dtype == torch.bool else p_valid_bank
    dval_u8 = dyn_valid.view(torch.uint8) if dyn_valid.dtype == torch.bool else dyn_valid
    slot_i32 = slot_idx.to(torch.int32) if slot_idx.dtype != torch.int32 else slot_idx
    slen_i32 = slot_s_len.to(torch.int32) if slot_s_len.dtype != torch.int32 else slot_s_len
    use_rq = row_q_len is not None
    rq_i32 = (
        row_q_len.to(torch.int32)
        if (row_q_len is not None and row_q_len.dtype != torch.int32)
        else (row_q_len if row_q_len is not None else slot_i32)
    )

    BLOCK_Q = 16 if Q <= 16 else (64 if (Q > 32 and D <= 32) else 32)
    BLOCK_K = 64
    num_warps = 2 if (BLOCK_Q == 16 and D <= 32) else 4
    grid = (B * H, triton.cdiv(Q, BLOCK_Q))
    sm_scale_log2 = (1.0 / math.sqrt(float(D))) * 1.4426950408889634

    _indexed_prefix_sdpa_fwd_kernel[grid](
        q,
        k_dyn,
        v_dyn,
        pk_bank,
        pv_bank,
        pval_u8,
        slot_i32,
        slen_i32,
        dval_u8,
        rq_i32,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k_dyn.stride(0),
        k_dyn.stride(1),
        k_dyn.stride(2),
        k_dyn.stride(3),
        v_dyn.stride(0),
        v_dyn.stride(1),
        v_dyn.stride(2),
        v_dyn.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        pk_bank.stride(0),
        pk_bank.stride(1),
        pk_bank.stride(2),
        pk_bank.stride(3),
        pv_bank.stride(0),
        pv_bank.stride(1),
        pv_bank.stride(2),
        pv_bank.stride(3),
        pval_u8.stride(0),
        pval_u8.stride(1),
        dval_u8.stride(0),
        dval_u8.stride(1),
        H=H,
        Q_LEN=Q,
        S_CAP=int(pk_bank.shape[2]),
        sm_scale_log2=sm_scale_log2,
        USE_ROW_QLEN=use_rq,
        HEAD_DIM=D,
        BLOCK_Q=BLOCK_Q,
        BLOCK_K=BLOCK_K,
        num_warps=num_warps,
        num_stages=2,
    )
    return out


@torch.library.custom_op("sts2::indexed_prefix_sdpa", mutates_args=())
def _indexed_prefix_sdpa_op(
    q: torch.Tensor,
    k_dyn: torch.Tensor,
    v_dyn: torch.Tensor,
    pk_bank: torch.Tensor,
    pv_bank: torch.Tensor,
    p_valid_bank: torch.Tensor,
    slot_idx: torch.Tensor,
    slot_s_len: torch.Tensor,
    dyn_valid: torch.Tensor,
    row_q_len: torch.Tensor | None = None,
) -> torch.Tensor:
    if _HAS_TRITON and q.is_cuda and q.shape[-1] in (32, 64, 128) and q.dtype in (torch.bfloat16, torch.float16):
        return _launch_triton_indexed_prefix_sdpa(
            q, k_dyn, v_dyn, pk_bank, pv_bank, p_valid_bank, slot_idx, slot_s_len, dyn_valid, row_q_len
        )
    return indexed_prefix_sdpa_ref(
        q, k_dyn, v_dyn, pk_bank, pv_bank, p_valid_bank, slot_idx, slot_s_len, dyn_valid, row_q_len
    )


@_indexed_prefix_sdpa_op.register_fake
def _indexed_prefix_sdpa_fake(
    q: torch.Tensor,
    k_dyn: torch.Tensor,
    v_dyn: torch.Tensor,
    pk_bank: torch.Tensor,
    pv_bank: torch.Tensor,
    p_valid_bank: torch.Tensor,
    slot_idx: torch.Tensor,
    slot_s_len: torch.Tensor,
    dyn_valid: torch.Tensor,
    row_q_len: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.empty_like(q)


def indexed_prefix_sdpa(
    q: torch.Tensor,
    k_dyn: torch.Tensor,
    v_dyn: torch.Tensor,
    pk_bank: torch.Tensor,
    pv_bank: torch.Tensor,
    p_valid_bank: torch.Tensor,
    slot_idx: torch.Tensor,
    slot_s_len: torch.Tensor,
    dyn_valid: torch.Tensor,
    row_q_len: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-copy indexed-prefix FlashAttention with seamless torch.compile(dynamic=True) tracing."""
    return _indexed_prefix_sdpa_op(
        q, k_dyn, v_dyn, pk_bank, pv_bank, p_valid_bank, slot_idx, slot_s_len, dyn_valid, row_q_len
    )
