"""FP32 complete ragged model, persistent task grids and reusable outputs."""

import math
import torch
import triton
import triton.language as tl
from .attention import attention_tile
from triton.language.extra.cuda import libdevice


@triton.jit
def norm64(x, W, B, EPS: tl.constexpr):
    d = tl.arange(0, 64)
    u = x - tl.sum(x, 1)[:, None] / 64.0
    return (
        u * tl.rsqrt(tl.sum(u * u, 1) / 64.0 + EPS)[:, None] * tl.load(W + d)[None, :]
        + tl.load(B + d)[None, :]
    )


@triton.jit
def input_tokens(
    FEAT, SYMBOL, SLOT, W, B, SE, LE, X, COUNTS, ENCODED: tl.constexpr = False,
    BRANCH_OFFSETS: tl.constexpr = False, FRAME_SELECTIONS: tl.constexpr = False,
):
    n = tl.load(COUNTS)
    d = tl.arange(0, 128)
    o = tl.arange(0, 64)
    if not ENCODED:
        weight = tl.load(W + o[None, :] * 128 + d[:, None])
    for block in range(tl.program_id(0), tl.cdiv(n, 32), tl.num_programs(0)):
        r = block * 32 + tl.arange(0, 32)
        live = r < n
        if ENCODED:
            if BRANCH_OFFSETS:
                base = tl.load(SYMBOL + r, live, 0)
            else:
                base = r * 128
            location = FEAT + base
            if FRAME_SELECTIONS:
                # W aliases the encoded frame features in this specialization.
                location = tl.where(base < 0, W + r * 128, location)
            value = tl.load(location[:, None] + o[None, :], live[:, None], 0.0)
        else:
            a = tl.load(FEAT + r[:, None] * 128 + d[None, :], live[:, None], 0.0)
            value = (
                tl.dot(a, weight, input_precision="tf32x3") + tl.load(B + o)[None, :]
            )
            sy = tl.load(SYMBOL + r, live, 0)
            sl = tl.load(SLOT + r, live, 0)
            value = value + tl.load(
                SE + sl[:, None] * 64 + o[None, :], live[:, None], 0.0
            )
            value = value + tl.load(
                LE + sy[:, None] * 64 + o[None, :], live[:, None], 0.0
            )
        tl.store(X + r[:, None] * 64 + o[None, :], value, live[:, None])


@triton.jit
def qkv_project(X, NW, NB, W, B, Y, COUNTS, EPS: tl.constexpr):
    n = tl.load(COUNTS)
    d = tl.arange(0, 64)
    cols = tl.program_id(1) * 64 + d
    weight = tl.load(W + cols[None, :] * 64 + d[:, None])
    for block in range(tl.program_id(0), tl.cdiv(n, 32), tl.num_programs(0)):
        r = block * 32 + tl.arange(0, 32)
        x = tl.load(X + r[:, None] * 64 + d[None, :], r[:, None] < n, 0.0)
        z = norm64(x, NW, NB, EPS)
        y = tl.dot(z, weight, input_precision="tf32x3") + tl.load(B + cols)[None, :]
        tl.store(Y + r[:, None] * 192 + cols[None, :], y, r[:, None] < n)


@triton.jit
def attend(
    QKV, PRESENT, QUERY, STARTS, LENS, BLOCKS, OUT, COUNTS, SECOND: tl.constexpr,
    PK=None, PV=None, LENGTHS=None, OWNER=None, LIVE=None,
    CAPACITY: tl.constexpr = 0, MAX_DYNAMIC: tl.constexpr = 256,
):
    nb = tl.load(COUNTS + (3 if SECOND else 2))
    for taskhead in range(tl.program_id(0), nb * 4, tl.num_programs(0)):
        task = taskhead // 4
        h = taskhead % 4
        sid = tl.load(BLOCKS + task * 2)
        local = tl.load(BLOCKS + task * 2 + 1)
        ts = tl.load(STARTS + sid * 4)
        nt = tl.load(LENS + sid * 4)
        qs = ts
        nq = nt
        if SECOND:
            qs = tl.load(STARTS + sid * 4 + 1)
            nq = tl.load(LENS + sid * 4 + 1)
        if nt <= 16:
            y = attention_tile(
                QKV, PRESENT, QUERY, ts, qs, nt, nq, local, h, 4, 16, SECOND, 16,
                PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY,
            )
        elif nt <= 32:
            y = attention_tile(
                QKV, PRESENT, QUERY, ts, qs, nt, nq, local, h, 4, 16, SECOND, 32,
                PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY,
            )
        elif nt <= 64:
            y = attention_tile(
                QKV, PRESENT, QUERY, ts, qs, nt, nq, local, h, 4, 16, SECOND, 64,
                PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY,
            )
        elif MAX_DYNAMIC <= 128 or nt <= 128:
            y = attention_tile(
                QKV, PRESENT, QUERY, ts, qs, nt, nq, local, h, 4, 16, SECOND, 128,
                PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY,
            )
        else:
            y = attention_tile(
                QKV, PRESENT, QUERY, ts, qs, nt, nq, local, h, 4, 16, SECOND, 256,
                PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY,
            )
        qi = local + tl.arange(0, 16)
        di = tl.arange(0, 16)
        tl.store(
            OUT + (qs + qi[:, None]) * 64 + h * 16 + di[None, :], y, qi[:, None] < nq
        )


@triton.jit
def mix_feed(
    A,
    X,
    QUERY,
    MW,
    MB,
    NW,
    NB,
    F1,
    B1,
    F2,
    B2,
    OUT,
    COUNTS,
    SECOND: tl.constexpr,
    EPS: tl.constexpr,
):
    n = tl.load(COUNTS + (1 if SECOND else 0))
    d = tl.arange(0, 64)
    h = tl.arange(0, 128)
    for block in tl.range(
        tl.program_id(0), tl.cdiv(n, 32), tl.num_programs(0), disable_licm=True
    ):
        r = block * 32 + tl.arange(0, 32)
        xr = r
        if SECOND:
            xr = tl.load(QUERY + r, r < n, 0)
        a = tl.load(A + r[:, None] * 64 + d[None, :], r[:, None] < n, 0.0)
        residual = tl.load(X + xr[:, None] * 64 + d[None, :], r[:, None] < n, 0.0)
        wm = tl.load(MW + d[None, :] * 64 + d[:, None])
        mixed = tl.dot(a, wm, input_precision="tf32x3") + tl.load(MB + d)[None, :]
        residual = residual + mixed
        v = norm64(residual, NW, NB, EPS)
        w1 = tl.load(F1 + h[None, :] * 64 + d[:, None])
        hidden = tl.maximum(
            tl.dot(v, w1, input_precision="tf32x3") + tl.load(B1 + h)[None, :], 0.0
        )
        w2 = tl.load(F2 + d[None, :] * 128 + h[:, None])
        out = residual + (
            tl.dot(hidden, w2, input_precision="tf32x3") + tl.load(B2 + d)[None, :]
        )
        tl.store(OUT + r[:, None] * 64 + d[None, :], out, r[:, None] < n)


@triton.jit
def final_head(
    X, NW, NB, W, Y, COUNTS, EPS: tl.constexpr, WIDTH: tl.constexpr = 34, BIAS=None,
    SPLIT_POLICY_ONLY: tl.constexpr = False,
):
    n = tl.load(COUNTS + 1)
    d = tl.arange(0, 64)
    tile = tl.program_id(1)
    if SPLIT_POLICY_ONLY:
        # Normalized state, pointer keys and subset keys. Joint target heads are unused.
        tile = tl.where(tile == 2, 4, tile)
    o = tile * 64 + tl.arange(0, 64)
    w = tl.load(W + o[None, :] * 64 + d[:, None], o[None, :] < WIDTH, 0.0)
    for block in range(tl.program_id(0), tl.cdiv(n, 32), tl.num_programs(0)):
        r = block * 32 + tl.arange(0, 32)
        x = tl.load(X + r[:, None] * 64 + d[None, :], r[:, None] < n, 0.0)
        v = norm64(x, NW, NB, EPS)
        y = tl.dot(v, w, input_precision="tf32x3")
        if BIAS is not None:
            y += tl.load(BIAS + o, o < WIDTH, 0.0)[None, :]
        tl.store(
            Y + r[:, None] * WIDTH + o[None, :],
            y,
            (r[:, None] < n) & (o[None, :] < WIDTH),
        )


@triton.jit
def state_head(
    STATE, W1, B1, W2, B2, PROJ, LIN, Z, COEF, COUNTS, H: tl.constexpr, HH: tl.constexpr
):
    n = tl.load(COUNTS + 4)
    d = tl.arange(0, 32)
    h = tl.arange(0, HH)
    w1 = tl.load(W1 + h[None, :] * 32 + d[:, None], h[None, :] < H, 0.0)
    w2 = tl.load(W2 + d[None, :] * H + h[:, None], h[:, None] < H, 0.0)
    wp = tl.load(PROJ + d[:, None] * 24 + d[None, :], d[None, :] < 24, 0.0)
    for block in range(tl.program_id(0), tl.cdiv(n, 16), tl.num_programs(0)):
        r = block * 16 + tl.arange(0, 16)
        x = tl.load(STATE + r[:, None] * 32 + d[None, :], r[:, None] < n, 0.0)
        hidden = tl.maximum(
            tl.dot(x, w1, input_precision="tf32x3")
            + tl.load(B1 + h, h < H, 0.0)[None, :],
            0.0,
        )
        z = tl.dot(hidden, w2, input_precision="tf32x3") + tl.load(B2 + d)[None, :]
        coef = (
            tl.dot(z, wp, input_precision="tf32x3")
            + tl.load(LIN + d, d < 24, 0.0)[None, :]
        )
        tl.store(Z + r[:, None] * 32 + d[None, :], z, r[:, None] < n)
        tl.store(
            COEF + r[:, None] * 24 + d[None, :],
            coef,
            (r[:, None] < n) & (d[None, :] < 24),
        )


@triton.jit
def action_head(
    acts,
    keys,
    owners,
    source,
    target,
    meta,
    query_map,
    starts,
    lens,
    z,
    coef,
    token,
    embedding,
    bias,
    out,
    COUNTS,
    T: tl.constexpr,
    K: tl.constexpr,
    S: tl.constexpr,
    B: tl.constexpr,
):
    N = tl.load(COUNTS + 5)
    for block in range(tl.program_id(0), tl.cdiv(N, B), tl.num_programs(0)):
        row = block * B + tl.arange(0, B)
        valid = row < N
        d = tl.arange(0, 32)
        j = tl.arange(0, 16)
        own = tl.load(owners + row, valid, 0)
        na = tl.load(meta + own * 4, valid, 0)
        live = valid & (na > 1)
        base = tl.load(starts + own * 4 + 1, live, 0) * 34
        nq = tl.load(lens + own * 4 + 1, live, 0)
        z0 = tl.load(z + own[:, None] * 32 + d[None, :], live[:, None], 0.0)
        action = tl.load(
            acts + row[:, None] * 24 + d[None, :],
            live[:, None] & (d[None, :] < 24),
            0.0,
        )
        coeff = tl.load(
            coef + own[:, None] * 24 + d[None, :],
            live[:, None] & (d[None, :] < 24),
            0.0,
        )
        main = tl.sum(action * coeff, 1)
        ek = tl.full((B,), 0, tl.float32)
        nk = tl.full((B,), 0, tl.int32)
        for i in tl.static_range(K):
            key = tl.load(keys + row * K + i, live, -1).to(tl.int64)
            ok = live & (key >= 0)
            v = tl.load(embedding + key[:, None] * 32 + d[None, :], ok[:, None], 0.0)
            ek += tl.sum(v * z0, 1) + tl.load(bias + key, ok, 0.0)
            nk += ok.to(tl.int32)
        main += ek / tl.maximum(1, nk)
        ss = tl.full((B,), 0, tl.float32)
        left = tl.full((B, 16), 0, tl.float32)
        ns = tl.full((B,), 0, tl.int32)
        for i in tl.static_range(S):
            old = tl.load(source + row * S + i, live, -1)
            sid = tl.load(query_map + own * T + old, live & (old >= 0), -1)
            ok = live & (sid >= 0) & (sid < nq)
            addr = base + sid * 34
            ss += tl.load(token + addr, ok, 0.0)
            left += tl.load(token + addr[:, None] + 1 + j[None, :], ok[:, None], 0.0)
            ns += ok.to(tl.int32)
        factor = 1.0 / tl.maximum(1, ns)
        ss = tl.where(ns > 0, ss * factor, tl.load(token + base, live, 0.0))
        left = tl.where(
            ns[:, None] > 0,
            left * factor[:, None],
            tl.load(token + base[:, None] + 1 + j[None, :], live[:, None], 0.0),
        )
        old = tl.load(target + row, live, -1)
        tgt = tl.load(query_map + own * T + old, live & (old >= 0), -1)
        ok = live & (tgt >= 0) & (tgt < nq)
        addr = base + tgt * 34
        ts = tl.load(token + addr + 17, ok, 0.0)
        right = tl.load(token + addr[:, None] + 18 + j[None, :], ok[:, None], 0.0)
        tl.store(
            out + row,
            tl.where(live, main + ss + ts + 0.25 * tl.sum(left * right, 1), 0.0),
            valid,
        )


@triton.jit
def attend_bucket(
    QKV,
    PRESENT,
    QUERY,
    STARTS,
    LENS,
    BLOCKS,
    OUT,
    COUNTS,
    SECOND: tl.constexpr,
    BUCKET: tl.constexpr,
    PK=None, PV=None, LENGTHS=None, OWNER=None, LIVE=None,
    CAPACITY: tl.constexpr = 0,
):
    nb = tl.load(COUNTS + (3 if SECOND else 2))
    for taskhead in range(tl.program_id(0), nb * 4, tl.num_programs(0)):
        task = taskhead // 4
        h = taskhead % 4
        sid = tl.load(BLOCKS + task * 2)
        local = tl.load(BLOCKS + task * 2 + 1)
        ts = tl.load(STARTS + sid * 4)
        nt = tl.load(LENS + sid * 4)
        qs = ts
        nq = nt
        if SECOND:
            qs = tl.load(STARTS + sid * 4 + 1)
            nq = tl.load(LENS + sid * 4 + 1)
        eligible = (
            (nt <= 32)
            if BUCKET == 0
            else ((nt > 32) & (nt <= 64) if BUCKET == 1 else nt > 64)
        )
        if eligible:
            if BUCKET == 0:
                if nt <= 16:
                    y = attention_tile(
                        QKV, PRESENT, QUERY, ts, qs, nt, nq, local, h, 4, 16, SECOND, 16,
                        PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY
                    )
                else:
                    y = attention_tile(
                        QKV, PRESENT, QUERY, ts, qs, nt, nq, local, h, 4, 16, SECOND, 32,
                        PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY
                    )
            elif BUCKET == 1:
                y = attention_tile(
                    QKV, PRESENT, QUERY, ts, qs, nt, nq, local, h, 4, 16, SECOND, 64,
                    PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY
                )
            else:
                if nt <= 128:
                    y = attention_tile(
                        QKV,
                        PRESENT,
                        QUERY,
                        ts,
                        qs,
                        nt,
                        nq,
                        local,
                        h,
                        4,
                        16,
                        SECOND,
                        128,
                        PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY,
                    )
                else:
                    y = attention_tile(
                        QKV,
                        PRESENT,
                        QUERY,
                        ts,
                        qs,
                        nt,
                        nq,
                        local,
                        h,
                        4,
                        16,
                        SECOND,
                        256,
                        PK, PV, LENGTHS, OWNER, LIVE, sid, CAPACITY,
                    )
            qi = local + tl.arange(0, 16)
            di = tl.arange(0, 16)
            tl.store(
                OUT + (qs + qi[:, None]) * 64 + h * 16 + di[None, :],
                y,
                qi[:, None] < nq,
            )


@triton.jit
def deck_global(TOKEN, STARTS, MAP, META, W, BIAS, Z, COUNTS, SPLIT_POLICY_ONLY: tl.constexpr = False):
    n = tl.load(COUNTS + 4)
    d = tl.arange(0, 64)
    tile = tl.program_id(1)
    if SPLIT_POLICY_ONLY:
        tile *= 2  # Pointer query, then subset query and end-turn logit.
    cols = tile * 64 + d
    weight = tl.load(W + cols[None, :] * 64 + d[:, None], cols[None, :] < 225, 0.0)
    for block in range(tl.program_id(0), tl.cdiv(n, 16), tl.num_programs(0)):
        rows = block * 16 + tl.arange(0, 16)
        live = rows < n
        live = live & (
            (tl.load(META + rows * 4, live, 0) > 1)
            | (tl.load(META + rows * 4 + 3, live, 0) == 2)
        )
        base = tl.load(STARTS + rows * 4 + 1, live, 0) + tl.load(
            MAP + rows * 161, live, 0
        )
        x = tl.load(TOKEN + base[:, None] * 288 + d[None, :], live[:, None], 0.0)
        y = (
            tl.dot(x, weight, input_precision="tf32x3")
            + tl.load(BIAS + cols, cols < 225, 0.0)[None, :]
        )
        tl.store(
            Z + rows[:, None] * 225 + cols[None, :],
            y,
            live[:, None] & (cols[None, :] < 225),
        )


@triton.jit
def _legal_action(LEGAL, LIVE, row, action, valid, STRIDE: tl.constexpr):
    if STRIDE:
        lane = tl.load(LIVE + row).to(tl.int64)
        word = tl.load(LEGAL + lane * STRIDE + action // 32, valid, 0).to(tl.uint32)
        return ((word >> (action % 32)) & 1).to(tl.int32)
    return tl.load(LEGAL + row * 198 + action, valid, 0).to(tl.int32)


@triton.jit
def deck_subset(
    TOKEN,
    STARTS,
    MAP,
    META,
    Z,
    LEGAL,
    SELECTED,
    REMAIN,
    PREFIX,
    KEY,
    STOP,
    STOPBIAS,
    COMPLETIONS,
    VW,
    VB,
    OUT,
    COUNTS,
    SPLIT_POLICY_ONLY: tl.constexpr = False,
    LIVE=None,
    LEGAL_STRIDE: tl.constexpr = 0,
):
    n = tl.load(COUNTS + 4)
    d = tl.arange(0, 32)
    h = tl.arange(0, 16)
    vd = tl.arange(0, 64)
    for sid in range(tl.program_id(0), n, tl.num_programs(0)):
        needed = (tl.load(META + sid * 4) > 1) | (tl.load(META + sid * 4 + 3) == 2)
        if SPLIT_POLICY_ONLY:
            needed &= tl.sum(_legal_action(LEGAL, LIVE, sid, 187 + h, h < 11, LEGAL_STRIDE), 0) > 0
        if needed:
            base = tl.load(STARTS + sid * 4 + 1)
            indices = tl.load(MAP + sid * 161 + 1 + h, h < 10, -1)
            hand = tl.load(
                TOKEN + (base + indices[:, None]) * 288 + 256 + d[None, :],
                (h[:, None] < 10) & (indices[:, None] >= 0),
                0.0,
            )
            selected = tl.load(SELECTED + sid * 10 + h, h < 10, 0).to(tl.float32)
            prefix = tl.sum(hand * selected[:, None], 0)
            pw = tl.load(PREFIX + d[:, None] + d[None, :] * 32)
            state = tl.load(Z + sid * 225 + 128 + d)
            query = libdevice.tanh(state + tl.sum(prefix[:, None] * pw, 0))
            kw = tl.load(KEY + d[:, None] * 32 + d[None, :])
            key_query = tl.sum(query[:, None] * kw, 0)
            score = tl.sum(hand * key_query[None, :], 1) * 0.1767766952966369
            legal = _legal_action(LEGAL, LIVE, sid, 187 + h, h < 11, LEGAL_STRIDE)
            later = (
                tl.sum(legal)
                - tl.cumsum(legal)
                - _legal_action(LEGAL, LIVE, sid, 197, True, LEGAL_STRIDE)
            )
            later = tl.maximum(later, 0)
            capacity = tl.minimum(
                10, tl.maximum(0, tl.load(REMAIN + sid).to(tl.int32) - 1)
            )
            completions = tl.load(COMPLETIONS + later * 11 + capacity, h < 10, 1.0)
            score += tl.log(completions)
            stop = tl.sum(query * tl.load(STOP + d), 0) + tl.load(STOPBIAS)
            score = tl.where(h == 10, stop, score)
            score = tl.where((h < 11) & (legal != 0), score, -1.0e9)
            maximum = tl.max(score, 0)
            # Padded lanes do not belong to the eleven-way conditional distribution.
            denominator = (
                tl.log(tl.sum(tl.where(h < 11, tl.exp(score - maximum), 0.0), 0))
                + maximum
            )
            tl.store(OUT + sid * 24 + h, score - denominator, h < 11)
            if not SPLIT_POLICY_ONLY:
                tl.store(OUT + sid * 24 + 11, tl.load(Z + sid * 225 + 160))
                hidden = tl.load(Z + sid * 225 + 161 + vd)
                gelu = 0.5 * hidden * (1.0 + libdevice.erf(hidden * 0.7071067811865476))
                value = tl.sum(gelu * tl.load(VW + vd), 0) + tl.load(VB)
                tl.store(OUT + sid * 24 + 12, value)


@triton.jit
def deck_actions(KEYS, OWNERS, META, MAP, STARTS, Z, AUX, TOKEN, LEGAL, OUT, COUNTS, SPLIT_TARGETS: tl.constexpr = False, POLICY_ONLY: tl.constexpr = False, LIVE=None, LEGAL_STRIDE: tl.constexpr = 0, BUTTON_STRIDE: tl.constexpr = 10):
    n = tl.load(COUNTS + 5)
    d = tl.arange(0, 64)
    for block in range(tl.program_id(0), tl.cdiv(n, 16), tl.num_programs(0)):
        rows = block * 16 + tl.arange(0, 16)
        valid = rows < n
        sid = tl.load(OWNERS + rows, valid, 0)
        na = tl.load(META + sid * 4, valid, 0)
        live = valid & (na > 1)
        action = tl.load(KEYS + rows * BUTTON_STRIDE, live, 0)
        base = tl.load(STARTS + sid * 4 + 1, live, 0)
        group = (action - 1) // 6
        target = (action - 1) % 6
        targeted = (action >= 1) & (action <= 90)
        slot = tl.where(
            action >= 91,
            25 + action - 91,
            tl.where(group < 10, 1 + group, 16 + group - 10),
        )
        pointer = live & (action >= 1) & (action < 187)
        if SPLIT_TARGETS:
            slot = tl.where((action >= 1) & (action <= 5), 10 + action, slot)
        index = tl.load(MAP + sid * 161 + slot, pointer, -1)
        q = tl.load(Z + sid[:, None] * 225 + d[None, :], pointer[:, None], 0.0)
        key = tl.load(
            TOKEN + (base[:, None] + index[:, None]) * 288 + 64 + d[None, :],
            pointer[:, None] & (index[:, None] >= 0),
            0.0,
        )
        source = tl.sum(q * key, 1) * 0.125
        value = source
        if not SPLIT_TARGETS:
            target_live = live & targeted
            source_q = tl.load(
                TOKEN + (base[:, None] + index[:, None]) * 288 + 128 + d[None, :],
                target_live[:, None],
                0.0,
            )
            global_q = tl.load(
                Z + sid[:, None] * 225 + 64 + d[None, :], target_live[:, None], 0.0
            )
            query = source_q + global_q
            maximum = tl.full((16,), -float("inf"), tl.float32)
            summed = tl.full((16,), 0.0, tl.float32)
            chosen = tl.full((16,), 0.0, tl.float32)
            for t in tl.static_range(6):
                if t < 5:
                    ti = tl.load(MAP + sid * 161 + 11 + t, target_live, -1)
                    tk = tl.load(
                        TOKEN + (base[:, None] + ti[:, None]) * 288 + 192 + d[None, :],
                        target_live[:, None] & (ti[:, None] >= 0),
                        0.0,
                    )
                    score = tl.sum(query * tk, 1) * 0.125
                else:
                    score = tl.full((16,), 0.0, tl.float32)
                allowed = _legal_action(LEGAL, LIVE, sid, 1 + group * 6 + t, target_live, LEGAL_STRIDE)
                score = tl.where(allowed != 0, score, -1.0e9)
                next_max = tl.maximum(maximum, score)
                summed = summed * tl.exp(maximum - next_max) + tl.exp(score - next_max)
                maximum = next_max
                chosen = tl.where(target == t, score, chosen)
            value = source + tl.where(targeted, chosen - (maximum + tl.log(summed)), 0.0)
        if POLICY_ONLY:
            end = tl.load(Z + sid * 225 + 160, live & (action == 0), 0.0)
        else:
            end = tl.load(AUX + sid * 24 + 11, live & (action == 0), 0.0)
        subset = tl.load(
            AUX + sid * 24 + action - 187, live & (action >= 187) & (action < 198), 0.0
        )
        value = tl.where(action == 0, end, tl.where(action >= 187, subset, value))
        tl.store(OUT + rows, tl.where(live, value, 0.0), valid)
