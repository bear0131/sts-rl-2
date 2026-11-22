import math
import triton
import triton.language as tl


@triton.jit
def attention_tile(
    qkv,
    present,
    query_tokens,
    ts,
    qs,
    nt,
    nq,
    local,
    h,
    H: tl.constexpr,
    D: tl.constexpr,
    SECOND: tl.constexpr,
    KT: tl.constexpr,
    PK=None, PV=None, LENGTHS=None, OWNER=None, LIVE=None, sid=0,
    CAPACITY: tl.constexpr = 0,
):
    qi = local + tl.arange(0, 16)
    ki = tl.arange(0, KT)
    di = tl.arange(0, D)
    qtoken = ts + qi
    if SECOND:
        qtoken = tl.load(query_tokens + qs + qi, qi < nq, 0)
    q = tl.load(
        qkv + qtoken[:, None] * (3 * H * D) + h * D + di[None, :], qi[:, None] < nq, 0.0
    )
    k = tl.load(
        qkv + (ts + ki[None, :]) * (3 * H * D) + H * D + h * D + di[:, None],
        ki[None, :] < nt,
        0.0,
    )
    live = (ki < nt) & (tl.load(present + ts + ki, ki < nt, False) != 0)
    scores = tl.where(
        live[None, :],
        tl.dot(q, k, input_precision="ieee") * (1.0 / math.sqrt(D)),
        -float("inf"),
    )
    maximum = tl.max(scores, 1)
    probs = tl.exp(scores - maximum[:, None])
    denominator = tl.sum(probs, 1)
    v = tl.load(
        qkv + (ts + ki[:, None]) * (3 * H * D) + 2 * H * D + h * D + di[None, :],
        ki[:, None] < nt,
        0.0,
    )
    if CAPACITY == 0:
        return tl.dot(probs / denominator[:, None], v, input_precision="ieee")
    else:
        lane = tl.load(LIVE + sid)
        owner = tl.load(OWNER + lane)
        length = tl.load(LENGTHS + owner)
        base = (owner * H + h) * CAPACITY * D
        result = tl.dot(probs.to(tl.float16), v.to(tl.float16))
        q16 = q.to(tl.float16)
        for start in range(0, length, 32):
            j = start + tl.arange(0, 32)
            pk = tl.load(PK + base + j[None, :] * D + di[:, None], j[None, :] < length, 0.)
            ps = tl.where(j[None, :] < length, tl.dot(q16, pk.to(tl.float16)) * (1.0 / math.sqrt(D)), -float("inf"))
            updated = tl.maximum(maximum, tl.max(ps, 1))
            scale = tl.exp(maximum - updated)
            weights = tl.exp(ps - updated[:, None])
            pv = tl.load(PV + base + j[:, None] * D + di[None, :], j[:, None] < length, 0.)
            result = result * scale[:, None] + tl.dot(weights.to(tl.float16), pv.to(tl.float16))
            denominator = denominator * scale + tl.sum(weights, 1)
            maximum = updated
        return result / denominator[:, None]
