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
    probs = tl.exp(scores - tl.max(scores, 1)[:, None])
    probs = probs / tl.sum(probs, 1)[:, None]
    v = tl.load(
        qkv + (ts + ki[:, None]) * (3 * H * D) + 2 * H * D + h * D + di[None, :],
        ki[:, None] < nt,
        0.0,
    )
    return tl.dot(probs, v, input_precision="ieee")
