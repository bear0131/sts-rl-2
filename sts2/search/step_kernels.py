"""Stable device compaction and transactional frame accounting."""

import triton
import triton.language as tl


# Control: active, cursor, enabled, error, compact, ticks, applied, choices,
# forced, model_frames, tokens, queries, actions, attention_blocks, frames,
# overflows, first_failed_summary[10], failed_count, context_pause, tick_limit,
# fused single targets, enable deterministic continuation, fused end turns.
@triton.jit
def compact_local(
    ALIVE,
    DIRTY,
    PREFIX,
    TOTALS,
    C,
    N: tl.constexpr,
    B: tl.constexpr,
    DECK: tl.constexpr,
    LIVE=None, CANDIDATES=None, ACTIVE_LIST: tl.constexpr = False,
):
    if tl.load(C + 4):
        b = tl.program_id(0)
        i = b * B + tl.arange(0, B)
        valid = i < N
        if ACTIVE_LIST:
            valid &= i < tl.load(C)
            job = tl.load(LIVE + i, valid, 0)
            tl.store(CANDIDATES + i, job, valid)
        else:
            job = i
        x = (tl.load(ALIVE + job, valid, 0) != 0).to(tl.int32)
        y = tl.cumsum(x, 0)
        tl.store(PREFIX + i, y, i < N)
        tl.store(TOTALS + b, tl.sum(x, 0))
        dirty = tl.full((B,), 0, tl.int32)
        if DECK:
            dirty = ((x != 0) & (tl.load(DIRTY + job, valid, 0) != 0)).to(tl.int32)
        tl.store(TOTALS + tl.cdiv(N, B) + b, tl.sum(dirty, 0))


@triton.jit
def compact_scatter(
    ALIVE,
    PREFIX,
    TOTALS,
    LIVE,
    WORLDS,
    C,
    N: tl.constexpr,
    ROOT_BUDGET: tl.constexpr,
    B: tl.constexpr,
    CB: tl.constexpr,
    CANDIDATES=None, ACTIVE_LIST: tl.constexpr = False,
):
    if tl.load(C + 4):
        b = tl.program_id(0)
        i = b * B + tl.arange(0, B)
        q = tl.arange(0, CB)
        offset = tl.sum(tl.load(TOTALS + q, q < b, 0), 0)
        valid = i < N
        if ACTIVE_LIST:
            valid &= i < tl.load(C)
            job = tl.load(CANDIDATES + i, valid, 0)
        else:
            job = i
        valid &= tl.load(ALIVE + job, valid, 0) != 0
        dst = offset + tl.load(PREFIX + i, i < N, 0) - 1
        tl.store(LIVE + dst, job, valid)
        tl.store(WORLDS + dst, job // ROOT_BUDGET, valid)


@triton.jit
def compact_finish(TOTALS, C, NB: tl.constexpr, CB: tl.constexpr,
                   ROOT_DONE=None, DUE=None, ROOTS: tl.constexpr = 0, RB: tl.constexpr = 1,
                   ONE_HANDOFF: tl.constexpr = False):
    if tl.load(C + 4):
        q = tl.arange(0, CB)
        n = tl.sum(tl.load(TOTALS + q, q < NB, 0), 0)
        tl.store(C, n)
        tl.store(C + 1, 0)
        tl.store(C + 4, 0)
        tl.store(C + 27, tl.sum(tl.load(TOTALS + NB + q, q < NB, 0), 0) > 0)
        if DUE is not None:
            owner = tl.arange(0, RB)
            budget = tl.load(DUE + owner, owner < ROOTS, 0)
            done = tl.load(ROOT_DONE + owner, owner < ROOTS, 0)
            ready = (budget > 0) & (budget == done)
            nready = tl.sum(ready.to(tl.int32), 0)
            if ONE_HANDOFF:
                ndue = tl.sum((budget > 0).to(tl.int32), 0)
                notify = (nready > 0) & (nready * 2 >= ndue)
            else:
                notify = nready > 0
            if notify:
                if ONE_HANDOFF:
                    tl.store(DUE + owner, 0, budget > 0)
                    tl.store(DUE + ROOTS, 1)
                else:
                    tl.store(DUE + owner, 0, ready)
                # The conditional graph checks this bound before its next frame.
                tl.store(C + 28, tl.load(C + 5))


@triton.jit
def frame_prepare(
    LIVE, WORLDS, OUT_LIVE, OUT_WORLDS, DISPATCH, C, F: tl.constexpr, B: tl.constexpr,
    WORK=None, COUNTERS: tl.constexpr = 2,
):
    active = tl.load(C)
    cursor = tl.load(C + 1)
    enabled = (
        (tl.load(C + 2) != 0)
        & (tl.load(C + 3) == 0)
        & (tl.load(C + 27) == 0)
        & (tl.load(C + 5) < tl.load(C + 28))
    )
    count = tl.where(enabled, tl.minimum(F, active - cursor), 0).to(tl.int32)
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = (i < F) & (i < count)
    job = tl.load(LIVE + cursor + i, valid, 0)
    world = tl.load(WORLDS + cursor + i, valid, 0)
    tl.store(OUT_LIVE + i, job, i < F)
    tl.store(OUT_WORLDS + i, world, i < F)
    if tl.program_id(0) == 0:
        tl.store(DISPATCH, count)
        if WORK is not None:
            tl.store(WORK + tl.arange(0, COUNTERS), 0)


@triton.jit
def frame_commit(SUMMARY, DISPATCH, C, WORK=None, COUNTERS: tl.constexpr = 2):
    n = tl.load(DISPATCH).to(tl.int64)
    if (tl.load(C + 2) != 0) & (tl.load(C + 3) == 0) & (n > 0):
        flags = tl.load(SUMMARY + 2)
        if flags != 0:
            tl.store(C + 3, flags)
            tl.store(C + 15, tl.load(C + 15) + 1)
            q = tl.arange(0, 16)
            v = tl.load(SUMMARY + q, q < 10, 0).to(tl.int64)
            tl.store(C + 16 + q, v, q < 10)
            tl.store(C + 26, n)
        else:
            real = tl.load(SUMMARY + 9).to(tl.int64)
            cursor = tl.load(C + 1) + n
            tl.store(C + 1, cursor)
            tl.store(C + 6, tl.load(C + 6) + n)
            tl.store(C + 7, tl.load(C + 7) + real)
            tl.store(C + 8, tl.load(C + 8) + n - real)
            tl.store(C + 14, tl.load(C + 14) + 1)
            if WORK is not None:
                j = tl.arange(0, COUNTERS)
                tl.store(C + 32 + j, tl.load(C + 32 + j) + tl.load(WORK + j))
            if real > 0:
                tl.store(C + 9, tl.load(C + 9) + 1)
                tl.store(C + 10, tl.load(C + 10) + tl.load(SUMMARY + 5))
                tl.store(C + 11, tl.load(C + 11) + tl.load(SUMMARY + 6))
                tl.store(C + 12, tl.load(C + 12) + tl.load(SUMMARY))
                tl.store(
                    C + 13,
                    tl.load(C + 13) + tl.load(SUMMARY + 7) + tl.load(SUMMARY + 8),
                )
            if cursor == tl.load(C):
                tl.store(C + 4, 1)
                tl.store(C + 5, tl.load(C + 5) + 1)


@triton.jit
def group_rule_rows(GROUPS, LIVE, META, OUT_LIVE, OUT_META, DISPATCH, SUMMARY, CONTROL,
                    B: tl.constexpr, INTERLEAVE: tl.constexpr = False):
    """Keep each selected action and its metadata on the same simulation lane."""
    base = tl.program_id(0) * B
    count = tl.load(DISPATCH)
    if (base < count) & (tl.load(CONTROL + 2) != 0) & (tl.load(CONTROL + 3) == 0) & (tl.load(SUMMARY + 2) == 0):
        lane = tl.arange(0, B)
        valid = base + lane < count
        group = tl.load(GROUPS + base + lane, valid, 0x7fffff).to(tl.uint32)
        # Original lane breaks ties. Padded entries sort after all action groups.
        order = tl.sort((group * B + lane).to(tl.uint32))
        if INTERLEAVE:
            n = tl.minimum(count - base, B)
            position = tl.where(lane % 2 == 0, lane // 2, n - 1 - lane // 2)
            order = tl.gather(order, tl.where(valid, position, lane), axis=0)
        source = base + (order & (B - 1)).to(tl.int32)
        tl.store(OUT_LIVE + base + lane, tl.load(LIVE + source, valid, 0), valid)
        for field in tl.static_range(4):
            value = tl.load(META + 4 * source + field, valid, 0)
            tl.store(OUT_META + 4 * (base + lane) + field, value, valid)
