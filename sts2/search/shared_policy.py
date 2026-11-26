"""Reuse deck action scores only for bitwise-equal inputs in the current frame.

The hash proposes one representative; full comparison decides whether it is safe
to omit a row. The table is cleared on every replay, so it never reuses scores
across frames or weight versions. Only ordinary action rows participate. Root
and value-only scoring must retain their own value outputs.

Deck action heads read keys[:, 0], legal actions, selected cards, remaining
selections and the packed token inputs. Entity order and action order are also
compared. Hash collisions can lose sharing opportunities, never change scores.
Temporary action counts are restored even when packing exceeds its capacity.
"""

import triton
import triton.language as tl
import torch


@triton.jit
def _token_candidates(ROWS, OWNER, SELECT, CAT, SCALARS, TABLE, HASH,
                      CAT_WIDTH: tl.constexpr, SCALAR_WIDTH: tl.constexpr, CAP: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 32)
    src = tl.load(ROWS + row)
    cat = tl.load(CAT + src * CAT_WIDTH + j)
    x = tl.load(SCALARS + src * SCALAR_WIDTH + (j * 47) % SCALAR_WIDTH).to(tl.uint32, bitcast=True)
    mixed = (x ^ cat.to(tl.uint32) * 0x9E3779B9) * (2 * j + 1).to(tl.uint32)
    h = tl.sum(mixed ^ (mixed >> 16), 0).to(tl.uint32)
    h ^= tl.load(OWNER + row).to(tl.uint32) * 0x85EBCA6B
    h ^= tl.load(SELECT + row).to(tl.uint32) * 0x27D4EB2D
    key = (h ^ (h >> 13)) & (CAP - 1)
    tl.store(HASH + row, key)
    tl.atomic_min(TABLE + key, row, sem="relaxed")


@triton.jit
def _token_equal(ROWS, OWNER, SELECT, FIELDS, TABLE, HASH, REPS,
                 WIDTHS: tl.constexpr, LEGAL_FIELD: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    other = tl.load(TABLE + tl.load(HASH + row))
    equal = (other < row) & (tl.load(OWNER + row) == tl.load(OWNER + other))
    equal &= tl.load(SELECT + row) == tl.load(SELECT + other)
    if equal:
        src, dst = tl.load(ROWS + row), tl.load(ROWS + other)
        for i in tl.static_range(len(WIDTHS)):
            start = 0
            while equal & (start < WIDTHS[i]):
                j = start + tl.arange(0, BLOCK)
                x = tl.load(FIELDS[i] + src * WIDTHS[i] + j, j < WIDTHS[i], 0)
                y = tl.load(FIELDS[i] + dst * WIDTHS[i] + j, j < WIDTHS[i], 0)
                if i == LEGAL_FIELD:
                    difference = (x == -1) != (y == -1)
                else:
                    difference = x != y
                equal = tl.sum(difference.to(tl.int32), 0) == 0
                start += BLOCK
    tl.store(REPS + row, tl.where(equal, other, row))


def token_representatives(rows, owners, selections, raw):
    """Reuse the frame's first exact public input. Each row keeps its own RNG and action bits."""
    capacity = triton.next_power_of_2(4 * len(rows))
    table = rows.new_full((capacity,), 2147483647, dtype=torch.int32)
    proposed = table.new_empty(len(rows))
    representatives = rows.new_empty(len(rows))
    widths = tuple(t[0].numel() for t in raw)
    _token_candidates[(len(rows),)](rows, owners, selections, raw[1], raw[0], table, proposed,
                                    widths[1], widths[0], capacity, num_warps=1)
    _token_equal[(len(rows),)](rows, owners, selections, raw, table, proposed, representatives,
                               widths, 4, 256, num_warps=4)
    return representatives


@triton.jit
def propose(META, CHUNK, FEAT, IDS, DISPATCH, FLAGS, TABLE, HASH, CAP: tl.constexpr):
    if tl.load(FLAGS + 2) == 0:
        count = tl.load(DISPATCH)
        d = tl.arange(0, 32)
        for sid in range(tl.program_id(0), count, tl.num_programs(0)):
            na = tl.load(META + sid * 4)
            ne = tl.load(META + sid * 4 + 1)
            if (
                (na > 1)
                & (na <= 256)
                & (ne > 0)
                & (ne <= 121)
                & (tl.load(META + sid * 4 + 3) == 1)
            ):
                pos = d % ne
                at = tl.load(CHUNK + sid * 16 + pos // 64) + pos % 64
                sample = tl.load(FEAT + at * 64 + (d * 13) % 64).to(
                    tl.uint32, bitcast=True
                )
                slot = tl.load(IDS + at).to(tl.uint32)
                x = (sample ^ (slot * 0x9E3779B9)) * (1 + d.to(tl.uint32) * 2)
                x = (x ^ (x >> 16)) * 0x85EBCA6B
                h = tl.sum(x, 0).to(tl.uint32) ^ (na.to(tl.uint32) * 0x27D4EB2D)
                h = ((h ^ (h >> 16)) * 0x85EBCA6B).to(tl.uint32)
                key = (h ^ (h >> 13)) & (CAP - 1)
                tl.store(HASH + sid, key)
                tl.atomic_min(TABLE + key, sid, sem="relaxed")


@triton.jit
def compare(
    META,
    CHUNK,
    FEAT,
    IDS,
    ZONES,
    MON,
    KEYS,
    BITS,
    LEGAL,
    SEL,
    REM,
    DISPATCH,
    FLAGS,
    TABLE,
    HASH,
    REPS,
    SAVED,
    OWNERS,
    LIVE=None, PREFIX=None, HAS_PREFIX: tl.constexpr = False,
):
    if tl.load(FLAGS + 2) == 0:
        count = tl.load(DISPATCH)
        d = tl.arange(0, 256)
        e = tl.arange(0, 512)
        for sid in range(tl.program_id(0), count, tl.num_programs(0)):
            na = tl.load(META + sid * 4)
            ne = tl.load(META + sid * 4 + 1)
            tl.store(REPS + sid, -1)
            if (
                (na > 1)
                & (na <= 256)
                & (ne > 0)
                & (ne <= 121)
                & (tl.load(META + sid * 4 + 3) == 1)
            ):
                other = tl.load(TABLE + tl.load(HASH + sid))
                mb = META + other * 4
                same_prefix = True
                if HAS_PREFIX:
                    same_prefix = tl.load(PREFIX + tl.load(LIVE + sid)) == tl.load(PREFIX + tl.load(LIVE + other))
                if (
                    (other != sid)
                    & same_prefix
                    & (na == tl.load(mb))
                    & (ne == tl.load(mb + 1))
                    & (tl.load(META + sid * 4 + 3) == tl.load(mb + 3))
                ):
                    a = tl.load(META + sid * 4 + 2)
                    b = tl.load(mb + 2)
                    differ = (
                        tl.load(BITS + a + d, d < na, 0)
                        != tl.load(BITS + b + d, d < na, 0)
                    ) | (
                        tl.load(KEYS + (a + d) * 10, d < na, 0)
                        != tl.load(KEYS + (b + d) * 10, d < na, 0)
                    )
                    differ |= tl.load(LEGAL + sid * 198 + d, d < 198, 0) != tl.load(
                        LEGAL + other * 198 + d, d < 198, 0
                    )
                    differ |= tl.load(SEL + sid * 10 + d, d < 10, 0).to(
                        tl.int32, bitcast=True
                    ) != tl.load(SEL + other * 10 + d, d < 10, 0).to(
                        tl.int32, bitcast=True
                    )
                    at = tl.load(CHUNK + sid * 16 + d // 64, d < ne, 0) + d % 64
                    bt = tl.load(CHUNK + other * 16 + d // 64, d < ne, 0) + d % 64
                    differ |= (
                        (tl.load(IDS + at, d < ne, 0) != tl.load(IDS + bt, d < ne, 0))
                        | (
                            tl.load(ZONES + at, d < ne, 0)
                            != tl.load(ZONES + bt, d < ne, 0)
                        )
                        | (tl.load(MON + at, d < ne, 0) != tl.load(MON + bt, d < ne, 0))
                    )
                    equal = (tl.sum(differ.to(tl.int32), 0) == 0) & (
                        tl.load(REM + sid) == tl.load(REM + other)
                    )
                    block = 0
                    while equal & (block * 512 < ne * 64):
                        j = block * 512 + e
                        t = j // 64
                        x = tl.load(CHUNK + sid * 16 + t // 64, t < ne, 0) + t % 64
                        y = tl.load(CHUNK + other * 16 + t // 64, t < ne, 0) + t % 64
                        u = tl.load(FEAT + x * 64 + e % 64, t < ne, 0).to(
                            tl.uint32, bitcast=True
                        )
                        v = tl.load(FEAT + y * 64 + e % 64, t < ne, 0).to(
                            tl.uint32, bitcast=True
                        )
                        equal = tl.sum((u != v).to(tl.int32), 0) == 0
                        block += 1
                    if equal:
                        tl.store(REPS + sid, other)
                        tl.store(SAVED + sid, na)
                        tl.store(OWNERS + a + d, sid, d < na)
                        tl.store(META + sid * 4, 1)


@triton.jit
def scatter(META, SCORE, DISPATCH, SUMMARY, REPS, SAVED, TOTAL):
    n = tl.load(DISPATCH)
    d = tl.arange(0, 256)
    sumrows = 0
    for sid in range(tl.program_id(0), n, tl.num_programs(0)):
        k = tl.load(REPS + sid)
        if k >= 0:
            na = tl.load(SAVED + sid)
            tl.store(META + sid * 4, na)
            if tl.load(SUMMARY + 2) == 0:
                a = tl.load(META + sid * 4 + 2)
                b = tl.load(META + k * 4 + 2)
                tl.store(SCORE + a + d, tl.load(SCORE + b + d, d < na, 0.0), d < na)
                sumrows += 1
    if sumrows:
        tl.atomic_add(SUMMARY + 9, sumrows, sem="relaxed")
        tl.atomic_add(TOTAL, sumrows, sem="relaxed")


def prepare(p, w, n, rows=None):
    rows = len(w["shared_rep"]) if rows is None else rows
    cap = 4 * triton.next_power_of_2(rows)
    w["shared_table"][:cap].fill_(2147483647)
    w["shared_rep"][:rows].fill_(-1)
    propose[(n,)](
        p.meta,
        p.chunks,
        p.numbers,
        p.ids,
        w["dispatch"],
        p.allocator,
        w["shared_table"],
        w["shared_hash"],
        cap,
        num_warps=1,
    )
    bank = getattr(p.flat, "prefix_bank", None)
    prefix_args = (w["live"], bank.owners, True) if bank is not None else ()
    compare[(n,)](
        p.meta,
        p.chunks,
        p.numbers,
        p.ids,
        p.zones,
        p.monsters,
        p.keys,
        p.bits,
        w["legal"],
        w["selected"],
        w["remaining"],
        w["dispatch"],
        p.allocator,
        w["shared_table"],
        w["shared_hash"],
        w["shared_rep"],
        w["shared_saved"],
        w["owners"],
        *prefix_args,
        num_warps=4,
    )


def finish(p, w, n):
    scatter[(n,)](
        p.meta,
        p.scores,
        w["dispatch"],
        w["summary"],
        w["shared_rep"],
        w["shared_saved"],
        w["shared_total"],
        num_warps=4,
    )
