"""Allocate public root order, nonce and leaf offsets on the device from a rank's saved PCG64."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _multiply_high(x, y):
    return tl.inline_asm_elementwise("mul.hi.u64 $0, $1, $2;", constraints="=l,l,l",
                                    args=[x,y], dtype=tl.uint64, is_pure=True, pack=1)


@triton.jit
def _next64(lo, hi, inc_lo, inc_hi):
    multiplier = tl.full((), 0x4385df649fccf645, tl.uint64)
    product = lo * multiplier
    next_lo = product + inc_lo
    next_hi = hi * multiplier + lo * 0x2360ed051fc65da4 + _multiply_high(lo,multiplier) + inc_hi
    next_hi += (next_lo < product).to(tl.uint64)
    word = next_lo ^ next_hi
    rot = next_hi >> 58
    return next_lo, next_hi, (word >> rot) | (word << ((64 - rot) & 63))


@triton.jit
def _buttons(LEGAL, ELIGIBLE, BOSS, ORDER, SIZE, BUDGET, COLS: tl.constexpr, WIDTH: tl.constexpr,
             NORMAL: tl.constexpr, BOSS_BUDGET: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    valid = tl.load(LEGAL + row*COLS + col, col < COLS, 0).to(tl.int1)
    size = tl.sum(valid.to(tl.int32), 0)
    searched = (size > 1) & tl.load(ELIGIBLE+row).to(tl.int1)
    place = tl.cumsum(valid.to(tl.int32), 0)-1
    tl.store(ORDER + row*COLS + place, col, valid & searched)
    tl.store(SIZE+row, tl.where(searched, size, 0))
    budget = tl.where(tl.load(BOSS+row).to(tl.int1), BOSS_BUDGET, NORMAL)
    tl.store(BUDGET+row, tl.where(searched, budget, 0))


@triton.jit
def _allocate(STATE, SIZE, BUDGET, ORDER, NONCE, OFFSET, SLOTS: tl.constexpr, COLS: tl.constexpr):
    lo = tl.load(STATE).to(tl.uint64)
    hi = tl.load(STATE+1).to(tl.uint64)
    inc_lo = tl.load(STATE+2).to(tl.uint64)
    inc_hi = tl.load(STATE+3).to(tl.uint64)
    cached = tl.load(STATE+4).to(tl.int1)
    cache = tl.load(STATE+5).to(tl.uint32)
    total = tl.full((), 0, tl.int32)
    bound = tl.full((), 0x7fffffffffffffff, tl.uint64)
    # Only the original rank-wide stream is serial. Each game has already compacted its legal buttons.
    for row in range(SLOTS):
        n = tl.load(SIZE+row)
        tl.store(OFFSET+row, total)
        total += tl.load(BUDGET+row)
        if n > 0:
            lo, hi, raw = _next64(lo, hi, inc_lo, inc_hi)
            # NumPy's bounded uint64 rejects the bottom 2 of 2**64 products for this bound.
            while raw * bound < 2:
                lo, hi, raw = _next64(lo, hi, inc_lo, inc_hi)
            tl.store(NONCE+row, _multiply_high(raw, bound))
            p = ORDER+row*COLS
            i = n-1
            while i > 0:
                mask = i | (i >> 1)
                mask |= mask >> 2
                mask |= mask >> 4
                j = i+1
                while j > i:
                    if cached:
                        part = cache
                        cached = tl.full((), False, tl.int1)
                    else:
                        lo, hi, raw = _next64(lo, hi, inc_lo, inc_hi)
                        part = raw.to(tl.uint32)
                        cache = (raw >> 32).to(tl.uint32)
                        cached = tl.full((), True, tl.int1)
                    j = (part & mask.to(tl.uint32)).to(tl.int32)
                a = tl.load(p+i)
                b = tl.load(p+j)
                tl.store(p+i, b)
                tl.store(p+j, a)
                i -= 1
        else:
            tl.store(NONCE+row, -1)
    tl.store(STATE, lo)
    tl.store(STATE+1, hi)
    tl.store(STATE+4, cached.to(tl.int64))
    tl.store(STATE+5, cache.to(tl.int64))


def rank_words(state):
    if state["bit_generator"] != "PCG64":
        raise ValueError("expected the original PCG64 search stream")
    s, inc = (state["state"][k] for k in ("state","inc"))
    mask = (1 << 64)-1
    return np.array([s & mask, s >> 64, inc & mask, inc >> 64, state["has_uint32"], state["uinteger"]],
                    dtype=np.uint64)


class DeviceRootOrder:
    def __init__(self, state, slots, columns, *, device, normal_budget, boss_budget):
        if not 0 < columns <= 198 or slots < 1 or min(normal_budget,boss_budget) < 1:
            raise ValueError("invalid public root dimensions or budget")
        self.slots, self.columns = slots, columns
        self.normal_budget, self.boss_budget = normal_budget, boss_budget
        self.state = torch.as_tensor(rank_words(state).view(np.int64), device=device)
        self.order = torch.full((slots,columns), -1, device=device, dtype=torch.int32)
        self.sizes = torch.empty(slots, device=device, dtype=torch.int32)
        self.nonce = torch.empty(slots, device=device, dtype=torch.int64)
        self.budgets = torch.empty_like(self.sizes)
        self.offsets = torch.empty_like(self.sizes)

    def advance(self, legal, eligible, boss):
        if (legal.shape != self.order.shape or eligible.shape != self.sizes.shape or boss.shape != eligible.shape
                or any(not v.is_contiguous() or v.device != self.order.device for v in (legal,eligible,boss))):
            raise ValueError("expected contiguous public masks in real game-slot order")
        _buttons[(self.slots,)](legal, eligible, boss, self.order, self.sizes, self.budgets, self.columns,
                                triton.next_power_of_2(self.columns), self.normal_budget, self.boss_budget)
        _allocate[(1,)](self.state, self.sizes, self.budgets, self.order, self.nonce, self.offsets,
                        self.slots, self.columns, num_warps=1)

    def restore_generator(self, generator):
        words = self.state.cpu().numpy().view(np.uint64)
        state = generator.bit_generator.state
        if state["bit_generator"] != "PCG64":
            raise ValueError("expected the saved PCG64 search stream")
        state["state"]["state"] = int(words[0]) | int(words[1]) << 64
        state["state"]["inc"] = int(words[2]) | int(words[3]) << 64
        state.update(has_uint32=int(words[4]),uinteger=int(words[5]))
        generator.bit_generator.state = state
