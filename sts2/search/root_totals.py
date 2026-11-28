"""Small device reductions for the token teacher's paired, round-robin search."""

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _mean(VALUES, PLAN, OUT, WIDTH: tl.constexpr, LOG_WIDTH: tl.constexpr):
    action = tl.program_id(0)
    # Each row describes one visited public button, in its native world order.
    offset = tl.load(PLAN + action * 3)
    stride = tl.load(PLAN + action * 3 + 1)
    visits = tl.load(PLAN + action * 3 + 2)
    world = tl.arange(0, WIDTH)
    row = tl.load(VALUES + offset + world * stride, world < visits, 0.)
    total = tl.sum(row.to(tl.float64), 0)
    # With a wide exponent spread, a different addition order can change the
    # rounded FP32 mean. Match the reference's leaf order in that case.
    exponent = (row.to(tl.uint32, bitcast=True) >> 23) & 255
    exponent = tl.maximum(exponent.to(tl.int32), 1)
    low = tl.min(tl.where(row != 0, exponent, 256), 0)
    high = tl.max(tl.where(row != 0, exponent, 0), 0)
    if high - low + 24 + LOG_WIDTH > 53:
        total = tl.full((), 0., tl.float64)
        for i in range(visits):
            total += tl.load(VALUES + offset + i * stride).to(tl.float64)
    tl.store(OUT + action, (total / visits).to(tl.float32))


def action_layout(offsets, buttons, budgets):
    """Derive the ordered leaf ranges and public columns when the roots are admitted."""
    counts = np.array([len(row) for row in buttons], np.int32)
    budgets = np.asarray(budgets, np.int32)
    visited = np.minimum(budgets, counts)
    owners = np.repeat(np.arange(len(visited)), visited)
    local = np.arange(len(owners)) - np.repeat(np.cumsum(visited) - visited, visited)
    visits = (budgets[owners] - 1 - local) // counts[owners] + 1
    plan = np.column_stack((np.asarray(offsets)[owners] + local, counts[owners], visits)).astype(np.int32)
    ids = np.concatenate([row[:n] for row, n in zip(buttons, visited, strict=True)])
    width = triton.next_power_of_2(int(visits.max()))
    return owners, ids, visits, plan, width


def device_means(values, plan, width):
    means = values.new_empty(plan.shape[0])
    _mean[(plan.shape[0],)](values, plan, means, width, width.bit_length() - 1)
    return means


def action_means(values, offsets, buttons, budgets):
    """Return visited buttons and FP32 means, preserving a partial last world."""
    owners, ids, visits, plan, width = action_layout(offsets, buttons, budgets)
    host = device_means(values, torch.as_tensor(plan, device=values.device), width).cpu().numpy()
    if not np.isfinite(host).all():
        raise ValueError("nonfinite token teacher search value")
    return owners, ids, visits, host


@triton.jit
def _stats(STATS, OUTCOMES, SLOTS, BUDGETS, OUT, CAP: tl.constexpr, COLS: tl.constexpr,
           WIDTH: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(SLOTS + row)
    budget = tl.load(BUDGETS + slot)
    idx = tl.arange(0, WIDTH)
    physical = slot * CAP + idx
    for k in tl.static_range(4):
        col = (1, 2, 7, 11)[k]
        v = tl.load(STATS + physical * COLS + col, idx < budget, 0)
        tl.store(OUT + row * 5 + k, tl.sum(v, 0))
    outcome = tl.load(OUTCOMES + physical, idx < budget, -1)
    tl.store(OUT + row * 5 + 4, tl.sum((outcome == 0).to(tl.int32), 0))


def training_stats(pool, slots, width):
    result = torch.empty((len(slots), 5), device=slots.device, dtype=torch.int64)
    _stats[(len(slots),)](pool.stats, pool.outcomes, slots, pool.budgets, result,
                          pool.budget_cap, pool.stats.shape[1], triton.next_power_of_2(width))
    return result.cpu().tolist()
