"""Compare rollout-step barriers and GPU admission with the same resident root plans.

This measures branch execution, not live rollout latency. Each replay stages genuine
paired worlds before timing. The next recorded root of an environment is eligible
only after all leaves of its preceding root have finished. Admission reserves the
actual number of surviving lanes after the forced root action, using the largest
original cohort as its ceiling. Every requested leaf still executes.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from replay_search_refill import (
    Session, TokenAgent, TokenConfig, capture, execute, leaf_hashes, prepare_search,
)
from refill_score_tape import ScoreTape


@triton.jit
def decide(PHASE, PREVIOUS, STEP, BUDGET, DONE, SIZE, STATUS, ISSUED, LEFT, START,
           COUNT: tl.constexpr, CAP: tl.constexpr, FIXED: tl.constexpr, BLOCK: tl.constexpr,
           TRACE: tl.constexpr):
    i = tl.arange(0, BLOCK)
    valid = i < COUNT
    phase = tl.load(PHASE + i, valid, 2)
    budget = tl.load(BUDGET + i, valid, 0)
    settled = tl.load(DONE + i, valid, 0)
    phase = tl.where((phase == 1) & (settled == budget), 2, phase)
    previous = tl.load(PREVIOUS + i, valid, -1)
    ready = (phase == 0) & ((previous < 0) | (tl.gather(phase, tl.maximum(previous, 0), 0) == 2))
    if FIXED:
        step = tl.load(STEP + i, valid, 2147483647)
        ready &= step == tl.min(tl.where(phase != 2, step, 2147483647), 0)
    remaining = CAP - tl.load(STATUS)
    cost = tl.load(SIZE + i, valid, 0)
    admit = ready & (tl.cumsum(tl.where(ready, cost, 0), 0) <= remaining)
    tl.store(ISSUED + i, admit.to(tl.int32), valid)
    tl.store(PHASE + i, tl.where(admit, 1, phase), valid)
    tl.store(LEFT, tl.sum((valid & (phase != 2)).to(tl.int32), 0))
    if TRACE:
        tl.store(START + i, tl.load(STATUS + 5).to(tl.int32), admit)


@triton.jit
def open_lanes(ISSUED, FIRST, LIVE, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    root = tl.program_id(0)
    if tl.load(ISSUED + root):
        j = tl.arange(0, BLOCK)
        offset = root * WIDTH + j
        tl.store(LIVE + offset, tl.load(FIRST + offset, j < WIDTH, 0), j < WIDTH)


def resident_run(search, roots, fixed, interval, audit):
    p = search.pool
    f = p.frame_pipeline
    n = len(roots)
    def vector(values):
        return torch.tensor(values, device='cuda', dtype=torch.int32)
    last = {}
    before = []
    for i, root in enumerate(roots):
        before.append(last.get(root.env, -1))
        last[root.env] = i
    prev, steps = vector(before), vector([r.step for r in roots])
    phase = torch.zeros_like(prev)
    issued, left = torch.empty_like(prev), torch.empty_like(prev[:1])
    launched = torch.full_like(prev, -1)
    f.complete_values = lambda handles: None
    f._draining = True
    f._drain_key = None
    try:
        torch.cuda.synchronize()
        beginning = perf_counter()
        handles = p.submit({i: r.plan for i, r in enumerate(roots)})
        if any(h.slot != i for i, h in handles.items()):
            raise AssertionError('resident plans must own consecutive physical slots')
        initial = p.alive.clone()
        cost = p.budgets[:n] - p.root_done[:n]
        original_live = Counter()
        for root, lanes in zip(roots, cost.tolist(), strict=True):
            original_live[root.step] += lanes
        cap = max(original_live.values())
        p.alive.zero_()
        p.refresh()
        start = perf_counter()
        ticks, rows = p.step_last[5:7]
        admission_seconds = advance_seconds = 0.
        polls = peak = 0
        while True:
            mark = perf_counter()
            decide[(1,)](phase, prev, steps, p.budgets, p.root_done, cost, p.step_status,
                         issued, left, launched, n, cap, fixed, triton.next_power_of_2(n), audit)
            open_lanes[(n,)](issued, initial, p.alive, p.budget_cap, triton.next_power_of_2(p.budget_cap))
            p.refresh()
            peak = max(peak, p.active_count)
            polls += 1
            if peak > cap or polls > 201 * n + n:
                raise RuntimeError('admission capacity or liveness violation')
            admission_seconds += perf_counter() - mark
            if not p.active_count:
                if not int(left.item()):
                    break
                continue
            mark = perf_counter()
            f.device_tick_limit = interval
            p.tick()
            advance_seconds += perf_counter() - mark
        end = perf_counter()
        actual = leaf_hashes(p, list(handles.values()))
        bad = [i for i, r in enumerate(roots) if actual[i] != r.expected]
        mismatch = None
        if bad:
            i = bad[0]
            expected = getattr(search, '_reference_leaves', {}).get(i)
            if expected is not None:
                actual_fields = snapshot_fields(p, [handles[i]])[i]
                wrong = (actual_fields != expected).any(axis=1).nonzero()[0]
                if len(wrong):
                    j = int(wrong[0])
                    mismatch = dict(root=i, env=roots[i].env, step=roots[i].step, leaf=j,
                                    actual=actual_fields[j].tolist(), expected=expected[j].tolist())
        finish = perf_counter()
        output = p.reap()
        if len(output) != n:
            raise AssertionError('resident search returned an incomplete window')
        torch.cuda.synchronize()
        if bad:
            try:
                search._diagnostic_tape.check()
            except ValueError as error:
                mismatch = dict(leaf=mismatch, tape=str(error))
            raise AssertionError(f'fixed={fixed}, interval={interval}: {len(bad)} different root leaf digests, '
                                 f'first {bad[:4]}, example {mismatch}')
        row = dict(seconds=end-start, stage_seconds=start-beginning, finish_seconds=perf_counter()-finish,
                    decision_seconds=admission_seconds, advance_seconds=advance_seconds, polls=polls,
                    peak_live=peak, live_limit=cap, waves=p.step_last[5]-ticks, branch_rows=p.step_last[6]-rows,
                    roots=len(output), leaves=sum(r['simulations'] for r in output.values()),
                    transitions=sum(r['actual_transitions'] for r in output.values()))
        if audit:
            row['start_wave'] = (launched - ticks).tolist()
            if min(row['start_wave']) < 0:
                raise AssertionError('missing root admission')
        return row
    finally:
        f._draining = False
        f._drain_key = None


def snapshot_fields(pool, handles):
    slots = torch.tensor([h.slot for h in handles], device='cuda')
    parts = [v.view(pool.m, pool.budget_cap, -1)[slots].long()
             for v in (pool.outcomes, pool.stats, pool.policy_seeds)]
    block = torch.cat(parts, dim=2).cpu().numpy()
    return {h.key: block[j, :pool.bank[h.slot]['budget']].copy() for j, h in enumerate(handles)}


@torch.no_grad()
def experiment(checkpoint, start, steps, repeats, intervals, profile=False):
    roots, reference, work = capture(checkpoint, start, steps)
    budgets = Counter()
    for r in roots:
        budgets[r.step] += r.plan['budget']
    cap = max(budgets.values())
    game = Session(None, split_targets=True)
    try:
        model = TokenAgent.from_checkpoint(game.env.observation_space, checkpoint).cuda().eval()
    finally:
        game.close()
    cfg = TokenConfig(**checkpoint['signature']['config'])
    backing = max(cfg.slots, len(roots))
    with patch('sts2.search.token_search.search_slots', return_value=backing):
        search = prepare_search(model, replace(cfg, slots=backing), roots)
    try:
        tape = ScoreTape(search, [r.plan['budget'] for r in roots], verify_actions=profile)
        search._diagnostic_tape = tape
        with tape.mode(0):
            execute(search, roots, 'barrier', 128, cap, audit=True)
        tape.allocate()
        with tape.mode(1):
            tape.reset()
            def reference_hash(pool, handles):
                search._reference_leaves.update(snapshot_fields(pool, handles))
                return leaf_hashes(pool, handles)
            search._reference_leaves = {}
            with patch('replay_search_refill.leaf_hashes', reference_hash):
                execute(search, roots, 'barrier', 128, cap, audit=True)
            tape.check()
        trials = [(True, 128), (True, 16), *((False, k) for k in intervals)]
        records, audits, profiles = [], {}, {}
        with tape.mode(2):
            for rep in range(repeats + 1):
                for fixed, interval in (trials if rep % 2 == 0 else reversed(trials)):
                    tape.reset()
                    row = resident_run(search, roots, fixed, interval, audit=rep == 0)
                    try:
                        tape.check()
                    except ValueError as error:
                        raise ValueError(f'fixed={fixed}, interval={interval}, repeat={rep}, {error}') from error
                    if any(row[k] != work[k] for k in ('roots','transitions','leaves')):
                        raise AssertionError('work differs from original rollout')
                    mode = f'fixed_{interval}' if fixed else f'rolling_{interval}'
                    if rep:
                        records.append(dict(rep=rep, mode=mode, **row))
                    else:
                        audits[mode] = row
            if profile:
                from admission_frame_timing import frame_timing
                with frame_timing(search.pool) as bins:
                    for fixed, interval in ((True, 128), (False, 8)):
                        name = f'fixed_{interval}' if fixed else f'rolling_{interval}'
                        profiles[name] = []
                        for rep in range(4):
                            tape.reset()
                            bins.zero_()
                            row = resident_run(search, roots, fixed, interval, audit=rep == 0)
                            tape.check()
                            counts = bins.tolist()
                            if sum(b[1] for b in counts) != row['branch_rows']:
                                raise ValueError('profiled frames did not cover every executed row')
                            if rep:
                                profiles[name].append(counts)
        return dict(start=start, steps=steps, row_limit=audits['fixed_128']['live_limit'],
                    cohort_budget_limit=cap, physical_roots=backing,
                    verified_actions=profile, all_repeats_leaf_verified=True,
                    environments=cfg.slots, root_counts=dict(Counter(r.step for r in roots)),
                    root_order=[[r.step,r.env] for r in roots], audits=audits,
                    work=dict(work), original=reference, recorded_scores=tape.scores.numel(), results=records,
                    profile_fields=['frames','rows','make_inputs_ns','replay_scores_ns','selection_ns','rules_ns','compact_ns'],
                    profile_upper_bounds=[32,256,2048,8192,16384,32768], profiles=profiles)
    finally:
        search.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--start', type=int, default=64)
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--repeats', type=int, default=6)
    ap.add_argument('--profile', action='store_true')
    ap.add_argument('--interval', type=int, nargs='+', default=[8, 16])
    args = ap.parse_args()
    if args.start < 0 or min(args.steps, args.repeats, *args.interval) < 1 or max(args.interval) > 128:
        ap.error('invalid rollout window or scheduling interval')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    result = experiment(torch.load(args.checkpoint, map_location='cpu', weights_only=False),
                        args.start, args.steps, args.repeats, args.interval, args.profile)
    args.output.write_text(json.dumps(result))
