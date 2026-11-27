"""Time real GPU search branches across recorded rollout steps with and without a barrier.

Root plans include their original paired worlds and RNG seeds. Real-game steps, root
prefix encoding and exit values are outside both timings. A game's next root can
enter only after the previous root finishes. The device runs the trained student,
the production action sampler, game rules, input encoder and retirement code.
"""
import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from benchmark_sampling_without_forward import run
from sts2.decision.upper_tokens import EXIT
from sts2.learning.token_ppo import TokenAgent, TokenConfig
from sts2.search.combo_runtime import BattlePool
from sts2.search.flex_stream import StreamingPool
from sts2.search.token_search import TokenSearch
from sts2.session import Session


def leaf_hashes(pool, handles):
    slots = torch.tensor([h.slot for h in handles], device='cuda')
    matrices = [x.reshape(pool.m, pool.budget_cap, -1)[slots].cpu().numpy()
                for x in (pool.outcomes, pool.stats, pool.policy_seeds)]
    hashes = {}
    for i, h in enumerate(handles):
        digest = hashlib.sha256()
        budget = pool.bank[h.slot]['budget']
        for data in matrices:
            digest.update(data[i, :budget].tobytes())
        hashes[h.key] = digest.hexdigest()
    return hashes


@dataclass
class Root:
    env: int
    step: int
    plan: dict
    expected: str = ''


def capture(checkpoint, start, steps):
    roots, local_ids = [], {}
    work = Counter()
    prepare, submit, release = TokenSearch.prepare_roots, BattlePool.submit, StreamingPool.release_results
    environments, step = [], 0

    def begin(search, slots, obs):
        nonlocal environments, step
        environments = list(map(int, slots))
        step = search.steps
        local_ids.clear()
        return prepare(search, slots, obs)

    def store(pool, rows):
        if step <= start:
            return submit(pool, rows)
        for key, plan in rows.items():
            local_ids[key] = len(roots)
            clone = deepcopy({**plan, 'observation': dict(plan['observation'])})
            roots.append(Root(environments[key], step, clone))
        return submit(pool, rows)

    def finished(pool, handles, outputs):
        if step > start:
            for key, digest in leaf_hashes(pool, handles).items():
                roots[local_ids[key]].expected = digest
                work.update(roots=1, leaves=outputs[key]['simulations'],
                            transitions=outputs[key]['actual_transitions'])
        return release(pool, handles, outputs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(TokenSearch, 'prepare_roots', begin))
        stack.enter_context(patch.object(BattlePool, 'submit', store))
        stack.enter_context(patch.object(StreamingPool, 'release_results', finished))
        reference = run(checkpoint, start + steps, 'normal', [], [], 4, False)
    if not start and len(roots) != reference['work']['search_roots']:
        raise ValueError('captured root count differs from rollout')
    if not roots or len(roots) != work['roots'] or not all(r.expected for r in roots):
        raise ValueError('incomplete root recording')
    return roots, reference, work


def prepare_search(model, cfg, roots):
    state = {k: np.stack([r.plan['observation'][k] for r in roots])
             for k in roots[0].plan['observation']}
    search = TokenSearch(model, cfg, np.random.default_rng(0), batch_completed_roots=True, step_batch=8)
    try:
        # Preserve the original teacher prefix batch shape and order at every step.
        # Variants from permanent card changes are appended after all root prefixes.
        keys = np.arange(len(roots))
        steps = np.asarray([r.step for r in roots])
        batches = np.split(keys, np.flatnonzero(steps[1:] != steps[:-1]) + 1)
        combined = {k: torch.from_numpy(v).cuda() for k, v in state.items()}
        for group in batches:
            first, last = int(group[0]), int(group[-1]) + 1
            search.roots = {k: v[first:last] for k, v in combined.items()}
            if first == 0:
                search.prepare_roots(group, state)
            else:
                prefix = search.teacher.prepare_prefix(search.roots, EXIT)
                search.entity_bank.store(search.student.prepare_prefix(prefix).memory, first)
        search.roots = combined
        return search
    except BaseException:
        search.close()
        raise


def execute(search, roots, mode, interval, cap, *, audit=False):
    pool = search.pool
    frame = pool.frame_pipeline
    pending = defaultdict(deque)
    for i, root in enumerate(roots):
        pending[root.env].append(i)
    first_steps = sorted({r.step for r in roots})
    active = set()
    totals = Counter()
    frame.complete_values = lambda handles: None  # Branches never read endpoint scores.
    expected = {i: r.expected for i, r in enumerate(roots)}
    seen = {}
    def verify(handles):
        seen.update(leaf_hashes(pool, handles))
    if audit:
        frame.complete_values = verify

    frame._draining = True
    current = first_steps[0]
    torch.cuda.synchronize()
    start = perf_counter()
    tick_start, rows_start = pool.step_last[5:7]
    phases = Counter()
    try:
        while pending or active:
            if mode == 'barrier' and not active:
                current = min(roots[q[0]].step for q in pending.values())
            available = pool.m - len(active)
            remaining = cap - pool.active_count
            candidates = sorted((q[0], e) for e, q in pending.items() if e not in active)
            requests = {}
            for i, env in candidates:
                root = roots[i]
                budget = root.plan['budget']
                if mode == 'barrier' and root.step != current:
                    continue
                if not available or budget > remaining:
                    continue
                requests[i] = root.plan
                active.add(env)
                pending[env].popleft()
                if not pending[env]:
                    del pending[env]
                remaining -= budget
                available -= 1
            if requests:
                frame._drain_key = None
                mark = perf_counter()
                pool.submit(requests)
                phases['submit_seconds'] += perf_counter() - mark
                totals['admissions'] += 1
            if not pool.pending:
                raise ValueError('ready root exceeds pool capacity')
            if pool.active_count:
                mark = perf_counter()
                if mode == 'barrier' or not pending:
                    frame.device_tick_limit = 128
                    while pool.active_count:
                        pool.tick()
                else:
                    frame.device_tick_limit = interval
                    pool.tick()
                phases['advance_seconds'] += perf_counter() - mark
                totals['polls'] += 1
            mark = perf_counter()
            done = pool.reap()
            phases['reap_seconds'] += perf_counter() - mark
            for i, result in done.items():
                totals['roots'] += 1
                totals['transitions'] += result['actual_transitions']
                totals['leaves'] += result['simulations']
                active.remove(roots[i].env)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
    finally:
        frame._draining = False
        frame._drain_key = None
    if audit and seen != expected:
        bad = [i for i in expected if expected[i] != seen.get(i)]
        raise AssertionError(f'{mode}: {len(bad)} different roots out of {len(roots)}, first {bad[:5]}')
    return dict(seconds=elapsed, waves=pool.step_last[5]-tick_start,
                branch_rows=pool.step_last[6]-rows_start, **totals, **phases)


@torch.no_grad()
def experiment(checkpoint, start, steps, repeats, intervals, replay_logits=False):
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
    search = prepare_search(model, cfg, roots)
    with ExitStack() as resources:
        resources.callback(search.close)
        results = []
        tape = None
        if replay_logits:
            from refill_score_tape import ScoreTape
            tape = ScoreTape(search, [r.plan['budget'] for r in roots])
            with tape.mode(0):
                execute(search, roots, 'barrier', 128, cap, audit=True)
            tape.allocate()
            with tape.mode(1):
                tape.reset()
                execute(search, roots, 'barrier', 128, cap, audit=True)
                tape.check()
            resources.enter_context(tape.mode(2))
        trials = [('barrier', 128)] + [('refill', interval) for interval in intervals]
        for mode, interval in trials:
            if tape:
                tape.reset()
            execute(search, roots, mode, interval, cap, audit=True)
            if tape:
                tape.check()
        # Balance warm-up and order effects using paired, reversed trials.
        for rep in range(repeats):
            for mode, interval in (trials if rep % 2 == 0 else reversed(trials)):
                if tape:
                    tape.reset()
                row = execute(search, roots, mode, interval, cap)
                if tape:
                    tape.check()
                if (row['leaves'], row['transitions']) != (
                    work['leaves'], work['transitions']
                ):
                    raise ValueError(f'{mode}: search work differs from capture')
                results.append(dict(mode=mode if mode == 'barrier' else f'refill_{interval}', **row))
        return dict(start=start, steps=steps, intervals=intervals, row_limit=cap, root_limit=search.pool.m,
                    replay_logits=replay_logits, recorded_scores=tape.scores.numel() if tape else None,
                    verified_leaf_fields=['outcome','stats','policy_seed'], reference=reference, results=results)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--steps', type=int, default=8)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--replay-logits', action='store_true', help='replay each original logit and omit the student forward')
    ap.add_argument('--repeats', type=int, default=4)
    ap.add_argument('--interval', type=int, nargs='+', default=[16])
    args = ap.parse_args()
    if args.start < 0 or min(args.steps, args.repeats, *args.interval) < 1 or max(args.interval) > 128:
        ap.error('positive steps and repetitions and an interval of 1 to 128 are required')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    result = experiment(torch.load(args.checkpoint, map_location='cpu', weights_only=False),
                        args.start, args.steps, args.repeats, args.interval, args.replay_logits)
    args.output.write_text(json.dumps(result))
    print(json.dumps(result['results']), flush=True)
