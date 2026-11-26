"""Compare new student layouts while replaying every real search branch action."""

from copy import deepcopy
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl

from sts2.decision.token_distillation import EntityPlayoutStudent
from sts2.search.combo_runtime import BattlePool
from sts2.search.token_search import TokenSearch
from tools.profile_token_search import student_at_ffn_width


@triton.jit
def _branch_tape(LIVE, DISPATCH, META, BITS, SCORES, CHOSEN, STATS, SUMMARY, CONTROL, ROOTS,
                 TAPE, REPLAY, ERRORS, BUDGET: tl.constexpr, DEPTH: tl.constexpr,
                 STRIDE: tl.constexpr, AFTER: tl.constexpr):
    if (tl.load(CONTROL + 2) != 0) & (tl.load(CONTROL + 3) == 0) & (tl.load(SUMMARY + 2) == 0):
        count = tl.load(DISPATCH)
        replay = tl.load(REPLAY) != 0
        j = tl.arange(0, 256)
        for row in range(tl.program_id(0), count, tl.num_programs(0)):
            lane = tl.load(LIVE + row)
            root = tl.load(ROOTS + lane // BUDGET)
            step = tl.load(STATS + lane * STRIDE).to(tl.int32) - (1 if AFTER else 0)
            ptr = TAPE + (root * BUDGET + lane % BUDGET) * DEPTH + step
            if (step >= 0) & (step < DEPTH):
                if AFTER:
                    bits = tl.load(CHOSEN + lane)
                    if replay:
                        if bits != tl.load(ptr):
                            tl.atomic_add(ERRORS, 1, sem="relaxed")
                    else:
                        tl.store(ptr, bits)
                elif replay:
                    na = tl.load(META + row * 4)
                    if na > 1:
                        start = tl.load(META + row * 4 + 2)
                        expected = tl.load(ptr)
                        actual = tl.load(BITS + start + j, j < na, 0)
                        tl.store(SCORES + start + j, tl.where(actual == expected, 0., -float("inf")), j < na)
            else:
                tl.atomic_add(ERRORS, 1, sem="relaxed")


@torch.no_grad()
def compare(agent, space, cfg, rng, games, obs, expected, check):
    from sts2.learning.token_rollout import stacked

    batch = stacked(obs)
    initial = deepcopy(rng.bit_generator.state)
    tape = torch.full((cfg.slots, cfg.boss_budget, 200), -1, device="cuda", dtype=torch.int32)
    mode, errors = tape.new_zeros(1), tape.new_zeros(1)
    original = BattlePool.launch
    narrow = student_at_ffn_width(agent.student, 128)
    reference = None
    output = {}
    work_keys = ("search_roots", "search_boss_roots", "search_leaves", "search_decisions",
                 "search_transitions", "search_game_actions", "search_exit", "search_cutoff")
    for name in ("per_action", "entities_2", "entities_3", "entities_2_without_static"):
        if name == "per_action":
            agent.student = narrow
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(cfg.seed)
                agent.student = EntityPlayoutStudent(space, 3 if name == "entities_3" else 2).cuda().eval()
        engine = TokenSearch(agent, cfg, rng)
        if name == "entities_2_without_static":
            engine.entity_bank.disabled = True
        def launch(pool, kernel, args, *more, **kw):
            if kernel != "packed_apply_dynamic":
                return original(pool, kernel, args, *more, **kw)
            frame = pool.frame_pipeline
            roots = engine.entity_bank.root_ids if engine.entity_bank is not None else frame.owners
            buffers = (args[1], args[20], pool.meta, pool.bits, pool.scores, pool.chosen, pool.stats,
                       args[21], pool.step_status, roots, tape, mode, errors, pool.budget_cap, 200, pool.stats.shape[1])
            grid = (min(frame.F, 2048),)
            _branch_tape[grid](*buffers, False, num_warps=4)
            result = original(pool, kernel, args, *more, **kw)
            _branch_tape[grid](*buffers, True, num_warps=4)
            return result
        times = []
        try:
            with patch.object(BattlePool, "launch", launch):
                for iteration in range(8):
                    mode.fill_(int(name != "per_action" or iteration != 0))
                    rng.bit_generator.state = deepcopy(initial)
                    torch.cuda.synchronize()
                    start = perf_counter()
                    means, visits, counts = engine(games, batch)
                    torch.cuda.synchronize()
                    elapsed = perf_counter() - start
                    check(visits, means, expected, batch, cfg)
                    work = {key: counts[key] for key in work_keys}
                    if reference is None:
                        reference = (means.copy(), visits.copy(), work)
                    else:
                        np.testing.assert_array_equal(visits, reference[1])
                        np.testing.assert_allclose(means, reference[0], atol=2e-5, rtol=0)
                        if work != reference[2] or int(errors.item()):
                            raise ValueError(f"fixed search actions or simulator work changed {work}, {errors.item()}")
                    if iteration >= 2:
                        times.append(elapsed)
            output[name] = dict(wall_seconds=times, median_seconds=float(np.median(times)), work=work)
        finally:
            engine.close()
            del engine
            torch.cuda.empty_cache()
    return dict(models=output, recorded_branch_actions=int((tape != -1).sum()), differing_actions=int(errors.item()))
