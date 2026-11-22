"""Matched ablations of the production student's real branch work on one fixed search batch."""

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import replace
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sts2.decision.upper_tokens import TokenMemory
from sts2.learning.token_rollout import stacked


@contextmanager
def audit_entity_frames(engine):
    """Compare the captured native scores with an independent decode of the same live simulator pages."""
    from sts2.decision.upper_tokens import EXIT
    from sts2.search.combo_runtime import BattlePool
    from tools.benchmark_combat_branches import native_layout

    original = BattlePool.tick
    samples = []
    checked = set()

    def tick(pool):
        if pool is engine.pool and engine.steps % 64 == 1 and engine.steps not in checked and pool.active_count:
            checked.add(engine.steps)
            positions = torch.linspace(0, pool.active_count - 1, min(24, pool.active_count), device="cuda").long()
            lanes = pool.live[positions].contiguous()
            physical = pool.job_roots[lanes.long()]
            frame = pool.frame_pipeline
            frame.refresh_contexts(lanes)
            layout = frame.run(0, len(lanes), selected=lanes, worlds=physical)
            owners = engine.entity_bank.root_ids[physical.long()].long()
            obs = engine.live_observations(lanes, owners)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prefix = engine.student.prepare_prefix(engine.teacher.prepare_prefix(obs, EXIT)).memory
            with torch.autocast("cuda", enabled=False):
                empty = engine.student(obs, None).softmax(1)
                dense = engine.student(obs, prefix).softmax(1)
                _, present, _, _ = engine.student.combat.token_inputs(dict(obs, _combat_context=empty.new_zeros(len(lanes), 64)))
            keep, query = native_layout(present, obs)
            choice = obs["combat_legal"].sum(1) > 1
            token_counts = int(keep[choice].sum()), int(query[choice].sum())
            if tuple(layout[5:7]) != token_counts:
                raise ValueError(f"native entity token and query counts differ from the reference {layout[5:7]} {token_counts}")
            expected = empty if engine.entity_bank.disabled else dense
            maximum = 0.
            for row, (na, _, offset, _) in enumerate(pool.meta[:len(lanes)].tolist()):
                if na <= 1:
                    continue
                ids = pool.keys[offset:offset+na, 0].long()
                if not torch.equal(ids.sort().values, obs["combat_legal"][row].nonzero().flatten()):
                    raise ValueError("the native action head lost a legal action")
                actual = pool.scores[offset:offset+na].float().softmax(0)
                maximum = max(maximum, float((actual - expected[row, ids]).abs().max()))
            effect = float((empty - dense).abs().max())
            if maximum > .003 or not torch.isfinite(dense).all() or effect == 0 and choice.any():
                raise ValueError(f"native entity probabilities disagree with the dense student {maximum}, K/V effect {effect}")
            samples.append(dict(step=engine.steps, rows=int(choice.sum()), tokens=token_counts[0], queries=token_counts[1],
                                max_probability_error=maximum, static_probability_effect=effect))
        return original(pool)

    with patch.object(BattlePool, "tick", tick):
        yield samples


def student_at_ffn_width(student, width):
    """Slice the hidden neurons of the frozen branch FFNs while preserving all other weights."""
    from sts2.decision.token_distillation import TokenPlayoutStudent

    model_width = student.input.out_features
    original_width = student.layers[0].ff1.out_features
    if width < model_width or width > original_width or width % model_width:
        raise ValueError("the replay FFN width must be a multiple of the model width within the checkpoint")
    if width == original_width:
        return student
    with torch.random.fork_rng(devices=[]):
        narrow = TokenPlayoutStudent(depth=len(student.layers), width=model_width,
                                     ffn_multiplier=width // model_width, pool_piles=student.pool_piles)
    trained = student.state_dict()
    narrow.load_state_dict({k: trained[k][tuple(slice(0, n) for n in target.shape)]
                            for k, target in narrow.state_dict().items()})
    return narrow.to(student.input.weight).eval()


@contextmanager
def audit_pending_exits(engine, report, *, compare_native=False):
    """Verify that score graph replays preserve the simulator's published exit inputs until evaluation."""
    from sts2.search.token_leaf import ExitValues

    add, finish = ExitValues.add, ExitValues.finish
    recorded = []

    def remember(exits, *args):
        add(exits, *args)
        if engine.steps <= 2 or engine.steps % 64 == 1:
            tensor = exits.features[-1]
            indices = sorted({0, len(tensor) // 2, len(tensor) - 1})
            recorded.append((tensor, indices, tensor[indices].cpu()))

    def verify(exits, values):
        for tensor, indices, expected in recorded:
            if not torch.equal(tensor[indices].cpu(), expected):
                raise ValueError(f"student scoring overwrote live exit inputs at step {engine.steps}")
            report["verified_exit_rows"] += len(indices)
        recorded.clear()
        return finish(exits, values)

    report["verified_exit_rows"] = 0
    with ExitStack() as patches:
        patches.enter_context(patch.object(ExitValues, "add", remember))
        patches.enter_context(patch.object(ExitValues, "finish", verify))
        if compare_native:
            from sts2.search import token_pool
            read = token_pool.read_pool_exits
            report["verified_native_exit_rows"] = 0

            def checked(pool, jobs, physical, bindings, dynamic):
                observation = read(pool, jobs, physical, bindings, dynamic)
                if engine.steps <= 2 or engine.steps % 64 == 1:
                    ix = sorted({0, len(jobs) // 2, len(jobs) - 1})
                    sample = jobs[ix]
                    frame = pool.frame_pipeline
                    frame.observe(sample, sample.new_tensor([len(ix)]), exits=True, capacity=len(ix))
                    f, c, _, misc, _, status = (v[:len(ix)] for v in frame.raw)
                    owners = frame.owners[physical[ix].long()]
                    reference = engine.decoder.exit_observation(engine.roots, owners, f, c, misc, status, ())
                    for field, value in observation.items():
                        expected = reference[field][:, :2] if field == "player_scalars" else reference[field]
                        torch.testing.assert_close(value[ix].float(), expected.float(), rtol=0, atol=1e-7, msg=field)
                    report["verified_native_exit_rows"] += len(ix)
                return observation

            patches.enter_context(patch.object(token_pool, "read_pool_exits", checked))
        yield


def without_static_attention(prefix):
    memory = prefix.memory
    layers = [(k[:, :, :0], v[:, :, :0]) for k, v in memory.layers]
    return replace(prefix, memory=TokenMemory(layers, memory.present[:, :0]))


def disable_student_static_tokens(student):
    """Skip both root K/V projection and branch attention. The teacher still owns its full prefix."""
    def empty_memory(prefix):
        layers = []
        for index, projection in zip(student.teacher_layers, student.keys, strict=True):
            k, v = prefix.layers[index]
            shape = (*k.shape[:2], 0, projection.out_features)
            layers.append((k.new_empty(shape), v.new_empty(shape)))
        return TokenMemory(layers, prefix.present[:, :0])

    return patch.object(student, "_project", empty_memory)


def diagnose_student(engine, agent, games, observations, expected, check_visits, *, static_only=False, ffn_width=None):
    from sts2.search.token_search import TokenSearch
    from sts2.search.token_branch_frame import TokenBranchFrame
    batch = stacked(observations)
    initial = deepcopy(engine.random.bit_generator.state)
    other_agent = agent if ffn_width is None else SimpleNamespace(
        teacher=agent.teacher, student=student_at_ffn_width(agent.student, ffn_width))
    other = TokenSearch(other_agent, engine.cfg, np.random.default_rng())
    saved, roots = [], {}
    elapsed, prefix_cost = defaultdict(list), defaultdict(list)
    modes = ("full", "no_static_attention") if static_only else (
        "full", "reuse_root_encoding", "no_static_attention", "replay_under_256", "replay_up_to_4096", "replay_all_scores")
    if ffn_width is not None:
        modes = ("full", "narrow_ffn", "narrow_replay_scores", "narrow_skip_decode", "narrow_skip_gather_decode")

    def run(target):
        target.random.bit_generator.state = deepcopy(initial)
        torch.cuda.synchronize()
        start = perf_counter()
        means, visits, counts = target(games, batch)
        torch.cuda.synchronize()
        return means, visits, counts, perf_counter() - start

    try:
        run(engine)
        score = engine.score_student

        def record(*args):
            logits = score(*args)
            saved.append(logits.detach().clone())
            return logits

        def keep(name, function):
            def wrapper(*args, **kwargs):
                result = function(*args, **kwargs)
                roots.setdefault(name, result)
                return result
            return wrapper

        with (patch.object(engine, "score_student", record),
              patch.object(engine.teacher, "prepare_prefix", keep("teacher", engine.teacher.prepare_prefix)),
              patch.object(engine.student, "prepare_prefix", keep("student", engine.student.prepare_prefix)),
              patch.object(engine, "refresh_prefix", keep("bound", engine.refresh_prefix))):
            means, visits, counts, _ = run(engine)
        check_visits(visits, means, expected, batch, engine.cfg)
        if sum(len(v) for v in saved) + counts["search_shared_student_rows"] != counts["search_decisions"]:
            raise ValueError("missing recorded branch decisions")
        root_memory = roots["teacher"]
        measured_counts = Counter()

        def trial(mode, measure_prefix=False):
            target = other if mode == "no_static_attention" or mode.startswith("narrow_") else engine
            index = 0
            inside_score = False
            original_score = target.score_student
            events = []
            calls = Counter()

            def prepare(name, original):
                def wrapped(*args, **kwargs):
                    root = not calls[name]
                    calls[name] += 1
                    location = "root" if root else ("branch" if inside_score else "exit")
                    if root and mode == "reuse_root_encoding":
                        return roots[name]
                    if measure_prefix:
                        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        a.record()
                    result = original(*args, **kwargs)
                    if measure_prefix:
                        b.record()
                        rows = len(result.source) if name != "bound" else len(args[0].source)
                        events.append((location + "_" + name, rows, a, b))
                    return result
                return wrapped

            def fixed(cache, obs, owners):
                nonlocal index, inside_score
                logits = saved[index]
                index += 1
                if len(logits) != len(owners):
                    raise ValueError("frozen branch frame changed")
                omit = (mode in ("replay_all_scores", "narrow_replay_scores", "narrow_skip_decode", "narrow_skip_gather_decode")
                        or (mode == "replay_under_256" and len(owners) < 256)
                        or (mode == "replay_up_to_4096" and len(owners) <= 4096))
                if not omit:
                    if mode == "no_static_attention" and cache.memory.present.shape[1]:
                        raise ValueError("the static attention control retained prefix slots")
                    inside_score = True
                    try:
                        original_score(cache, obs, owners)
                    finally:
                        inside_score = False
                # Every mode advances exactly the same simulated actions, even when
                # the timed forward uses a different set of keys or a narrower FFN.
                return logits

            with ExitStack() as patches:
                # The native observer and exact-input deduplicator still run. Supplying
                # recorded logits lets us omit the public field decode and its raw gather.
                if mode in ("narrow_skip_decode", "narrow_skip_gather_decode"):
                    patches.enter_context(patch.object(TokenBranchFrame, "prepare", lambda *args: None))
                if mode == "narrow_skip_gather_decode":
                    patches.enter_context(patch.object(TokenBranchFrame, "load", lambda *args: None))
                if mode == "no_static_attention":
                    patches.enter_context(disable_student_static_tokens(target.student))
                for obj, method, name in ((target.teacher, "prepare_prefix", "teacher"),
                                          (target.student, "prepare_prefix", "student"),
                                          (target, "refresh_prefix", "bound")):
                    patches.enter_context(patch.object(obj, method, prepare(name, getattr(obj, method))))
                patches.enter_context(patch.object(target, "score_student", fixed))
                actual, repeated, work, seconds = run(target)
            np.testing.assert_array_equal(repeated, visits)
            np.testing.assert_array_equal(actual, means)
            if work != counts or index != len(saved):
                raise ValueError("a diagnostic changed the branch workload")
            if measure_prefix:
                for key, rows, a, b in events:
                    prefix_cost[key].append(a.elapsed_time(b))
                    measured_counts[key + "_calls"] += 1
                    measured_counts[key + "_rows"] += rows
            return seconds

        for mode in modes:
            trial(mode)
        for i in range(6):
            offset = i % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                elapsed[mode].append(trial(mode))
        trial("full", measure_prefix=True)
        frame_sizes = [len(v) for v in saved]
        return dict(search=dict(counts), frame_sizes=frame_sizes, measured_root_tokens=int(root_memory.present.sum()),
                    real_actions=0, optimizer_updates=0, fixed_means_visits_and_work=True,
                    **({"ffn_widths": [agent.student.layers[0].ff1.out_features, ffn_width]} if ffn_width is not None else {}),
                    prefix_measurements=dict(measured_counts),
                    prefix_stream_ms={k: sum(v) for k, v in prefix_cost.items()}, wall_seconds=dict(elapsed),
                    median_seconds={k: float(np.median(v)) for k, v in elapsed.items()})
    finally:
        other.close()
