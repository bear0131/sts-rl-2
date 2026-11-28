"""Sample the stages of one production search batch on the active CUDA stream."""
from collections import Counter, defaultdict
from contextlib import ExitStack
from unittest.mock import patch

import torch


def profile_entity_frame(frame, phase="first"):
    """Time one live, integrated frame. Capture does not take a simulator step. Replay takes exactly one."""
    from . import shared_policy, step_pipeline

    key = (frame.fingerprint(), frame.active_limit)
    cache = getattr(frame, "_timed_entity_frames", {})
    cached = cache.get(phase)
    if cached is None or cached[0] != key:
        intervals = defaultdict(list)
        graph = torch.cuda.CUDAGraph()
        shape = frame.buffers["summary"].new_empty(10)

        def wrap(patches, obj, name, group):
            fn = getattr(obj, name)

            def timed(*args, **kw):
                label = group(args[0]) if callable(group) else group
                if label is None:
                    return fn(*args, **kw)
                a, b = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
                a.record()
                result = fn(*args, **kw)
                b.record()
                intervals[label].append((a, b))
                return result
            patches.enter_context(patch.object(obj, name, timed))

        def model_stage(name):
            if name.startswith("attention"):
                return "attention"
            if name.startswith(("qkv", "mix_feed")):
                return "projection_ffn"
            return "entity_input" if name == "input" else "action_head"

        with ExitStack() as patches:
            wrap(patches, frame, "prepare_frame", "prepare")
            def native_stage(name):
                if name.startswith(("pack_", "packed_")) or name == "training_plan_inputs":
                    return "pack"
                if name in ("normal_features", "deck_mask_features", "training_policy_inputs",
                            "training_encode_tokens", "branch_live_vectors", "branch_live_input_view",
                            "branch_policy_vectors"):
                    return "embedding"
                return "observation"
            wrap(patches, frame.modules, "launch", native_stage)
            wrap(patches, shared_policy, "prepare", "sharing")
            wrap(patches, shared_policy, "finish", "sharing")
            wrap(patches, frame.model, "launch", model_stage)
            wrap(patches, frame, "apply_frame", "apply_compact")
            rule_stages = {
                "packed_apply_dynamic": "select_and_apply_rules",
                "packed_select_dynamic": "select_rule",
                "packed_select_events": "select_and_begin_choices",
                "packed_apply_selected": "apply_selected_rule",
                "packed_advance_decisions": "advance_decision",
                "packed_resume_decisions": "resume_decision",
                "packed_route_decisions": "advance_player_decision",
                "packed_settle_turns": "settle_ordered_turn",
                "packed_finish_decisions": "resume_general_rule",
                "packed_player_actions": "settle_player_actions",
                "packed_turn_actions": "settle_turn_actions",
                "packed_resume_turns": "resume_player_or_turn" if frame.pool.event_workers else "resume_turn_effects",
            }
            wrap(patches, frame.pool, "launch", rule_stages.get)
            wrap(patches, step_pipeline, "compact", "compact_survivors")
            with torch.cuda.graph(graph):
                frame.execute_step()
                shape.copy_(frame.buffers["summary"])
        cached = key, graph, intervals, shape
        cache[phase] = cached
        frame._timed_entity_frames = cache
    _, graph, intervals, shape = cached
    graph.replay()
    return intervals, shape


def measure_search_stages(engine, games, observation):
    """Time disjoint intervals of one real root batch. Nested student graphs are reported separately."""
    from sts2.search import token_pool
    from sts2.search.token_branch_frame import TokenBranchFrame
    from sts2.search.token_leaf import ExitValues

    intervals = defaultdict(list)
    inner = defaultdict(list)
    batches = defaultdict(Counter)
    score_intervals = defaultdict(list)
    score_frame = None
    entity_frames = {}

    def record(bucket, name, fn, *args, **kwargs):
        before = torch.cuda.Event(enable_timing=True)
        after = torch.cuda.Event(enable_timing=True)
        before.record()
        result = fn(*args, **kwargs)
        after.record()
        bucket[name].append((before, after))
        return result

    original_replay = torch.cuda.CUDAGraph.replay

    def replay(graph):
        pipeline = engine.pool.frame_pipeline if engine.pool is not None else None
        if pipeline is not None:
            if graph is getattr(pipeline, "step_graph", None):
                return record(intervals, "native_observe_student_apply_compact", original_replay, graph)
            probes = getattr(pipeline, "_timed_entity_frames", {})
            if any(graph is probe[1] for probe in probes.values()):
                return record(intervals, "native_observe_student_apply_compact", original_replay, graph)
            if graph is getattr(pipeline, "observe_graph", None):
                return record(intervals, "prepare_and_observe_live_simulator", original_replay, graph)
            if graph is getattr(pipeline, "apply_graph", None):
                return record(intervals, "apply_action_and_compact", original_replay, graph)
        if score_frame is not None:
            if graph is score_frame.layout_graph:
                return record(inner, "layout_graph", original_replay, graph)
            if graph is score_frame.score_graph:
                return record(inner, "forward_graph", original_replay, graph)
        return original_replay(graph)

    with ExitStack() as patches:
        patches.enter_context(patch.object(torch.cuda.CUDAGraph, "replay", replay))
        methods = [
            (engine, "prepare_roots", "teacher_prefix_and_roots"),
            (token_pool, "token_representatives", "find_identical_inputs"),
            (TokenBranchFrame, "load", "gather_inputs"),
            (TokenBranchFrame, "prepare", "decode_observation"),
            (token_pool.TokenPolicyFrame, "complete_values", "collect_leaves"),
            (ExitValues, "finish", "teacher_exit_values"),
        ]
        if getattr(engine, "entity_bank", None) is not None and engine.pool is not None:
            frame = engine.pool.frame_pipeline
            ordinary = frame.replay_step

            initial_active = 0
            def sample_frame():
                nonlocal initial_active
                live = engine.pool.active_count
                if initial_active == 0:
                    initial_active = live
                phase = "tail" if 10*live <= initial_active else "middle" if 2*live <= initial_active else "first"
                if live and phase not in entity_frames:
                    entity_frames[phase] = profile_entity_frame(frame, phase)
                else:
                    ordinary()

            patches.enter_context(patch.object(frame, "replay_step", sample_frame))
            methods.append((frame, "complete_values", "collect_leaves"))
        for obj, name, label in methods:
            original = getattr(obj, name)
            def measured(*args, _fn=original, _label=label, **kwargs):
                return record(intervals, _label, _fn, *args, **kwargs)
            patches.enter_context(patch.object(obj, name, measured))
        score = engine.score_student

        def measured_score(cache, obs, owners):
            nonlocal score_frame
            frame = engine.native_frames[engine.frame_bucket(len(owners))]
            score_frame = frame.scorer
            try:
                result = record(intervals, "student_score", score, cache, obs, owners)
                kind = "small" if len(owners) < 256 else ("medium" if len(owners) <= 4096 else "large")
                group = batches[kind]
                group.update(calls=1, rows=len(owners), padded_rows=frame.size)
                score_intervals[kind].append(intervals["student_score"][-1])
                scorer = frame.scorer
                sizes = scorer.last_sizes
                if sizes and not sizes[8] and scorer.tile_fits(sizes):
                    group.update(live_tokens=sizes[6], allocated_tokens=scorer.last_capacity[-2],
                                 live_actions=sizes[7], allocated_actions=scorer.last_capacity[-1])
                else:
                    group["ordinary_calls"] += 1
                return result
            finally:
                score_frame = None

        patches.enter_context(patch.object(engine, "score_student", measured_score))
        entire = defaultdict(list)
        result = record(entire, "search", engine, games, observation)
    torch.cuda.synchronize()

    def total(pairs):
        return sum(a.elapsed_time(b) for a, b in pairs)

    elapsed = total(entire["search"])
    stages = {name: total(pairs) for name, pairs in intervals.items()}
    stages["queue_gathers_and_other_dispatch"] = elapsed - sum(stages.values())
    for group, pairs in score_intervals.items():
        batches[group]["ms"] = total(pairs)
    profile = dict(stream_ms=elapsed, stages_ms=stages,
                        calls={k: len(v) for k, v in intervals.items()},
                        batches=dict(batches), within_student_ms={name: total(pairs) for name, pairs in inner.items()})
    for phase, (spans, shape) in entity_frames.items():
        times = {name: total(pairs) for name, pairs in spans.items()}
        # Keep the original first-frame aggregate for existing dashboards.
        if phase == "first":
            profile["native_frame_ms"] = {k: v for k, v in times.items() if k not in ("embedding", "observation")}
            profile["native_frame_ms"]["observe"] = times.get("embedding", 0.0) + times.get("observation", 0.0)
            profile["native_frame_shape"] = shape.tolist()
        profile.setdefault("native_phases", {})[phase] = dict(ms=times, shape=shape.tolist())
    return result, profile
