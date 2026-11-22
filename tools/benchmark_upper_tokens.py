"""Replay the archived plateau panel on one device. Timings include no game simulation or PPO."""
import argparse
import base64
from collections import Counter, defaultdict
from dataclasses import replace
from functools import partial
import json
from pathlib import Path
import pickle
import statistics
import time
import zipfile

import numpy as np
import torch

from sts2.decision.deck_latent import DeckLatentCore
from sts2.decision.upper_tokens import EXIT, UpperTokens
from sts2.game import vocab


def load_panel(directory):
    observations, exits = [], []
    counts = Counter()
    for rank in range(4):
        with zipfile.ZipFile(directory / f"rank{rank}.zip") as archive:
            run = json.loads(archive.read("data"))
        observations.append(pickle.loads(base64.b64decode(run["_last_obs"][":serialized:"])))
        for key in ("policy_rows", "anchor_rows", "searched_roots", "chains", "forced_rows"):
            counts[key] += run["deck_search_last_stats"][key]
        for key in ("anchor_cache_requests", "anchor_cache_misses", "anchor_cache_batch_duplicates",
                    "anchor_cache_hits", "real_rows", "simulator_transitions"):
            counts[key] += run["_independent_rollout_diagnostic"][key]
        with np.load(directory / f"paired-inputs-r{rank}.npz", allow_pickle=False) as shard:
            for key in ("slot", "seed"):
                np.testing.assert_array_equal(shard[key][::2], shard[key][1::2])
            np.testing.assert_array_equal(shard["arm"], np.tile([0, 1], len(shard["arm"]) // 2))
            exits.append({k: shard[k] for k in shard.files
                          if k not in ("slot", "seed", "arm", "original_value", "digest")})
    space = pickle.loads(base64.b64decode(run["observation_space"][":serialized:"]))
    return space, run["policy_kwargs"], observations, exits, counts


def device_batch(shards, device):
    return {k: torch.as_tensor(np.concatenate([s[k] for s in shards]), device=device) for k in shards[0]}


def take(obs, rows):
    return {k: v[rows] for k, v in obs.items()}


def timings(methods, device, repeats):
    """Interleave order, include dispatch, gathers and synchronization in measured wall time."""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    measurements = defaultdict(list)
    items = list(methods.items())
    for iteration in range(4 + repeats):
        for key, fn in items[iteration % len(items):] + items[:iteration % len(items)]:
            sync()
            start = time.perf_counter()
            fn()
            sync()
            if iteration >= 4:
                measurements[key].append((time.perf_counter() - start) * 1000)
    return {k: round(statistics.median(v), 4) for k, v in measurements.items()}


@torch.no_grad()
def branch_throughput(checkpoint, device, sizes, repeats, bf16, *, prefix_cost=False, fast_tokens=False,
                      alternate_frames=False, profile_stages=False, packed_student=False, student_shape=(2, 64, 2),
                      packed_only=False, student_head_tile=None):
    """Measure one student on real root owners reused by many branch lanes."""
    from sts2.decision.token_distillation import TokenPlayoutStudent, WholeGameTokenPolicy

    if (profile_stages or packed_student or packed_only) and not (fast_tokens and bf16 and device.type == "cuda"):
        raise ValueError("student profiling and packing require the CUDA BF16 fast tokenizer")
    if packed_only and prefix_cost:
        raise ValueError("packed-only timing excludes the dense prefix-cost comparison")
    if student_head_tile is not None and not (packed_student or packed_only):
        raise ValueError("the head-tile control requires the packed student")
    with zipfile.ZipFile(checkpoint) as archive:
        run = json.loads(archive.read("data"))
    space = pickle.loads(base64.b64decode(run["observation_space"][":serialized:"]))
    obs = device_batch([pickle.loads(base64.b64decode(run["_last_obs"][":serialized:"]))], device)
    rows = ((obs["phase"][:, 0] == EXIT) & ~obs["combat_exit_anchor"].bool().any(1)
            & (obs["combat_legal"].sum(1) > 1)).nonzero().flatten()
    if len(rows) == 0:
        raise ValueError("checkpoint has no nonforced live combat roots")
    obs = take(obs, rows)
    teacher = WholeGameTokenPolicy(space).to(device).eval()
    depth, width, ffn_multiplier = student_shape
    student = TokenPlayoutStudent(depth=depth, width=width, ffn_multiplier=ffn_multiplier).to(device).eval()
    measured, profiles, token_checks, stage_profiles, packed_results = {}, {}, {}, {}, {}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        root = teacher.combat_root(obs)
        cache = student.prepare_prefix(root.prefix)
        if fast_tokens:
            from sts2.search.combat_tokens import FrozenCombatTokenizer
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            tokenizer = FrozenCombatTokenizer(teacher)
            torch.cuda.synchronize(device)
            table_ms = (time.perf_counter() - start) * 1000
        for size in sizes:
            owners = torch.arange(size, device=device) % len(rows)
            part = take(obs, owners)
            if packed_only:
                captured = tokenizer.bind(part)
                try:
                    packed_results[size] = measure_packed_student(tokenizer, student, cache, part, owners, captured,
                                                                  repeats, time_dense=False, profile_score=profile_stages,
                                                                  head_tile=student_head_tile)
                finally:
                    captured.close()
                continue
            decision = teacher.combat_decision(part)
            memory = cache.memory.rows(owners)
            def from_obs():
                return student.branch_logits(teacher, cache, part, owners)

            def from_tokens():
                return student(decision, memory)

            expected = from_tokens()
            torch.testing.assert_close(from_obs(), expected)
            assert torch.equal(expected.isfinite(), decision.legal)
            methods = dict(from_observation=from_obs, from_ready_tokens=from_tokens)
            if fast_tokens:
                fast = tokenizer(part)
                token_checks[size] = compare_tokenizers(decision, fast, student, memory)
                start = time.perf_counter()
                captured = tokenizer.bind(part)
                torch.cuda.synchronize(device)
                token_checks[size]["capture_ms_after_kernel_warmup"] = (time.perf_counter() - start) * 1000
                replay = captured(part)
                torch.testing.assert_close(replay.ids, fast.ids)
                for a, b in zip(replay.groups(), fast.groups(), strict=True):
                    torch.testing.assert_close(a.present, b.present)
                    torch.testing.assert_close(a.vectors[a.present], b.vectors[b.present], atol=0., rtol=0.)
                token_checks[size]["action_queries_only"] = [
                    compare_policy_scores(student(decision, prefix), student(replay, prefix, action_queries_only=True),
                                          decision.legal, owners=owners) for prefix in (None, memory)]
                del replay, fast
                methods.update(build_dynamic_tokens=partial(teacher.combat_decision, part),
                               build_fast_tokens=partial(tokenizer, part),
                               build_captured_tokens=partial(captured, part),
                               token_graph_replay=captured.graph.replay,
                               fast_from_observation=partial(student.branch_logits, teacher, cache, part, owners,
                                                             tokenizer=tokenizer),
                               captured_from_observation=partial(student.branch_logits, teacher, cache, part, owners,
                                                                 tokenizer=captured),
                               captured_last_actions=partial(student.branch_logits, teacher, cache, part, owners,
                                                             tokenizer=captured, action_queries_only=True),
                               no_prefix_from_observation=lambda: student(teacher.combat_decision(part), None),
                               fast_no_prefix_from_observation=lambda: student(tokenizer(part), None),
                               captured_no_prefix_from_observation=lambda: student(captured(part), None),
                               captured_no_prefix_last_actions=lambda: student(captured(part), None,
                                                                               action_queries_only=True))
            if prefix_cost:
                profiles[size] = prefix_cost_methods(methods, teacher, student, cache, owners, part, decision, memory)
            measured[size] = timings(methods, device, repeats)
            del methods
            if profile_stages:
                from tools.profile_student_stages import profile_student
                stage_profiles[size] = profile_student(teacher, student, cache, part, owners, captured, repeats)
            if packed_student:
                packed_results[size] = measure_packed_student(tokenizer, student, cache, part, owners, captured, repeats,
                                                              head_tile=student_head_tile)
            if fast_tokens:
                captured.close()
            del part, decision, memory, expected
        if alternate_frames:
            changing = alternating_token_frames(tokenizer, student, cache.memory, obs, max(sizes), repeats,
                                                packed_cache=cache if packed_student or packed_only else None,
                                                packed_only=packed_only, head_tile=student_head_tile)
    result = dict(device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  torch=torch.__version__, precision="bf16 autocast" if bf16 else "fp32",
                  weights="randomly initialized WholeGameTokenPolicy and TokenPlayoutStudent",
                  student=dict(depth=depth, width=width, ffn_width=width * ffn_multiplier, heads=4,
                               teacher_layers=student.teacher_layers, parameters=sum(p.numel() for p in student.parameters()),
                               root_kv_bytes=sum(x.numel() * x.element_size() for kv in cache.memory.layers for x in kv)),
                  checkpoint_input=["observation_space", "_last_obs"],
                  roots=len(rows), static_tokens=float(root.prefix.present.sum(1).float().median()),
                  repeats=repeats, milliseconds=measured)
    if profiles:
        result["prefix_cost"] = profiles
    if fast_tokens:
        result["token_checks"] = token_checks
        result["weight_table_ms"] = table_ms
    if alternate_frames:
        result["alternating_frames"] = changing
    if stage_profiles:
        result["stage_profiles"] = stage_profiles
    if packed_results:
        result["packed_student"] = packed_results
    return result


def measure_packed_student(tokenizer, student, cache, obs, owners, captured, repeats, *, time_dense=True,
                           profile_score=False, head_tile=None):
    device = owners.device
    dense = partial(student.branch_logits, tokenizer.teacher, cache, obs, owners, tokenizer=captured,
                    action_queries_only=True)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    packed = tokenizer.bind_student(student, cache, obs, owners, head_tile=head_tile)
    try:
        torch.cuda.synchronize(device)
        bind_ms = (time.perf_counter() - start) * 1000
        actual = packed(obs, owners)
        parity = compare_policy_scores(dense(), actual, obs["combat_legal"].bool(), owners=owners)
        methods = dict(dense=dense) if time_dense else {}
        methods.update(packed=partial(packed, obs, owners), layout_graph=packed.layout_graph.replay)
        if packed.score_graph is not None:
            methods["score_graph"] = packed.score_graph.replay
        result = dict(parity=parity, capacity=packed.capacity, bind_ms=bind_ms, head_tile=packed.head_tile,
                      live_tokens_and_actions=packed.summary[6:8].tolist(), dense_widths=packed.summary[:3].tolist(),
                      milliseconds=timings(methods, device, repeats))
        if profile_score and packed.score_graph is not None:
            from tools.profile_student_stages import compare_student_head_tiles, cuda_kernel_times
            result["kernel_device_ms"] = cuda_kernel_times(packed.score_graph.replay, device)[0]
            if student.input.out_features // student.layers[0].heads == 16:
                result["head_tile_control"] = compare_student_head_tiles(packed, obs, owners, repeats)
        return result
    finally:
        packed.close()


def alternating_token_frames(tokenizer, student, memory, roots, size, repeats, *, packed_cache=None, packed_only=False,
                             head_tile=None):
    """Both implementations see the same live buffers rewritten from two disjoint sets of real roots."""
    count = len(roots["phase"])
    if count < 2:
        raise ValueError("alternating frames need two nonempty sets of roots")
    device = roots["phase"].device
    splits = torch.arange(count, device=device).tensor_split(2)
    owners = [ids[torch.arange(size, device=device) % len(ids)] for ids in splits]
    fields = tokenizer.fields if packed_cache is None else (*tokenizer.fields, *packed_cache.fields)
    inputs = {k: roots[k] for k in fields}
    frames = [take(inputs, ids) for ids in owners]
    live = {k: v.clone() for k, v in frames[0].items()}
    live_owners = owners[0].clone()
    captured = tokenizer.bind(live)
    packed = None
    results = [dict(roots=len(ids)) for ids in splits]
    elapsed = [defaultdict(list) for _ in frames]

    def write(side, frame):
        for k, dst in live.items():
            dst.copy_(frame[k])
        live_owners.copy_(owners[side])

    try:
        methods = [] if packed_only else [("eager", tokenizer.teacher.combat_decision), ("captured", captured)]
        if packed_cache is not None:
            packed = tokenizer.bind_student(student, packed_cache, live, live_owners, head_tile=head_tile)
            def dense(obs):
                return student.branch_logits(tokenizer.teacher, packed_cache, obs, live_owners, tokenizer=captured,
                                             action_queries_only=True)
            if not packed_only:
                methods.append(("dense_student", dense))
            methods.append(("packed_student", lambda obs: packed(obs, live_owners)))
        for side, frame in enumerate(frames):
            write(side, frame)
            if not packed_only:
                results[side]["validation"] = compare_tokenizers(tokenizer.teacher.combat_decision(live), captured(live),
                                                                student, memory.rows(owners[side]))
            if packed is not None:
                before = packed.score_graph
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                actual = packed(live, live_owners)
                torch.cuda.synchronize(device)
                results[side]["packed_first_call_ms"] = (time.perf_counter() - start) * 1000
                results[side]["packed_rebuilt"] = before is not packed.score_graph
                results[side]["packed_parity"] = compare_policy_scores(dense(live), actual, live["combat_legal"].bool(),
                                                                      owners=live_owners)
                results[side]["live_tokens_and_actions"] = packed.summary[6:8].tolist()
        for iteration in range(4 + repeats):
            for side, frame in enumerate(frames):
                write(side, frame)
                torch.cuda.synchronize(device)
                offset = (iteration + side) % len(methods)
                order = methods[offset:] + methods[:offset]
                for name, method in order:
                    start = time.perf_counter()
                    method(live)
                    torch.cuda.synchronize(device)
                    if iteration >= 4:
                        elapsed[side][name].append((time.perf_counter() - start) * 1000)
        for result, values in zip(results, elapsed, strict=True):
            result["median_ms"] = {k: round(statistics.median(v), 4) for k, v in values.items()}
            if packed is not None:
                result["p95_student_ms"] = {k: round(float(np.percentile(values[k], 95)), 4)
                                            for k in ("dense_student", "packed_student") if k in values}
        return results
    finally:
        if packed is not None:
            packed.close()
        captured.close()


def compare_policy_scores(reference, actual, legal, *, owners=None):
    reference, actual = reference.float(), actual.float()
    torch.testing.assert_close(reference.isfinite(), legal)
    torch.testing.assert_close(actual.isfinite(), legal)
    a, b = reference[legal], actual[legal]
    torch.testing.assert_close(a, b, rtol=0.01, atol=0.01)
    ref_id, actual_id = reference.argmax(1), actual.argmax(1)
    changed = ref_id != actual_id
    result = dict(max_logit_error=(a - b).abs().max().item(),
                  max_probability_error=(reference.softmax(1) - actual.softmax(1)).abs().max().item(),
                  top1_changes=int(changed.sum()))
    if owners is not None:
        result["changed_roots"] = owners[changed].unique().numel()
        row = torch.arange(len(reference), device=reference.device)
        result["max_reference_logit_gap_on_switch"] = (reference[row, ref_id] - reference[row, actual_id]).max().item()
    return result


def compare_tokenizers(eager, fast, student, memory):
    """Only valid token vectors have defined values. Padded action IDs must also match for scatter."""
    torch.testing.assert_close(eager.ids, fast.ids)
    torch.testing.assert_close(eager.legal, fast.legal)
    errors = []
    for a, b in zip(eager.groups(), fast.groups(), strict=True):
        torch.testing.assert_close(a.present, b.present)
        x, y = a.vectors[a.present].float(), b.vectors[b.present].float()
        torch.testing.assert_close(x, y, rtol=0.004, atol=0.008)
        errors.append((x - y).abs().max().item())
    scores = [compare_policy_scores(student(eager, prefix), student(fast, prefix), eager.legal)
              for prefix in (None, memory)]
    return dict(max_valid_vector_error=errors, group_widths=[g.present.shape[1] for g in eager.groups()],
                legal_scores=eager.legal.sum().item(), no_prefix=scores[0], full_prefix=scores[1])


def prefix_cost_methods(methods, teacher, student, cache, owners, obs, decision, ready):
    """Vary physical prefix length while keeping branch owners, tokens, weights and legal actions fixed."""
    root = cache.memory
    methods["gather_full_kv"] = partial(root.rows, owners)
    methods["build_dynamic_tokens"] = partial(teacher.combat_decision, obs)

    def gather_and_score():
        return student(decision, root.rows(owners))

    methods["ready_tokens_with_gather"] = gather_and_score
    for width in (0, 16):
        layers = [(k[:, :, :width], v[:, :, :width]) for k, v in root.layers]
        shortened = replace(root, layers=layers, present=root.present[:, :width])
        ready_short = shortened.rows(owners)
        methods[f"observation_prefix_{width}"] = partial(
            student.branch_logits, teacher, replace(cache, memory=shortened), obs, owners)
        methods[f"ready_prefix_{width}"] = partial(student, decision, ready_short)
        if width == 0:
            methods["attention_0"], methods["join_kv_0"] = capture_prefix_ops(student, decision, ready_short)
    methods["attention_full"], methods["join_kv_full"] = capture_prefix_ops(student, decision, ready)

    # Same attention result as a physically empty prefix, but retain every column for SDPA and torch.cat.
    masked = replace(ready, present=torch.zeros_like(ready.present))
    methods["ready_masked_full"] = partial(student, decision, masked)
    empty_logits = methods["ready_prefix_0"]()[decision.legal]
    masked_logits = methods["ready_masked_full"]()[decision.legal]
    # Changing the SDPA sequence length can change the reduction order even with identical visible keys.
    atol = 2 * torch.finfo(torch.bfloat16).eps if empty_logits.dtype == torch.bfloat16 else 2e-5
    torch.testing.assert_close(masked_logits, empty_logits, rtol=atol, atol=atol)
    torch.testing.assert_close(gather_and_score(), student(decision, ready))

    def kv_bytes(memory):
        return sum(v.numel() * v.element_size() for layer in memory.layers for v in layer)

    return dict(root_kv_bytes=kv_bytes(root), expanded_kv_bytes=kv_bytes(ready),
                static_padded=root.present.shape[1], kv_element_bytes=root.layers[0][0].element_size(),
                dynamic_padded=[group.present.shape[1] for group in decision.groups()],
                dynamic_mean=[group.present.sum(1).float().mean().item() for group in decision.groups()],
                masked_empty_max_logit_error=(masked_logits.float() - empty_logits.float()).abs().max().item())


def capture_prefix_ops(student, decision, memory):
    """Save the exact attention and KV concatenation inputs from both real student layers."""
    from unittest.mock import patch

    attention = torch.nn.functional.scaled_dot_product_attention
    cat = torch.cat
    attention_calls, joins = [], []

    def record_attention(*args, **kwargs):
        attention_calls.append(partial(attention, *args, **kwargs))
        return attention(*args, **kwargs)

    def record_cat(tensors, dim=0, **kwargs):
        if dim == 2 and len(tensors) == 2 and tensors[0].ndim == 4:
            joins.append(partial(cat, tensors, dim, **kwargs))
        return cat(tensors, dim, **kwargs)

    with (
        patch.object(torch.nn.functional, "scaled_dot_product_attention", record_attention),
        patch.object(torch, "cat", record_cat),
    ):
        student(decision, memory)
    if len(attention_calls) != len(student.layers) or len(joins) != 2 * len(student.layers):
        raise RuntimeError("the timed calls must cover one attention and two KV joins per layer")

    def replay(calls):
        for call in calls:
            call()

    return partial(replay, attention_calls), partial(replay, joins)


@torch.no_grad()
def evaluate_distillation(space, obs, device, repeats):
    from sts2.decision.token_distillation import TokenPlayoutStudent, WholeGameTokenPolicy
    teacher = WholeGameTokenPolicy(space).to(device).eval()
    student = TokenPlayoutStudent().to(device).eval()
    live = (obs["phase"][:, 0] == EXIT) & ~obs["combat_exit_anchor"].bool().any(1)
    full_scores = []
    for start in range(0, len(live), 64):
        part = take(obs, slice(start, start + 64))
        scores, value = teacher(part)
        assert torch.equal(scores.isfinite(), part["combat_legal"].bool()) and value.isfinite().all()
        full_scores.append(scores)
    reference = torch.cat(full_scores)[live]
    combat = take(obs, live)
    static_sizes, maximum_error = [], 0.
    for start in range(0, len(reference), 64):
        part = take(combat, slice(start, start + 64))
        root = teacher.combat_root(part)
        rows = torch.arange(len(root.value), device=device)
        cache = student.prepare_prefix(root.prefix)
        assert torch.equal(cache.memory.present, root.prefix.present)
        static_sizes.extend(cache.memory.present.sum(1).tolist())
        slow = teacher.branch_logits(root.prefix, part, rows)
        torch.testing.assert_close(slow, reference[start:start + len(rows)], atol=2e-5, rtol=2e-5)
        mask = root.decision.legal
        maximum_error = max(maximum_error, (slow[mask] - root.logits[mask]).abs().max().item())
        fast = student.branch_logits(teacher, cache, part, rows)
        torch.testing.assert_close(fast, student(root.decision, cache.memory), atol=2e-5, rtol=2e-5)
        assert torch.equal(fast.isfinite(), mask)
    times = {}
    for size in (32, 128, 256):
        part = take(combat, slice(0, size))
        root = teacher.combat_root(part)
        cache = student.prepare_prefix(root.prefix)
        rows = torch.arange(size, device=device)
        times[size] = timings({
            "teacher_branch": lambda: teacher.branch_logits(root.prefix, part, rows),
            "student_branch": lambda: student.branch_logits(teacher, cache, part, rows),
            "teacher_from_same_tokens": lambda: teacher._cached_policy(root.decision, root.prefix),
            "student_from_same_tokens": lambda: student(root.decision, cache.memory),
            "prepare_student_prefix": lambda: student.prepare_prefix(root.prefix),
        }, device, repeats)
    return dict(observations=len(live), live=len(reference), exits=int(obs["combat_exit_anchor"].any(1).sum()),
                choices=int((combat["combat_legal"].sum(1) > 1).sum()), static_token_median=float(np.median(static_sizes)),
                max_teacher_root_logit_error=maximum_error, milliseconds=times,
                student_parameters=sum(p.numel() for p in student.parameters()), repeats=repeats,
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", torch=torch.__version__)


@torch.no_grad()
def evaluate(new, old, obs, exits, device, repeats):
    phase = obs["phase"][:, 0].long()
    report = {}
    screens = {}
    for screen in phase.unique().tolist():
        if screen == EXIT:
            continue
        example = take(obs, phase == screen)
        mask = example["combat_legal"].bool()
        logits, value = new(example, screen)
        assert torch.equal(logits.isfinite(), mask)
        reference = new.value(example, screen)
        cached = new.value_from_prefix(new.prepare_prefix(example, screen), example)
        torch.testing.assert_close(cached, reference, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(value, reference, atol=2e-5, rtol=2e-5)
        screens[vocab.PHASE_VOCAB[screen]] = len(mask)
    report["upper_screens"] = screens
    errors, resource_lengths, static_lengths = [], [], []
    refreshed = 0
    for start in range(0, len(exits["act"]), 64):
        leaves = take(exits, slice(start, start + 64))
        root = take(leaves, slice(None, None, 2))
        cache = new.prepare_prefix(root, EXIT)
        resources, _ = new._resources(leaves, EXIT)
        owners = torch.arange(len(root["act"]), device=device).repeat_interleave(2)
        refreshed += (new._source_key(leaves, cache.fields) != cache.source[owners]).any(1).sum().item()
        fresh = new.value(leaves, EXIT)
        cached = new.value_from_prefix(cache, leaves, owners)
        torch.testing.assert_close(cached, fresh, atol=2e-5, rtol=2e-5)
        errors.append((cached - fresh).abs().max().item())
        static_lengths.extend(cache.present.sum(1).tolist())
        resource_lengths.extend(resources.present.sum(1).tolist())
    report.update(exit_pairs=len(resource_lengths) // 2, branches_with_changed_prefix=refreshed,
                  max_cache_abs_error=max(errors),
                  static_tokens_median=float(np.median(static_lengths)),
                  resource_tokens_median=float(np.median(resource_lengths)))
    anchor_time = {}
    combat_time = {}
    for size in (32, 128, 256):
        leaves = take(exits, slice(0, size))
        root = take(leaves, slice(None, None, 2))
        cache = new.prepare_prefix(root, EXIT)
        owners = torch.arange(size // 2, device=device).repeat_interleave(2)
        context = old.anchor.context_projection(old.context(dict(leaves, phase=leaves["act"])))
        anchor_time[size] = timings({
            "old_cached_context": lambda: old.anchor_with_context(leaves, context),
            "new_full": lambda: new.value(leaves, EXIT),
            "new_cached": lambda: new.value_from_prefix(cache, leaves, owners),
            "new_prepare_roots": lambda: new.prepare_prefix(root, EXIT),
        }, device, repeats)
        indices = ((phase == EXIT) & ~obs["combat_exit_anchor"].bool().any(1)).nonzero().flatten()[:size]
        assert len(indices) == size
        combat = take(obs, indices)
        combat["_run_context"] = old.context(combat)
        x, mask, _, _ = old.combat.token_inputs(combat)
        wide = x.repeat(1, 1, 4)

        def trunk(layers, inputs):
            for layer in layers:
                inputs = layer(inputs, mask)
            return inputs

        combat_time[size] = dict(tokens=x.shape[1], **timings({
            "2x64": lambda: trunk(old.combat.blocks, x),
            "4x256": lambda: trunk(new.layers, wide),
        }, device, repeats))
    report.update(anchor_ms=anchor_time, combat_trunk_ms=combat_time)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="trusted panel directory or one model.zip for branch throughput")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--distillation", action="store_true", help="compare the unified teacher and the token-only student")
    parser.add_argument("--branch-throughput", action="store_true",
                        help="time an untrained teacher/student prototype using only the checkpoint's observations and space")
    parser.add_argument("--sizes", nargs="+", type=int, default=[128, 512, 2048, 6144])
    parser.add_argument("--bf16", action="store_true", help="use BF16 autocast for the branch throughput test")
    parser.add_argument("--prefix-cost", action="store_true",
                        help="isolate KV gathers and physical prefix length in the branch throughput test")
    parser.add_argument("--fast-tokens", action="store_true",
                        help="compare the frozen CUDA tokenizer with eager on the same live observations")
    parser.add_argument("--alternate-frames", action="store_true",
                        help="also overwrite the largest batch with alternating sets of real combat rows")
    parser.add_argument("--profile-stages", action="store_true",
                        help="profile dense student stages or, with --packed-only, its captured GPU kernels")
    parser.add_argument("--packed-student", action="store_true",
                        help="measure the full student using only live dynamic tokens and root-owned prefix K/V")
    parser.add_argument("--student-shape", type=int, nargs=3, metavar=("DEPTH", "WIDTH", "FFN_MULTIPLIER"),
                        help="change the playout student's layers, hidden width and feed-forward expansion")
    parser.add_argument("--packed-only", action="store_true",
                        help="time packed inference only, verifying the full dense reference once for each frame")
    parser.add_argument("--student-head-tile", type=int,
                        help="physical channels per packed attention head tile; model dimensions stay as specified")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.manual_seed(20261122)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if (args.alternate_frames or args.profile_stages or args.packed_student or args.packed_only) and not args.fast_tokens:
        parser.error("the requested student benchmark requires --fast-tokens")
    if args.branch_throughput:
        if args.fast_tokens and (not args.bf16 or device.type != "cuda"):
            parser.error("--fast-tokens requires CUDA and --bf16")
        if args.distillation or min(args.sizes) < 1:
            parser.error("branch throughput requires positive sizes and its own checkpoint input")
        shape = args.student_shape or (2, 64, 2)
        if min(shape) < 1 or shape[1] % 4:
            parser.error("--student-shape needs positive dimensions and a width divisible by four")
        if args.student_head_tile is not None:
            tile = args.student_head_tile
            if not (args.packed_student or args.packed_only) or tile < max(16, shape[1] // 4) or tile & (tile - 1):
                parser.error("--student-head-tile requires packed inference and a covering power-of-two tile of at least 16")
        print(json.dumps(branch_throughput(args.directory, device, args.sizes, args.repeats, args.bf16,
                                           prefix_cost=args.prefix_cost, fast_tokens=args.fast_tokens,
                                           alternate_frames=args.alternate_frames, profile_stages=args.profile_stages,
                                           packed_student=args.packed_student, student_shape=shape,
                                           packed_only=args.packed_only, student_head_tile=args.student_head_tile),
                         indent=2))
        return
    if args.bf16 or args.prefix_cost or args.fast_tokens or args.student_shape or args.student_head_tile is not None:
        parser.error("student throughput options require --branch-throughput")
    space, config, obs, exits, counts = load_panel(args.directory)
    if args.distillation:
        print(json.dumps(evaluate_distillation(space, device_batch(obs, device), device, args.repeats), indent=2))
        return
    new = UpperTokens(space).eval().to(device)
    old = DeckLatentCore(space, width=config["d_model"], layers=config["n_layers"], heads=config["n_heads"],
                         combat_encoder=config["deck_combat_encoder"]).eval()
    weights = torch.load(args.directory / "policy-635.pth", weights_only=True, map_location="cpu", mmap=True)
    old.load_state_dict({k.removeprefix("core."): v for k, v in weights.items()}, strict=True)
    old.to(device)
    result = evaluate(new, old, device_batch(obs, device), device_batch(exits, device), device, args.repeats)
    result.update(device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  torch=torch.__version__, precision="float32", repeats=args.repeats, round635=counts,
                  candidate_parameters=sum(p.numel() for p in new.parameters()))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
