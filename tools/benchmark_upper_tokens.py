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
def branch_throughput(checkpoint, device, sizes, repeats, bf16, *, prefix_cost=False):
    """Measure one student on real root owners reused by many branch lanes."""
    from sts2.decision.token_distillation import TokenPlayoutStudent, WholeGameTokenPolicy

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
    student = TokenPlayoutStudent().to(device).eval()
    measured, profiles = {}, {}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        root = teacher.combat_root(obs)
        cache = student.prepare_prefix(root.prefix)
        for size in sizes:
            owners = torch.arange(size, device=device) % len(rows)
            part = take(obs, owners)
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
            if prefix_cost:
                profiles[size] = prefix_cost_methods(methods, teacher, student, cache, owners, part, decision, memory)
            measured[size] = timings(methods, device, repeats)
            del methods
            del part, decision, memory, expected
    result = dict(device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  torch=torch.__version__, precision="bf16 autocast" if bf16 else "fp32",
                  roots=len(rows), static_tokens=float(root.prefix.present.sum(1).float().median()),
                  repeats=repeats, milliseconds=measured)
    if profiles:
        result["prefix_cost"] = profiles
    return result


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
                        help="read one trusted model.zip and time the student on repeated combat roots")
    parser.add_argument("--sizes", nargs="+", type=int, default=[128, 512, 2048, 6144])
    parser.add_argument("--bf16", action="store_true", help="use BF16 autocast for the branch throughput test")
    parser.add_argument("--prefix-cost", action="store_true",
                        help="isolate KV gathers and physical prefix length in the branch throughput test")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.manual_seed(20261122)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if args.branch_throughput:
        if args.distillation or min(args.sizes) < 1:
            parser.error("branch throughput requires positive sizes and its own checkpoint input")
        print(json.dumps(branch_throughput(args.directory, device, args.sizes, args.repeats, args.bf16,
                                           prefix_cost=args.prefix_cost), indent=2))
        return
    if args.bf16 or args.prefix_cost:
        parser.error("--bf16 and --prefix-cost require --branch-throughput")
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
