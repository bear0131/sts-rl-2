"""Attribute one normal student forward, and isolate dynamic padding at the same batch size."""
from collections import Counter
from contextlib import ExitStack, contextmanager
from functools import partial
import statistics
import time
from unittest.mock import patch

import torch

from sts2.decision import token_distillation
from sts2.decision.token_distillation import CombatDecision
from sts2.decision.upper_tokens import Tokens


def profile_packed_forward(scorer, repeats):
    """Place external CUDA events inside the real packed graph and check its logits against the original."""
    from sts2.search.inference import capture_policy_graph
    events = []
    graph = torch.cuda.CUDAGraph()
    device = scorer.owners.device
    def boundary(name):
        event = torch.cuda.Event(enable_timing=True, external=True)
        event.record()
        events.append((name, event))

    sizes = scorer.summary.tolist()
    if scorer.score_graph is None or sizes[8]:
        raise ValueError("the chosen rows must use the packed root-K/V scorer")
    try:
        with ExitStack() as hooks, torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            def mark(module, name, *, after=False):
                callback = lambda *unused: boundary(name)
                register = module.register_forward_hook if after else module.register_forward_pre_hook
                hooks.callback(register(callback).remove)
            mark(scorer.student.input, "input_projection")
            mark(scorer.student.input, "input_norm", after=True)
            for i, layer in enumerate(scorer.student.layers, 1):
                mark(layer.qkv, f"layer{i}_qkv")
                mark(layer.qkv, f"layer{i}_attention", after=True)
                mark(layer.mix, f"layer{i}_mix_and_norm")
            feed_forward = scorer.feed_forward
            layers = {layer: i for i, layer in enumerate(scorer.student.layers, 1)}
            def marked_ffn(layer, norm):
                boundary(f"layer{layers[layer]}_ffn")
                delta = feed_forward(layer, norm)
                boundary(f"layer{layers[layer]}_residual")
                return delta
            hooks.enter_context(patch.object(scorer, "feed_forward", marked_ffn))
            mark(scorer.student.head, "action_head_and_scatter")
            with capture_policy_graph(graph):
                boundary("dynamic_tokens")
                logits = scorer.forward()
                boundary("end")
        normal, stages = [], []
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for i in range(repeats + 4):
            for marked in ((True, False) if i % 2 else (False, True)):
                start.record()
                (graph if marked else scorer.score_graph).replay()
                end.record()
                end.synchronize()
                if i < 4:
                    continue
                if marked:
                    stages.append([a.elapsed_time(b) for (_, a), (_, b) in zip(events, events[1:])])
                else:
                    normal.append(start.elapsed_time(end))
        torch.testing.assert_close(logits, scorer.output, rtol=0, atol=0)
        stages.sort(key=sum)
        cut = len(stages) // 10
        kept = stages[cut:len(stages)-cut]
        averages = [statistics.mean(part) for part in zip(*kept, strict=True)]
        return dict(rows=len(scorer.owners), live_tokens=sizes[6], allocated_tokens=scorer.capacity[-2],
                    live_actions=sizes[7], allocated_actions=scorer.capacity[-1],
                    prefix_width=scorer.present.shape[1], normal_graph_ms=statistics.median(normal),
                    marked_graph_ms=sum(averages), stages_ms=dict(zip([n for n,_ in events[:-1]], averages, strict=True)))
    finally:
        graph.reset()


def compare_fused_packed_ffn(scorer, repeats):
    """Pair the existing graph with a BF16 bias/ReLU GEMM on exactly the same live token buffers."""
    from tools.benchmark_upper_tokens import compare_policy_scores
    from sts2.search.inference import capture_policy_graph

    def unfused(layer, norm):
        return layer.ff2(torch.relu(layer.ff1(norm)))

    graph = torch.cuda.CUDAGraph()
    with patch.object(scorer, "feed_forward", unfused), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        scorer.forward()
        torch.cuda.synchronize()
        with capture_policy_graph(graph):
            candidate = scorer.forward()
    try:
        graph.replay()
        scorer.score_graph.replay()
        parity = compare_policy_scores(scorer.output, candidate, scorer.legal)
        samples = {"baseline": [], "fused_ffn": []}
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for i in range(repeats + 5):
            for key in (list(samples) if i % 2 else list(reversed(samples))):
                target = graph if key == "baseline" else scorer.score_graph
                start.record()
                target.replay()
                end.record()
                end.synchronize()
                if i >= 5:
                    samples[key].append(start.elapsed_time(end))
        return dict(graph_ms={k: statistics.median(v) for k, v in samples.items()}, parity=parity)
    finally:
        graph.reset()


@contextmanager
def mark_student_calls(student, tokenizer, memory, mark):
    """Add event boundaries to calls already made by branch_logits, leaving their arguments intact."""
    with ExitStack() as stack:
        def wrap(owner, name, before=None, after=None):
            original = getattr(owner, name)

            def wrapped(*args, **kwargs):
                if before:
                    mark(before)
                out = original(*args, **kwargs)
                if after:
                    mark(after)
                return out

            stack.enter_context(patch.object(owner, name, wrapped))

        wrap(type(tokenizer), "__call__", "dynamic_tokens")
        wrap(type(memory), "rows", "gather_root_kv")
        wrap(student, "forward", "input_projection")
        wrap(token_distillation, "encode_groups", "assemble_mask_and_tokens")
        for i, layer in enumerate(student.layers, 1):
            wrap(layer, "project", f"layer{i}_qkv", f"layer{i}_join_kv")
            wrap(layer, "attend", f"layer{i}_attention")
            wrap(layer.norm2, "forward", f"layer{i}_ffn")
        # This boundary follows SDPA, before output layout conversion, mix projection and its residual.
        attention = torch.nn.functional.scaled_dot_product_attention
        calls = (f"layer{i}_mix" for i in range(1, len(student.layers) + 1))

        def sdpa(*args, **kwargs):
            out = attention(*args, **kwargs)
            mark(next(calls))
            return out

        stack.enter_context(patch.object(torch.nn.functional, "scaled_dot_product_attention", sdpa))
        wrap(token_distillation, "action_logits", "action_head")
        yield


def stage_timings(run, student, tokenizer, memory, device, repeats):
    labels = ("root_checks", "dynamic_tokens", "gather_root_kv", "input_projection", "assemble_mask_and_tokens",
              *(f"layer{i}_{name}" for i in range(1, len(student.layers) + 1)
                for name in ("qkv", "join_kv", "attention", "mix", "ffn")), "action_head", "end")
    events = [torch.cuda.Event(enable_timing=True) for _ in labels]
    for event in events:
        event.record()
    reference = run()
    baseline, traced, intervals = [], [], []
    for it in range(4 + repeats):
        for record in ((False, True) if it % 2 == 0 else (True, False)):
            seen = []

            def mark(label):
                i = len(seen)
                if label != labels[i]:
                    raise RuntimeError(f"expected measurement boundary {labels[i]}, got {label}")
                events[i].record()
                seen.append(label)

            with ExitStack() as stack:
                if record:
                    stack.enter_context(mark_student_calls(student, tokenizer, memory, mark))
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                if record:
                    mark("root_checks")
                actual = run()
                if record:
                    mark("end")
                torch.cuda.synchronize(device)
                wall = (time.perf_counter() - start) * 1000
            if it == 0:
                torch.testing.assert_close(reference, actual, rtol=0, atol=0)
            if it < 4:
                continue
            if record:
                traced.append(wall)
                intervals.append([a.elapsed_time(b) for a, b in zip(events, events[1:])])
            else:
                baseline.append(wall)
    # Choose the same central runs for every component so that their means sum to the measured interval.
    ordered = sorted(intervals, key=sum)
    cut = len(ordered) // 10
    kept = ordered[cut:len(ordered)-cut]
    means = [statistics.mean(values) for values in zip(*kept, strict=True)]
    return dict(normal_wall_ms=statistics.median(baseline), marked_wall_ms=statistics.median(traced),
                stream_ms=sum(means), stages_ms=dict(zip(labels[:-1], means, strict=True)), central_repeats=len(kept))


def buckets(decision, n=4):
    lengths = torch.stack([g.present.sum(1) for g in decision.groups()], 1)
    order = lengths.sum(1).argsort(stable=True)
    rows = order.tensor_split(min(n, len(order)))
    widths = torch.stack([lengths.index_select(0, ix).amax(0) for ix in rows]).tolist()
    return rows, widths, order.argsort()


def select_decision(decision, rows, widths):
    groups = [Tokens(g.vectors[:, :n].index_select(0, rows), g.present[:, :n].index_select(0, rows))
              for g, n in zip(decision.groups(), widths, strict=True)]
    return CombatDecision(*groups, decision.ids[:, :widths[-1]].index_select(0, rows),
                          decision.legal.index_select(0, rows))


def compare_padding(student, decision, memory, owners, device, repeats):
    """The two split controls use identical owners, legal actions, weights, prefix width and number of calls."""
    from tools.benchmark_upper_tokens import compare_policy_scores, timings

    score = partial(student, action_queries_only=True)
    full = memory.rows(owners)
    rows, widths, restore = buckets(decision)
    padded_widths = [g.present.shape[1] for g in decision.groups()]
    parts = [(select_decision(decision, ix, padded_widths), select_decision(decision, ix, w),
              memory.rows(owners.index_select(0, ix))) for ix, w in zip(rows, widths, strict=True)]

    def grouped(trim):
        return torch.cat([score(short if trim else padded, mem) for padded, short, mem in parts]).index_select(0, restore)

    def online():
        indices, sizes, back = buckets(decision)
        out = [score(select_decision(decision, ix, w), memory.rows(owners.index_select(0, ix)))
               for ix, w in zip(indices, sizes, strict=True)]
        return torch.cat(out).index_select(0, back)

    expected = score(decision, full)
    actual = grouped(True)
    torch.testing.assert_close(actual, online(), atol=0, rtol=0)
    parity = compare_policy_scores(expected, actual, decision.legal, owners=owners)
    graph = torch.cuda.CUDAGraph()
    torch.cuda.synchronize(device)
    try:
        with torch.cuda.graph(graph):
            captured = score(decision, full)
        graph.replay()
        torch.testing.assert_close(captured, expected, atol=0, rtol=0)
        times = timings(dict(ready_dense=lambda: score(decision, full), ready_dense_graph=graph.replay,
                             ready_split_padded=partial(grouped, False), ready_split_trimmed=partial(grouped, True),
                             from_tokens_dense=lambda: score(decision, memory.rows(owners)),
                             from_tokens_split_trimmed=online), device, repeats)
    finally:
        graph.reset()
    return dict(times_ms=times, group_sizes=[len(r) for r in rows], dense_widths=padded_widths,
                bucket_widths=widths, valid_per_row=[g.present.sum(1).float().mean().item() for g in decision.groups()],
                static_width=memory.present.shape[1], parity=parity)


def compare_query_tile(q, k, v, additive, device, repeats):
    """Hold K/V and the first 64 queries fixed. The 65th is a dummy whose output is discarded."""
    from tools.benchmark_upper_tokens import timings

    count = min(q.shape[2], 64)
    queries = q.new_zeros((q.shape[0], 65, q.shape[1], q.shape[3])).transpose(1, 2)
    queries[:, :, :count].copy_(q[:, :, :count])
    keys = additive.size(-1)
    aligned = ((keys + 7) // 8) * 8
    mask = q.new_full((q.shape[0], 1, 65, aligned), -torch.inf)[..., :keys]
    mask[..., 0] = 0
    mask[:, :, :count].copy_(additive[:, :, :count])

    def score(width):
        return torch.nn.functional.scaled_dot_product_attention(
            queries[:, :, :width], k, v, attn_mask=mask[:, :, :width])

    short, long = score(64), score(65)
    torch.testing.assert_close(short, long[:, :, :64], rtol=0.01, atol=0.01)
    delta = (short - long[:, :, :64]).abs().max().item()
    measured = timings(dict(q64=partial(score, 64), q65=partial(score, 65)), device, repeats)
    return dict(original_queries_retained=count, max_shared_output_error=delta, times_ms=measured)


def cuda_kernel_times(run, device, traces=4):
    """Return mean device milliseconds per call, measured separately from wall-clock trials."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        for _ in range(traces):
            run()
        torch.cuda.synchronize(device)
    by_kernel, direct_ops = Counter(), Counter()
    backends = set()
    for event in prof.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            by_kernel[event.name] += event.device_time_total / traces / 1000
        elif event.device_type == torch.autograd.DeviceType.CPU:
            if event.name.startswith("aten::_scaled_dot_product"):
                backends.add(event.name)
            for kernel in event.kernels:
                direct_ops[event.name] += kernel.duration / traces / 1000
    if not by_kernel:
        raise RuntimeError("no CUDA kernel activity in the profile")
    return dict(by_kernel.most_common()), dict(direct_ops.most_common()), sorted(backends)


def compare_student_head_tiles(packed, obs, owners, repeats):
    """Change only the physical dot-product tile of a 16-channel head. Both scorers own a live graph."""
    from sts2.search.packed_student import PackedCombatStudent
    from tools.benchmark_upper_tokens import compare_policy_scores, timings

    other_tile = 32 if packed.head_tile == 16 else 16
    other = PackedCombatStudent(packed.tokenizer, packed.student, packed.cache, obs, owners, head_tile=other_tile)
    try:
        parity = compare_policy_scores(packed(obs, owners), other(obs, owners), obs["combat_legal"].bool(), owners=owners)
        methods = {f"tile{s.head_tile}": partial(s, obs, owners) for s in (packed, other)}
        measured = timings(methods, owners.device, repeats)
        kernels = cuda_kernel_times(other.score_graph.replay, owners.device)[0]
        return dict(parity=parity, full_wall_ms=measured, alternative_tile=other_tile,
                    alternative_attention_device_ms=kernels["_attend"])
    finally:
        other.close()


def inspect_attention(run, device, repeats, layer_count):
    """Replay each SDPA call and inspect the kernels executed for the normal Boolean masks."""
    from tools.benchmark_upper_tokens import timings

    sdpa = torch.nn.functional.scaled_dot_product_attention
    calls = []

    def observe(q, k, v, *, attn_mask):
        calls.append((q, k, v, attn_mask))
        return sdpa(q, k, v, attn_mask=attn_mask)

    with patch.object(torch.nn.functional, "scaled_dot_product_attention", observe):
        run()
    if len(calls) != layer_count:
        raise RuntimeError("expected one attention call for each student layer")
    report = []
    for q, k, v, allowed in calls:
        attend = partial(sdpa, q, k, v)
        key_count = allowed.shape[-1]
        stride = ((key_count + 7) // 8) * 8
        additive = q.new_empty((*allowed.shape[:-1], stride))[..., :key_count]
        additive.zero_().masked_fill_(~allowed, -torch.inf)
        dense = additive.contiguous()
        reference = attend(attn_mask=allowed)
        diff = []
        for mask in (dense, additive):
            actual = attend(attn_mask=mask)
            torch.testing.assert_close(reference, actual, rtol=0.01, atol=0.01)
            diff.append((reference - actual).abs().max().item())
        measured = timings(dict(normal_bool=partial(attend, attn_mask=allowed),
                                ready_additive=partial(attend, attn_mask=dense),
                                ready_aligned_additive=partial(attend, attn_mask=additive)), device, repeats)
        by_kernel, direct_ops, backends = cuda_kernel_times(partial(attend, attn_mask=allowed), device)
        layer = dict(q=list(q.shape), k=list(k.shape), mask=list(allowed.shape), mask_stride=list(allowed.stride()),
                     times_ms=measured, max_mask_output_errors=diff, sdpa_backends=backends,
                     device_ms_by_kernel=by_kernel, device_ms_by_launching_op=direct_ops)
        if not report:
            layer["query_tile_control"] = compare_query_tile(q, k, v, additive, device, repeats)
        report.append(layer)
    return report


def profile_student(teacher, student, cache, obs, owners, tokenizer, repeats):
    device = owners.device
    run = partial(student.branch_logits, teacher, cache, obs, owners, tokenizer=tokenizer, action_queries_only=True)
    with torch.cuda.device(device):
        return dict(full_prefix=stage_timings(run, student, tokenizer, cache.memory, device, repeats),
                    padding=compare_padding(student, tokenizer(obs), cache.memory, owners, device, repeats),
                    attention=inspect_attention(run, device, repeats, len(student.layers)))
