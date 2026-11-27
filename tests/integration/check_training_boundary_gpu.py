"""Compare a rule-to-input warp with separate simulator and packed observation kernels."""
import argparse
import gzip
import hashlib
import json
import resource
import struct
import time
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

from check_training_program_gpu import Module
from sts2.search.run_device import _stack_limit, check as driver_check, initialize, lib


def load(directory):
    contexts = torch.load(directory / "contexts.pt", map_location="cpu", weights_only=True)
    records = []
    with gzip.open(directory / "branches.bin.gz", "rb") as f:
        for frame in contexts:
            for j in range(len(frame["live"])):
                h = struct.unpack("<10I", f.read(40))
                if h[:2] != (frame["step"], frame["frame"]) or not (1 <= h[3] <= 4):
                    raise ValueError("context and native action disagree")
                words = [np.frombuffer(f.read(8 * n), dtype="<i8") for n in h[8:]]
                if [len(w) for w in words] != list(h[8:]):
                    raise EOFError("partial boundary capture")
                if frame["dirty"][j]:
                    role = "refresh"
                elif frame["outcome"][j]:
                    role = "terminal"
                else:
                    role = "policy" if frame["live"][j] else "value"
                records.append((frame, j, h, *words, role))
        if f.read(1):
            raise ValueError("extra policy records")
    return records


def cuda_vector(values, dtype=torch.int32):
    return torch.as_tensor(values, dtype=dtype, device="cuda")


def pack(rows):
    lengths = np.array([len(r) for r in rows], dtype=np.int32)
    return (torch.from_numpy(np.concatenate(rows)).cuda(),
            torch.from_numpy(np.cumsum(lengths, dtype=np.int32) - lengths).cuda())


class Outputs:
    def __init__(self, n, shape, weights, contexts):
        def buffer(*sizes, dtype=torch.int32):
            return torch.empty(sizes, dtype=dtype, device="cuda")

        raw, cat = shape[1:3]
        self.cap = (n * 198, n * 121, n * 121, n * 8, n * 8)
        a, t, q, b1, b2 = self.cap
        f32, i64 = torch.float32, torch.int64
        # Field order of training_battle::BoundaryBuffers.
        self.v = v = dict(
            weights=weights, bits=buffer(a), keys=buffer(a, 10), sources=buffer(a, 10),
            targets=buffer(a), meta=buffer(n, 4), allocator=buffer(16), raw=buffer(n, raw, dtype=f32),
            cat=buffer(n, cat), legal=buffer(n, 198), selected=buffer(n, 10, dtype=f32),
            remaining=buffer(n), masks=buffer(n, 8), relics=contexts["relics"],
            counters=contexts["counters"], inputs=contexts["inputs"], features=buffer(t, 128, dtype=f32),
            symbols=buffer(t, dtype=i64), slots=buffer(t, dtype=i64), present=buffer(t, dtype=torch.bool),
            queries=buffer(q, dtype=i64), blocks1=buffer(b1, 2), blocks2=buffer(b2, 2), owners=buffer(a),
            starts=buffer(n, 4, dtype=i64), lengths=buffer(n, 4, dtype=i64), query_map=buffer(n, 161),
            scores=buffer(a, dtype=f32), totals=buffer(5))
        self.pointers = cuda_vector([x.data_ptr() for x in v.values()], i64)
        if self.pointers.numel() * 8 != shape[4]:
            raise ValueError("CUDA output structure size mismatch")

    def reset(self):
        self.v["allocator"].zero_()
        self.v["totals"].zero_()

    def fields(self, names):
        return [self.v[k] for k in names.split()]

    def digest(self):
        v = self.v
        if int(v["allocator"][2].item()):
            raise AssertionError("output capacity exceeded")
        meta = v["meta"]
        starts_sorted, order = meta[:, 2].sort()
        counts_sorted = meta[order, 0].long()
        if (counts_sorted <= 0).any() or not torch.equal(starts_sorted, counts_sorted.cumsum(0) - counts_sorted):
            raise AssertionError("each decision must own one nonempty, disjoint action range without gaps")
        if counts_sorted.sum().item() != v["allocator"][0].item():
            raise AssertionError("an action range was allocated without an owning decision")
        row = torch.arange(len(meta), device="cuda")
        lengths = v["lengths"]
        starts = v["starts"]

        def indices(bases, counts):
            owners = torch.repeat_interleave(row, counts.long())
            compact_starts = counts.long().cumsum(0) - counts
            offset = torch.arange(len(owners), device="cuda") - compact_starts[owners]
            return bases[owners] + offset, owners

        def digest(t):
            return hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest()

        outputs = {}
        actions, _ = indices(meta[:, 2], meta[:, 0])
        for name in ("bits", "keys", "sources", "targets", "owners"):
            outputs[name] = digest(v[name][actions])
        outputs["meta"] = digest(meta[:, [0, 1, 3]])
        outputs["legal"] = digest(v["legal"])
        outputs["lengths"] = digest(lengths)
        valid = lengths[:, 0] != 0
        outputs["forced_score"] = digest(v["scores"][meta[~valid, 2].long()])
        for name in ("selected", "remaining", "query_map"):
            outputs[name] = digest(v[name][valid])
        tokens, _ = indices(starts[:, 0], lengths[:, 0])
        for name in ("features", "symbols", "slots", "present"):
            outputs[name] = digest(v[name][tokens])
        query, owners = indices(starts[:, 1], lengths[:, 1])
        outputs["queries"] = digest(v["queries"][query] - starts[owners, 0])
        for col, name in ((2, "blocks1"), (3, "blocks2")):
            at, _ = indices(starts[:, col], lengths[:, col])
            outputs[name] = digest(v[name][at])
        outputs["totals"] = v["totals"].cpu().tolist()
        outputs["actions"] = len(actions)
        return outputs


FEATURE_KERNELS = ["boundary_" + name for name in ("player", "monsters", "cards_and_potions", "relics", "piles")]


def check_case(module, layout, records, tables, role, repeats, role_inputs=False, *, prepare_only=False,
               block_inputs=False):
    n = len(records)
    headers = torch.from_numpy(np.array([r[2] for r in records], dtype="<u4").view("<i4")).cuda()
    pre, ix = pack([r[3] for r in records])
    gold, ox = pack([r[4] for r in records])
    result = torch.empty_like(gold)
    states = torch.empty((n, getattr(module, "battle_storage_bytes", layout[0])), dtype=torch.uint8, device="cuda")
    rows = torch.arange(n, dtype=torch.int32, device="cuda")
    arena = rows.long() * layout[0] + states.data_ptr()
    prefix, chosen, status = [torch.empty_like(rows) for _ in range(3)]
    mode = {"terminal": -1, "refresh": -1, "policy": 0, "value": 1}[role]
    count, value = cuda_vector([n]), cuda_vector([mode])
    contexts = {k: torch.stack([r[0][k][r[1]] for r in records]).contiguous().cuda()
                for k in ("relics", "counters", "inputs")}
    output = Outputs(n, layout, tables, contexts)
    fields = output.fields
    carried = (torch.zeros((n, 2, 400), dtype=torch.uint8, device="cuda")
               if prepare_only and "training_chain_inputs" in module.funcs else None)
    generation = rows.long() if carried is not None else None

    markers = None

    def run(name, arrays, ints=(), threads=2, items=n):
        if markers is not None:
            begin, end = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)]
            markers[name] = begin, end
            begin.record()
        module.launch(name, arrays, ints, grid=items, threads=threads)
        if markers is not None:
            end.record()

    def restore():
        run("corpus_restore", [states, headers, pre, ix, prefix, status], [n])
        output.reset()

    def verify():
        run("corpus_save", [states, headers, result, ox, prefix, chosen], [n])
        if not torch.equal(result, gold):
            word = int(torch.nonzero(result != gold)[0].item())
            raise AssertionError(f"native state differs at output word {word}")

    def enumerate_actions(action_cap=None, order=rows):
        if mode < 0:
            return
        run("training_decision", [arena, order, prefix] +
            fields("weights bits keys sources targets meta allocator raw cat legal selected remaining") +
            [count, value] + fields("masks"), [output.cap[0] if action_cap is None else action_cap], threads=32)

    def encode_inputs(capacity=None, carry=False, order=rows):
        if mode < 0:
            return
        run("training_chain_inputs" if carry else "training_policy_inputs", [arena, order, order, prefix] +
            fields("weights meta allocator raw cat legal relics counters inputs") +
            [count, value] + fields("masks features symbols slots present queries blocks1 blocks2 owners "
                                    "starts lengths query_map scores totals") + ([carried, generation] if carry else []),
            [n, *(capacity or output.cap)[1:]], threads=128, items=n * 128)

    def write_reference(order=rows):
        enumerate_actions(order=order)
        encode_inputs(order=order)

    def write_roles(capacity):
        run("boundary_plan", [states, headers, prefix, chosen, status, output.pointers],
            [mode, n, *capacity], threads=128, items=n * 32)
        if mode == 0:
            for name in FEATURE_KERNELS:
                run(name, [states, prefix, output.pointers], [mode, n], threads=128, items=n * 32)

    def settle():
        run("boundary_settle", [states, headers, prefix, chosen, status], [n])

    writer = {"direct": "successor_direct", "facts": "successor_facts", "decisions": "queued_decisions"}.get(block_inputs, "successor_block")
    exceptions = rows.new_empty(n + 1) if block_inputs == "decisions" else None

    def write_block(capacity):
        if block_inputs == "decisions":
            exceptions[:1].zero_()
            arrays = ([arena, rows, prefix] +
                      fields("weights bits keys sources targets meta allocator raw cat legal selected remaining") +
                      [count, value] + fields("masks") + [exceptions])
            run("decision_normal_rows", arrays, [capacity[0]], threads=128, items=n * 32)
            run("decision_exception_rows", arrays, [capacity[0]], threads=32, items=n)
            encode_inputs(capacity)
            return
        if block_inputs == "facts":
            enumerate_actions(capacity[0])
            run("successor_facts", [states, prefix, output.pointers], [mode, n, *capacity],
                threads=128, items=n * 128)
            return
        if block_inputs == "direct":
            args = [states, prefix, output.pointers]
            run("successor_common", args, [mode, n, *capacity], threads=256, items=n * 256)
            run("successor_exception", args, [mode, n, *capacity], threads=128, items=n * 32)
            return
        run("boundary_successor_block", [states, headers, prefix, chosen, status, output.pointers],
            [mode, n, *capacity], threads=256, items=n*256)

    def execute(path, capacity=None):
        args = [states, headers, prefix, chosen, status]
        if path != "fused":
            settle()
        if path == "separate":
            write_reference()
        elif path == writer and mode >= 0:
            write_block(capacity or output.cap)
        elif path == "role_inputs" and mode >= 0:
            write_roles(capacity or output.cap)
        elif mode >= 0 or path == "fused":
            kernel = "boundary_fused" if path == "fused" else "boundary_write"
            run(kernel, args + [output.pointers], [mode, n, *(capacity or output.cap)],
                threads=128, items=n * 32)

    if prepare_only == "branch":
        return SimpleNamespace(restore=restore, reset=output.reset, settle=settle, verify=verify,
                               observe=write_reference, digest=output.digest, rows=rows, mode=mode,
                               args=[states, headers, prefix, chosen, status], output=output,
                               headers=headers, contexts=contexts)
    if prepare_only:
        return SimpleNamespace(restore=restore, settle=settle, observe=write_reference,
                               verify=verify, digest=output.digest, enumerate_actions=enumerate_actions,
                               encode=encode_inputs, reset=output.reset,
                               lengths=output.v["lengths"], features=output.v["features"], meta=output.v["meta"],
                               starts=output.v["starts"], masks=output.v["masks"], present=output.v["present"],
                               allocator=output.v["allocator"], generation=generation, contexts=contexts)
    report, kernel_times = {}, {}
    gold_inputs = None
    paths = ("separate", writer) if block_inputs else (
        ("separate", "role_inputs") if role_inputs else ("separate", "split_warp", "fused"))
    for path in paths:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            execute(path)
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        times = []
        for i in range(repeats + 1):
            restore()
            if role_inputs or block_inputs:
                output.v["features"].fill_(float("nan"))
            start.record()
            graph.replay()
            stop.record()
            verify()
            if i:
                times.append(start.elapsed_time(stop))
            if mode >= 0 and i in (0, repeats):
                got = output.digest()
                if gold_inputs is None:
                    gold_inputs = got
                if got != gold_inputs:
                    raise AssertionError((role, path, {k for k in got if got[k] != gold_inputs[k]}))
        report[path] = times
        # Keep event insertion and its overhead out of the path totals above.
        if mode >= 0 and path != "fused":
            markers = {}
            detailed = torch.cuda.CUDAGraph()
            with torch.cuda.graph(detailed):
                execute(path)
            events, markers = markers, None
            parts = []
            for i in range(repeats + 1):
                restore()
                detailed.replay()
                verify()
                if i:
                    parts.append({name: a.elapsed_time(b) for name, (a, b) in events.items()})
            kernel_times[path] = parts
    retries = []
    if mode >= 0:
        for column, (name, bit) in enumerate((("actions", 1), ("tokens", 4), ("queries", 8),
                                               ("first_blocks", 16), ("second_blocks", 32))):
            need = gold_inputs["actions"] if column == 0 else gold_inputs["totals"][column - 1]
            if not need:
                continue
            limits = list(output.cap)
            limits[column] = need - 1
            restore()
            execute(writer if block_inputs else "role_inputs" if role_inputs else "fused", limits)
            if not int(output.v["allocator"][2].item()) & bit:
                raise AssertionError(f"{name}: capacity failure was not reported")
            output.reset()
            if block_inputs:
                output.v["features"].fill_(float("nan"))
                write_block(output.cap)
            elif role_inputs:
                output.v["features"].fill_(float("nan"))
                write_roles(output.cap)
            else:
                run("boundary_write", [states, headers, prefix, chosen, status, output.pointers],
                    [mode, n, *output.cap], threads=128, items=n * 32)
            verify()
            if output.digest() != gold_inputs:
                raise AssertionError(f"{name}: incorrect inputs after retry")
            retries.append(name)
    result = dict(rows=n, state_words=len(gold), inputs=gold_inputs, elapsed_ms=report,
                  kernel_ms=kernel_times, retries=retries)
    if exceptions is not None and mode >= 0:
        rare = int(exceptions[0])
        queued = exceptions[1:1 + rare].tolist()
        if not 0 <= rare <= n or len(set(queued)) != rare or any(not 0 <= j < n for j in queued):
            raise ValueError("invalid exceptional decision queue")
        if mode and rare != n:
            raise ValueError("value inputs require the complete decision codec")
        result.update(normal_rows=n - rare, exceptional_rows=rare)
    return result


def check_overlap(module, layout, subset, tables, repeats):
    """Join two independent streams in the captured graph at each true data dependency."""
    observer = torch.cuda.Stream()
    reports = {}
    for count in (1, 2, 4):
        cuts = np.linspace(0, len(subset), count + 1, dtype=int)
        chunks = [check_case(module, layout, subset[a:b], tables, 'policy', repeats, prepare_only=True)
                  for a, b in zip(cuts[:-1], cuts[1:])]
        graphs = {}
        for overlap in ([False, True] if count > 1 else [False]):
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                main = torch.cuda.current_stream()
                for part in chunks:
                    part.settle()
                    if overlap:
                        observer.wait_stream(main)
                        with torch.cuda.stream(observer):
                            part.observe()
                    else:
                        part.observe()
                if overlap:
                    main.wait_stream(observer)
            graphs[overlap] = g
        expected = None
        measurements = {k: [] for k in graphs}
        for rep in range(repeats + 1):
            for overlap in (graphs if rep % 2 == 0 else reversed(graphs)):
                for part in chunks:
                    part.restore()
                start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                start.record()
                graphs[overlap].replay()
                end.record()
                for part in chunks:
                    part.verify()
                if rep:
                    measurements[overlap].append(start.elapsed_time(end))
                if rep in (0, repeats):
                    outputs = [part.digest() for part in chunks]
                    if expected is None:
                        expected = outputs
                    elif outputs != expected:
                        raise AssertionError('multi-stream policy inputs differ from single-stream inputs')
        reports[count] = dict(rows=np.diff(cuts).tolist(), expected=expected,
                              serial_ms=measurements[False], concurrent_ms=measurements.get(True))
        for g in graphs.values():
            g.reset()
    return reports


def check_lengths(module, layout, subset, tables, repeats, target_rows, single_token=False):
    def setup(records):
        part = check_case(module, layout, records, tables, "policy", repeats, prepare_only=True)
        part.restore()
        part.settle()
        part.observe()
        return part

    all_rows = setup(subset)
    lengths = all_rows.lengths[:, 0].cpu().numpy()
    actions = all_rows.meta[:, 0].cpu().numpy()
    visible = all_rows.masks[:, 0].cpu().numpy()
    all_rows.verify()  # Serializing the final state destroys its native storage.
    del all_rows
    valid = lengths > 0
    if not valid.any():
        return {"natural_histogram": {"0": len(subset)}, "groups": {}}
    if single_token:
        # Hold the states, actions, and decode path fixed. Only the diagnostic
        # projection mask changes; these partial observations never enter a model.
        slots = {"player": 0, "first_card": 1, "relics": 21, "draw_pile": 22}
        required = sum(1 << s for s in slots.values())
        ix = np.flatnonzero(valid & ((visible & required) == required))
        if not len(ix):
            raise ValueError("no multi-choice states contain every probe slot")
        n = target_rows or len(ix)
        rng = np.random.default_rng(569)
        copies, remainder = divmod(n, len(ix))
        take = np.concatenate((np.tile(ix, copies), rng.choice(ix, remainder, replace=False)))
        rng.shuffle(take)
        part = setup([subset[i] for i in take])
        used = (part.masks[:, 0] | part.masks[:, 4]).long()
        original_length = part.lengths[:, 0].clone()
        def packed_rows():
            length = part.lengths[:, 0]
            owner = torch.repeat_interleave(torch.arange(n, device="cuda"), length)
            offset = torch.arange(len(owner), device="cuda") - (length.cumsum(0) - length)[owner]
            return owner, offset, part.starts[owner, 0] + offset
        owner, offset, packed = packed_rows()
        original_vectors = part.features[packed].clone()
        expected = {}
        for name, slot in slots.items():
            index = sum(((used >> bit) & 1 for bit in range(slot)), torch.zeros_like(used))
            expected[name] = part.features[part.starts[:, 0] + index].clone()
            if name == "relics":
                expected["omit_relics"] = original_vectors[offset != index[owner]]
        expected_all = part.digest()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            part.encode()
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        elapsed = {name: [] for name in ("all", *slots, "omit_relics")}
        for rep in range(repeats + 1):
            # Alternate order so clocks and allocator warmup do not favor a role.
            for name in (list(elapsed) if rep % 2 == 0 else reversed(elapsed)):
                part.reset()
                part.enumerate_actions()
                if name in slots:
                    part.masks.zero_()
                    part.masks[:, 0].fill_(1 << slots[name])
                    part.masks[:, 4].fill_(1 << slots[name])
                    part.meta[:, 1].fill_(1)
                elif name == "omit_relics":
                    bit = ~(1 << slots["relics"])
                    part.masks[:, 0].bitwise_and_(bit)
                    part.masks[:, 4].bitwise_and_(bit)
                    part.meta[:, 1].copy_(original_length - 1)
                start.record()
                graph.replay()
                stop.record()
                stop.synchronize()
                if rep:
                    elapsed[name].append(start.elapsed_time(stop))
                if rep in (0, repeats):
                    if name in slots:
                        actual = part.features[part.starts[:, 0]]
                        if not torch.equal(actual.view(torch.int32), expected[name].view(torch.int32)):
                            raise ValueError(f"one-token projection changed {name}")
                    elif name == "omit_relics":
                        actual = part.features[packed_rows()[2]]
                        if not torch.equal(actual.view(torch.int32), expected[name].view(torch.int32)):
                            raise ValueError("removing the relic token changed other features")
                    elif part.digest() != expected_all:
                        raise ValueError("complete input differs after one-token probe")
        part.verify()
        graph.reset()
        return dict(rows=n, distinct_rows=len(np.unique(take)), eligible=len(ix),
                    mean_full_length=float(lengths[take].mean()), mean_actions=float(actions[take].mean()),
                    elapsed_ms=elapsed, digest=expected_all)
    cuts = np.unique(np.quantile(lengths[valid], [0.25, 0.75], method="nearest")).tolist()
    groups = {"forced": np.flatnonzero(~valid)}
    start = 1
    for end in [*cuts, int(lengths.max())]:
        if end >= start:
            groups[f"{start}-{end}"] = np.flatnonzero((lengths >= start) & (lengths <= end))
        start = end + 1
    groups = {name: ix for name, ix in groups.items() if len(ix)}
    common_size = target_rows or min(1024, *(len(ix) for ix in groups.values()))
    rng = np.random.default_rng(569)
    result = {}
    for name, ix in groups.items():
        copies, remainder = divmod(common_size, len(ix))
        take = np.concatenate((np.tile(ix, copies), rng.choice(ix, remainder, replace=False)))
        if target_rows:
            rng.shuffle(take)
        else:
            take.sort()
        part = setup([subset[i] for i in take])
        gold = part.digest()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            part.observe()
        events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(3)]
        detail = torch.cuda.CUDAGraph()
        with torch.cuda.graph(detail):
            events[0].record()
            part.enumerate_actions()
            events[1].record()
            part.encode()
            events[2].record()
        count = int(lengths[take].sum())
        source = part.features[:count]
        destination = torch.empty_like(source)
        copy_graph = torch.cuda.CUDAGraph() if count else None
        if copy_graph is not None:
            with torch.cuda.graph(copy_graph):
                destination.copy_(source)
        start_event, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        elapsed, phases, copy_ms = [], [], []
        for trial in range(repeats + 1):
            part.reset()
            start_event.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            part.reset()
            detail.replay()
            events[-1].synchronize()
            if trial:
                elapsed.append(start_event.elapsed_time(stop))
                phases.append([a.elapsed_time(b) for a, b in zip(events, events[1:])])
            if copy_graph is not None:
                start_event.record()
                copy_graph.replay()
                stop.record()
                stop.synchronize()
                if trial:
                    copy_ms.append(start_event.elapsed_time(stop))
        if part.digest() != gold:
            raise ValueError(f"repeated observation changed group {name}")
        part.verify()
        result[name] = dict(rows=common_size, available=len(ix), tokens=lengths[take].tolist(),
                            actions=actions[take].tolist(), elapsed_ms=elapsed, phase_ms=phases,
                            feature_copy_ms=copy_ms, feature_bytes=count * 128 * 4, digest=gold)
        graph.reset()
        detail.reset()
        if copy_graph is not None:
            copy_graph.reset()
        del part
    unique, counts = np.unique(lengths, return_counts=True)
    return dict(natural_histogram=dict(zip(map(str, unique), map(int, counts))), groups=result)


def measure_input_changes(module, layout, records, weights):
    """Compare the same physical slot before and after a recorded branch action."""
    groups = ("player", "hand", "monster", "potion", "relics", "draw", "discard", "exhaust", "selection")
    roles = np.repeat(np.arange(len(groups)), [1, 10, 5, 5, 1, 1, 1, 1, 96])
    counts = np.zeros((len(groups), 4), dtype=np.int64)
    pairs = 0
    def snapshot(part):
        if int(part.allocator[2]):
            raise AssertionError("a resized observation must be regenerated before comparing inputs")
        lengths = part.lengths[:, 0].cpu().numpy()
        active = lengths > 0
        masks = part.masks.cpu().numpy().view(np.uint32)
        slot = np.arange(len(roles))
        bits = np.bitwise_or(masks[:, :4], masks[:, 4:])
        valid = active[:, None] & ((bits[:, slot // 32] >> (slot % 32)) & 1).astype(bool)
        row, col = np.nonzero(valid)
        if not np.array_equal(valid.sum(1), lengths):
            raise AssertionError("packed entities and slot masks disagree")
        ordinal = np.arange(len(row)) - (lengths.cumsum() - lengths)[row]
        at = part.starts[:, 0].cpu().numpy()[row] + ordinal
        vec = part.features[torch.as_tensor(at, device="cuda"), :64].contiguous().view(torch.int32).cpu().numpy()
        pos = np.full(valid.shape, -1, dtype=np.int32)
        pos[row, col] = np.arange(len(row))
        return active, pos, vec, part.present[torch.as_tensor(at, device="cuda")].cpu().numpy()

    for offset in range(0, len(records), 512):
        part = check_case(module, layout, records[offset:offset+512], weights, "policy", 1, prepare_only=True)
        def compare_carried():
            if part.generation is not None:
                expected = part.digest()
                for _ in range(2):
                    part.reset()
                    part.enumerate_actions()
                    part.encode(carry=True)
                    if part.digest() != expected:
                        raise AssertionError("carried inputs differ from complete encoding")
        part.restore()
        part.observe()
        compare_carried()
        old_active, old, before, old_visible = snapshot(part)
        part.settle()
        part.reset()
        part.observe()
        compare_carried()
        new_active, new, after, new_visible = snapshot(part)
        if part.generation is not None:
            # Reuse these exact lanes for new roots. Switch the inventories
            # while leaving the battle counters untouched to expose stale data.
            part.generation.add_(1)
            for name in ("relics", "counters"):
                source = part.contexts[name]
                source.copy_(source.roll(1, 0))
            part.reset()
            part.observe()
            compare_carried()
        part.verify()  # Saving the native state also releases it.
        comparable = old_active & new_active
        pairs += int(comparable.sum())
        for r, c in zip(*np.nonzero(comparable[:, None] & ((old >= 0) | (new >= 0)))):
            a, b = old[r, c], new[r, c]
            if a < 0: outcome = 2
            elif b < 0: outcome = 3
            else: outcome = int(old_visible[a] != new_visible[b] or not np.array_equal(before[a], after[b]))
            counts[roles[c], outcome] += 1
    return dict(records=len(records), two_policy_inputs=pairs, fields=["same", "changed", "added", "removed"],
                by_slot={k:v.tolist() for k,v in zip(groups,counts,strict=True)})


def check_branch_steps(m, layout, records, tables, role):
    from sts2.search.combo_kernels import input_tokens
    size = cuda_vector([0])
    m.launch("branch_input_size", [size], threads=1, grid=1)
    stride = size.item()
    overall = np.zeros(5, dtype=np.int64)
    times = {"separate_ms": [], "branch_ms": []}
    for offset in range(0, len(records), 256):
        chunk = records[offset:offset+256]
        part = check_case(m, layout, chunk, tables, role, 1, prepare_only="branch")
        n = len(chunk)
        order = part.rows.flip([0])
        part.restore()
        if part.mode >= 0:
            part.observe()
            before = part.digest()
        part.settle()
        part.reset()
        if part.mode >= 0:
            part.observe(order)
            after = part.digest()
        part.verify()

        # Poison the storage: admission must set membership before reading a
        # previous occupant. After the first snapshot reverse the packed rows
        # while retaining the physical branch slots.
        state = torch.full((n, stride), 0xa5, dtype=torch.uint8, device="cuda")
        counts = torch.zeros((n, 5), dtype=torch.int32, device="cuda")
        output = part.output.v
        # The candidate may write offsets and the branch-owned vectors. The
        # old transient feature buffer must remain completely untouched.
        output["features"].fill_(17.25)
        def student_digest():
            total = int(output["totals"][0])
            offsets = output["symbols"][:total]
            if total and (offsets.min().item() < 0 or offsets.max().item()+64 > state.numel()//4):
                raise AssertionError("student input offset outside the branch arena")
            dense = torch.zeros((total, 128), dtype=torch.float32, device="cuda")
            actual = torch.empty((total, 64), dtype=torch.float32, device="cuda")
            if total:
                input_tokens[(min(256, (total+31)//32),)](
                    state.view(torch.float32), offsets, output["slots"], actual, actual, actual,
                    actual, actual, output["totals"], True, True, num_warps=4, num_stages=1)
                dense[:, :64] = actual
            # Only the oracle needs dense rows and zero symbol IDs.
            saved = output["features"], output["symbols"]
            output["features"], output["symbols"] = dense, torch.zeros_like(offsets)
            try:
                return part.digest()
            finally:
                output["features"], output["symbols"] = saved
        def step(op, indices, cap=None):
            part.reset()
            m.launch("branch_rule_inputs",
                     [*part.args, indices, state, part.output.pointers, counts],
                     [op, part.mode, n, *(cap or part.output.cap)], threads=128, grid=n * 128)
        def check_decision(expected, stage):
            actual = student_digest()
            differences = [field for field in expected if expected[field] != actual[field]]
            if differences:
                raise AssertionError(f"{stage}, {role} rows {offset}..{offset+n}: {differences}")
        part.restore()
        step(0, part.rows)
        if part.mode >= 0:
            check_decision(before, "branch admission")
        counts.zero_()
        step(1, order)
        if part.mode >= 0:
            check_decision(after, "after rules")
        overall += counts.long().sum(0).cpu().numpy()
        if part.mode >= 0:
            counts.zero_()
            step(2, order)
            check_decision(after, "repeated read")
            if counts[:, 4].count_nonzero().item():
                raise AssertionError("reading an unchanged decision regenerated vectors")
            # Retry in the same lane; do not execute any action a second time.
            step(2, order, (0, 0, 0, 0, 0))
            if not part.output.v["allocator"][2].item():
                raise AssertionError("undersized frame did not request a retry")
            step(2, order)
            check_decision(after, "frame retry")
        if torch.any(output["features"] != 17.25).item():
            raise AssertionError("branch input writer repacked a transient feature tensor")
        if not offset and part.mode >= 0:
            # Assign this physical lane a different root's relics and outer
            # input. Compare the new occupant before releasing its game state.
            for values in part.contexts.values():
                values.copy_(values.roll(1, 0))
            part.reset()
            part.observe(order)
            rotated = part.digest()
            step(0, order)
            check_decision(rotated, "new root")
            for values in part.contexts.values():
                values.copy_(values.roll(-1, 0))
        part.verify()
        if role == "policy" and n == 256 and offset % 1024 == 0:
            # Restore the same populated branch before every timed advance.
            # Both intervals end with the exact FP32 tensor the student reads.
            x = torch.empty((part.output.cap[1], 64), dtype=torch.float32, device="cuda")
            for trial in range(4):
                order_of_runs = ("branch_ms", "separate_ms") if trial % 2 else ("separate_ms", "branch_ms")
                for label in order_of_runs:
                    indexed = label == "branch_ms"
                    part.restore()
                    if indexed:
                        step(0, part.rows)
                    else:
                        part.observe()
                    part.reset()
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    if indexed:
                        m.launch("branch_rule_inputs", [*part.args, order, state, part.output.pointers, counts],
                                 [1, part.mode, n, *part.output.cap], threads=128, grid=n*128)
                    else:
                        part.settle()
                        part.observe(order)
                    input_tokens[(256,)](
                        state.view(torch.float32) if indexed else output["features"], output["symbols"],
                        output["slots"], x, x, x, x, x, output["totals"], True, indexed,
                        num_warps=4, num_stages=1)
                    end.record()
                    end.synchronize()
                    if trial:
                        times[label].append(start.elapsed_time(end))
                    part.verify()
    if sum(overall[:3]) != sum(r[2][3] for r in records):
        raise AssertionError("each recorded rule or selection must update its own branch")
    return dict(rows=len(records), branch_bytes=stride, select=int(overall[0]), plain=int(overall[1]),
                general=int(overall[2]), reused=int(overall[3]), projected=int(overall[4]),
                timing_rows=256, **times)


def check(directory, binary, repeats, role_inputs=False, overlap=False, copies=1, block_inputs=False,
          direct_module=None, length_profile=False, length_rows=0, facts_module=None, single_token=False,
          decision_module=None, input_changes=False, chain_module=None, branch_steps=False):
    records = load(directory)
    names = ["boundary_layout", "corpus_layout", "corpus_restore", "corpus_save", "boundary_settle", "boundary_fused",
             "boundary_write", "training_decision", "training_policy_inputs"]
    if role_inputs:
        names.extend(["boundary_plan", *FEATURE_KERNELS])
    if block_inputs:
        names.append("boundary_successor_block")
    if branch_steps:
        names.extend(["branch_rule_inputs", "branch_input_size"])
    m = Module(binary, names)
    direct = None
    if chain_module:
        direct = Module(chain_module, ["training_chain_inputs", "successor_layout"])
        sizes = torch.empty(2, dtype=torch.int64, device="cuda")
        direct.launch("successor_layout", [sizes], grid=1, threads=1)
        m.funcs.update(direct.funcs)
        input_changes = True
    elif direct_module:
        direct = Module(direct_module, ["successor_common", "successor_exception"])
        m.funcs.update(direct.funcs)
        m.resources.update(direct.resources)
        block_inputs = "direct"
    elif decision_module:
        direct = Module(decision_module, ["decision_normal_rows", "decision_exception_rows", "successor_layout"])
        sizes = torch.empty(2, dtype=torch.int64, device="cuda")
        direct.launch("successor_layout", [sizes], grid=1, threads=1)
        m.funcs.update(direct.funcs)
        m.resources.update(direct.resources)
        block_inputs = "decisions"
    elif facts_module:
        direct = Module(facts_module, ["successor_facts"])
        m.funcs.update(direct.funcs)
        m.resources.update(direct.resources)
        block_inputs = "facts"
    layout = torch.empty(5, dtype=torch.int32, device="cuda")
    m.launch("boundary_layout", [layout], grid=1, threads=1)
    layout = layout.cpu().tolist()
    storage_bytes = torch.empty(1, dtype=torch.int32, device="cuda")
    m.launch("corpus_layout", [storage_bytes], grid=1, threads=1)
    m.battle_storage_bytes = storage_bytes.item()
    if (decision_module or chain_module) and sizes[0].item() != layout[0]:
        raise ValueError("decision queue and reference use different battle sizes")
    cases, cutoff_probes = {}, {}
    for capacity in sorted({r[0]["upgrade_capacity"] for r in records}):
        saved = torch.load(directory / f"weights-{capacity}.pt", map_location="cpu", weights_only=True)
        if saved["defines"]["RELIC_WIDTH"] != layout[3]:
            raise AssertionError("input schema and CUDA binary disagree")
        tensors = [t.contiguous().cuda() for t in saved["tables"].values()]
        tables = cuda_vector([t.data_ptr() for t in tensors], torch.int64)
        for role in ("policy", "value", "terminal", "refresh"):
            subset = [r for r in records if r[-1] == role and r[0]["upgrade_capacity"] == capacity]
            if subset:
                if branch_steps:
                    cases[f"{capacity}/{role}"] = check_branch_steps(m, layout, subset, tables, role)
                    if role == "policy":
                        cutoff_probes[str(capacity)] = check_branch_steps(m, layout, subset[::32], tables, "value")
                    continue
                if input_changes:
                    if role == "policy":
                        cases[f"{capacity}/{role}"] = measure_input_changes(m, layout, subset, tables)
                    continue
                if length_profile or single_token:
                    if role == "policy":
                        cases[f"{capacity}/{role}"] = check_lengths(m, layout, subset, tables, repeats, length_rows, single_token)
                    continue
                if overlap:
                    if role == 'policy' and len(subset) >= 4:
                        cases[f"{capacity}/{role}"] = check_overlap(m, layout, subset * copies, tables, repeats)
                    continue
                cases[f"{capacity}/{role}"] = check_case(m, layout, subset, tables, role, repeats,
                                                         role_inputs, block_inputs=block_inputs)
                if role == "policy":
                    # The sample may contain no natural search cutoff. Stop a
                    # subset at its captured decision and request only a value.
                    cutoff_probes[str(capacity)] = check_case(m, layout, subset[::32], tables, "value", 1,
                                                              role_inputs, block_inputs=block_inputs)
    report = dict(layout=layout, resources=m.resources, cases=cases, cutoff_probes=cutoff_probes,
                  independent_state_copies=copies,
                  device=torch.cuda.get_device_name(),
                  stack_bytes=_stack_limit(),
                  torch=torch.__version__, device_free_total=list(torch.cuda.mem_get_info()),
                  peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                  cpu_process_seconds=time.process_time(), rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    m.close()
    if direct is not None:
        direct.close()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--role-inputs", action="store_true",
                        help="compare independent feature-family writers against the original complete inputs")
    parser.add_argument("--overlap", action="store_true",
                        help="time rule execution alongside encoding of independent successor states")
    parser.add_argument("--block-inputs", action="store_true",
                        help="construct legal actions and public token features together for each successor")
    parser.add_argument("--direct-module", type=Path,
                        help="pair the reference with standalone common and exceptional writers")
    parser.add_argument("--facts-module", type=Path,
                        help="decode ordinary public state once and project its ordered facts to the full model rows")
    parser.add_argument("--decision-module", type=Path,
                        help="enumerate ordinary decisions in parallel and send other rows to the full codec")
    parser.add_argument("--length-profile", action="store_true",
                        help="time the original decision and encoding kernels at equal row counts by true token length")
    parser.add_argument("--length-rows", type=int, default=0,
                        help="balanced independently stored rows per length group, reusing observations when needed")
    parser.add_argument("--single-token", action="store_true",
                        help="on identical states time only one genuine feature vector or the full projection")
    parser.add_argument("--input-changes", action="store_true",
                        help="compare individual input vectors across a recorded transition of the same branch")
    parser.add_argument("--chain-module", type=Path,
                        help="compare carried relic vectors against complete encoding before/after actions and root rotation")
    parser.add_argument("--branch-steps", action="store_true",
                        help="apply real rules to branch-owned vectors and legal actions, including row reordering and retries")
    parser.add_argument("--copies", type=int, default=1, choices=(1, 2, 4),
                        help="physically independent copies of the corpus in the overlap capacity experiment")
    parser.add_argument("--stack-kib", type=int, choices=(64, 96), default=96,
                        help="use 96 KiB for the fused reference, whose static frame exceeds 64 KiB")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("expected 1..100 repeats")
    if args.copies != 1 and not args.overlap:
        parser.error("--copies applies only to --overlap")
    if args.length_rows < 0 or (args.length_rows and not (args.length_profile or args.single_token)):
        parser.error("--length-rows requires length profiling and a nonnegative row count")
    if sum(map(bool, (args.block_inputs, args.direct_module, args.role_inputs, args.overlap, args.length_profile, args.facts_module, args.single_token, args.decision_module, args.input_changes, args.chain_module, args.branch_steps))) > 1:
        parser.error("choose one comparison mode")
    initialize()
    driver_check(lib.cuCtxSetLimit(0, args.stack_kib * 1024), "boundary diagnostic stack")
    print(json.dumps(check(args.directory, args.binary, args.repeats, args.role_inputs, args.overlap,
                           args.copies, args.block_inputs, args.direct_module, args.length_profile, args.length_rows, args.facts_module, args.single_token, args.decision_module, args.input_changes, args.chain_module, args.branch_steps)), flush=True)
