"""Compare student-ready and rule-ready queues using two independent, live CP568 searches."""

import argparse
import ctypes
from contextlib import ExitStack, contextmanager
from collections import OrderedDict
from pathlib import Path
import json
import time
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from sts2.search.frame_pipeline import FramePipeline
from sts2.search.run_device import check, lib, ptr
from sts2.search.step_pipeline import StepPipeline

ordinary_drain = StepPipeline.drain


@triton.jit
def _mark_sms(visited):
    sm = tl.inline_asm_elementwise(
        "mov.u32 $0, %smid;",
        constraints="=r,r",
        args=[tl.program_id(0)],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )
    tl.atomic_or(visited + sm, 1, sm < 4096)


def graph_sms(stream):
    marks = torch.zeros(4096, device="cuda", dtype=torch.int32)
    _mark_sms[(1,)](marks, num_warps=1)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        _mark_sms[(8192,)](marks, num_warps=1)
    marks.zero_()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
    stream.synchronize()
    graph.reset()
    return marks.nonzero().flatten().tolist()


@contextmanager
def stage_streams(mode, partition_lib):
    total = torch.cuda.get_device_properties(0).multi_processor_count
    if mode in ("fused", "serial", "shared", "independent", "graph"):
        first = torch.cuda.Stream()
        second = torch.cuda.Stream() if mode in ("shared", "independent", "graph") else first
        yield (first, second), dict(mode=mode, available_sms=[total, total])
        return
    size = int(mode.removeprefix("split"))
    native = ctypes.CDLL(str(partition_lib.resolve()))
    handle = ptr()
    streams = (ctypes.c_size_t * 2)()
    counts = (ctypes.c_uint * 2)()
    native.open_queue_partition.argtypes = [
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(ptr),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint),
    ]
    native.close_queue_partition.argtypes = [ptr]
    code = native.open_queue_partition(0, size, ctypes.byref(handle), streams, counts)
    if code:
        raise RuntimeError(f"driver could not create disjoint SM partitions ({code})")
    try:
        pair = tuple(torch.cuda.ExternalStream(address, device=0) for address in streams)
        ids = [graph_sms(stream) for stream in pair]
        if set(ids[0]) & set(ids[1]) or any(len(s) < n * 0.8 for s, n in zip(ids, counts)):
            raise RuntimeError(
                f"captured graph did not respect the split: reported {list(counts)}, observed "
                f"{[len(x) for x in ids]}, shared {len(set(ids[0]) & set(ids[1]))}"
            )
        yield pair, dict(mode=mode, available_sms=list(counts), observed_sm_ids=ids)
    finally:
        torch.cuda.synchronize()
        native.close_queue_partition(handle)


def occupancy(function, threads, shared=0):
    if not isinstance(function, ptr):
        function = ptr(function)
    blocks = ctypes.c_int()
    check(
        lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(
            ctypes.byref(blocks), function, threads, ctypes.c_size_t(shared)
        ),
        "kernel occupancy",
    )
    values = dict(threads=threads, dynamic_shared_bytes=shared, resident_blocks=blocks.value)
    for field, attribute in (("registers", 4), ("local_bytes", 3), ("static_shared_bytes", 1)):
        amount = ctypes.c_int()
        check(lib.cuFuncGetAttribute(ctypes.byref(amount), attribute, function), field)
        values[field] = amount.value
    return values


@torch.inference_mode()
def split_graph(frame, streams, resources, keep_graph=False):
    model, rules = (torch.cuda.CUDAGraph(keep_graph=keep_graph) for _ in range(2))

    def inspect_model(name, kernel, grid, *args, warps=4):
        compiled = kernel[grid](*args, num_warps=warps, num_stages=1)
        if name not in resources:
            resources[name] = occupancy(compiled.function, 32 * warps, compiled.metadata.shared)

    with torch.cuda.graph(model, stream=streams[0]), patch.object(frame.model, "launch", inspect_model):
        frame.prepare_frame()
        FramePipeline.execute(frame, share=frame.pool.deck_consumer, row_limit=frame.launch_rows)
    with torch.cuda.graph(rules, stream=streams[1]):
        frame.apply_frame()
    for name in ("packed_select_dynamic", "packed_apply_selected", "packed_apply_dynamic"):
        if name in frame.pool.funcs and name not in resources:
            threads = (
                frame.pool.rule_apply_threads
                if name in ("packed_apply_selected", "packed_apply_dynamic")
                else 32
            )
            resources[name] = occupancy(frame.pool.funcs[name], threads)
    return model, rules


def turn_packets(frame):
    """Let the existing tick own retries, dynamic root changes, work counters and completed leaves."""
    graphs = []
    with patch.object(frame, "replay_step", lambda: graphs.append(frame.step_graph)):
        finish = frame.tick(deferred=True, steps=frame.pool.step_batch)
    if not graphs:
        raise RuntimeError("the sampler offered no runnable frames")
    return graphs, finish


def disjoint_overlap(left, right):
    left, right = sorted(left), sorted(right)
    i = j = 0
    total = 0.0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0.0, min(b, d) - max(a, c))
        if b < d:
            i += 1
        else:
            j += 1
    return total


def graph_dependencies(jobs):
    previous_lane = [-1, -1]
    previous_branch = [-1] * len(jobs)
    graphs, lanes, branches = [], [], []
    for wave in range(max(map(len, jobs))):
        for i, packets in enumerate(jobs):
            if wave >= len(packets):
                continue
            for stage, graph in enumerate(packets[wave]):
                lanes.append(previous_lane[stage])
                branches.append(previous_branch[i])
                previous_lane[stage] = previous_branch[i] = len(graphs)
                graphs.append(graph)
    return graphs, lanes, branches


class DeviceGroups:
    def __init__(self, path):
        self.native = ctypes.CDLL(str(path.resolve()))
        self.native.build_queue_graph.argtypes = [
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_uint,
            ctypes.POINTER(ptr),
        ]
        self.cache = OrderedDict()
        self.builds = self.launches = 0

    def get(self, jobs):
        key = tuple(tuple(packets) for packets in jobs)
        if key not in self.cache:
            graphs, lanes, branches = graph_dependencies(jobs)
            size = len(graphs)
            addresses = (ctypes.c_size_t * size)(*(g.raw_cuda_graph() for g in graphs))
            deps = ctypes.c_int * size
            handle = ptr()
            check(
                self.native.build_queue_graph(
                    addresses, deps(*lanes), deps(*branches), size, ctypes.byref(handle)
                ),
                "compose two search queues",
            )
            self.cache[key] = handle
            self.builds += 1
            if len(self.cache) > 16:
                _, old = self.cache.popitem(last=False)
                check(lib.cuGraphExecDestroy(old), "release old queue group")
        self.cache.move_to_end(key)
        return self.cache[key]

    def close(self):
        for handle in self.cache.values():
            check(lib.cuGraphExecDestroy(handle), "release queue group")
        self.cache.clear()


def run_queues(frames, mode, streams, resources, cache=None, trace=True, device_groups=None):
    with ExitStack() as scope:
        if not trace:
            for frame in frames:
                scope.enter_context(patch.object(frame, "_draining", True))
                scope.enter_context(patch.object(frame, "_drain_key", None))
        return run_ready_groups(frames, mode, streams, resources, cache, trace, device_groups)


def run_ready_groups(frames, mode, streams, resources, cache, trace, device_groups):
    """Each packet alternates between streams, with events only to its own producer or consumer."""
    control = torch.cuda.current_stream()
    if cache is None:
        cache = {}
    groups = []
    started = time.perf_counter()
    while all(frame.pool.active_count for frame in frames):
        submitted = [turn_packets(frame) for frame in frames]
        jobs = []
        for frame, (graphs, _) in zip(frames, submitted):
            packets = []
            for original in graphs:
                if mode in ("fused", "independent"):
                    packets.append((original,))
                else:
                    if original not in cache:
                        cache[original] = split_graph(frame, streams, resources, keep_graph=mode == "graph")
                    packets.append(cache[original])
            jobs.append(packets)
        live = [f.pool.active_count for f in frames]
        group = device_groups.get(jobs) if mode == "graph" else None
        starts = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        starts.record(control)
        for stream in streams:
            stream.wait_event(starts)
        tails = [None, None]
        timeline = [[], []]
        cpu_start = time.perf_counter()
        if group is not None:
            check(lib.cuGraphLaunch(group, ptr(control.cuda_stream)), "submit two search queues")
            device_groups.launches += 1
        for wave in range(0 if group is not None else max(map(len, jobs))):
            for i, batch in enumerate(jobs):
                if wave >= len(batch):
                    continue
                for stage, graph in enumerate(batch[wave]):
                    lane = i if mode == "independent" else stage
                    stream = streams[lane]
                    with torch.cuda.stream(stream):
                        if tails[i] is not None and mode not in ("fused", "independent", "serial"):
                            stream.wait_event(tails[i])
                        if trace:
                            a = torch.cuda.Event(enable_timing=True)
                            a.record()
                        graph.replay()
                        if (
                            not trace
                            and mode in ("fused", "serial", "independent")
                            and (wave + 1 < len(batch) or stage + 1 < len(batch[wave]))
                        ):
                            continue
                        b = torch.cuda.Event(enable_timing=trace)
                        b.record()
                        tails[i] = b
                        if trace:
                            timeline[lane].append((a, b))
        for tail in tails:
            if tail is not None:
                control.wait_event(tail)
        stop.record(control)
        stop.synchronize()
        wall_ms = (time.perf_counter() - cpu_start) * 1000
        spans = [[(starts.elapsed_time(a), starts.elapsed_time(b)) for a, b in pairs] for pairs in timeline]
        groups.append(
            dict(
                live=live,
                packets=list(map(len, jobs)),
                device_ms=starts.elapsed_time(stop),
                host_ms=wall_ms,
                stages_ms=[sum(b - a for a, b in intervals) for intervals in spans],
                concurrent_stage_ms=disjoint_overlap(*spans),
            )
        )
        for _, finish in submitted:
            finish()
    # Once a cohort has no further work, finish the other's tail on the ordinary path.
    for frame in frames:
        if frame.pool.active_count:
            ordinary_drain(frame)
    total = time.perf_counter() - started
    return dict(
        groups=groups,
        root_drain_seconds=total,
        paired_device_ms=sum(g["device_ms"] for g in groups),
        paired_host_ms=sum(g["host_ms"] for g in groups),
        concurrent_stage_ms=sum(g["concurrent_stage_ms"] for g in groups),
    )


def subset(checkpoint, start, count):
    data = dict(checkpoint)
    piece = slice(start, start + count)
    data.update(
        games=data["games"][piece],
        rng=[*data["rng"][piece], *data["rng"][-2:]],
        starts=data["starts"][piece].copy(),
        balances=data["balances"][piece].copy(),
        signature=dict(data["signature"], config=dict(data["signature"]["config"], slots=count)),
    )
    if len(data["games"]) != count:
        raise ValueError("checkpoint has too few complete environments")
    return data


def training_fields(record):
    result = {k: record[k] for k in ("real_actions", "optimizer_updates", "work", "ends", "hashes")}
    if len(result["hashes"]) != 96:
        raise ValueError("incomplete training fields")
    return json.loads(json.dumps(result))


def evaluate(bench, checkpoint, slots, horizon, mode, streams, resources):
    original = StepPipeline.drain
    outputs, timings, pending = [None, None], [], []
    nested = False

    def run(index):
        record = bench.run(subset(checkpoint, index * slots, slots), horizon, "normal", [], [], 4, False)
        outputs[index] = training_fields(record)

    def drain(frame):
        nonlocal nested
        if timings or frame.pool.active_count < slots * 32:
            return original(frame)
        if nested:
            timings.append(run_queues([pending[0], frame], mode, streams, resources))
            return
        pending.append(frame)
        nested = True
        run(1)
        nested = False
        if not timings:
            return original(frame)

    started = time.perf_counter()
    with patch.object(StepPipeline, "drain", drain):
        run(0)
    if len(timings) != 1 or not all(outputs) or not timings[0]["groups"]:
        raise RuntimeError("two real root batches did not meet at the ready queues")
    timings[0]["two_collector_seconds"] = time.perf_counter() - started
    return timings[0], outputs


if __name__ == "__main__":
    import benchmark_sampling_without_forward as bench

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--modes", nargs="+", default=["fused", "serial", "shared", "split56", "split88", "split112"]
    )
    parser.add_argument("--partition-lib", type=Path, default=Path("queue_sm_partition.so"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert checkpoint["round"] == 568
    report = dict(
        rank=checkpoint["rank"],
        device=torch.cuda.get_device_name(),
        slots_per_cohort=args.slots,
        horizon=args.horizon,
        queue_stages=["observation_and_real_student", "select_rules_and_compact"],
        resources={},
        streams={},
        runs=[],
        rejected={},
    )
    ordinary = [
        bench.run(subset(checkpoint, i * args.slots, args.slots), args.horizon, "normal", [], [], 4, False)
        for i in range(2)
    ]
    reference = [training_fields(record) for record in ordinary]
    report["outputs"] = reference
    report["ordinary_sample_seconds"] = [record["sample_seconds"] for record in ordinary]

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        tmp.replace(args.output)

    # Alternate order between repeats and between physical GPUs.
    with ExitStack() as stack:
        all_streams = {}
        for mode in args.modes:
            try:
                pair, details = stack.enter_context(stage_streams(mode, args.partition_lib))
            except (RuntimeError, ValueError) as e:
                if not mode.startswith("split"):
                    raise
                report["rejected"][mode] = str(e)
            else:
                all_streams[mode] = pair
                report["streams"][mode] = details
        save()
        for rep in range(args.repeats):
            modes = list(all_streams)
            if (rep + report["rank"]) % 2:
                modes.reverse()
            for mode in modes:
                result, output = evaluate(
                    bench,
                    checkpoint,
                    args.slots,
                    args.horizon,
                    mode,
                    all_streams[mode],
                    report["resources"],
                )
                output = json.loads(json.dumps(output))
                if output != reference:
                    raise ValueError(
                        f"{mode} changed a cohort's trajectories, budget, end states or training fields"
                    )
                report["runs"].append(dict(repetition=rep, mode=mode, **result))
                save()
                print(
                    rep,
                    mode,
                    round(result["paired_device_ms"], 3),
                    round(result["concurrent_stage_ms"], 3),
                    len(result["groups"]),
                    flush=True,
                )
