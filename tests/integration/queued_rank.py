"""Test two search queues inside one ordinary full-rank rollout, with its original RNG stream."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch
from weakref import WeakKeyDictionary

import numpy as np
import torch

if __package__:
    from .queued_search_frames import DeviceGroups, run_queues, stage_streams, training_fields
else:
    from queued_search_frames import DeviceGroups, run_queues, stage_streams, training_fields
from sts2.search.step_pipeline import StepPipeline
from sts2.search.token_search import TokenSearch
from sts2.search.entity_prefix import EntityPrefixBank


class BorrowedRootPrefix(EntityPrefixBank):
    """Both queues can read the same frozen root keys. A permanent change gets private storage."""

    borrowed = False
    copies = 0

    def borrow(self, root):
        self.layers = list(root.layers)
        self.lengths, self.used, self.capacity = root.lengths, root.used, root.capacity
        self.variants.clear()
        self.borrowed = True

    def store(self, memory, offset):
        if self.borrowed:
            if offset < self.used:
                raise ValueError("a branch attempted to overwrite its shared root prefix")
            self.layers = [(k.clone(), v.clone()) for k, v in self.layers]
            self.lengths = self.lengths.clone()
            self.copies += 1
            self.borrowed = False
        return super().store(memory, offset)


class QueuedRank:
    def __init__(self, agent, config, random, *, mode, streams, samples, **kwargs):
        self.mode, self.streams, self.samples = mode, streams, samples
        self.mid = config.slots // 2
        self.resources, self.cache = {}, WeakKeyDictionary()
        # Both children consume the same generator. The left child always assigns all its
        # root nonces and permutations first. The main collector still owns all game draws.
        self.children = [
            TokenSearch(agent, replace(config, slots=n), random, **kwargs)
            for n in (self.mid, config.slots - self.mid)
        ]

    @property
    def pool(self):
        return self.children[0].pool or self.children[1].pool

    def close(self):
        self.cache.clear()
        for child in self.children:
            child.close()

    def sample_with_timings(self, games, observation):
        return self.sample_during(games, observation, None)

    def sample_during(self, games, observation, host_work):
        left, right = self.children
        parts = [
            {k: v[s] for k, v in observation.items()} for s in (slice(0, self.mid), slice(self.mid, None))
        ]
        original = StepPipeline.drain
        paired, waiting, right_result = False, None, None

        def run_right():
            return right.sample_with_timings(games[self.mid :], parts[1])

        def drain(frame):
            nonlocal paired, waiting, right_result
            if paired or right_result is not None:
                return original(frame)
            if waiting is not None:
                if right.pool is None or frame is not right.pool.frame_pipeline:
                    raise RuntimeError("the right queue received an unrelated pool")
                paired = True
                sample = run_queues(
                    [waiting, frame], self.mode, self.streams, self.resources, cache=self.cache, trace=False
                )
                self.samples.append({k: sample[k] for k in ("paired_device_ms", "root_drain_seconds")})
                return
            if left.pool is None or frame is not left.pool.frame_pipeline:
                return original(frame)
            waiting = frame
            right_result = run_right()
            waiting = None
            if not paired:
                original(frame)

        with ExitStack() as scope:
            if self.mode != "children_serial":
                scope.enter_context(patch.object(StepPipeline, "drain", drain))
            left_result = left.sample_during(games[: self.mid], parts[0], host_work)
        if right_result is None:
            right_result = run_right()
        counts = Counter(left_result[2])
        counts.update(right_result[2])
        return (
            np.concatenate([left_result[0], right_result[0]]),
            np.concatenate([left_result[1], right_result[1]]),
            counts,
        )


class QueueFrame:
    def __init__(self, queues):
        self.queues = queues
        self.host_work = None
        self.buffers = {}

    def __getattr__(self, name):
        return getattr(self.queues.search.children[0].pool.frame_pipeline, name)

    @property
    def counts(self):
        return self.queues.counts

    def drain(self):
        self.queues.drain()


class RootBatchQueues:
    """Route complete, already seeded root requests to two simulation workspaces."""

    def __init__(self, search, mode, streams, samples):
        self.search, self.m = search, search.cfg.slots
        self.mode, self.streams, self.samples = mode, streams, samples
        self.frame_pipeline = QueueFrame(self)
        self.cache = WeakKeyDictionary()
        self.resources = {}
        self.device_groups = DeviceGroups(Path("queue_sm_partition.so")) if mode == "graph" else None

    def __getattr__(self, name):
        # The sampling benchmark asks for the cubin identity and observer metadata.
        return getattr(self.search.children[0].pool, name)

    @property
    def modules(self):
        return self.search.children[0].pool.modules

    @property
    def counts(self):
        counts = Counter()
        for child in self.search.children:
            if child.pool is None:
                continue
            frame = child.pool.frame_pipeline
            counts.update(frame.counts)
            if "shared_total" in frame.buffers:
                counts["shared_policy_rows"] += int(frame.buffers["shared_total"].item())
        return counts

    def submit(self, rows):
        ordered = list(rows.items())
        cut = (len(ordered) + 1) // 2
        assignments = list(zip(self.search.children, (ordered[:cut], ordered[cut:]), strict=True))
        if any(len(requests) > child.pool.m for child, requests in assignments):
            raise ValueError("root requests exceed the simulation workspace")
        for child, requests in assignments:
            if requests:
                child.pool.submit(dict(requests))

    def drain(self):
        frames = [c.pool.frame_pipeline for c in self.search.children if c.pool.active_count]
        if not frames:
            return
        frames[0].host_work, self.frame_pipeline.host_work = self.frame_pipeline.host_work, None
        if len(frames) == 1 or self.mode == "ordinary":
            for frame in frames:
                frame.drain()
        else:
            result = run_queues(
                frames,
                self.mode,
                self.streams,
                self.resources,
                self.cache,
                trace=False,
                device_groups=self.device_groups,
            )
            sample = {k: result[k] for k in ("paired_device_ms", "root_drain_seconds")}
            if self.device_groups is not None:
                sample.update(
                    group_builds=self.device_groups.builds, group_launches=self.device_groups.launches
                )
            self.samples.append(sample)

    def receive(self):
        out = {}
        parent = self.search
        try:
            for child in parent.children:
                if not child.pool.pending:
                    continue
                # complete_values reads the native pages from this workspace, and writes
                # directly into the parent's original leaf offsets and shared exit table.
                parent.pool = child.pool
                finished = child.pool.receive()
                if not out.keys().isdisjoint(finished):
                    raise ValueError("a root was returned twice")
                out.update(finished)
        finally:
            parent.pool = self
        return out


class RootOwnedSearch(TokenSearch):
    """One full-rank teacher prefix, RNG, leaf reduction and exit-value batch."""

    def __init__(self, agent, config, random, *, mode, streams, samples, **kwargs):
        super().__init__(agent, config, random, **kwargs)
        half = config.slots // 2
        self.children = [
            TokenSearch(agent, replace(config, slots=n), random, **kwargs)
            for n in (config.slots - half, half)
        ]
        self.borrowed_prefix = mode == "borrowed"
        if self.borrowed_prefix:
            for child in self.children:
                child.entity_bank = BorrowedRootPrefix(child)
        self.pool = RootBatchQueues(self, "graph" if self.borrowed_prefix else mode, streams, samples)

    def prepare_roots(self, slots, observation):
        projected = self.student.prepare_prefix
        prepared = {}

        def save(prefix):
            prepared["teacher"] = prefix
            prepared["student"] = projected(prefix)
            return prepared["student"]

        # The parent's prefix is retained by its exit scorer. Only its two native
        # workspaces need a branch-indexed copy of the projected student memory.
        with ExitStack() as scope:
            scope.enter_context(patch.object(self.student, "prepare_prefix", save))
            if not self.borrowed_prefix:
                scope.enter_context(patch.object(self.entity_bank, "roots", lambda _: None))
            super().prepare_roots(slots, observation)
        with (
            patch.object(self.teacher, "prepare_prefix", lambda *_: prepared["teacher"]),
            patch.object(self.student, "prepare_prefix", lambda *_: prepared["student"]),
        ):
            for child in self.children:
                child.roots = self.roots
                if self.borrowed_prefix:
                    child.entity_bank.borrow(self.entity_bank)
                    if child.pool is not None:
                        continue
                    with patch.object(child.entity_bank, "roots", lambda _: None):
                        child.prepare_roots(slots, observation)
                else:
                    child.prepare_roots(slots, observation)
                child.pool.frame_pipeline.complete_values = self.complete_values

    def close(self):
        if self.pool.device_groups is not None:
            self.pool.device_groups.close()
        self.pool.cache.clear()
        for child in self.children:
            child.close()
        self.pool = None
        super().close()


def changed(expected, actual):
    differences = []
    for field in expected:
        if expected[field] == actual[field]:
            continue
        if field in ("hashes", "work"):
            differences.extend(
                f"{field}.{k}" for k in expected[field] if expected[field][k] != actual[field].get(k)
            )
        else:
            differences.append(field)
    return differences


@contextmanager
def host_stages(enabled):
    from sts2.search.combo_runtime import BattlePool
    from sts2.search.token_leaf import ExitValues

    times = Counter()
    active = set()

    def measure(name, method):
        def wrapper(*a, **kw):
            if name in active:
                return method(*a, **kw)
            active.add(name)
            start = time.perf_counter()
            try:
                return method(*a, **kw)
            finally:
                active.remove(name)
                times[name] += time.perf_counter() - start

        return wrapper

    with ExitStack() as scope:
        if enabled:
            for name, method, classes in (
                ("root_prefix", "prepare_roots", (TokenSearch, RootOwnedSearch)),
                ("submit", "submit", (BattlePool, RootBatchQueues)),
                ("drain", "drain", (StepPipeline, QueueFrame)),
                ("receive", "receive", (BattlePool, RootBatchQueues)),
                ("exit_values", "finish", (ExitValues,)),
            ):
                for cls in classes:
                    scope.enter_context(patch.object(cls, method, measure(name, getattr(cls, method))))
        yield times


def main():
    import benchmark_sampling_without_forward as bench

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--slots", type=int, default=64, help="environments per child within one original rank"
    )
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--modes", nargs="+", default=["ordinary", "children_serial", "shared", "independent"]
    )
    parser.add_argument("--stages", action="store_true")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert checkpoint["round"] == 568 and len(checkpoint["games"]) == args.slots * 2
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    report = dict(
        rank=checkpoint["rank"],
        slots=len(checkpoint["games"]),
        horizon=args.horizon,
        device=torch.cuda.get_device_name(),
        runs=[],
        streams={},
        rejected={},
    )

    def save():
        temp = args.output.with_suffix(".tmp")
        temp.write_text(json.dumps(report))
        temp.replace(args.output)

    def run():
        return bench.run(checkpoint, args.horizon, "normal", [], [], 4, False)

    control = run()
    reference = training_fields(control)
    report.update(reference=reference, cold_control_seconds=control["sample_seconds"])
    save()
    with ExitStack() as stack:
        streams = {}
        for mode in args.modes:
            lane_mode = mode.removeprefix("owner_")
            if lane_mode in ("ordinary", "children_serial"):
                continue
            streams[mode], info = stack.enter_context(
                stage_streams(
                    "graph" if lane_mode == "borrowed" else lane_mode, Path("queue_sm_partition.so")
                )
            )
            report["streams"][mode] = info
        for rep in range(args.repeats):
            modes = list(args.modes)
            if (rep + report["rank"]) % 2:
                modes.reverse()
            for mode in modes:
                samples = []

                def factory(*a, **kw):
                    cls = RootOwnedSearch if mode.startswith("owner_") else QueuedRank
                    return cls(
                        *a,
                        mode=mode.removeprefix("owner_"),
                        streams=streams.get(mode),
                        samples=samples,
                        **kw,
                    )

                with ExitStack() as scope:
                    if mode != "ordinary":
                        scope.enter_context(patch.object(bench, "TokenSearch", factory))
                    with host_stages(args.stages) as times:
                        record = run()
                output = training_fields(record)
                errors = changed(reference, output)
                report["runs"].append(
                    dict(
                        repetition=rep,
                        mode=mode,
                        seconds=record["sample_seconds"],
                        exact=not errors,
                        differing=errors,
                        output=output,
                        paired=samples,
                        host_stages=times,
                        peak_allocated_bytes=record["torch_memory_bytes"]["peak_allocated"],
                    )
                )
                save()
                print(rep, mode, round(record["sample_seconds"], 4), len(samples), errors, flush=True)


if __name__ == "__main__":
    main()
