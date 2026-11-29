"""Consume finished battle resources inside the real replayed rule graph."""

import ctypes
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import benchmark_sampling_without_forward as bench
from sts2.decision.upper_tokens import EXIT
from sts2.search.combo_runtime import BattlePool
from sts2.search.run_device import check, lib, ptr
from sts2.search.step_pipeline import StepPipeline
from sts2.search.token_leaf import CachedTokenExits, ExitValues, read_pool_exits
from sts2.search.token_search import TokenSearch
from exit_cache_reference import finish_witness, outputs, witness
from exit_cache_round import Native


class Settled:
    def __init__(self, checkpoint, site, observer):
        self.owners = len(checkpoint["games"])
        self.library = site / "exit_cache.so"
        self.observer = observer
        self.module, self.function = ptr(), ptr()
        self.cache = None
        self.current = None

    def allocate(self, pool, search):
        # The archived sampler owns the device context and its stack and heap.
        # Load the observer after the sampler has constructed its battle pool.
        check(
            lib.cuModuleLoad(ctypes.byref(self.module), str(self.observer).encode()),
            "load finished-root observer",
        )
        check(
            lib.cuModuleGetFunction(
                ctypes.byref(self.function), self.module, b"deck_finished_exits"
            ),
            "finished roots",
        )
        self.stream = torch.cuda.Stream()
        self.pool = pool
        self.frame = pool.frame_pipeline
        self.width = 11 + pool.root_misc.shape[1] + pool.root_relics.shape[1]
        self.roots = torch.full((pool.m, 4), -1, device="cuda", dtype=torch.long)
        self.published = torch.full((pool.m,), -1, device="cuda", dtype=torch.long)
        self.rows = torch.zeros((), device="cuda", dtype=torch.int32)
        self.capacity = min(pool.n, self.owners * pool.budget_cap)
        self.ids = torch.empty(self.capacity, device="cuda", dtype=torch.int64)
        self.inputs = torch.empty((self.capacity, self.width), device="cuda")
        self.counters = torch.zeros(2, device="cuda", dtype=torch.long)
        self.fixed = search.teacher.exit_counters
        assert self.fixed.is_contiguous() and self.fixed.dtype == torch.float32
        self.frame.modules.functions["deck_finished_exits"] = self.function
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.cache = Native(
                self.library, self.owners, self.width, limit=pool.budget_cap
            )

    def begin(self, pool, search):
        if self.cache is None:
            self.allocate(pool, search)
        assert self.pool is pool
        if self.current is search.exits:
            return
        self.current = search.exits
        self.roots.fill_(-1)
        self.rows.zero_()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.cache.begin(
                torch.as_tensor(search.exits.scopes, device="cuda"), search.values
            )
        torch.cuda.current_stream().wait_stream(self.stream)

    def admitted(self, pool, requests, handles):
        indices = pool.upload([h.slot for h in handles.values()], np.int64)
        self.roots.index_copy_(
            0,
            indices,
            pool.upload(
                [
                    (
                        h.generation,
                        owner,
                        requests[owner]["leaf_offset"],
                        int(h.slot in pool.dynamic_context_roots),
                    )
                    for owner, h in handles.items()
                ],
                np.int64,
            ),
        )
        # Some worlds terminate on their first forced action, before any frame.
        self.read_previous()
        torch.cuda.current_stream().wait_stream(self.stream)
        self.collect()

    def read_previous(self):
        # An iteration only needs the prior packet to be consumed before reusing
        # its storage. Its regular student and battle kernels do not read the
        # exit values. Capture those two independent chains on separate streams.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.cache.check(
                self.cache.lib.stsExitReceiveOnStream(
                    self.cache.handle,
                    self.inputs.data_ptr(),
                    self.ids.data_ptr(),
                    self.rows.data_ptr(),
                    self.capacity,
                    self.stream.cuda_stream,
                )
            )

    def collect(self):
        p = self.pool
        self.rows.zero_()
        self.frame.modules.launch(
            "deck_finished_exits",
            [
                p.arena,
                self.roots,
                p.root_generation,
                p.budgets,
                p.root_done,
                p.outcomes,
                p.flat.input_tables.bindings,
                p.root_relics,
                p.root_counters,
                self.fixed,
                p.root_misc,
                self.published,
                self.rows,
                self.ids,
                self.inputs,
            ],
            [p.m, p.budget_cap, p.root_misc.shape[1]],
            p.m,
            threads=128,
        )
        self.counters[0].add_(self.rows)
        self.counters[1].add_(self.rows * (p.step_status[0] > 0))

    def finish(self, exits, values):
        assert exits is self.current
        main = torch.cuda.current_stream()
        self.read_previous()
        with torch.cuda.stream(self.stream):
            n, features = self.cache.seal()
        main.wait_stream(self.stream)
        scores = (
            ExitValues.score_features(exits, features)
            if len(features)
            else features.new_empty(0)
        )
        self.stream.wait_stream(main)
        with torch.cuda.stream(self.stream):
            self.cache.finish(scores)
        scores.record_stream(self.stream)
        features.record_stream(main)
        main.wait_stream(self.stream)
        return n

    def close(self):
        if self.cache:
            torch.cuda.synchronize()
            self.cache.close()
        if self.module:
            check(lib.cuModuleUnload(self.module), "unload finished-root observer")


def finish_remaining(search, handles):
    """The device producer already owns every winning row. Only cutoffs need a live page."""
    pool = search.pool
    pages, targets = [], []
    for handle in handles:
        request = pool.bank[handle.slot]
        leaves = np.arange(request["budget"])
        pages.append(handle.slot * pool.budget_cap + leaves)
        targets.append(request["leaf_offset"] + leaves)
    jobs = pool.upload(np.concatenate(pages), np.int32)
    target = pool.upload(np.concatenate(targets), np.int64)
    outcomes = pool.outcomes[jobs.long()]
    won = torch.where((outcomes == 1) | (outcomes == 3))[0]
    cutoff = torch.where(outcomes == 0)[0]
    search.values[target[outcomes == 2]] = 0
    if len(won) and search.steps % 64 == 1 and search.audit_rows is None:
        # Preserve the sampler's dense-teacher cross-check on the exact original leaves.
        rows = won[
            torch.linspace(0, len(won) - 1, min(32, len(won)), device="cuda").long()
        ]
        search.audit_rows = target[rows]
        selected = jobs[rows]
        owners = search.owners[search.audit_rows]
        dense = {key: value[owners] for key, value in search.roots.items()}
        dense.update(
            read_pool_exits(
                pool,
                selected,
                pool.job_roots[selected.long()],
                pool.flat.input_tables.bindings,
                any(h.slot in pool.dynamic_context_roots for h in handles),
            )
        )
        with search.teacher_precision():
            search.audit_values = search.teacher.value(dense, EXIT).flatten().float()
        search.checked_exits += len(rows)
    if len(cutoff):
        with search.teacher_precision():
            live = search.cutoff_values(jobs[cutoff], search.owners[target[cutoff]])
        search.values[target[cutoff]] = live
        pool.values[jobs[cutoff].long()] = live.to(pool.values.dtype)
    search.counts.update(search_exit=len(won), search_cutoff=len(cutoff))


def run(
    checkpoint,
    site,
    observer,
    reference,
    *,
    audit=True,
    mode="normal",
    chunks=None,
    labels=None,
):
    native = Settled(checkpoint, site, observer)
    prepare, submit, frame = (
        TokenSearch.prepare_roots,
        BattlePool.submit,
        StepPipeline.execute_step,
    )
    host = None

    def prepare_roots(search, slots, observation):
        nonlocal host
        host = search
        return prepare(search, slots, observation)

    def submit_roots(pool, requests):
        native.begin(pool, host)
        handles = submit(pool, requests)
        if handles:
            native.admitted(pool, requests, handles)
        return handles

    def frame_done(pipeline):
        native.read_previous()
        frame(pipeline)
        torch.cuda.current_stream().wait_stream(native.stream)
        native.collect()

    leaves = []

    def received(exits, values):
        return (
            finish_witness(native.finish, values, leaves, exits)
            if audit
            else native.finish(exits, values)
        )

    try:
        with ExitStack() as stack:
            if audit:
                misses = stack.enter_context(witness())
            stack.enter_context(
                patch.object(TokenSearch, "prepare_roots", prepare_roots)
            )
            stack.enter_context(patch.object(BattlePool, "submit", submit_roots))
            stack.enter_context(patch.object(StepPipeline, "execute_step", frame_done))
            stack.enter_context(
                patch.object(TokenSearch, "complete_values", finish_remaining)
            )
            stack.enter_context(patch.object(CachedTokenExits, "finish", received))
            result = bench.run(
                checkpoint,
                768,
                mode,
                [] if chunks is None else chunks,
                [] if labels is None else labels,
                4,
                False,
            )
        actual = outputs(result)
        assert actual == reference["output"], [
            k for k in actual if actual[k] != reference["output"][k]
        ]
        if audit:
            for name, observed in (("misses", misses), ("leaves", leaves)):
                expected = reference[name]
                assert observed == expected, (
                    name,
                    len(observed),
                    len(expected),
                    next(
                        (
                            i
                            for i, (a, b) in enumerate(zip(observed, expected))
                            if a != b
                        ),
                        None,
                    ),
                )
        total, while_active = native.counters.tolist()
        assert total == actual["work"]["search_exit"] and 0 < while_active <= total
        return dict(
            rank=checkpoint["rank"],
            round=checkpoint["round"],
            output=actual,
            device_exits=total,
            exits_before_drain=while_active,
            steps=len(leaves),
            seconds=result["sample_seconds"],
            wall=result["wall_seconds"],
        )
    finally:
        native.close()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    site = Path(__file__).resolve().parent
    ref = json.loads(Path(sys.argv[3]).read_bytes())
    observer = Path(sys.argv[2])
    report = run(cp, site, observer, ref)
    (site / "result.json").write_text(json.dumps(report))
    print("audit", report["device_exits"], report["exits_before_drain"], flush=True)
    if "--time" in sys.argv:
        order = ["device", "original"] if cp["rank"] else ["original", "device"]
        cases = [(v, "normal") for v in order]
        if cp["round"] == 568:
            cases += [
                ("original", "record"),
                *((v, "replay") for v in order + order[::-1]),
            ]
        else:
            cases += [(v, "normal") for v in order[::-1]]
        chunks, labels, report["runs"] = [], [], []
        for variant, mode in cases:
            if variant == "device":
                sample = run(
                    cp,
                    site,
                    observer,
                    ref,
                    audit=False,
                    mode=mode,
                    chunks=chunks,
                    labels=labels,
                )
            else:
                source = bench.run(cp, 768, mode, chunks, labels, 4, False)
                sample = dict(
                    output=outputs(source),
                    seconds=source["sample_seconds"],
                    wall=source["wall_seconds"],
                )
                assert sample["output"] == ref["output"]
            sample.update(variant=variant, mode=mode)
            report["runs"].append(sample)
            tmp = site / "result.tmp"
            tmp.write_text(json.dumps(report))
            tmp.replace(site / "result.json")
            print(variant, mode, sample["seconds"], flush=True)
