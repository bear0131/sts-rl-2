"""Advance ready successors in the original CP568 pool while other actions are still running."""

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
from weakref import WeakKeyDictionary

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import globaltimer

from sts2.search.device_buffers import ScoringPool
from sts2.search.frame_pipeline import FramePipeline
from sts2.search.run_device import check, lib, ptr
from sts2.search.step_kernels import frame_commit, group_rule_rows
from sts2.search.step_pipeline import StepPipeline, compact


@triton.jit
def enable_pair(C, DISPATCH, SUMMARY, ENABLED, LIMIT: tl.constexpr = 0, ALLOWED=None):
    n = tl.load(DISPATCH)
    ok = (
        (n > 0)
        & (tl.load(C + 2) != 0)
        & (tl.load(C + 3) == 0)
        & (tl.load(SUMMARY + 2) == 0)
        & (tl.load(C + 1) + n == tl.load(C))
        & (tl.load(C + 5) + 1 < tl.load(C + 28))
    )
    if LIMIT:
        ok &= tl.load(C) <= LIMIT
    if ALLOWED is not None:
        ok &= tl.load(ALLOWED) != 0
    tl.store(ENABLED, ok.to(tl.int32))


@triton.jit
def sample_readiness(FINISHED, DISPATCH, ENABLED, AUDIT, PERCENT: tl.constexpr, WAIT: tl.constexpr):
    if tl.load(ENABLED):
        n = tl.load(DISPATCH)
        target = tl.cdiv(n * PERCENT, 100)
        observed = tl.atomic_add(FINISHED, 0, sem="acquire", scope="gpu")
        if WAIT:
            start = globaltimer()
            while (observed < target) & (globaltimer() - start < 2_000_000):
                observed = tl.atomic_add(FINISHED, 0, sem="acquire", scope="gpu")
            tl.atomic_add(AUDIT + 2, (observed < target).to(tl.int64))
        tl.atomic_add(AUDIT, 1)
        tl.atomic_add(AUDIT + 1, (observed < n).to(tl.int64))
        tl.atomic_add(AUDIT + 3, n.to(tl.int64))
        tl.atomic_add(AUDIT + 4, observed.to(tl.int64))


@triton.jit
def unfinished_before_stage(FINISHED, FIRST_COUNT, DISPATCH, SUMMARY, AUDIT, STAGE: tl.constexpr):
    # On the scoring stream, after feature production. Only count real multi-choice rows.
    if (tl.load(DISPATCH) > 0) & (tl.load(SUMMARY + 2) == 0) & (tl.load(SUMMARY + 9) > 0):
        observed = tl.atomic_add(FINISHED, 0, sem="acquire", scope="gpu")
        tl.atomic_add(AUDIT + STAGE, (observed < tl.load(FIRST_COUNT)).to(tl.int64))


@triton.jit
def mark_rows(
    SOURCE,
    COUNT,
    READY,
    CLAIMED,
    PREFIX,
    TOTALS,
    ENABLED,
    EARLY_SUMMARY,
    C,
    EARLY: tl.constexpr,
    B: tl.constexpr,
):
    block = tl.program_id(0)
    i = block * B + tl.arange(0, B)
    n = tl.load(COUNT)
    valid = (i < n) & (tl.load(ENABLED) != 0)
    job = tl.load(SOURCE + i, valid, 0)
    if EARLY:
        settled = tl.atomic_add(READY + job, 0, valid, sem="acquire", scope="gpu")
        take = valid & (settled == 1)
    else:
        allowed = (
            (tl.load(C + 2) != 0)
            & (tl.load(C + 3) == 0)
            & (tl.load(C + 27) == 0)
            & (tl.load(C + 5) < tl.load(C + 28))
        )
        claimed = tl.load(CLAIMED + job, valid, 0)
        take = valid & allowed & ((claimed == 0) | (tl.load(EARLY_SUMMARY + 2) != 0))
    within = tl.cumsum(take.to(tl.int32), 0)
    tl.store(PREFIX + i, tl.where(take, within - 1, -1))
    tl.store(TOTALS + block, tl.sum(take.to(tl.int32), 0))


@triton.jit
def gather_rows(
    SOURCE,
    COUNT,
    PREFIX,
    TOTALS,
    LIVE,
    WORLDS,
    DISPATCH,
    CLAIMED,
    AUDIT,
    N: tl.constexpr,
    CAP: tl.constexpr,
    BUDGET: tl.constexpr,
    EARLY: tl.constexpr,
    B: tl.constexpr,
    CB: tl.constexpr,
):
    block = tl.program_id(0)
    i = block * B + tl.arange(0, B)
    nb = tl.cdiv(N, B)
    q = tl.arange(0, CB)
    counts = tl.load(TOTALS + q, q < nb, 0)
    offset = tl.sum(tl.where(q < block, counts, 0), 0)
    within = tl.load(PREFIX + i)
    dst = within + offset
    keep = (i < tl.load(COUNT)) & (within >= 0) & (dst < CAP)
    job = tl.load(SOURCE + i, keep, 0)
    tl.store(LIVE + dst, job, keep)
    tl.store(WORLDS + dst, job // BUDGET, keep)
    if EARLY:
        tl.store(CLAIMED + job, 1, keep)
    if block == 0:
        n = tl.minimum(tl.sum(counts, 0), CAP)
        tl.store(DISPATCH, n)
        if EARLY:
            tl.atomic_add(AUDIT + 5, n.to(tl.int64))
        else:
            tl.atomic_add(AUDIT + 6, n.to(tl.int64))


@triton.jit
def cancel_failed_preview(COUNT, SUMMARY):
    if tl.load(SUMMARY + 2) != 0:
        tl.store(COUNT, 0)


@triton.jit
def split_ticket(
    LIVE, META, COUNT, HEAD, TAIL, TAIL_META, TAIL_COUNT, PERCENT: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    n = tl.load(COUNT)
    cut = tl.cdiv(n * PERCENT, 100)
    keep = i < n - cut
    tl.store(TAIL + i, tl.load(LIVE + cut + i, keep, 0), keep)
    for k in tl.static_range(4):
        tl.store(TAIL_META + 4 * i + k, tl.load(META + 4 * (cut + i) + k, keep, 0), keep)
    if tl.program_id(0) == 0:
        tl.store(HEAD, cut)
        tl.store(TAIL_COUNT, n - cut)


@triton.jit
def publish_finished_tile(LIVE, COUNT, ALIVE, READY, FINISHED, SUMMARY, C, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    valid = (
        (i < tl.load(COUNT)) & (tl.load(SUMMARY + 2) == 0) & (tl.load(C + 2) != 0) & (tl.load(C + 3) == 0)
    )
    job = tl.load(LIVE + i, valid, 0)
    state = tl.where(tl.load(ALIVE + job, valid, 0) != 0, 1, 2)
    tl.atomic_xchg(READY + job, state, valid, sem="release", scope="gpu")
    tl.atomic_add(FINISHED, tl.sum(valid.to(tl.int32), 0), sem="release", scope="gpu")


@triton.jit
def restore_retry_order(LIVE, WORLDS, EARLY, N1, LATE, N2, SUMMARY, BUDGET: tl.constexpr, B: tl.constexpr):
    # The original retry starts at the committed cursor. Put the unpaid rows in its suffix.
    if (tl.load(SUMMARY + 2) != 0) & (tl.load(N1) > 0):
        i = tl.program_id(0) * B + tl.arange(0, B)
        a, b = tl.load(N1), tl.load(N2)
        ok = i < a + b
        job = tl.where(i < a, tl.load(EARLY + i, i < a, 0), tl.load(LATE + i - a, (i >= a) & ok, 0))
        tl.store(LIVE + i, job, ok)
        tl.store(WORLDS + i, job // BUDGET, ok)


class Publisher:
    launch = ScoringPool.launch

    def __init__(self, binary):
        self.handle, fn = ptr(), ptr()
        check(
            lib.cuModuleLoad(ctypes.byref(self.handle), str(binary.resolve()).encode()), "load ready rules"
        )
        check(
            lib.cuModuleGetFunction(ctypes.byref(fn), self.handle, b"packed_apply_publish"), "ready symbol"
        )
        self.funcs = {"packed_apply_publish": fn}
        self.resources = {}
        for name, key in (("registers", 4), ("local_bytes", 3)):
            value = ctypes.c_int()
            check(lib.cuFuncGetAttribute(ctypes.byref(value), key, fn), name)
            self.resources[name] = value.value

    def apply(self, p, args, ready, finished, grid):
        deck = [
            p.pcg,
            p.selection_prefix,
            p.context_hash,
            p.context_dirty,
            p.context_roots,
            p.root_stop_turn,
        ]
        self.launch(
            "packed_apply_publish", args + deck + [ready, finished], grid=grid, threads=p.rule_apply_threads
        )

    def close(self):
        torch.cuda.synchronize()
        check(lib.cuModuleUnload(self.handle), "close ready rules")


def args_for(p, live, meta, count, summary):
    return [
        p.arena,
        live,
        p.job_roots,
        p.scores,
        p.bits,
        meta,
        p.policy_seeds,
        p.temperatures,
        p.stats,
        p.alive,
        p.outcomes,
        p.values,
        p.chosen,
        p.draws,
        p.root_boss,
        p.root_maximum,
        p.root_limits,
        p.job_generation,
        p.root_generation,
        p.root_done,
        count,
        summary,
        p.step_status,
    ]


class Ticket:
    def __init__(self, frame):
        p, w = frame.pool, frame.buffers
        self.live = torch.empty_like(p.grouped_live)
        self.meta = torch.empty_like(p.grouped_meta)
        self.count = torch.empty_like(w["dispatch"])
        self.summary = torch.empty_like(w["summary"])

    def args(self, p):
        return args_for(p, self.live, self.meta, self.count, self.summary)


class ReadyPair:
    def __init__(self, frame, module, mode):
        self.frame, self.module, self.mode = frame, module, mode
        self.p = frame.pool
        self.ready = torch.zeros_like(self.p.alive)
        self.claimed = torch.empty_like(self.ready)
        self.finished = self.ready.new_zeros(1)
        self.enabled = self.ready.new_empty(1)
        self.allowed = self.ready.new_ones(1)
        self.counts = torch.zeros(9, dtype=torch.int64, device=self.ready.device)
        self.rule_stream = torch.cuda.Stream()
        self.graphs = WeakKeyDictionary()
        self.tickets = None

    def release_graphs(self):
        self.graphs.clear()

    def record_scores(self, rows, early=False):
        f = self.frame
        if not early:
            return FramePipeline.execute(f, share=f.pool.deck_consumer, row_limit=rows)
        execute = f.model.execute
        w = f.buffers

        def measured(*args, **kwargs):
            inputs = (self.finished, self.tickets[0].count, w["dispatch"], w["summary"], self.counts)
            unfinished_before_stage[(1,)](*inputs, 7, num_warps=1)
            execute(*args, **kwargs)
            unfinished_before_stage[(1,)](*inputs, 8, num_warps=1)

        with patch.object(f.model, "execute", measured):
            FramePipeline.execute(f, share=f.pool.deck_consumer, row_limit=rows)

    def select(self, ticket, rows):
        f, p = self.frame, self.p
        w = f.buffers
        p.launch(
            "packed_select_dynamic", args_for(p, w["live"], p.meta, w["dispatch"], w["summary"]), grid=rows
        )
        # CP568's original kernel groups exactly 256 rows. Later releases expose the width.
        width = min(getattr(f, "rule_group_width", 256), max(256, triton.next_power_of_2(rows)))
        layout = (True,) if getattr(f, "interleave_rule_rows", False) else ()
        group_rule_rows[(triton.cdiv(rows, width),)](
            p.rule_groups,
            w["live"],
            p.meta,
            ticket.live,
            ticket.meta,
            w["dispatch"],
            w["summary"],
            p.step_status,
            width,
            *layout,
        )
        ticket.count.copy_(w["dispatch"])
        ticket.summary.copy_(w["summary"])

    def gather(self, source, count, early, upper, cap):
        p, f = self.p, self.frame
        w = f.buffers
        blocks = triton.cdiv(upper, 256)
        mark_rows[(blocks,)](
            source,
            count,
            self.ready,
            self.claimed,
            self.prefix,
            self.totals,
            self.enabled,
            self.tickets[1].summary,
            p.step_status,
            early,
            256,
        )
        gather_rows[(blocks,)](
            source,
            count,
            self.prefix,
            self.totals,
            w["live"],
            w["worlds"],
            w["dispatch"],
            self.claimed,
            self.counts,
            upper,
            cap,
            p.budget_cap,
            early,
            256,
            triton.next_power_of_2(blocks),
        )

    def execute(self):
        f, p = self.frame, self.p
        first, early, late = self.tickets
        rows = f.launch_rows
        pct = int(
            self.mode.removeprefix("tile").removeprefix("now").removeprefix("early").removeprefix("barrier")
        )
        cap = min(rows, max(256, triton.next_power_of_2(triton.cdiv(rows * pct, 100))))
        f.prepare_frame()
        self.record_scores(rows)
        self.select(first, rows)
        self.ready.zero_()
        self.claimed.zero_()
        self.finished.zero_()
        enable_pair[(1,)](p.step_status, first.count, first.summary, self.enabled, rows, self.allowed)
        submit = torch.cuda.current_stream()
        self.rule_stream.wait_stream(submit)
        with torch.cuda.stream(self.rule_stream):
            if self.mode.startswith("tile"):
                t = self.tile_tail
                split_ticket[(triton.cdiv(rows, 256),)](
                    first.live, first.meta, first.count, self.tile_head, t.live, t.meta, t.count, pct, 256
                )
                for live, meta, count, limit in (
                    (first.live, first.meta, self.tile_head, cap),
                    (t.live, t.meta, t.count, rows),
                ):
                    p.launch(
                        "packed_apply_selected", args_for(p, live, meta, count, first.summary), grid=limit
                    )
                    publish_finished_tile[(triton.cdiv(limit, 256),)](
                        live, count, p.alive, self.ready, self.finished, first.summary, p.step_status, 256
                    )
                    if live is first.live:
                        self.tile_event.record()
            else:
                self.module.apply(p, first.args(p), self.ready, self.finished, rows)
            frame_commit[(1,)](first.summary, first.count, p.step_status)
            compact(p, f.active_limit)
        if "barrier" in self.mode:
            submit.wait_stream(self.rule_stream)
        elif self.mode.startswith("tile"):
            submit.wait_event(self.tile_event)
        sample_readiness[(1,)](
            self.finished,
            first.count,
            self.enabled,
            self.counts,
            pct,
            self.mode.startswith("early"),
            num_warps=1,
        )
        self.gather(first.live, first.count, True, rows, cap)
        self.record_scores(cap, early=True)
        self.select(early, cap)
        cancel_failed_preview[(1,)](early.count, early.summary)
        submit.wait_stream(self.rule_stream)
        self.rule_stream.wait_stream(submit)
        with torch.cuda.stream(self.rule_stream):
            p.launch("packed_apply_selected", early.args(p), grid=cap)
        self.gather(p.live, p.step_status, False, rows, rows)
        self.record_scores(rows)
        self.select(late, rows)
        p.launch("packed_apply_selected", late.args(p), grid=rows)
        submit.wait_stream(self.rule_stream)
        restore_retry_order[(triton.cdiv(rows, 256),)](
            p.live,
            p.logical_ids,
            early.live,
            early.count,
            f.buffers["live"],
            late.count,
            late.summary,
            p.budget_cap,
            256,
        )
        frame_commit[(1,)](early.summary, early.count, p.step_status)
        frame_commit[(1,)](late.summary, late.count, p.step_status)
        compact(p, f.active_limit)

    def allocate_tickets(self):
        f = self.frame
        if self.tickets is not None:
            return
        self.tickets = [Ticket(f) for _ in range(3)]
        if self.mode.startswith("tile"):
            self.tile_tail = Ticket(f)
            self.tile_head = self.ready.new_empty(1)
            self.tile_event = torch.cuda.Event()
        n = triton.cdiv(f.F, 256) * 256
        self.prefix = self.ready.new_empty(n)
        self.totals = self.ready.new_empty(n // 256)

    @torch.inference_mode()
    def replay(self):
        f = self.frame
        original = f.step_graph
        graph = self.graphs.get(original)
        if graph is None:
            self.allocate_tickets()
            graph = torch.cuda.CUDAGraph()
            # Compile the branching kernels before capture, with real state transitions gated off.
            f.pool.step_status[2].zero_()
            self.execute()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                self.execute()
            f.pool.step_status[2].fill_(1)
            self.graphs[original] = graph
        graph.replay()


@contextmanager
def installed(mode, module, threshold, results):
    frames = {}
    original = StepPipeline.tick
    original_body = StepPipeline.execute_step
    use_device_loop = mode.startswith("loop")

    def paired(frame):
        if frame not in frames:
            frames[frame] = ReadyPair(frame, module, mode.removeprefix("loop"))
        return frames[frame]

    def loop_body(frame):
        p = frame.pool
        if (
            frame.launch_rows < threshold
            or not frame.loop_library
            or p.rule_groups is None
            or getattr(p, "decision_continuation", None) is not None
            or not p.deck_consumer
        ):
            return original_body(frame)
        pair = paired(frame)
        pair.allocate_tickets()
        pair.execute()

    def tick(frame, *, deferred=False, steps=1):
        p = frame.pool
        if use_device_loop:
            pair = paired(frame)
            pair.allowed.fill_(int(not p.dynamic_context_roots))
            return original(frame, deferred=deferred, steps=steps)
        if not (
            threshold <= p.active_count <= frame.F
            and p.rule_groups is not None
            and not p.dynamic_context_roots
            and getattr(p, "decision_continuation", None) is None
            and p.deck_consumer
        ):
            return original(frame, deferred=deferred, steps=steps)
        pair = paired(frame)
        if mode == "publish":
            native = p.launch

            def publish(name, args, *a, **kw):
                if name == "packed_apply_selected":
                    return module.apply(p, args, pair.ready, pair.finished, kw["grid"])
                return native(name, args, *a, **kw)

            with patch.object(p, "launch", publish):
                return original(frame, deferred=deferred, steps=steps)
        credit = 0
        ensure = frame.ensure_step_graph

        def prepare():
            nonlocal credit
            credit = 0
            ensure()

        def replay():
            nonlocal credit
            if credit == 0:
                pair.replay()
            credit = 1 - credit

        with patch.object(frame, "ensure_step_graph", prepare), patch.object(frame, "replay_step", replay):
            return original(frame, deferred=deferred, steps=steps)

    try:
        with (
            patch.object(StepPipeline, "tick", tick),
            patch.object(StepPipeline, "execute_step", loop_body if use_device_loop else original_body),
        ):
            yield
    finally:
        for frame, pair in frames.items():
            results.append(
                dict(
                    counts=pair.counts.cpu().tolist(),
                    published=int(pair.finished.item()),
                    arena="original",
                    device_loop_launches=int(frame.counts["device_loop_launches"]),
                )
            )
            pair.release_graphs()


def fields(record):
    return json.loads(
        json.dumps({k: record[k] for k in ("hashes", "ends", "work", "real_actions", "optimizer_updates")})
    )


def main():
    import benchmark_sampling_without_forward as bench

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--threshold", type=int, default=8192)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=(
            "ordinary",
            "publish",
            "now25",
            "now50",
            "early25",
            "early50",
            "early75",
            "barrier25",
            "barrier50",
            "barrier75",
            "tile25",
            "tile50",
            "tilebarrier25",
            "tilebarrier50",
            "loopnow50",
            "loopbarrier50",
            "looptile50",
            "looptilebarrier50",
        ),
        default=["ordinary", "now50"],
    )
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert state["round"] == 568 and len(state["games"]) == 128
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.init()
    # Ensure a current primary context before using the CUDA driver directly.
    torch.empty(1, device="cuda")
    tiled = str(args.binary) == "-"
    if tiled and any(m != "ordinary" and not m.removeprefix("loop").startswith("tile") for m in args.modes):
        raise ValueError("the installed rule module supports the tile-event comparison only")
    module = None if tiled else Publisher(args.binary)

    def run():
        return bench.run(state, args.horizon, "normal", [], [], 4, False)

    baseline = run()
    reference = fields(baseline)
    assert len(reference["hashes"]) == 96
    report = dict(
        rank=state["rank"],
        device=torch.cuda.get_device_name(),
        horizon=args.horizon,
        threshold=args.threshold,
        binary_sha256=None if tiled else hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        resources={"rules": "installed module"} if tiled else module.resources,
        reference=reference,
        cold_seconds=baseline["sample_seconds"],
        count_fields=[
            "eligible_pairs",
            "incomplete_at_gate",
            "gate_timeouts",
            "first_rows",
            "settled_at_gate",
            "early_rows",
            "late_rows",
            "incomplete_at_student_start",
            "incomplete_at_student_end",
        ],
        runs=[],
    )

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        tmp.replace(args.output)

    save()
    try:
        for rep in range(args.repeats):
            modes = args.modes if (rep + state["rank"]) % 2 == 0 else list(reversed(args.modes))
            for mode in modes:
                stats = []
                if mode == "ordinary":
                    record = run()
                else:
                    with installed(mode, module, args.threshold, stats):
                        record = run()
                output = fields(record)
                errors = [k for k in reference if output[k] != reference[k]]
                diff = [k for k in reference["hashes"] if output["hashes"][k] != reference["hashes"][k]]
                report["runs"].append(
                    dict(
                        mode=mode,
                        repetition=rep,
                        seconds=record["sample_seconds"],
                        exact=not errors,
                        errors=errors,
                        fields=diff,
                        output=output,
                        stats=stats,
                    )
                )
                save()
                print(rep, mode, round(record["sample_seconds"], 4), errors, diff[:6], stats, flush=True)
    finally:
        if module is not None:
            module.close()


if __name__ == "__main__":
    main()
