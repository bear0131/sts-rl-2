"""Feed the original CP568 arena with completed root plans while the host prepares later ones."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack, nullcontext
from copy import deepcopy
import json
from pathlib import Path
from queue import Empty, Queue
import time
from unittest.mock import patch

import numpy as np
import torch


class OrderedFeed:
    """One producer. The consumer takes the currently ready prefix, including a lone item."""

    def __init__(self, executor, generate):
        self.messages = Queue()
        self.ended = False
        self.future = executor.submit(self.produce, generate)

    def produce(self, generate):
        try:
            for value in generate():
                self.messages.put(value)
        finally:
            self.messages.put(None)

    def take(self):
        if self.ended:
            return []
        first = self.messages.get()
        batch = []
        while first is not None:
            batch.append(first)
            try:
                first = self.messages.get_nowait()
            except Empty:
                return batch
        self.ended = True
        self.future.result()
        return batch


def mark(trace, label):
    if trace:
        torch.cuda.nvtx.mark(label)


@contextmanager
def native_first(statistics, trace=False):
    """Warm arenas can execute a root's first rule before its teacher prefix is read."""
    from sts2.search import decision
    from sts2.search.paired_roots import PairedTokenRoots

    parent = PairedTokenRoots.__call__
    build = decision.root_request
    native = torch.cuda.Stream()

    def collect(search, games, obs):
        pool = search.pool
        if pool is None or search.entity_bank is None or pool.pending:
            return parent(search, games, obs)
        prepare = search.prepare_roots
        submit = pool.submit
        refresh = pool.refresh
        batch = {}
        claimed = {}
        params = []
        groups = []
        native_done = None
        produced = leaf_offset = 0
        tag = f"root_feed.{search.steps + 1}"
        times = {}

        def delayed(slots, observations):
            if len(slots) > pool.m:
                raise ValueError("rank is larger than this root arena")
            mark(trace, tag + ".open")
            mark(trace, tag + ".independent")
            native.wait_stream(torch.cuda.current_stream())
            params.append((slots, observations))
            statistics.append({"roots": len(slots), "groups": groups})

        def issue():
            nonlocal native_done
            if not batch:
                return
            first = next(iter(batch))
            size = len(batch)
            begin = time.perf_counter_ns()
            groups.append([size, (begin - times[first]) / 1e6])
            mark(trace, f"{tag}.take.{first}.{size}")
            with torch.cuda.stream(native), patch.object(pool, "refresh", lambda: pool.active_count):
                claimed.update(submit(batch))
                native_done = native.record_event()
            mark(trace, tag + ".issued")
            batch.clear()

        def plan(*args, **kwargs):
            nonlocal produced, leaf_offset
            row = build(*args, **kwargs)
            if not row["eligible"]:
                raise ValueError("invalid native root")
            row.update(leaf_offset=leaf_offset, token_training_stats=True)
            leaf_offset += row["budget"]
            batch[produced] = row
            times[produced] = time.perf_counter_ns()
            mark(trace, f"{tag}.ready.{produced}.{row['budget']}")
            produced += 1
            if native_done is None or native_done.query():
                issue()
            if params:
                # assign() writes root ownership, not the prefix bank's keys, values or lengths.
                # The scoring stream can prepare those while the native stream executes the opening.
                prepare(*params.pop())
                mark(trace, tag + ".prefix")
            return row

        def finish(requests):
            issue()
            if list(claimed) != list(requests) or any(
                pool.bank[h.slot] is not requests[k] for k, h in claimed.items()
            ):
                raise ValueError("native root handle does not own the sampler's immutable plan")
            torch.cuda.current_stream().wait_event(native_done)
            refresh()
            mark(trace, tag + ".closed")
            return claimed

        try:
            with (
                patch.object(search, "prepare_roots", delayed),
                patch.object(pool, "submit", finish),
                patch.object(decision, "root_request", plan),
            ):
                return parent(search, games, obs)
        except BaseException:
            native.synchronize()
            raise

    with patch.object(PairedTokenRoots, "__call__", collect):
        yield


@contextmanager
def install(mode, statistics, *, trace=False):
    from sts2.search import decision
    from sts2.search.paired_roots import ObservationRow, PairedTokenRoots

    original_call = PairedTokenRoots.__call__
    make = decision.root_request
    use_packet = mode in ("packet", "packet_stream")
    native_stream = torch.cuda.Stream() if mode in ("independent", "packet_stream") else None

    def dispatcher(pool):
        if not use_packet:
            return pool.submit
        if not hasattr(pool, "_trial_root_packet"):
            if __package__:
                from .root_packet import RootPacket
            else:
                from root_packet import RootPacket
            pool._trial_root_packet = RootPacket(pool)
        return pool._trial_root_packet.submit

    def collect(search, games, observation):
        with ExitStack() as scope:
            prepare = search.prepare_roots
            pending = {}

            def begin(slots, obs):
                step = search.steps
                timers = {"groups": [], "roots": len(slots)}
                statistics.append(timers)
                cursor = 0
                rows = {}
                step_tag = f"root_feed.{step}"
                mark(trace, f"{step_tag}.open")
                cached = search.pool
                can_start_native = (
                    native_stream is not None
                    and cached is not None
                    and not cached.pending
                    and search.entity_bank is not None
                    and len(slots) <= cached.m
                )
                prior_refresh = cached.refresh if cached is not None else None
                native_future = None
                native_event = None
                if mode not in ("ordinary", "packet"):
                    # Keep a second copy of just the rank RNG. The normal sampler still advances its
                    # authoritative RNG and checks the exact nonce and button order before each use.
                    rng = deepcopy(search.random)
                    boss = obs["combat_is_boss"][slots].any(1)

                    def generate():
                        offset = 0
                        for owner, slot in enumerate(slots):
                            budget = search.cfg.boss_budget if boss[owner] else search.cfg.normal_budget
                            nonce = int(rng.integers(2**63 - 1))
                            legal = np.flatnonzero(obs["combat_legal"][slot])
                            buttons = legal[rng.permutation(len(legal))].tolist()
                            row = make(
                                games[slot].env,
                                ObservationRow(obs, slot),
                                nonce,
                                budget,
                                boss=bool(boss[owner]),
                                button_order=buttons,
                                include_inventory=False,
                            )
                            if not row["eligible"]:
                                raise ValueError("an ineligible root was published")
                            row.update(leaf_offset=offset, token_training_stats=True)
                            offset += budget
                            mark(trace, f"{step_tag}.ready.{owner}.{budget}")
                            yield owner, row, nonce, buttons, time.perf_counter_ns()

                    feed = OrderedFeed(executor, generate)
                    scope.callback(feed.future.result)

                def submit_ready(p, send, batch, handles, saved, allowed_after):
                    started = time.perf_counter_ns()
                    group = {j: row for j, row, _, _, _ in batch}
                    mark(trace, f"{step_tag}.take.{batch[0][0]}.{len(group)}")
                    with patch.object(p, "refresh", lambda: p.active_count):
                        handles.update(send(group))
                    mark(trace, f"{step_tag}.issued")
                    timers["groups"].append([len(group), (started - max(allowed_after, batch[0][4])) / 1e6])
                    for j, row, nonce, buttons, _ in batch:
                        saved[j] = (row, nonce, buttons)

                if can_start_native:
                    native_submit = dispatcher(cached)
                    native_stream.wait_stream(torch.cuda.current_stream())
                    mark(trace, f"{step_tag}.independent")

                    def launch_ready():
                        claimed, saved = {}, {}
                        with (
                            torch.cuda.device(native_stream.device),
                            torch.cuda.stream(native_stream),
                            torch.no_grad(),
                        ):
                            while batch := feed.take():
                                submit_ready(cached, native_submit, batch, claimed, saved, 0)
                            return claimed, saved, native_stream.record_event()

                    native_future = executor.submit(launch_ready)
                    scope.callback(native_future.result)
                prepare(slots, obs)
                pool = search.pool
                if (
                    search.entity_bank is None
                    or (not can_start_native and pool.pending)
                    or len(slots) > pool.m
                ):
                    raise ValueError(
                        "expected one empty entity-policy arena with room for the original rank"
                    )
                mark(trace, f"{step_tag}.prefix")
                prefix_time = time.perf_counter_ns()
                submit = dispatcher(pool)
                refresh = prior_refresh or pool.refresh
                all_handles = {}
                received = {}

                def request(env, view, nonce, budget, **options):
                    nonlocal cursor, native_event, received, all_handles
                    owner = cursor
                    cursor += 1
                    if mode in ("ordinary", "packet"):
                        row = make(env, view, nonce, budget, **options)
                        mark(trace, f"{step_tag}.ready.{owner}.{budget}")
                        return row
                    if native_future is not None and native_event is None:
                        all_handles, received, native_event = native_future.result()
                    if owner not in received:
                        batch = feed.take()
                        if not batch or batch[0][0] != owner:
                            raise ValueError("plan producer ended or reordered a root")
                        submit_ready(pool, submit, batch, all_handles, received, prefix_time)
                    row, expected_nonce, buttons = received.pop(owner)
                    if (
                        env is not games[slots[owner]].env
                        or nonce != expected_nonce
                        or budget != row["budget"]
                        or buttons != options["button_order"]
                        or options["include_inventory"]
                    ):
                        raise ValueError(f"root {owner} disagrees with the authoritative sampler")
                    rows[owner] = row
                    return row

                def finish(requests):
                    if mode in ("ordinary", "packet"):
                        mark(trace, f"{step_tag}.take.0.{len(requests)}")
                        handles = submit(requests)
                        if use_packet:
                            refresh()
                        mark(trace, f"{step_tag}.issued")
                        mark(trace, f"{step_tag}.closed")
                        return handles
                    if received or cursor != len(slots) or list(requests) != list(all_handles):
                        raise ValueError(
                            "a root was skipped, submitted twice, or assigned a different slot"
                        )
                    if any(row is not requests[k] for k, row in rows.items()):
                        raise ValueError("root ownership changed before search")
                    if native_event is not None:
                        torch.cuda.current_stream().wait_event(native_event)
                    refresh()
                    mark(trace, f"{step_tag}.closed")
                    return all_handles

                pending["request"] = request
                scope.enter_context(patch.object(pool, "submit", finish))

            def dispatch(*args, **kw):
                return pending["request"](*args, **kw)

            scope.enter_context(patch.object(decision, "root_request", dispatch))
            scope.enter_context(patch.object(search, "prepare_roots", begin))
            return original_call(search, games, observation)

    with (
        ThreadPoolExecutor(max_workers=2 if native_stream is not None else 1) as executor,
        patch.object(PairedTokenRoots, "__call__", collect),
    ):
        yield


def fields(result):
    return json.loads(
        json.dumps({k: result[k] for k in ("hashes", "ends", "work", "real_actions", "optimizer_updates")})
    )


def main():
    import benchmark_sampling_without_forward as bench
    from sts2.learning import token_rollout

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--horizon", type=int, default=96)
    parser.add_argument("--trace-work", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument(
        "--trace",
        choices=("ordinary", "stream", "native", "independent", "packet", "packet_stream", "exits"),
    )
    parser.add_argument(
        "--candidate",
        choices=("stream", "native", "independent", "packet", "packet_stream", "exits"),
        default="stream",
    )
    args = parser.parse_args()
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert cp["round"] == 568 and len(cp["games"]) == 128
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    chunks, labels = [], []

    def run(mode):
        return bench.run(cp, args.horizon, mode, chunks, labels, 4, False)

    original = run("record")
    reference = fields(original)
    assert len(reference["hashes"]) == 96
    report = dict(
        rank=cp["rank"],
        device=torch.cuda.get_device_name(),
        horizon=args.horizon,
        reference=reference,
        runs=[],
    )

    def save():
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        tmp.replace(args.output)

    save()

    def one(ingress, policy, trace=False):
        timers = []
        marks = []
        pack = token_rollout.pack_step

        def boundary(obs, stored, index, counts):
            if index == 64:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                torch.cuda.nvtx.range_push("sampler_steps_65_80")
                marks.append(time.perf_counter())
            if index == 80:
                torch.cuda.synchronize()
                marks.append(time.perf_counter())
                torch.cuda.nvtx.range_pop()
                torch.cuda.cudart().cudaProfilerStop()
            return pack(obs, stored, index, counts)

        if ingress == "native":
            context = native_first(timers, trace)
        elif ingress == "exits":
            context = install("ordinary", timers, trace=True) if trace else nullcontext()
        else:
            context = (
                install(ingress, timers, trace=trace) if ingress != "ordinary" or trace else nullcontext()
            )
        with ExitStack() as scope:
            scope.enter_context(context)
            exits = []
            if (trace and args.trace_work) or ingress == "exits":
                if __package__:
                    from . import sampler_ready_work
                else:
                    import sampler_ready_work
            if trace and args.trace_work:
                scope.enter_context(sampler_ready_work.installed(bench.Session))
            if ingress == "exits":
                scope.enter_context(sampler_ready_work.value_while_reaping(exits))
            if trace:
                scope.enter_context(patch.object(token_rollout, "pack_step", boundary))
            result = run(policy)
        got = fields(result)
        errors = [k for k in reference if got[k] != reference[k]]
        diff = [k for k in reference["hashes"] if got["hashes"][k] != reference["hashes"][k]]
        report["runs"].append(
            dict(
                ingress=ingress,
                policy=policy,
                seconds=result["sample_seconds"],
                exact=not errors,
                output=got,
                errors=errors,
                changed_fields=diff,
                per_step=timers,
                exit_batches=exits,
                window_s=(marks[1] - marks[0] if trace else None),
            )
        )
        save()
        print(ingress, policy, round(result["sample_seconds"], 4), errors, diff[:4], flush=True)
        if errors:
            raise ValueError(f"trajectory changed: {errors}, {diff[:4]}")

    if args.trace:
        assert args.horizon > 80
        one(args.trace, "replay", True)
    else:
        for repeat in range(args.repeats):
            order = ["ordinary", args.candidate]
            if (repeat + cp["rank"]) % 2:
                order.reverse()
            for mode in order:
                one(mode, "replay")
        for mode in order[::-1]:
            one(mode, "normal")


if __name__ == "__main__":
    main()
