"""One captured frame includes observation, model, apply, and final compaction."""

import collections
import time
from .frame_pipeline import FramePipeline, torch, triton
from .step_kernels import (
    compact_local,
    compact_scatter,
    compact_finish,
    frame_prepare,
    frame_commit,
    group_rule_rows,
)


def compact(pool, active_limit=None, completed_budgets=None):
    n = pool.n if active_limit is None else active_limit
    b = 1024
    nb = triton.cdiv(n, b)
    cb = triton.next_power_of_2(nb)
    compact_local[(nb,)](
        pool.alive,
        pool.context_dirty if pool.deck_consumer else pool.alive,
        pool.step_prefix,
        pool.step_totals,
        pool.step_status,
        n,
        b,
        pool.deck_consumer,
        *((pool.live, pool.step_candidates, True) if active_limit is not None else ()),
    )
    compact_scatter[(nb,)](
        pool.alive,
        pool.step_prefix,
        pool.step_totals,
        pool.live,
        pool.logical_ids,
        pool.step_status,
        n,
        pool.budget_cap,
        b,
        cb,
        *((pool.step_candidates, True) if active_limit is not None else ()),
    )
    notify = () if completed_budgets is None else (
        pool.root_done, completed_budgets, pool.m, triton.next_power_of_2(pool.m), completed_budgets.numel() > pool.m)
    compact_finish[(1,)](pool.step_totals, pool.step_status, nb, cb, *notify)


def refresh(pool):
    if not hasattr(pool, "step_status"):
        status_width = 32 + pool.turn_work_counters
        pool.step_status = torch.zeros(status_width, device="cuda", dtype=torch.int64)
        pool.step_prefix = torch.empty(pool.n, device="cuda", dtype=torch.int32)
        pool.step_candidates = torch.empty_like(pool.step_prefix)
        pool.step_totals = torch.empty(
            2 * triton.cdiv(pool.n, 1024), device="cuda", dtype=torch.int32
        )
        pool.live = torch.zeros(pool.n, device="cuda", dtype=torch.int32)
        pool.logical_ids = torch.zeros(pool.n, device="cuda", dtype=torch.int32)
        pool.step_counts = collections.Counter()
        pool.step_last = [0] * status_width
    else:
        assert pool.step_last[1] == 0 and pool.step_last[3] == 0, (
            "refresh during unfinished frame"
        )
    pool.step_status[4].fill_(1)
    compact(pool)
    pool.step_last = list(map(int, pool.step_status.cpu().tolist()))
    pool.active_count = pool.step_last[0]
    return pool.active_count


class StepPipeline(FramePipeline):
    one_completion_handoff = False
    device_tick_limit = 128
    active_limit = None
    interleave_rule_rows = False
    rule_group_width = 256
    loop_library = False
    graph_limits = (32, 256, 2048, 16384)

    def __init__(self, *a, **kw):
        self.step_graph = None
        self.step_graphs = {}
        self.device_loops = {}
        self.loop_library = None
        self._draining = False
        self._drain_key = None
        self.completed_budgets = None
        self.step_closed = False
        self.inference_stream = torch.cuda.Stream()
        super().__init__(*a, **kw)

    def release(self):
        self._drain_key = None
        for timed in getattr(self, "_timed_entity_frames", {}).values():
            timed[1].reset()
        self._timed_entity_frames = {}
        if self.step_graphs:
            torch.cuda.synchronize()
            for loop in self.device_loops.values():
                loop.close()
            self.device_loops.clear()
            for graph in self.step_graphs.values():
                graph.reset()
            self.step_graphs.clear()
            self.step_graph = None
            self.counts["step_evictions"] += 1
        super().release()

    def fingerprint(self):
        p = self.pool
        extra = (
            p.live,
            p.logical_ids,
            p.alive,
            p.step_status,
            p.step_prefix,
            p.step_candidates,
            p.step_totals,
            p.job_roots,
            p.policy_seeds,
            p.temperatures,
            p.stats,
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
        )
        if self.completed_budgets is not None:
            extra += (self.completed_budgets,)
        if p.deck_consumer:
            extra += (
                p.pcg,
                p.selection_prefix,
                p.context_hash,
                p.context_dirty,
                p.context_roots,
                p.root_stop_turn,
            )
        if p.decision_continuation is not None:
            extra += (p.decision_continuation,)
        if p.rule_groups is not None:
            extra += (p.rule_groups, p.grouped_live, p.grouped_meta)
        return super().fingerprint() + (
            tuple(x.data_ptr() for x in extra), self.rule_group_width, self.interleave_rule_rows
        )

    def execute_step(self):
        self.prepare_frame()
        FramePipeline.execute(self, share=self.pool.deck_consumer, row_limit=self.launch_rows)
        self.apply_frame()

    @property
    def launch_rows(self):
        return min(self.F, self.active_limit or self.pool.n)

    def prepare_frame(self):
        p = self.pool
        w = self.buffers
        frame_prepare[(triton.cdiv(self.launch_rows, 256),)](
            p.live,
            p.logical_ids,
            w["live"],
            w["worlds"],
            w["dispatch"],
            p.step_status,
            self.F,
            256,
            p.decision_continuation if p.turn_workers else None,
            p.turn_work_counters,
        )

    def apply_frame(self):
        p, w = self.pool, self.buffers
        args = [
            p.arena,
            w["live"],
            p.job_roots,
            p.scores,
            p.bits,
            p.meta,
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
            w["dispatch"],
            w["summary"],
            p.step_status,
        ]
        kernel = "packed_apply_dynamic"
        if p.rule_groups is not None and (p.action_workers or p.decision_continuation is None):
            select = "packed_select_events" if p.event_workers and p.decision_continuation is not None else "packed_select_dynamic"
            p.launch(select, args, grid=self.launch_rows)
            width = min(self.rule_group_width, max(256, triton.next_power_of_2(self.launch_rows)))
            group_rule_rows[(triton.cdiv(self.launch_rows, width),)](
                p.rule_groups, w["live"], p.meta, p.grouped_live, p.grouped_meta,
                w["dispatch"], w["summary"], p.step_status, width, self.interleave_rule_rows,
            )
            args[1], args[5] = p.grouped_live, p.grouped_meta
            kernel = "packed_apply_selected"
        if p.decision_continuation is not None:
            if p.action_workers:
                p.launch("packed_player_actions", args, grid=self.launch_rows)
                p.launch("packed_turn_actions", args, grid=self.launch_rows)
                kernel = "packed_resume_turns"
            elif p.turn_workers:
                p.launch("packed_route_decisions", args, grid=self.launch_rows)
                p.launch("packed_settle_turns", args, grid=self.launch_rows)
                kernel = "packed_finish_decisions"
            else:
                p.launch("packed_advance_decisions", args, grid=self.launch_rows)
                kernel = "packed_resume_decisions"
        p.launch(kernel, args, grid=self.launch_rows)
        frame_commit[(1,)](w["summary"], w["dispatch"], p.step_status,
                           p.decision_continuation if p.turn_workers else None, p.turn_work_counters)
        compact(p, self.active_limit, self.completed_budgets)

    def replay_step(self):
        self.step_graph.replay()

    def drain(self, after_wave=None):
        """Advance one fixed root batch synchronously, with no intervening weight update."""
        self._draining = True
        self._return_completed = after_wave is not None
        one_handoff = after_wave is not None and self.one_completion_handoff
        delivered = False
        try:
            if after_wave is not None:
                pool = self.pool
                size = pool.m + int(one_handoff)
                if self.completed_budgets is None or self.completed_budgets.numel() != size:
                    self.completed_budgets = pool.budgets.new_zeros(size)
                slots = [handle.slot for handle in pool.ledger.pending.values()]
                ids = torch.as_tensor(slots, dtype=torch.long, device=pool.budgets.device)
                self.completed_budgets[ids] = pool.budgets[ids]
            while self.pool.active_count:
                self.pool.tick()
                if after_wave is not None and (not one_handoff or not self.pool.active_count or
                                               (not delivered and self.completed_budgets[-1].item())):
                    after_wave()
                    delivered = True
        finally:
            if after_wave is not None:
                self.completed_budgets.zero_()
            self._draining = False
            self._return_completed = False
            self._drain_key = None

    @torch.inference_mode()
    def ensure_step_graph(self):
        # A permanent card change can replace the teacher prefix. A capacity
        # retry releases the graph and invalidates its lease in release().
        cacheable = self._draining and not self.pool.dynamic_context_roots
        if not cacheable or self._drain_key is None:
            if self.pool.deck_consumer:
                self.pool.flat.validate()
                self.pool.flat.input_tables.validate()
            key = self.fingerprint()
            if key != self.key:
                self.allocate(key)
            if cacheable:
                self._drain_key = key
        # Between submissions the live set can only shrink. These graphs use
        # identical buffers and rules, with fewer blocks for late, sparse waves.
        n = self.pool.active_count
        self.active_limit = next((cap for cap in self.graph_limits
                                  if n <= cap < self.pool.n), None)
        self.step_graph = self.step_graphs.get(self.active_limit)
        if self.step_graph is None:
            p = self.pool
            p.step_status[2].zero_()
            self.execute_step()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph(keep_graph=True) if self.loop_library else torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(g):
                    self.execute_step()
            except BaseException:
                g.reset()
                raise
            self.step_graph = g
            self.step_graphs[self.active_limit] = g
            self.counts["step_captures"] += 1
            p.step_status[2].fill_(1)

    def grow_failed_frame(self, s):
        a, e, flags, me, ma, nt, nq, nb1, nb2, real = s[16:26]
        assert flags == s[3] and flags > 0 and flags & ~127 == 0
        self.history.append(
            dict(
                kind="step",
                cursor=s[1],
                count=s[26],
                summary=s[16:26],
                capacity=list(self.capacity),
                action_capacity=self.pool.action_cap,
                entity_capacity=self.pool.entity_cap,
            )
        )
        self.counts["step_overflow_retries"] += 1
        p = self.pool
        self.release()
        if flags & 64:
            p.flat.input_tables.grow_upgrades(me)
        if a > p.action_cap:
            p.allocate_actions(triton.next_power_of_2(a))
        if e > p.entity_cap:
            p.allocate_entities(triton.next_power_of_2(e))
        if nt > self.requested_ct:
            self.requested_ct = triton.next_power_of_2(nt)
        if nq > self.requested_cq:
            self.requested_cq = triton.next_power_of_2(nq)
        p.step_status[3].zero_()
        s[3] = 0

    @torch.inference_mode()
    def tick(self, *, deferred=False, steps=1):
        started = time.perf_counter()
        p = self.pool
        assert 1 <= steps <= 8
        if p.deck_consumer:
            self.refresh_contexts()
            p.value_mode.zero_()
        assert p.active_count > 0 and not p.closed and not p._scored and not p._observed
        before = p.step_last.copy()
        s = before.copy()
        assert s[1] == 0 and s[3] == 0 and s[0] == p.active_count
        # Reuse the original transactional graph before returning to the host.
        # Device guards stop at the requested tick, an overflow, or an actual
        # permanent context change; only then is host intervention needed.
        if p.deck_consumer and self.loop_library is None:
            from .device_loop import load_library
            from .run_device import artifact_directory
            self.loop_library = load_library(artifact_directory()) or False
        use_loop = self.loop_library and self._draining and "replay_step" not in self.__dict__
        target_ticks = before[5] + (self.device_tick_limit if use_loop else steps)
        floor = 0
        p.step_status[27].zero_()
        p.step_status[28].fill_(target_ticks)

        def launch():
            nonlocal floor
            self.ensure_step_graph()
            if use_loop:
                from .device_loop import DeviceLoop
                cap = self.active_limit or p.n
                smaller = [size for size in self.graph_limits if size < cap]
                for size, lower in zip([cap, *reversed(smaller)], [*reversed(smaller), 0], strict=True):
                    key = size if size < p.n else None
                    graph = self.step_graphs.get(key)
                    if graph is None:
                        break
                    if key not in self.device_loops:
                        self.device_loops[key] = DeviceLoop(self.loop_library, graph, p.step_status, lower)
                    self.device_loops[key].run()
                    floor = lower
                    self.counts["device_loop_launches"] += 1
                return
            frames = triton.cdiv(s[0] - s[1], self.F)
            assert frames > 0
            # A retry can start partway through this tick; later ticks still need
            # enough frames for every live chain, not just the unfinished suffix.
            frames += triton.cdiv(s[0], self.F) * (target_ticks - s[5] - 1)
            for _ in range(frames):
                self.replay_step()
                self.counts["step_replays"] += 1

        # The side stream may read frozen policy inputs after every earlier producer.
        # Queue this dependency before the independent search graphs start.
        if deferred:
            self.inference_stream.wait_stream(torch.cuda.current_stream())
        launch()
        launched = time.perf_counter()
        if getattr(self, "host_work", None) is not None:
            run, self.host_work = self.host_work, None
            run()
        finished = False

        @torch.inference_mode()
        def finish():
            nonlocal s, finished
            assert not finished, "step result already consumed"
            if deferred:
                torch.cuda.current_stream().wait_stream(self.inference_stream)
            waiting = time.perf_counter()
            for attempt in range(8):
                s = list(map(int, p.step_status.cpu().tolist()))
                p.step_counts["host_reads"] += 1
                if not s[3]:
                    break
                self.grow_failed_frame(s)
                if attempt < 7:
                    launch()
            else:
                raise RuntimeError("Step graph overflow retry budget exhausted")
            ticks = s[5] - before[5]
            assert 1 <= ticks <= target_ticks - before[5] and s[1] == 0 and s[4] == 0
            notified = getattr(self, "_return_completed", False) and s[5] == s[28]
            assert s[5] == target_ticks or notified or s[0] == 0 or s[27] or (use_loop and s[0] <= floor)
            assert before[0] <= s[6] - before[6] <= before[0] * ticks
            delta = [x - y for x, y in zip(s, before)]
            fused = delta[29] + delta[31]
            p.real_neural_rows += delta[7]
            p.neural_rows += delta[7]
            p.skipped_forced_rows += delta[8] + fused
            p.model_calls += delta[9]
            if not hasattr(p, "ragged_counts"):
                p.ragged_counts = collections.Counter()
            p.ragged_counts.update(
                frames=delta[9],
                tokens=delta[10],
                queries=delta[11],
                states=delta[7],
                actions=delta[12],
                attention_blocks=delta[13],
            )
            p.step_counts.update(
                applied=delta[6] + fused,
                nonforced=delta[7],
                forced=delta[8] + fused,
                fused_targets=delta[29],
                fused_end_turns=delta[31],
                frames=delta[14],
                overflow_frames=delta[15],
                ticks=ticks,
            )
            if p.turn_workers and p.decision_continuation is not None:
                p.step_counts.update(turn_worker_rows=delta[32], general_worker_rows=delta[33])
                if p.action_workers:
                    p.step_counts.update(turns_after_player_action=delta[34], consecutive_end_turns=delta[35])
                if p.event_workers:
                    p.step_counts.update(player_to_turn=delta[36], player_to_general=delta[37],
                                         forced_ends_in_cold=delta[38], native_player_to_turn=delta[39])
            p.step_counts["context_pauses"] += int(bool(s[27]) and s[5] < target_ticks)
            p.step_last = s
            p.active_count = s[0]
            p.iterations += ticks
            finished = True
            self.counts["step_seconds"] += time.perf_counter() - started
            self.counts["step_finish_seconds"] += time.perf_counter() - waiting
            if deferred:
                self.counts["deferred_host_interval_seconds"] += waiting - launched

        if deferred:
            self.counts["deferred_ticks"] += 1
            return finish
        return finish()

    def statistics(self):
        s = super().statistics()
        s.update(
            chain_step_version=self.pool.modules.identity["rules"]["chain_step_version"],
            step_graph_cached=int(self.step_graph is not None),
            cached=int(self.graph is not None)
            + int(self.root_graph is not None)
            + int(self.step_graph is not None),
            step_counts=dict(self.pool.step_counts),
        )
        return s
