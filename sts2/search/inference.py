"""Bounded CUDA graph cache for deterministic combat leaf inference.

Graphs retain model parameter addresses, not a weight snapshot. AMP weight casts
are captured with caching disabled so optimizer updates remain visible. Call
clear() after replacing parameters or changing model structure. This backend is
owned by the runtime, excluded from checkpoints, and never used for backward.
"""

from collections import OrderedDict
from contextlib import contextmanager
import json
import time
from pathlib import Path

import numpy as np
import torch

from .precision import bf16_autocast, fp16_autocast


@contextmanager
def capture_policy_graph(graph, **kwargs):
    """Keep cuBLAS scratch in this graph's pool across captures and evictions on the same stream."""
    torch._C._cuda_clearCublasWorkspaces()
    try:
        with torch.cuda.graph(graph, **kwargs):
            yield
    finally:
        torch._C._cuda_clearCublasWorkspaces()


class ObservationBuffers:
    """Contiguous fields sharing one pinned host/device allocation per dtype."""

    @torch.inference_mode(False)
    def __init__(self, observations, capacity, device):
        self.capacity = capacity
        self.device = torch.device(device)
        self.buffers, self.tensors, self.host_views = [], {}, {}
        self.pending_copy = None
        groups = {}
        for key, value in observations.items():
            groups.setdefault(value.dtype, []).append((key, value.shape[1:]))
        for dtype, fields in groups.items():
            size = sum(capacity * int(np.prod(tail)) for _, tail in fields)
            torch_dtype = torch.from_numpy(np.empty(0, dtype=dtype)).dtype
            host = torch.empty(size, dtype=torch_dtype, pin_memory=True)
            target = torch.empty_like(host, device=device)
            array = host.numpy()
            offset, layout = 0, []
            for key, tail in fields:
                shape = (capacity, *tail)
                end = offset + int(np.prod(shape))
                self.tensors[key] = target[offset:end].view(shape)
                view = array[offset:end].reshape(shape)
                self.host_views[key] = view
                layout.append((key, view))
                offset = end
            self.buffers.append((host, target, layout))

    def upload(self, observations, slots=None):
        """Publish on the consuming stream. The device views last until the next upload."""
        if self.pending_copy is not None:
            self.pending_copy.synchronize()
        else:
            self.pending_copy = torch.cuda.Event()
        rows = len(next(iter(observations.values()))) if slots is None else len(slots)
        for key, value in observations.items():
            dest = self.host_views[key][:rows]
            if slots is None:
                np.copyto(dest, value, casting='no')
            else:
                # The caller supplies indices from flatnonzero of the same batch.
                np.take(value, slots, axis=0, out=dest, mode='clip')
        for host, target, _ in self.buffers:
            target.copy_(host, non_blocking=True)
        self.pending_copy.record(torch.cuda.current_stream(self.device))
        if rows == self.capacity:
            return self.tensors
        return {k: v[:rows] for k, v in self.tensors.items()}

    def update_fields(self, observations, order):
        """Replace just the search results after the other inputs were published."""
        self.pending_copy.synchronize()
        for key, value in observations.items():
            dest = self.host_views[key][:len(order)]
            np.take(value, order, axis=0, out=dest, mode="clip")
            self.tensors[key][:len(order)].copy_(torch.from_numpy(dest), non_blocking=True)
        self.pending_copy.record(torch.cuda.current_stream(self.device))


class CombatLeafGraphs:
    def __init__(
        self,
        core,
        device,
        *,
        amp="off",
        capacity=32,
        failure_path=None,
        profile_interval=0,
        batch_multiple=0,
        compile_forward=True,
        blocking_wait=False,
        device_outputs=False,
    ):
        if torch.device(device).type != "cuda":
            raise ValueError("combat CUDA graphs require a CUDA device")
        if capacity < 1 or amp not in ("off", "bf16", "fp16"):
            raise ValueError("invalid graph capacity or AMP mode")
        if amp == "fp16" and not (
            getattr(core, "autoregressive_actions", False)
            and getattr(core, "graph_actor_critic", None) is not None
        ):
            raise ValueError("FP16 leaf graphs require an autoregressive entity core")
        if device_outputs and (
            amp != "off"
            or getattr(core, "joint_actions", False)
            or getattr(core, "autoregressive_actions", False)
        ):
            raise ValueError(
                "device outputs require a non-joint FP32 core with independent graph pools"
            )
        self.core, self.device, self.amp, self.capacity = core, device, amp, capacity
        self.device_outputs = bool(device_outputs)
        # The callable belongs to this runtime, never the saved policy. Dynamic
        # batch/relic dimensions avoid compiling one program per graph shape.
        # Fusion changes floating point rounding, not model/search geometry.
        leaf = getattr(core, "graph_actor_critic", None)
        self.compile_forward = bool(compile_forward)
        self.blocking_wait = bool(blocking_wait)
        # FP32 uses PyTorch's fused encoder fast path, which cannot currently
        # be traced with symbolic shapes. Keep that supported backend eager.
        self.graph_forward = (
            leaf
            if amp in ("bf16", "fp16")
            and leaf is not None
            and getattr(core, "autoregressive_actions", False)
            else None
        )
        self.scratch_only = self.graph_forward is not None or getattr(
            core, "inference_scratch_only", False
        )
        compile_options = (
            {"mode": "max-autotune-no-cudagraphs"} if amp == "fp16" else {}
        )
        self.compiled_forward = None
        if self.compile_forward and self.graph_forward is not None:
            forward = self.graph_forward

            def positive_width_forward(observations, width, card_table):
                # The public boundary already normalizes empty relic sets.
                # Refine the symbolic width too: otherwise a cold 1 -> 8
                # transition can leave an unsupported SymMax in Inductor.
                torch._check(width >= 1)
                return forward(observations, width, card_table)

            self.compiled_forward = torch.compile(
                positive_width_forward, fullgraph=True, dynamic=True, **compile_options
            )
        # Pure entity forwards have no inter-graph device state: inputs and
        # the card table live outside capture, and outputs are copied to host
        # inside capture. All graph-pool allocations can therefore be scratch.
        # Other cores retain independent pools and their device output storage.
        # Allocate lazily, like the graph itself, so configuration inspection
        # does not initialize CUDA before the first actual inference.
        self._scratch_pool = self._scratch_stream = None
        self.entries = OrderedDict()
        self._pending = None
        self.hits = self.captures = 0
        self.failure_path = failure_path
        self.profile_interval = int(profile_interval)
        if self.profile_interval < 0:
            raise ValueError("profile interval must be nonnegative")
        self.evictions = self.profile_samples = 0
        self.capture_seconds = self.copy_seconds = self.output_seconds = 0.0
        self.h2d_ms = self.replay_ms = self.d2h_ms = 0.0
        self.batch_counts = {}
        self.subset_eager_rows = 0
        self.batch_multiple = int(batch_multiple)
        if self.batch_multiple < 0:
            raise ValueError("batch multiple must be nonnegative")

    def statistics(self):
        return dict(
            captures=self.captures,
            hits=self.hits,
            evictions=self.evictions,
            cached_graphs=len(self.entries),
            capture_seconds=self.capture_seconds,
            copy_seconds=self.copy_seconds,
            output_seconds=self.output_seconds,
            profile_samples=self.profile_samples,
            h2d_ms=self.h2d_ms,
            replay_ms=self.replay_ms,
            d2h_ms=self.d2h_ms,
            batch_counts=dict(self.batch_counts),
            subset_eager_rows=self.subset_eager_rows,
            timing_scope="captured-device-events",
        )

    def _autocast(self):
        if self.amp == "fp16":
            return fp16_autocast(cache_enabled=False)
        return bf16_autocast(enabled=self.amp == "bf16", cache_enabled=False)

    def clear(self):
        if self._pending is not None:
            self._pending()
        self.entries.clear()
        self._scratch_pool = None

    def forward_native_deferred(self, batch, rows=None):
        """Launch one independent batch; caller must finish before advancing."""
        finish = self.forward_native(batch, rows, deferred=True)

        def finish_native():
            try:
                return finish()
            except RuntimeError:
                if self.failure_path is not None:
                    self._save_failure(
                        batch.observations(rows), batch.relic_width(rows)
                    )
                raise

        return finish_native

    def forward_native(self, batch, rows=None, *, deferred=False):
        # Joint subset evaluation inspects actual legal rows before splitting;
        # it retains the ordinary materialized observation path.
        if getattr(self.core, "joint_actions", False) and not getattr(
            self.core, "autoregressive_actions", False
        ):
            result = self(batch.observations(rows), batch.relic_width(rows))
            return (lambda: result) if deferred else result
        return self(
            batch.observation_layout(rows),
            batch.relic_width(rows),
            writer=lambda destination: batch.write_observations(destination, rows),
            failure_observations=lambda: batch.observations(rows),
            deferred=deferred,
        )

    def __call__(
        self,
        observations,
        width,
        *,
        writer=None,
        failure_observations=None,
        deferred=False,
    ):
        if self._pending is not None:
            raise RuntimeError(
                "finish pending leaf inference before another submission"
            )
        # Entity encoders keep one masked slot for zero active relics, also
        # when FP32 stays eager. Other cores retain their original width API.
        if getattr(self.core, "autoregressive_actions", False) and callable(
            getattr(self.core, "graph_actor_critic", None)
        ):
            # None is the entity encoder's full observed-width spelling.
            width = max(
                1, int(observations["relics"].shape[1] if width is None else width)
            )
        try:
            if self.core.training:
                raise RuntimeError("leaf graphs require eval mode")
            prepare = getattr(self.core, "prepare_inference_cache", None)
            if prepare is not None:
                # A replay skips Python forward, so refresh weight-dependent
                # constants before replay as well as before the first capture.
                with torch.inference_mode(), self._autocast():
                    prepare()
            if getattr(self.core, "joint_actions", False) and not getattr(
                self.core, "autoregressive_actions", False
            ):
                from sts2.game import native_actions as C

                multi = np.asarray(observations["combat_legal"])[
                    :, C.JOINT_MULTI - C.JOINT_END :
                ].any(axis=1)
                if multi.any():
                    indices = np.flatnonzero(multi)
                    tensors = {
                        key: torch.as_tensor(value[indices], device=self.device)
                        for key, value in observations.items()
                    }
                    with torch.inference_mode(), self._autocast():
                        logits, values = self.core.combat_actor_critic(
                            tensors, active_relic_width=width
                        )
                    result_logits = np.empty(
                        (len(multi), logits.shape[1]), dtype=np.float32
                    )
                    result_values = np.empty(len(multi), dtype=np.float32)
                    result_logits[indices] = logits.float().cpu().numpy()
                    result_values[indices] = values.float().reshape(-1).cpu().numpy()
                    self.subset_eager_rows += len(indices)
                    normal = np.flatnonzero(~multi)
                    if len(normal):
                        normal_result = self._forward(
                            {key: value[normal] for key, value in observations.items()},
                            width,
                        )
                        result_logits[normal], result_values[normal] = normal_result
                    return result_logits, result_values
            return self._forward(observations, width, writer=writer, deferred=deferred)
        except RuntimeError:
            # CUDA errors can poison the context: save only CPU inputs here.
            if self.failure_path is not None:
                self._save_failure(
                    failure_observations() if failure_observations else observations,
                    width,
                )
            raise

    def _save_failure(self, observations, width):
        if self.failure_path is not None:
            target = Path(self.failure_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez(target, **observations)
            target.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        width=width,
                        amp=self.amp,
                        captures=self.captures,
                        hits=self.hits,
                        signatures=[repr(s) for s in self.entries],
                    )
                ),
                encoding="utf-8",
            )

    def _forward(self, observations, width, *, writer=None, deferred=False):
        if self.core.training:
            raise RuntimeError("leaf graphs require eval mode")
        batch = len(next(iter(observations.values())))
        if batch < 1 or any(len(v) != batch for v in observations.values()):
            raise ValueError("leaf observations require equal nonempty batches")
        padded = (
            (batch + self.batch_multiple - 1)
            // self.batch_multiple
            * self.batch_multiple
            if self.batch_multiple
            else batch
        )
        signature = (
            width,
            tuple(
                (k, (padded, *v.shape[1:]), v.dtype.str)
                for k, v in observations.items()
            ),
        )
        if signature not in self.entries:
            if len(self.entries) >= self.capacity:
                self.entries.popitem(last=False)
                self.evictions += 1
                if not self.entries:
                    self._scratch_pool = None
            started = time.perf_counter()
            self.entries[signature] = self._capture(
                observations, width, padded, writer=writer
            )
            self.capture_seconds += time.perf_counter() - started
            self.captures += 1
        else:
            self.hits += 1
        self.entries.move_to_end(signature)
        entry = self.entries[signature]
        self.batch_counts[batch] = self.batch_counts.get(batch, 0) + 1
        started = time.perf_counter()
        self._copy(entry, observations, writer=writer)
        self.copy_seconds += time.perf_counter() - started
        entry["graph"].replay()
        result = None

        def finish():
            nonlocal result
            if result is not None:
                return result
            started = time.perf_counter()
            try:
                # Keep the graph, pinned buffers and event alive until every
                # transfer completes. CPU-only settlement may run in between.
                entry["done"].synchronize()
                if self.device_outputs:
                    # Own the returned storage so replay/eviction cannot alter
                    # it. Track the clone's stream before releasing a graph's
                    # private pool; the clone may still be queued at clear().
                    with torch.inference_mode():
                        output = entry["output"][:batch].clone()
                    entry["output"].record_stream(
                        torch.cuda.current_stream(self.device)
                    )
                else:
                    output = entry["host_output_array"][:batch].copy()
                result = output[:, :-1], output[:, -1]
                if (
                    self.profile_interval
                    and (self.hits + self.captures) % self.profile_interval == 0
                ):
                    events = entry["events"]
                    self.h2d_ms += events[0].elapsed_time(events[1])
                    self.replay_ms += events[1].elapsed_time(events[2])
                    if not self.device_outputs:
                        self.d2h_ms += events[2].elapsed_time(events[3])
                    self.profile_samples += 1
                return result
            finally:
                self.output_seconds += time.perf_counter() - started
                self._pending = None

        self._pending = finish
        return finish if deferred else finish()

    @staticmethod
    def _copy(entry, observations, *, writer=None):
        if writer is not None:
            writer(entry["host_views"])
            if not entry.get("initialized", False):
                count = len(next(iter(observations.values())))
                for target in entry["host_views"].values():
                    target[count:] = target[0]
            entry["initialized"] = True
            return
        for host, device, layout in entry["buffers"]:
            for key, target in layout:
                value = observations[key]
                np.copyto(target[: len(value)], value)
                if not entry.get("initialized", False):
                    # Later padding may retain an earlier valid independent
                    # row. It is never returned and cannot affect real rows.
                    target[len(value) :] = value[0]
        entry["initialized"] = True

    def _capture(self, observations, width, padded, *, writer=None):
        if self.scratch_only and self._scratch_pool is None:
            self._scratch_pool = torch.cuda.graph_pool_handle()
            if self._scratch_stream is None:
                self._scratch_stream = torch.cuda.Stream(device=self.device)
        bank = ObservationBuffers(observations, padded, self.device)
        buffers, tensors = bank.buffers, bank.tensors
        entry = dict(buffers=buffers, host_views=bank.host_views)
        self._copy(entry, observations, writer=writer)
        for host, device, _ in buffers:
            device.copy_(host, non_blocking=True)
        current = torch.cuda.current_stream(self.device)
        stream = self._scratch_stream or torch.cuda.Stream(device=self.device)
        stream.wait_stream(current)

        def forward():
            with torch.inference_mode(), self._autocast():
                extra = (
                    {"evaluate_subsets": False}
                    if getattr(self.core, "joint_actions", False)
                    else {}
                )
                if self.graph_forward is None:
                    logits, values = self.core.combat_actor_critic(
                        tensors, active_relic_width=width, **extra
                    )
                elif self.compiled_forward is None:
                    logits, values = self.graph_forward(
                        tensors, width, self.core.combat.inference_card_table()
                    )
                else:
                    logits, values = self.compiled_forward(
                        tensors, width, self.core.combat.inference_card_table()
                    )
                return torch.cat((logits.float(), values.float().reshape(-1, 1)), dim=1)

        with torch.cuda.stream(stream):
            for _ in range(3):
                warm_output = forward()
        current.wait_stream(stream)
        torch.cuda.synchronize(self.device)
        graph = torch.cuda.CUDAGraph()
        host_output = (
            None
            if self.device_outputs
            else torch.empty(
                warm_output.shape, dtype=warm_output.dtype, pin_memory=True
            )
        )
        # A pure consumer may retain device outputs while sharing temporary
        # graph storage. Publication storage must be allocated outside capture.
        published_output = (
            torch.empty_like(warm_output)
            if self.device_outputs and self.scratch_only
            else None
        )
        events = (
            [
                torch.cuda.Event(
                    enable_timing=True,
                    external=True,
                    blocking=self.blocking_wait and index == 3,
                )
                for index in range(4)
            ]
            if self.profile_interval
            else None
        )
        # Only the completion event is host-waited. Blocking avoids consuming a
        # CPU core while CUDA runs, but wakeup latency can hurt short kernels.
        done = (
            events[-1]
            if events
            else torch.cuda.Event(external=True, blocking=self.blocking_wait)
        )
        with capture_policy_graph(graph, stream=stream, pool=self._scratch_pool):
            if events:
                events[0].record()
            for host, device, _ in buffers:
                device.copy_(host, non_blocking=True)
            if events:
                events[1].record()
            output = forward()
            if published_output is not None:
                published_output.copy_(output)
            if events:
                events[2].record()
            if host_output is not None:
                host_output.copy_(output, non_blocking=True)
            done.record()
        current.wait_stream(stream)
        entry.update(
            graph=graph,
            host_output=host_output,
            host_output_array=None if host_output is None else host_output.numpy(),
            events=events,
            done=done,
        )
        if published_output is not None:
            entry["output"] = published_output
        elif self._scratch_pool is None:
            entry["output"] = output
        # Shared-pool graphs retain no result in the scratch pool: later
        # captures may reuse every byte. Replays are serialized by _pending;
        # publication owns either host storage or external device storage.
        return entry
