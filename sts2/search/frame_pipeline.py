"""Bounded readonly observation-to-score CUDA graph; apply stays outside."""

from .run_device import artifact_directory
from pathlib import Path
import sys, collections, time
import numpy as np
import torch
import triton

P = artifact_directory()

from .frame_modules import FrameModules
from .frame_kernels import prepare_lens, finalize, prefix_local, prefix_add


class FramePipeline:
    def __init__(self, pool, model, token_capacity=None, query_capacity=None):
        self.pool = pool
        self.model = model
        self.modules = FrameModules(
            pool.modules.identity["rules"]["abi_layout"],
            deck=pool.deck_consumer,
            schema=pool.flat.input_tables.header() if pool.deck_consumer else None,
        )
        self.F = pool.frame_cap
        self.requested_ct = triton.next_power_of_2(token_capacity or self.F * 32)
        self.requested_cq = triton.next_power_of_2(query_capacity or self.F * 8)
        self.graph = None
        self.root_graph = None
        self.buffers = {}
        self.branch_storage = None
        self.branch_storage_key = None
        self.key = None
        self.bound = ()
        self.capacity = (0, 0, self.F)
        self.counts = collections.Counter()
        self.closed = False
        self.history = []
        self.leaf_inference = None
        self.owns_leaf_inference = False

    def signature(self):
        if self.pool.deck_consumer:
            self.pool.flat.validate()
            self.pool.flat.input_tables.validate()
        result = []
        for t in (
            self.pool.flat.lookup,
            self.pool.flat.head_weight,
            *self.pool.net.parameters(),
        ):
            try:
                version = t._version
            except RuntimeError:
                version = None
            result.append((t.data_ptr(), version))
        if p := getattr(self.pool.flat, "input_tables", None):
            for t in p.tables.values():
                result.append((t.data_ptr(), t._version))
        return tuple(result)

    def external(self):
        p = self.pool
        result = (
            p.arena,
            p.deck,
            p.state,
            p.bits,
            p.actions,
            p.keys,
            p.source_rows,
            p.targets,
            p.ids,
            p.zones,
            p.monsters,
            p.numbers,
            p.meta,
            p.chunks,
            p.allocator,
            *p.inv,
            p.inv_slots,
            p.symbols,
            p.counts,
            p.canonical_sources,
            p.canonical_targets,
            p.entity_slots,
            p.extra_slots,
            p.token_order,
            p.query_order,
            p.query_map,
            p.input_map,
            p.geometry,
            p.scores,
        )
        if p.deck_consumer:
            result += (
                p.selection_prefix,
                p.roots,
                p.root_addresses,
                p.root_prefix,
                p.flat.input_tables.bindings,
                p.root_inputs,
                p.root_relics,
                p.root_counters,
                p.chain_inputs,
                p.value_mode,
                *p.flat.tensors(),
            )
            bank = getattr(p.flat, "prefix_bank", None)
            if bank is not None:
                result += bank.tensors()
            if hasattr(p, "relic_cache"):
                result += (p.relic_cache,)
        return result

    def fingerprint(self):
        p = self.pool
        return (
            p.I,
            p.action_cap,
            p.entity_cap,
            self.requested_ct,
            self.requested_cq,
            tuple(t.data_ptr() for t in self.external()),
            p.flat.lookup.data_ptr(),
            p.flat.head_weight.data_ptr(),
            tuple(t.data_ptr() for t in p.net.parameters()),
            self.uses_normal_turns(),
            self.uses_policy_sources(),
            self.branch_owner() if "branch_live_decision" in self.modules.functions else None,
        )

    def uses_normal_turns(self):
        return ("branch_turn_decision" in self.modules.functions and
                self.pool.modules.identity["rules"].get("normal_turn_bytes", 0) in (16, 96))

    def uses_policy_sources(self):
        return (self.uses_normal_turns() and "branch_policy_vectors" in self.modules.functions and
                self.pool.modules.identity["rules"].get("chain_step_version") == 3)

    def branch_owner(self):
        p = self.pool
        return (p.arena.data_ptr(), p.root_generation.data_ptr(), p.n,
                self.modules.branch_bytes, p.flat.input_tables.version)

    def branch_rows(self):
        key = self.branch_owner()
        if key != self.branch_storage_key:
            self.branch_storage = None
            self.branch_storage_key = None
            self.branch_storage = self.pool.arena.new_zeros(
                (self.pool.n, self.modules.branch_bytes // 4), dtype=torch.float32
            )
            self.branch_storage_key = key
            self.counts["branch_storage_allocations"] += 1
        return self.branch_storage

    def release(self):
        if "shared_total" in self.buffers:
            self.counts["shared_policy_rows"] += int(
                self.buffers["shared_total"].item()
            )
        self.pool._frame_ready = False
        if self.graph is not None:
            torch.cuda.synchronize()
            self.graph.reset()
            self.graph = None
            self.counts["evictions"] += 1
        if self.root_graph is not None:
            torch.cuda.synchronize()
            self.root_graph.reset()
            self.root_graph = None
            self.counts["evictions"] += 1
        self.model.release()
        self.buffers = {}
        self.bound = ()
        self.key = None
        self.capacity = (0, 0, self.F)

    def allocate(self, key):
        self.release()
        p = self.pool
        ct = self.requested_ct
        cq = self.requested_cq
        F = self.F

        def arr(shape, dtype=torch.float32):
            return torch.empty(shape, dtype=dtype, device="cuda")

        # Input features die after input_tokens, before the first QKV projection.
        # The graph owns this shared storage; every replay packs fresh features first.
        token_workspace = arr((ct, 192))
        self.buffers = dict(
            features=token_workspace.reshape(-1)[: ct * 128].view(ct, 128),
            symbols=arr((ct,), torch.int64),
            slots=arr((ct,), torch.int64),
            present=arr((ct,), torch.bool),
            queries=arr((cq,), torch.int64),
            blocks1=arr((triton.cdiv(ct, 16) + F, 2), torch.int32),
            blocks2=arr((triton.cdiv(cq, 16) + F, 2), torch.int32),
            owners=arr((p.action_cap,), torch.int32),
            live=arr((F,), torch.int32),
            worlds=arr((F,), torch.int32),
            dispatch=arr((1,), torch.int32),
            normal_rows=arr((F, 8), torch.int32),
            totals=arr((5,), torch.int32),
            queues=arr((2 * F,), torch.int32),
            queue_counts=arr((2,), torch.int32),
            summary=arr((10,), torch.int32),
        )
        w = self.buffers
        if p.deck_consumer:
            from sts2.game.run_env import _nosl_compact_lut

            layout = _nosl_compact_lut()["layout"]
            w.update(
                raw=arr((F, layout["scalar_width"])),
                cat=arr((F, layout["categorical_width"]), torch.int32),
                legal=arr((F, 198), torch.int32),
                selected=arr((F, 10)),
                remaining=arr((F,), torch.int32),
            )
            if "training_decision" in self.modules.functions:
                w["decision_slots"] = arr((F, 8), torch.int32)
                if self.uses_normal_turns():
                    w["branch_buttons"] = p.keys.view(-1)[:p.action_cap]
                elif "branch_live_decision" in self.modules.functions:
                    # Packed graph growth changes the order and capacity of views only.
                    w["branch_inputs"] = self.branch_rows()
                    if "branch_button_decision" in self.modules.functions:
                        # Each frame writes either root keys or branch buttons.
                        w["branch_buttons"] = p.keys.view(-1)[:p.action_cap]
                    at = self.modules.branch_mask_word
                    if at is not None:
                        w["branch_legal"] = w["branch_inputs"].view(torch.int32)[:, at:at+7]
                    self.modules.identity["branch_inputs"]["allocated_bytes"] = p.n * self.modules.branch_bytes
                if "training_encode_tokens" in self.modules.functions:
                    w["token_jobs"] = arr((ct, 2), torch.int32)
            else:
                w.update(
                    shared_table=arr((triton.next_power_of_2(F) * 4,), torch.int32),
                    shared_hash=arr((F,), torch.int32),
                    shared_rep=arr((F,), torch.int32),
                    shared_saved=arr((F,), torch.int32),
                    shared_total=arr((1,), torch.int64).zero_(),
                )
            self.model.bind_deck(w["legal"], w["selected"], w["remaining"])
            self.model.live = w["live"]
        self.model.allocate(
            key,
            (
                w["features"],
                w["symbols"],
                w["slots"],
                w["present"],
                w["queries"],
                w["blocks1"],
                w["blocks2"],
                p.state,
                p.actions,
                p.keys,
                w["owners"],
                p.canonical_sources,
                p.canonical_targets,
                p.meta,
                p.query_map,
                p.scores,
            ),
            ct,
            cq,
            F,
            qkv_workspace=token_workspace,
        )
        self.bound = self.external()
        self.key = key
        self.capacity = (ct, cq, F)
        self.counts["allocations"] += 1

    def execute(self, roots=False, share=False, row_limit=None):
        assert not share or (self.pool.deck_consumer and not roots)
        p = self.pool
        w = self.buffers
        m = self.model.buffers
        F = self.F
        rows = F if row_limit is None else min(F, row_limit)
        p.allocator.zero_()
        w["totals"].zero_()
        if "decision_slots" in w:
            self.training_inputs(roots, rows)
            self.finalize_inputs()
            branch = {} if roots else {k: w[k] for k in ("branch_inputs", "branch_legal", "branch_buttons") if k in w}
            if "branch_inputs" in branch and self.modules.branch_frame_selections:
                branch["frame_selections"] = True
            self.model.execute(row_limit=row_limit, action_scores_only=share, **branch)
            if share:
                self.finish_branch_scores(rows)
            return
        w["queue_counts"].zero_()
        observer_args = [
            p.root_addresses if roots else p.arena,
            w["worlds"],
            w["live"],
            p.deck,
            p.state,
            p.bits,
            p.actions,
            p.keys,
            p.source_rows,
            p.targets,
            p.ids,
            p.zones,
            p.monsters,
            p.numbers,
            p.meta,
            p.chunks,
            p.allocator,
            w["dispatch"],
        ]
        if p.deck_consumer:
            observer_args += [
                p.root_prefix if roots else p.selection_prefix,
                p.flat.input_tables.bindings,
                w["raw"],
                w["cat"],
                w["legal"],
                w["selected"],
                w["remaining"],
                p.root_inputs,
                p.root_relics,
                p.root_counters,
                p.root_inputs if roots else p.chain_inputs,
                p.value_mode,
            ]
        shape = [0, p.m, p.action_cap, p.entity_cap]
        if hasattr(p, "relic_cache") and not roots:
            self.modules.launch("deck_prepare_mask", [
                p.arena, w["live"], p.selection_prefix, p.flat.input_tables.bindings,
                p.bits, p.keys, p.source_rows, p.targets, p.ids, p.zones, p.monsters,
                p.meta, p.chunks, p.allocator, w["raw"], w["cat"], w["legal"],
                w["selected"], w["remaining"], w["dispatch"], p.value_mode],
                [p.action_cap, p.entity_cap], triton.cdiv(rows, 32))
            self.modules.launch("deck_mask_features", [
                p.arena, w["worlds"], w["live"], p.meta, p.chunks, p.ids, p.numbers,
                w["dispatch"], p.selection_prefix, p.flat.input_tables.bindings, w["raw"], w["cat"],
                p.root_relics, p.root_counters, p.chain_inputs, p.value_mode, p.relic_cache,
                p.allocator, w["legal"]], [p.m], min(rows, self.model.sms * 16), threads=128)
        else:
            self.modules.launch(
                "frame_observe_special", observer_args, shape, triton.cdiv(rows, 32)
            )
            self.modules.launch(
                "normal_prepare", observer_args + [w["normal_rows"]], shape, triton.cdiv(rows, 32)
            )
            self.modules.launch(
                "normal_features", observer_args + [w["normal_rows"]], shape,
                min(rows, self.model.sms * 16), threads=128 if p.deck_consumer else 64,
            )
        if share:
            from . import shared_policy

            shared_policy.prepare(p, w, min(rows, self.model.sms * 12), rows)
        tensors = (
            [w["worlds"], p.ids, p.zones, p.monsters, p.numbers, p.meta, p.chunks]
            + p.inv
            + [
                p.inv_slots,
                p.source_rows,
                p.targets,
                p.canonical_sources,
                p.canonical_targets,
                p.query_map,
                w["features"],
                w["symbols"],
                w["slots"],
                w["present"],
                w["queries"],
                w["blocks1"],
                w["blocks2"],
                w["owners"],
                m["starts"],
                m["lens"],
                p.scores,
                p.allocator,
                w["dispatch"],
                w["totals"],
                w["queues"],
                w["queue_counts"],
            ]
        )
        for name, cap in [("pack_short", 32), ("pack_medium", 64), ("pack_long", 161)]:
            self.modules.launch(
                name,
                tensors,
                [
                    p.m,
                    p.I,
                    161,
                    F,
                    self.capacity[0],
                    self.capacity[1],
                    len(w["blocks1"]),
                    len(w["blocks2"]),
                ],
                min(rows, self.model.sms * 8),
                threads=256,
                shared=cap * 128 * 4,
            )
        self.finalize_inputs()
        self.model.execute(row_limit=row_limit, action_scores_only=share)
        if share:
            self.finish_branch_scores(rows)

    def finish_branch_scores(self, rows):
        if "decision_slots" not in self.buffers:
            from . import shared_policy
            shared_policy.finish(self.pool, self.buffers, min(rows, self.model.sms * 12))

    def finalize_inputs(self):
        p, w, m = self.pool, self.buffers, self.model.buffers
        self.modules.launch(
            "packed_finalize",
            [p.allocator, w["totals"], w["dispatch"], m["counts"], w["summary"]],
            [],
            1,
        )

    def branch_button_ids(self):
        if "decision_slots" in self.buffers and "branch_buttons" in self.buffers:
            return self.buffers["branch_buttons"]
        return self.pool.keys[:, 0]

    def training_inputs(self, roots, rows):
        p, w, m = self.pool, self.buffers, self.model.buffers
        arena = p.root_addresses if roots else p.arena
        prefix = p.root_prefix if roots else p.selection_prefix
        weights = p.flat.input_tables.bindings
        owned = None if roots else w.get("branch_inputs")
        if owned is not None:
            self.counts["branch_input_builds"] += 1
        decision_extra = [] if owned is None else [owned, p.job_roots, p.root_generation, p.stats]
        writer, buttons = "training_decision", p.keys
        if not roots and owned is None and "branch_buttons" in w:
            writer, buttons = "branch_turn_decision", w["branch_buttons"]
            self.counts["normal_turn_builds"] += 1
        elif owned is not None:
            writer = "branch_live_decision"
            if "branch_buttons" in w:
                writer, buttons = "branch_button_decision", w["branch_buttons"]
        self.modules.launch(
            writer,
            [arena, w["live"], prefix, weights, p.bits, buttons, p.canonical_sources,
             p.canonical_targets, p.meta, p.allocator, w["raw"], w["cat"], w["legal"],
             w["selected"], w["remaining"], w["dispatch"], p.value_mode, w["decision_slots"], *decision_extra],
            [p.action_cap] if owned is None else [p.action_cap, p.stats.shape[1]], triton.cdiv(rows, 32),
        )
        if "token_jobs" in w and owned is None:
            self.modules.launch(
                "training_plan_inputs",
                [p.meta, p.allocator, w["legal"], w["dispatch"], p.value_mode,
                 w["decision_slots"], w["token_jobs"], w["symbols"], w["slots"],
                 w["present"], w["queries"], w["blocks1"], w["blocks2"], w["owners"],
                 m["starts"], m["lens"], p.query_map, p.scores, w["totals"]],
                [self.capacity[0], self.capacity[1], len(w["blocks1"]), len(w["blocks2"])],
                triton.cdiv(rows, 4), threads=128,
            )
            self.modules.launch(
                "training_encode_tokens",
                [arena, w["live"], w["worlds"], prefix, weights, p.allocator,
                 w["totals"], w["token_jobs"], w["raw"], w["cat"], p.root_relics,
                 p.root_counters, p.root_inputs if roots else p.chain_inputs,
                 p.value_mode, w["features"]],
                [p.m], min(rows * 4, self.model.sms * 16), threads=128,
            )
            return
        vector_writer = "training_policy_inputs"
        if not roots and self.uses_policy_sources():
            vector_writer = "branch_policy_vectors"
            self.counts["policy_source_builds"] += 1
        elif owned is not None:
            vector_writer = "branch_live_input_view" if "branch_legal" in w else "branch_live_vectors"
        self.modules.launch(
            vector_writer,
            [arena, w["live"], w["worlds"], prefix, weights, p.meta, p.allocator,
             w["raw"], w["cat"], w["legal"], p.root_relics, p.root_counters,
             p.root_inputs if roots else p.chain_inputs, w["dispatch"], p.value_mode,
             w["decision_slots"], w["features"], w["symbols"], w["slots"], w["present"],
             w["queries"], w["blocks1"], w["blocks2"], w["owners"], m["starts"], m["lens"],
             p.query_map, p.scores, w["totals"]] + ([] if owned is None else [owned]),
            [p.m, self.capacity[0], self.capacity[1], len(w["blocks1"]), len(w["blocks2"])],
            min(rows, self.model.sms * 16), threads=128,
        )

    @torch.inference_mode()
    def run(
        self, base, count, *, selected=None, worlds=None, value_only=False, roots=False
    ):
        assert not self.closed and 0 < count <= self.F
        p = self.pool
        if p.deck_consumer:
            p.flat.validate()
            p.flat.input_tables.validate()
        if p.deck_consumer:
            p.value_mode.fill_(int(value_only))
        for attempt in range(8):
            key = self.fingerprint()
            if key != self.key:
                self.allocate(key)
            w = self.buffers
            w["live"][:count].copy_(
                p.live[base : base + count] if selected is None else selected
            )
            w["worlds"][:count].copy_(
                p.logical_ids[base : base + count] if worlds is None else worlds
            )
            w["dispatch"].fill_(count)
            graph_name = "root_graph" if roots else "graph"
            if getattr(self, graph_name) is None:
                self.execute(roots)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(g):
                        self.execute(roots)
                except BaseException:
                    g.reset()
                    raise
                setattr(self, graph_name, g)
                self.counts["captures"] += 1
            getattr(self, graph_name).replay()
            self.counts["replays"] += 1
            values = list(map(int, w["summary"].cpu().tolist()))
            a, e, flags, me, ma, nt, nq, nb1, nb2, real = values
            assert (
                flags >= 0
                and flags & ~127 == 0
                and a > 0
                and e >= 0
                and 0 <= real <= count
            ), values
            if not flags:
                assert (
                    nt >= real
                    and nq >= real
                    and nq <= nt
                    and (real > 0 or nt == nq == nb1 == nb2 == 0)
                )
                self.counts["valid_frames"] += 1
                return values
            row = dict(
                base=base,
                count=count,
                attempt=attempt,
                summary=values,
                capacity=list(self.capacity),
                action_capacity=p.action_cap,
                entity_capacity=p.entity_cap,
            )
            self.history.append(row)
            self.counts["overflow_retries"] += 1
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
            assert not flags & 48 or nt > 0 or nq > 0
        raise RuntimeError("Frame graph overflow retry budget exhausted")

    def completion_inference(self):
        if self.leaf_inference is None:
            self.leaf_inference = getattr(self.pool.flat, "inference", None)
            if self.leaf_inference is None:
                from .upper import UpperPolicyInference

                self.leaf_inference = UpperPolicyInference(self.pool.flat.core, "cuda")
                self.owns_leaf_inference = True
        return self.leaf_inference

    @torch.inference_mode()
    def score_roots(self, handles):
        """Reuse the original readonly frame before each root's first action."""
        started = time.perf_counter()
        p = self.pool
        for offset in range(0, len(handles), self.F):
            group = handles[offset : offset + self.F]
            roots = p.upload([h.slot for h in group], np.int32)
            total = self.run(
                0, len(group), selected=roots, worlds=roots, value_only=True, roots=True
            )[0]
            meta = p.meta[: len(group)].cpu().numpy()
            bits = p.bits[:total].cpu().numpy().view(np.uint32)
            scores = p.scores[:total].cpu().numpy()
            values = self.model.buffers["coef"][: len(group), 12].cpu().numpy()
            for j, h in enumerate(group):
                n, _, start, _ = map(int, meta[j])
                row = p.bank[h.slot]
                if not np.array_equal(bits[start : start + n], row["action_bits"]):
                    raise RuntimeError(
                        (
                            "GPU root legal actions differ",
                            h.key,
                            bits[start : start + n].tolist(),
                            row["action_bits"].tolist(),
                        )
                    )
                row["root_logits"] = scores[start : start + n].copy()
                row["root_value"] = float(values[j])
            self.counts["root_policy_rows"] += len(group)
        self.counts["root_policy_seconds"] += time.perf_counter() - started

    @torch.inference_mode()
    def complete_values(self, handles, *, terminal_hp=False, opening_only=False):
        """Score finished original pages before reap releases their leases."""
        started = time.perf_counter()
        p = self.pool
        slots = [h.slot for h in handles]
        jobs = np.concatenate(
            [s * p.budget_cap + np.arange(p.bank[s]["budget"]) for s in slots]
        )
        selected = p.upload(jobs, np.int32)
        owners = p.job_roots[selected.long()]
        outcomes = p.outcomes[selected.long()].cpu().numpy()
        if terminal_hp:
            # finish() has already written HP / root max HP or binary boss victory.
            # Depth cutoffs have no combat outcome and retain their usual bootstrap.
            cutoffs = np.flatnonzero(outcomes == 0)
            for start in range(0, len(cutoffs), self.F):
                rows = torch.as_tensor(cutoffs[start : start + self.F], device="cuda")
                self.bootstrap_cutoffs(selected[rows], owners[rows])
            self.counts.update(manual_exit_rows=len(jobs) - len(cutoffs), cutoff_rows=len(cutoffs))
            self.counts["completion_seconds"] += time.perf_counter() - started
            return
        inference = self.completion_inference()
        p.values[selected.long()] = 0.0
        roots = {s: i for i, s in enumerate(slots)}
        inputs_key = "anchor_opening" if opening_only else "observation"
        observations = [p.bank[s][inputs_key] for s in slots]
        fixed = None
        if opening_only:
            # Columns 0 and 1 in the packed leaf are the branch's current and max HP.
            fixed = np.stack([
                np.concatenate([obs[k] for k in ("potions", "gold", "combat_exit_anchor", "relic_counters")])
                for obs in observations
            ]).astype(np.float32)
        grouped = (
            inference.deck.worker_snapshot
            and inference.deck.native_anchor_cache
            and (opening_only or (
                getattr(p, "anchor_projections", None) is not None
                and not p.dynamic_context_roots.intersection(slots)
                and all(p.anchor_projections[s] is not None for s in slots)
            ))
        )
        cached_projection = grouped and not opening_only
        keys = ("relics",) if cached_projection else p.flat.core.context.keys
        context_data = {
            key: np.stack([obs[key] for obs in observations])
            for key in keys
        }
        root_context = (
            np.stack([p.anchor_projections[s] for s in slots])
            if cached_projection
            else inference.search_context(context_data).anchor.cpu().numpy()
        )
        relics = np.asarray(context_data["relics"], np.int32)
        run_keys = np.stack([obs["run_keys"] for obs in observations])
        for offset in range(0, len(jobs), self.F):
            ids = selected[offset : offset + self.F]
            root_ids = owners[offset : offset + self.F]
            state = outcomes[offset : offset + self.F]
            host_roots = root_ids.cpu().numpy()
            anchors = np.flatnonzero((state == 1) | (state == 3))
            cutoffs = np.flatnonzero(state == 0)
            if len(anchors):
                chosen = ids[torch.as_tensor(anchors, device="cuda")]
                source = root_ids[torch.as_tensor(anchors, device="cuda")]
                width = p.root_relics.shape[1]
                packed = torch.empty((len(anchors), 10 + width), device="cuda")
                self.modules.launch(
                    "deck_anchor_inputs",
                    [
                        p.arena,
                        chosen,
                        source,
                        p.flat.input_tables.bindings,
                        p.root_relics,
                        p.root_counters,
                        packed,
                    ],
                    [len(anchors)],
                    triton.cdiv(len(anchors), 32),
                )
                root_rows = np.array([roots[int(s)] for s in host_roots[anchors]])
                if grouped:
                    from .upper import anchor_relic_width

                    raw = (
                        packed[:, : 10 + anchor_relic_width(relics)]
                        .contiguous()
                        .cpu()
                        .numpy()
                    )
                else:
                    raw = packed.cpu().numpy()
                if opening_only:
                    raw[:, 2:] = fixed[root_rows, : raw.shape[1] - 2]
                if not grouped:
                    projected = root_context[root_rows].copy()
                    dynamic = np.flatnonzero(
                        np.isin(host_roots[anchors], list(p.dynamic_context_roots))
                    )
                    if len(dynamic) and not opening_only:
                        dynamic_rows = torch.as_tensor(dynamic, device="cuda")
                        misc = torch.empty(
                            (len(dynamic), p.root_misc.shape[1]), device="cuda"
                        )
                        self.modules.launch(
                            "deck_context_misc",
                            [
                                p.arena,
                                chosen[dynamic_rows],
                                source[dynamic_rows],
                                p.root_misc,
                                misc,
                            ],
                            [len(dynamic), misc.shape[1]],
                            triton.cdiv(len(dynamic), 32),
                        )
                        changed = {
                            key: value[root_rows[dynamic]].copy()
                            for key, value in context_data.items()
                        }
                        changed["outer_deck_misc"] = misc.cpu().numpy()
                        projected[dynamic] = (
                            inference.search_context(changed).anchor.cpu().numpy()
                        )
                    inputs = dict(
                        player_scalars=raw[:, :2],
                        potions=raw[:, 2:7].astype(np.int64),
                        gold=raw[:, 7:8],
                        combat_exit_anchor=raw[:, 8:10],
                        relic_counters=raw[:, 10:],
                        relics=relics[root_rows],
                        run_keys=run_keys[root_rows],
                    )
                # The completed pages stay leased. Advance only the other live chains
                # while the existing exact cache packs/looks up this completion batch.
                finish_step = (
                    self.tick(deferred=True, steps=p.step_batch)
                    if p.active_count
                    else None
                )
                try:
                    with torch.cuda.stream(
                        self.inference_stream
                        if finish_step is not None
                        else torch.cuda.current_stream()
                    ):
                        if grouped:
                            values = inference.deck.grouped_anchor_values(
                                raw, root_rows, root_context, relics, run_keys
                            )
                        else:
                            values = inference.anchor_values(inputs, projected).reshape(
                                -1
                            )
                finally:
                    if finish_step is not None:
                        finish_step()
                p.values[chosen.long()] = torch.as_tensor(
                    values, device="cuda", dtype=p.values.dtype
                )
            if len(cutoffs):
                chosen = ids[torch.as_tensor(cutoffs, device="cuda")]
                source = root_ids[torch.as_tensor(cutoffs, device="cuda")]
                self.bootstrap_cutoffs(chosen, source)
            self.counts.update(
                anchor_rows=len(anchors),
                cutoff_rows=len(cutoffs),
                terminal_rows=int((state == 2).sum()),
            )
        self.counts["completion_seconds"] += time.perf_counter() - started

    def bootstrap_cutoffs(self, chosen, source):
        self.refresh_contexts(chosen)
        self.run(0, len(chosen), selected=chosen, worlds=source, value_only=True)
        self.pool.values[chosen.long()] = self.model.buffers["coef"][: len(chosen), 12].to(self.pool.values.dtype)

    @torch.inference_mode()
    def refresh_contexts(self, selected=None):
        p = self.pool
        if not p.dynamic_context_roots:
            return
        if selected is None:
            selected = (
                torch.nonzero(p.context_dirty & p.alive, as_tuple=False)
                .flatten()
                .to(torch.int32)
            )
        else:
            selected = selected[p.context_dirty[selected.long()].bool()]
        count = len(selected)
        if not count:
            return
        owners = p.job_roots[selected.long()]
        roots = owners.cpu().tolist()
        width = p.root_misc.shape[1]
        misc = p.arr((count, width), torch.float32)
        self.modules.launch(
            "deck_context_misc",
            [p.arena, selected, owners, p.root_misc, misc],
            [count, width],
            triton.cdiv(count, 32),
        )
        if getattr(p.flat, "prefix_bank", None) is not None:
            p.flat.prefix_bank.refresh_branches(selected, owners, misc)
            p.context_dirty[selected.long()] = 0
            self.counts["context_refresh_rows"] += count
            return
        data = {
            key: np.stack([p.bank[r]["observation"][key] for r in roots])
            for key in p.flat.core.context.keys
        }
        data["outer_deck_misc"] = misc.cpu().numpy()
        context = self.completion_inference().search_context(data)
        index = selected.long()
        p.chain_inputs[index, :64] = context.combat
        p.context_dirty[index] = 0
        self.counts["context_refresh_rows"] += count

    def statistics(self):
        return dict(
            self.counts,
            cached=int(self.graph is not None) + int(self.root_graph is not None),
            capacity=list(self.capacity),
            closed=self.closed,
            shared_policy_rows=self.counts["shared_policy_rows"]
            + (
                int(self.buffers["shared_total"].item())
                if "shared_total" in self.buffers
                else 0
            ),
            kernels=self.model.kernel_metadata,
            workspace_bytes=self.model.workspace_bytes(self.buffers.values()),
            workspace_alias_version=1,
            aliased_input_bytes=0
            if not self.buffers
            else self.buffers["features"].numel()
            * self.buffers["features"].element_size(),
            overflow_history=self.history,
            modules_closed=self.modules.closed,
            identity=self.modules.identity,
        )

    def close(self):
        if self.closed:
            return
        self.release()
        self.branch_storage = None
        self.branch_storage_key = None
        self.model.close()
        self.modules.close()
        if self.owns_leaf_inference:
            self.leaf_inference.__exit__(None, None, None)
        self.leaf_inference = None
        self.closed = True
