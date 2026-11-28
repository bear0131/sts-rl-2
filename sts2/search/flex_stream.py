from .run_device import artifact_directory
from pathlib import Path
import sys, os, ctypes, json, hashlib, collections
import numpy as np
import triton

P = artifact_directory()
from .device_buffers import *
from .finite_plan import aggregate
from .root_ledger import RootLedger
from .state_pages import DevicePages, SlotPages

P = artifact_directory()


class StreamingPool(ScoringPool):
    def __init__(
        self,
        capacity=480,
        budget_cap=1000,
        *,
        precision="tf32x3",
        tile=16384,
        frame=65536,
        inventory_cap=32,
        modules=None,
        net=None,
        flat=None,
    ):
        assert (
            capacity > 0
            and 1 <= budget_cap <= 100000
            and tile >= 32
            and tile & (tile - 1) == 0
            and frame > 0
            and inventory_cap > 0
        )
        self.m = capacity
        self.budget_cap = budget_cap
        self.n = capacity * budget_cap
        self.ledger = RootLedger(capacity)
        self.bank = [None] * capacity
        self.root_inventory = self.bank
        self.precision = precision
        self.tile = tile
        self.frame_cap = min(self.n, frame)
        self.closed = False
        self.token_layout = "compact"
        self.scoring_mode = "choices"
        self.skipped_forced_rows = 0
        self.modules = modules
        self.owns_modules = False
        assert not self.modules.closed
        self.modules.references += 1
        self.funcs = self.modules.funcs
        self.net = net
        self.flat = flat
        if modules is None or net is None or flat is None:
            raise ValueError("a compiled backend and frozen policy are required")
        self.deck_consumer = getattr(self.flat, "consumer", None) in (
            "deck-latent-combat-v1", "token-playout",
        )
        self.rule_apply_threads = (
            8
            if self.deck_consumer
            and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5090"
            else 32
        )
        self.layout = self.modules.identity["rules"]["abi_layout"][0]
        self.I = inventory_cap
        self.action_width = 2048

        def arr(shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device="cuda")

        self.arr = arr
        if self.deck_consumer:
            inputs = self.flat.input_tables
            R = inputs.defines["RELIC_WIDTH"]
            self.selection_prefix = arr((self.n,)).zero_()
            self.root_prefix = arr((self.m,)).zero_()
            self.paired_words = arr((self.m, self.budget_cap, 5), torch.int64)
            self.pcg = arr((self.n, 4), torch.int64)
            self.context_hash = arr(
                (self.n, inputs.prototypes["outer_deck_misc"].shape[0]), torch.int64
            )
            self.context_dirty = arr((self.n,)).zero_()
            self.context_roots = arr((self.m,)).zero_()
            self.chain_inputs = arr((self.n, 68), torch.float32)
            self.root_misc = arr(
                (self.m, inputs.prototypes["outer_deck_misc"].shape[0]), torch.float32
            )
            self.value_mode = arr((1,)).zero_()
            self.root_stop_turn = arr((self.m,)).zero_()
            self.dynamic_context_roots = set()
            self.root_inputs = arr((self.m, 68), torch.float32)
            self.root_relics = arr((self.m, R))
            self.root_counters = arr((self.m, R), torch.float32)
        self.roots = arr((self.m, self.layout), torch.uint8)
        self.arena = arr((self.n,), torch.int64).zero_()
        assert self.modules.identity["rules"]["chain_addressing_version"] == 1
        self.fixed_slots = getattr(self.flat, "prefix_bank", None) is not None
        pages = SlotPages if self.fixed_slots else DevicePages
        branch_bytes = self.layout + self.modules.identity["rules"].get("normal_turn_bytes", 0)
        self.state_pages = pages(
            self.m,
            self.budget_cap,
            branch_bytes,
            lambda count: arr((count, branch_bytes), torch.uint8),
        )
        self.page_leases = {}
        self.root_constructed = arr((self.m,)).zero_()
        self.constructed = arr((self.n,)).zero_()
        self.alive = arr((self.n,)).zero_()
        self.job_roots = (
            torch.arange(self.n, dtype=torch.int32, device="cuda") // self.budget_cap
        )
        self.root_generation = arr((self.m,), torch.int64).zero_()
        self.job_generation = arr((self.n,), torch.int64)
        self.root_nonce = arr((self.m,), torch.int64)
        self.budgets = arr((self.m,)).zero_()
        self.action_counts = arr((self.m,))
        self.ordered_bits = arr((self.m, self.action_width))
        self.initial_bits = arr((self.n,))
        self.world_seeds = arr((self.n,), torch.int64)
        self.policy_seeds = arr((self.n,), torch.int64)
        self.root_done = arr((self.m,)).zero_()
        self.root_boss = arr((self.m,))
        self.root_maximum = arr((self.m,))
        self.root_limits = arr((self.m,))
        self.temperatures = arr((self.m,), torch.float64)
        self.deck = arr((self.m,))
        self.inv = [arr((self.m, self.I)).zero_() for _ in range(3)] + [
            arr((self.m, self.I, 16), torch.float32).zero_(),
            arr((self.m,)).zero_(),
        ]
        self.inv_slots = arr((self.m, self.I))
        F = self.frame_cap
        self.state = arr((F, 32), torch.float32)
        self.meta = arr((F, 4))
        self.action_workers = self.deck_consumer and "packed_player_actions" in self.funcs
        self.event_workers = self.action_workers and "packed_select_events" in self.funcs
        self.turn_workers = self.action_workers or (self.deck_consumer and "packed_route_decisions" in self.funcs)
        self.turn_work_counters = 8 if self.event_workers else 4 if self.action_workers else 2 if self.turn_workers else 0
        self.decision_continuation = None
        if self.turn_workers:
            self.decision_continuation = arr((self.turn_work_counters + 2 * F,))
        elif self.deck_consumer and "packed_advance_decisions" in self.funcs:
            self.decision_continuation = arr((F,))
        self.rule_groups = self.grouped_live = self.grouped_meta = None
        if self.action_workers or (self.decision_continuation is None and self.deck_consumer
                and "packed_apply_selected" in self.funcs and torch.cuda.get_device_name() == "NVIDIA GeForce RTX 5090"):
            self.rule_groups = arr((F,))
            self.grouped_live = arr((F,))
            self.grouped_meta = arr((F, 4))
        self.chunks = arr((F, 16))
        self.allocator = arr((5,))
        self.symbols = arr((F, T))
        self.counts = arr((F, T))
        self.token_order = arr((F, T))
        self.query_order = arr((F, T))
        self.query_map = arr((F, T))
        self.input_map = arr((F, T))
        self.geometry = arr((F, 4))
        self.stats = arr((self.n, STAT), torch.int64)
        self.chosen = arr((self.n,))
        self.draws = arr((self.n,), torch.float64)
        self.outcomes = arr((self.n,))
        self.values = arr((self.n,), torch.float64)
        self.cache = collections.OrderedDict()
        self.histogram = collections.Counter()
        self.retry_history = []
        self.frame_history = []
        self.neural_rows = 0
        self.real_neural_rows = 0
        self.model_calls = 0
        self.iterations = 0
        self.completed_counts = collections.Counter()
        self.allocate_actions(F * 8)
        self.allocate_entities(F if getattr(self.flat, "consumer", None) == "token-playout" else F * 128)
        self.refresh()

    def launch(self, name, tensors, ints=(), wide=(), grid=None):
        packed = {
            "stream_clear",
            "stream_start",
            "stream_begin",
            "stream_apply",
            "stream_snapshot",
            "stream_destroy",
        }
        if name in packed:
            arena_index = 1 if name == "stream_start" else 0
            if tensors[arena_index] is self.arena:
                name = "packed_" + name[len("stream_") :]
        if self.deck_consumer:
            if name == "packed_start":
                if "packed_seed_worlds" in self.funcs:
                    ScoringPool.launch(self, "packed_seed_worlds", [
                        self.roots, self.arena, tensors[2], self.budgets, self.action_counts,
                        self.paired_words, self.constructed,
                    ], ints[:2], grid=grid)
                    name = "packed_start_siblings"
                tensors = tensors + [
                    self.paired_words,
                    self.pcg,
                    self.selection_prefix,
                    self.root_prefix,
                    self.context_hash,
                    self.context_dirty,
                    self.context_roots,
                ]
            elif name in ("packed_begin", "packed_apply", "packed_apply_dynamic", "packed_select_dynamic", "packed_select_events",
                          "packed_apply_selected", "packed_advance_decisions", "packed_resume_decisions",
                          "packed_route_decisions", "packed_settle_turns", "packed_finish_decisions",
                          "packed_player_actions", "packed_turn_actions", "packed_resume_turns"):
                tensors = tensors + [
                    self.pcg,
                    self.selection_prefix,
                    self.context_hash,
                    self.context_dirty,
                    self.context_roots,
                    self.root_stop_turn,
                ]
        if name in ("packed_select_dynamic", "packed_select_events"):
            tensors = tensors + [self.rule_groups]
        if name in ("packed_advance_decisions", "packed_resume_decisions", "packed_route_decisions",
                    "packed_settle_turns", "packed_finish_decisions", "packed_player_actions",
                    "packed_turn_actions", "packed_resume_turns"):
            tensors = tensors + [self.decision_continuation]
        threads = self.rule_apply_threads if name in ("packed_apply_dynamic", "packed_apply_selected", "packed_resume_decisions",
                                                       "packed_settle_turns", "packed_finish_decisions",
                                                       "packed_player_actions", "packed_turn_actions", "packed_resume_turns") else 32
        return ScoringPool.launch(
            self, name, tensors, ints, wide, grid, threads=threads
        )

    def prepare_pages(self, handles, rows):
        assert all(h.slot not in self.page_leases for h in handles)
        specs = [((h.slot, h.generation), int(rows[h.key]["budget"])) for h in handles]
        if self.fixed_slots:
            leases = self.state_pages.acquire(specs, self.publish_slot_blocks)
            self.page_leases.update((h.slot, leases[(h.slot, h.generation)]) for h in handles)
            return
        leases, pointers = self.state_pages.acquire(specs)
        try:
            indices = np.concatenate(
                [
                    h.slot * self.budget_cap
                    + np.arange(rows[h.key]["budget"], dtype=np.int64)
                    for h in handles
                ]
            )
            values = np.concatenate([pointers[(h.slot, h.generation)] for h in handles])
            self.arena.index_copy_(
                0, self.upload(indices, np.int64), self.upload(values, np.uint64)
            )
        except BaseException:
            self.state_pages.release(leases.values())
            raise
        for h in handles:
            self.page_leases[h.slot] = leases[(h.slot, h.generation)]

    def publish_slot_blocks(self, blocks):
        ids = self.upload(list(blocks), np.int64)
        base = self.upload([block.data_ptr() for block in blocks.values()], np.int64)
        lengths = self.upload([len(block) for block in blocks.values()], np.int32)
        columns = torch.arange(self.budget_cap, device=self.arena.device)
        addresses = torch.where(columns < lengths[:, None], base[:, None] + columns * self.state_pages.state_bytes, 0)
        self.arena.view(self.m, self.budget_cap).index_copy_(0, ids, addresses)

    def retire_roots(self, output):
        if not output:
            return
        slots = [r["root_slot"] for r in output.values()]
        leases = [self.page_leases[s] for s in slots]
        for r, lease in zip(output.values(), leases, strict=True):
            assert (
                lease.key == (r["root_slot"], r["root_generation"])
                and lease.count == r["simulations"]
            )
        ids = self.upload(slots, np.int32)
        self.launch(
            "stream_clear",
            [self.arena, self.constructed, self.alive, ids],
            [len(slots), self.budget_cap],
            grid=len(slots) * self.budget_cap,
        )
        if not self.fixed_slots:
            self.arena.view(self.m, self.budget_cap).index_fill_(0, ids.long(), 0)
        self.state_pages.release(leases)
        for s in slots:
            del self.page_leases[s]

    def upload(self, value, dtype=None):
        a = np.ascontiguousarray(value, dtype=dtype)
        if a.dtype == np.uint64:
            a = a.view(np.int64)
        if a.dtype == np.uint32:
            a = a.view(np.int32)
        source = torch.from_numpy(a)
        # Pageable inputs are staged by CUDA. A caller can reuse pinned inputs
        # as soon as this method returns, so complete their copy here.
        return source.cuda(non_blocking=not source.is_pinned())

    def grow_inventory(self, required):
        if required <= self.I:
            return
        size = triton.next_power_of_2(required)
        old = self.I
        for k in range(4):
            x = self.inv[k]
            v = self.arr((self.m, size) + tuple(x.shape[2:]), x.dtype).zero_()
            v[:, :old].copy_(x)
            self.inv[k] = v
        self.inv_slots = self.arr((self.m, size))
        self.I = size

    def refresh(self):
        self.live = torch.nonzero(self.alive, as_tuple=False).flatten().to(torch.int32)
        self.active_count = self.live.numel()
        self.logical_ids = self.job_roots[self.live]
        return self.active_count

    def public(self):
        self.logical_host = self.logical_ids.cpu().numpy()
        return ScoringPool.public(self)

    def apply(self):
        self.launch(
            "stream_apply",
            [
                self.arena,
                self.live,
                self.job_roots,
                self.scores,
                self.bits,
                self.meta,
                self.policy_seeds,
                self.temperatures,
                self.stats,
                self.alive,
                self.outcomes,
                self.values,
                self.chosen,
                self.draws,
                self.root_boss,
                self.root_maximum,
                self.root_limits,
                self.job_generation,
                self.root_generation,
                self.root_done,
            ],
            [self.count, self.base],
            grid=self.count,
        )

    def tick(self):
        assert self.active_count > 0 and not self.closed
        for base in range(0, self.active_count, self.frame_cap):
            self.observe(base)
            self.score()
            self.apply()
        self.iterations += 1
        self.refresh()

    @property
    def pending(self):
        return bool(len(self.ledger))

    def root_result(self, root, plan, values, outcomes, stats):
        return aggregate([root], plan, values, outcomes, stats)[0]

    def reap(self, *, defer_cutoffs=False):
        if not self.pending:
            return {}
        done = self.root_done.cpu().numpy()
        handles = []
        for h in self.ledger.pending.values():
            b = self.bank[h.slot]["budget"]
            assert 0 <= done[h.slot] <= b
            if done[h.slot] == b:
                handles.append(h)
        if not handles:
            return {}
        if defer_cutoffs:
            # The rare depth-cutoff teacher readout originally sees every
            # cutoff in one batch. Retain those pages until the final wave.
            slots = self.upload([h.slot for h in handles], np.int64)
            budgets = self.budgets[slots]
            cols = torch.arange(self.budget_cap, device=slots.device)
            outcomes = self.outcomes.view(self.m, self.budget_cap)[slots]
            cut = ((cols < budgets[:, None]) & (outcomes == 0)).any(1).tolist()
            handles = [h for h, keep in zip(handles, cut, strict=True) if not keep]
            if not handles:
                return {}
        anchored = [
            h
            for h in handles
            if self.bank[h.slot].get("value_target") == "pre-reward-anchor"
        ]
        if anchored:
            learned, manual, hp_only = [], [], []
            for handle in anchored:
                row = self.bank[handle.slot]
                if "anchor_opening" in row:
                    hp_only.append(handle)
                elif row.get("combat_exit_evaluator") == "hp-boss-win":
                    manual.append(handle)
                else:
                    learned.append(handle)
            if learned:
                self.frame_pipeline.complete_values(learned)
            if manual:
                self.frame_pipeline.complete_values(manual, terminal_hp=True)
            if hp_only:
                self.frame_pipeline.complete_values(hp_only, opening_only=True)
        resumed = set()
        for h in handles:
            r = self.bank[h.slot]
            if r.get("search_teacher") != "turn-consensus-v1" or not r.get("stop_turn"):
                continue
            b = r["budget"]
            start = h.slot * self.budget_cap
            ids = torch.arange(start, start + b, device="cuda")
            r["_turn_values"] = self.values[ids].cpu().numpy().copy()
            boundary = (self.stats[ids, 6] > 0) & (self.outcomes[ids] == 0)
            exhausted = boundary & (self.stats[ids, 7] >= r["depth_limit"])
            live = ids[boundary & ~exhausted]
            self.stats[ids, 6] = 0
            self.stats[ids[exhausted], 5] = 1
            r["stop_turn"] = 0
            self.root_stop_turn[h.slot] = 0
            if len(live):
                self.alive[live] = 1
                self.root_done[h.slot] = b - len(live)
                resumed.add(h.slot)
            self.completed_counts["turn_probe_roots"] += 1
        if resumed:
            self.refresh()
            handles = [h for h in handles if h.slot not in resumed]
            if not handles:
                return {}
        indices = self.upload([h.slot for h in handles], np.int64)
        width = max(self.bank[h.slot]["budget"] for h in handles)
        if all(self.bank[h.slot].get("token_training_stats") for h in handles):
            from .root_totals import training_stats

            output = {}
            for h, totals in zip(handles, training_stats(self, indices, width), strict=True):
                nonforced, forced, decisions, selections, cuts = totals
                output[h.key] = dict(simulations=self.bank[h.slot]["budget"],
                                     nonforced_decisions=nonforced, forced_actions=forced,
                                     atomic_decisions=decisions, actual_transitions=decisions-selections,
                                     depth_cuts=cuts)
            return self.release_results(handles, output)
        stats = (
            self.stats.view(self.m, self.budget_cap, STAT)[indices, :width]
            .cpu()
            .numpy()
            .view(np.uint64)
        )
        values = self.values.view(self.m, self.budget_cap)[indices, :width].cpu().numpy()
        outcomes = self.outcomes.view(self.m, self.budget_cap)[indices, :width].cpu().numpy()
        contexts = (
            self.root_inputs[indices, :64].cpu().numpy()
            if getattr(self.flat, "consumer", None) == "deck-latent-combat-v1" else None
        )
        output = {}
        for k, h in enumerate(handles):
            r = self.bank[h.slot]
            b = r["budget"]
            na = len(r["action_bits"])
            plan = dict(
                root=np.zeros(b, np.int32),
                action_index=np.asarray(r["order"], np.int32)[np.arange(b) % na],
            )
            result = self.root_result(r, plan, values[k, :b], outcomes[k, :b], stats[k, :b])
            if r.get("combat_exit_evaluator") == "hp-boss-win":
                result["value_statistic"] = "hp-boss-win"
                self.completed_counts["manual_exit_leaves"] += int(result["terminal_visits"].sum())
            if "anchor_opening" in r:
                result["value_statistic"] = "learned-hp-only"
                state = outcomes[k, :b]
                self.completed_counts["hp_only_anchor_leaves"] += int(((state == 1) | (state == 3)).sum())
                self.completed_counts["hp_only_deaths"] += int((state == 2).sum())
            if r.get("search_teacher") == "turn-consensus-v1":
                raise ValueError("unsupported turn-consensus supervision")
            if "root_logits" in r:
                result.update(root_logits=r["root_logits"], root_value=r["root_value"])
            if contexts is not None:
                result["combat_context"] = contexts[k]
            output[h.key] = result
        return self.release_results(handles, output)

    def release_results(self, handles, output):
        for h in handles:
            result = output[h.key]
            b = self.bank[h.slot]["budget"]
            result["root_generation"] = h.generation
            result["root_slot"] = h.slot
            assert (
                result.get("atomic_decisions", result["actual_transitions"]) - b
                == result["nonforced_decisions"] + result["forced_actions"]
            )
            self.completed_counts.update(
                roots=1,
                simulations=b,
                actual_transitions=result["actual_transitions"],
                nonforced=result["nonforced_decisions"],
                forced=result["forced_actions"],
                cuts=result["depth_cuts"],
            )
            self.ledger.release(h)
            self.bank[h.slot] = None
            if self.deck_consumer:
                self.dynamic_context_roots.discard(h.slot)
        self.retire_roots(output)
        return output

    def receive(self, steps=1):
        assert steps >= 0
        out = self.reap()
        if out:
            return out
        for _ in range(steps):
            if not self.active_count:
                break
            self.tick()
            out = self.reap()
            if out:
                return out
        assert out or self.active_count or not self.pending, (
            "unfinished roots with no active tasks"
        )
        return out

    def snapshot(self, selected=None, roots=False):
        mask = self.root_constructed if roots else self.constructed
        if selected is None:
            selected = torch.nonzero(mask, as_tuple=False).flatten().to(torch.int32)
        elif not isinstance(selected, torch.Tensor):
            selected = self.upload(selected, np.int32)
        count = selected.numel()
        words = self.arr((count, 8192), torch.int64)
        meta = self.arr((count, 6))
        actions = self.arr((count, 2048))
        if count:
            self.launch(
                "stream_snapshot",
                [
                    self.roots if roots else self.arena,
                    mask,
                    selected,
                    words,
                    meta,
                    actions,
                ],
                [count],
                grid=count,
            )
        return (
            words.cpu().numpy().view(np.uint64),
            meta.cpu().numpy(),
            actions.cpu().numpy().view(np.uint32),
        )

    def close(self):
        if self.closed:
            return
        assert not self.pending, "cannot silently abandon unfinished root searches"
        assert self.real_neural_rows == self.completed_counts["nonforced"]
        assert self.skipped_forced_rows == self.completed_counts["forced"]
        self.launch(
            "stream_destroy", [self.arena, self.constructed], [self.n], grid=self.n
        )
        self.launch(
            "stream_destroy", [self.roots, self.root_constructed], [self.m], grid=self.m
        )
        torch.cuda.synchronize()
        self.state_pages.close()
        self.closed = True
        self.modules.references -= 1
        if self.owns_modules:
            self.modules.close()
