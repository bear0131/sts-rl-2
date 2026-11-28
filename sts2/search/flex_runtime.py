from .run_device import artifact_directory
from pathlib import Path
import sys, os, ctypes, json, hashlib, collections

P = artifact_directory()
from .flex_adapter import *

P = artifact_directory()


class BattleModules:
    def __init__(self, *, deck=False):
        from .run_device import initialize

        initialize()
        self.handles = []
        self.funcs = {}
        self.references = 0
        self.closed = False
        self.identity = {}
        build = json.loads((P / "build.json").read_text())
        self.training_battle = build.get("training_battle", False)
        from .artifacts import battle_layout, branch_layout
        expected_layout = battle_layout(build)
        self.deck_consumer = deck
        for kind, directory, names, probe in [
            (
                "observer",
                P,
                ["search_observe", "pool_layout", "pool_inventory_slots"],
                "observer_layout",
            ),
            (
                "rules",
                P,
                [
                    "stream_clear",
                    "stream_load",
                    "stream_start",
                    "stream_begin",
                    "stream_apply",
                    "stream_snapshot",
                    "stream_destroy",
                    "battle_step",
                    "battle_drop",
                    "battle_copy",
                    "battle_keys",
                    "packed_clear",
                    "packed_start",
                    "packed_begin",
                    "packed_apply",
                    "packed_snapshot",
                    "packed_destroy",
                    "packed_apply_dynamic",
                    "chain_step_layout",
                ],
                "rules_layout",
            ),
        ]:
            from .artifacts import binary

            if kind == "observer":
                names = ["pool_inventory_slots"]
                if deck:
                    names += ["deck_anchor_inputs", "deck_context_misc"]
            else:
                names = names + ["paired_pcg_probe"]
            path, digest = binary(kind)
            handle = ptr()
            check(
                lib.cuModuleLoad(ctypes.byref(handle), str(path).encode()),
                "load " + kind,
            )
            self.handles.append(handle)
            for name in names + [probe, "packed_layout"]:
                f = ptr()
                check(
                    lib.cuModuleGetFunction(ctypes.byref(f), handle, name.encode()),
                    name,
                )
                self.funcs[name] = f
            if kind == "rules" and deck:
                for first, *rest in (("packed_player_actions", "packed_turn_actions", "packed_resume_turns"),
                                     ("packed_route_decisions", "packed_settle_turns", "packed_finish_decisions")):
                    worker = ptr()
                    status = lib.cuModuleGetFunction(ctypes.byref(worker), handle, first.encode())
                    if status == 500:
                        continue
                    check(status, first)
                    self.funcs[first] = worker
                    for name in rest:
                        worker = ptr()
                        check(lib.cuModuleGetFunction(ctypes.byref(worker), handle, name.encode()), name)
                        self.funcs[name] = worker
                    break
                if "packed_player_actions" in self.funcs:
                    prepare = ptr()
                    status = lib.cuModuleGetFunction(ctypes.byref(prepare), handle, b"packed_select_events")
                    if status == 0:
                        self.funcs["packed_select_events"] = prepare
                    elif status != 500:
                        check(status, "select player events")
                advance, resume = ptr(), ptr()
                status = lib.cuModuleGetFunction(ctypes.byref(advance), handle, b"packed_advance_decisions")
                if status == 0:
                    check(lib.cuModuleGetFunction(ctypes.byref(resume), handle, b"packed_resume_decisions"), "resume pending decisions")
                    self.funcs.update(packed_advance_decisions=advance, packed_resume_decisions=resume)
                elif status != 500:
                    check(status, "advance decisions")
                select, apply = ptr(), ptr()
                status = lib.cuModuleGetFunction(ctypes.byref(select), handle, b"packed_select_dynamic")
                if status == 0:
                    check(lib.cuModuleGetFunction(ctypes.byref(apply), handle, b"packed_apply_selected"), "grouped rule application")
                    self.funcs.update(packed_select_dynamic=select, packed_apply_selected=apply)
                elif status != 500:  # CUDA_ERROR_NOT_FOUND on older builds
                    check(status, "grouped rule selection")
                seed, siblings = ptr(), ptr()
                if lib.cuModuleGetFunction(ctypes.byref(seed), handle, b"packed_seed_worlds") == 0:
                    check(lib.cuModuleGetFunction(ctypes.byref(siblings), handle, b"packed_start_siblings"), "paired branches")
                    self.funcs.update(packed_seed_worlds=seed, packed_start_siblings=siblings)
            out = torch.empty(2, dtype=torch.int64, device="cuda")
            address = ptr(out.data_ptr())
            args = (ptr * 1)(ctypes.cast(ctypes.byref(address), ptr))
            check(
                lib.cuLaunchKernel(
                    self.funcs.pop(probe),
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    ptr(torch.cuda.current_stream().cuda_stream),
                    args,
                    None,
                ),
                "ABI",
            )
            layout = out.cpu().tolist()
            assert layout == expected_layout, (layout, expected_layout)
            if self.identity:
                assert layout == self.identity["observer"]["abi_layout"]
            mode = torch.empty(3, dtype=torch.int64, device="cuda")
            address = ptr(mode.data_ptr())
            args = (ptr * 1)(ctypes.cast(ctypes.byref(address), ptr))
            check(
                lib.cuLaunchKernel(
                    self.funcs.pop("packed_layout"),
                    1,
                    1,
                    1,
                    1,
                    1,
                    1,
                    0,
                    ptr(torch.cuda.current_stream().cuda_stream),
                    args,
                    None,
                ),
                "packed addressing ABI",
            )
            assert mode.cpu().tolist() == [1, layout[0], 8]
            self.identity[kind] = dict(
                cubin_sha256=digest, abi_layout=layout, chain_addressing_version=1
            )
            if kind == "rules":
                step = torch.empty(3, dtype=torch.int64, device="cuda")
                address = ptr(step.data_ptr())
                args = (ptr * 1)(ctypes.cast(ctypes.byref(address), ptr))
                check(
                    lib.cuLaunchKernel(
                        self.funcs.pop("chain_step_layout"),
                        1,
                        1,
                        1,
                        1,
                        1,
                        1,
                        0,
                        ptr(torch.cuda.current_stream().cuda_stream),
                        args,
                        None,
                    ),
                    "chain-step ABI",
                )
                self.identity[kind].update(branch_layout(layout[0], step.cpu().tolist()))

    def close(self):
        if self.closed:
            return
        assert self.references == 0
        torch.cuda.synchronize()
        for h in reversed(self.handles):
            check(lib.cuModuleUnload(h), "unload stream")
        self.handles.clear()
        self.closed = True


class BattleArena:
    upload = StreamingPool.upload
    launch = ScoringPool.launch
    snapshot = StreamingPool.snapshot

    def __init__(self, capacity, modules=None, *, deck=False):
        assert capacity > 0
        self.m = self.n = capacity
        self.modules = BattleModules(deck=deck) if modules is None else modules
        self.owns_modules = modules is None
        assert not self.modules.closed
        self.modules.references += 1
        self.funcs = self.modules.funcs
        self.closed = False
        self.arr = lambda shape, dtype=torch.int32: torch.empty(
            shape, dtype=dtype, device="cuda"
        )
        self.arena = self.arr(
            (capacity, self.modules.identity["rules"]["abi_layout"][0]), torch.uint8
        )
        self.roots = self.arena
        self.constructed = self.arr((capacity,)).zero_()
        self.root_constructed = self.constructed
        self.epochs = self.arr((capacity,), torch.int64).zero_()
        self.revisions = self.arr((capacity,), torch.int64).zero_()
        self.last_epochs = [0] * capacity
        self.versions = {}

    def validate(self, index, epoch, revision):
        assert (
            not self.closed
            and 0 <= index < self.m
            and self.versions.get(index) == (epoch, revision)
        ), (index, epoch, revision, self.versions.get(index))

    def load(self, rows):
        assert not self.closed
        if not rows:
            return {}
        for i, s in rows.items():
            assert type(i) == int and 0 <= i < self.m
            assert (
                s["portable"]
                and s["input_state"] in (1, 2)
                and s["outcome"] == 0
                and len(s["words"]) <= 8192
            )
        ids = self.upload(list(rows), np.int32)
        words = np.zeros((len(rows), 8192), np.uint64)
        lengths = []
        for k, (i, s) in enumerate(rows.items()):
            words[k, : len(s["words"])] = s["words"]
            lengths.append(len(s["words"]))
        self.launch(
            "stream_load",
            [
                self.arena,
                self.constructed,
                ids,
                self.upload(words),
                self.upload(lengths, np.int32),
            ],
            [len(rows)],
            grid=len(rows),
        )
        epochs = []
        for i in rows:
            self.last_epochs[i] += 1
            self.versions[i] = (self.last_epochs[i], 0)
            epochs.append(self.last_epochs[i])
        indices = ids.long()
        self.epochs.index_copy_(0, indices, self.upload(epochs, np.uint64))
        self.revisions[indices] = 0
        return {i: self.versions[i] for i in rows}

    def step(self, rows):
        assert not self.closed
        if not rows:
            return
        for i, (epoch, revision, bits) in rows.items():
            self.validate(i, epoch, revision)
            assert 0 <= bits < 2**32
        n = len(rows)
        ids = self.upload(list(rows), np.int32)
        epochs = self.upload([v[0] for v in rows.values()], np.uint64)
        revs = self.upload([v[1] for v in rows.values()], np.uint64)
        bits = self.upload([v[2] for v in rows.values()], np.uint32)
        self.launch(
            "battle_step",
            [
                self.arena,
                self.constructed,
                self.epochs,
                self.revisions,
                ids,
                epochs,
                revs,
                bits,
            ],
            [n],
            grid=n,
        )
        for i, (ep, rev, _) in rows.items():
            self.versions[i] = (ep, rev + 1)

    def drop(self, indices):
        assert not self.closed
        indices = list(indices)
        assert len(set(indices)) == len(indices)
        for i in indices:
            assert i in self.versions
        if indices:
            self.launch(
                "battle_drop",
                [self.arena, self.constructed, self.upload(indices, np.int32)],
                [len(indices)],
                grid=len(indices),
            )
        for i in indices:
            del self.versions[i]

    def keys(self, indices):
        ids = list(indices)
        for i in ids:
            assert i in self.versions
        if not ids:
            return []
        keys = self.arr((len(ids), 2048), torch.int64)
        counts = self.arr((len(ids),))
        self.launch(
            "battle_keys",
            [self.arena, self.constructed, self.upload(ids, np.int32), keys, counts],
            [len(ids)],
            grid=len(ids),
        )
        k = keys.cpu().numpy().view(np.uint64)
        ns = counts.cpu().tolist()
        return [row[:n].copy() for row, n in zip(k, ns)]

    def close(self):
        if self.closed:
            return
        self.launch(
            "stream_destroy", [self.arena, self.constructed], [self.m], grid=self.m
        )
        torch.cuda.synchronize()
        self.versions.clear()
        self.closed = True
        self.modules.references -= 1
        if self.owns_modules:
            self.modules.close()


class BattlePool(CollectionPool):
    def __init__(self, mirror, budget_cap=1000, *, search_slots=None, **kw):
        assert "modules" not in kw
        capacity = mirror.m if search_slots is None else search_slots
        if not 1 <= capacity <= mirror.m:
            raise ValueError("invalid physical search slot count")
        super().__init__(capacity, budget_cap, modules=mirror.modules, **kw)
        self.mirror = mirror
        self.ordered_semantic = self.arr((self.m, self.action_width), torch.int64)
        self.root_executed = self.arr((self.n,))
        if self.deck_consumer:
            self.anchor_projections = [None] * self.m
            stride = self.roots.numel() * self.roots.element_size() // self.m
            self.root_addresses = (
                torch.arange(self.m, device="cuda", dtype=torch.int64) * stride
                + self.roots.data_ptr()
            )

    def submit(self, rows):
        assert not self.closed
        if not rows:
            return {}
        # Entity students receive the run inventory through the teacher K/V
        # and the resource tables. Their native packer consumes no inventory rows.
        needs_inventory = getattr(self.flat, "prefix_bank", None) is None
        # Validate every root before claiming or modifying any owned slot.
        for r in rows.values():
            stop_turn = r.get("stop_turn", 0)
            if type(stop_turn) is not int or not 0 <= stop_turn < 2**31:
                raise ValueError(
                    "search turn horizon requires a nonnegative native turn"
                )
            if stop_turn and (
                not self.deck_consumer or r.get("value_target") != "pre-reward-anchor"
            ):
                raise ValueError(
                    "search turn horizon requires the current value consumer"
                )
            if r.get("search_teacher") not in (None, "turn-consensus-v1"):
                raise ValueError("unknown full480 teacher observation contract")
            if r.get("search_teacher") and (
                not self.deck_consumer
                or r.get("value_target") != "pre-reward-anchor"
                or (r["budget"] // len(r["action_bits"]) >= 4 and not stop_turn)
            ):
                raise ValueError(
                    "turn consensus requires a natural-turn probe and full anchor returns"
                )
            if self.deck_consumer:
                from .finite_plan import PAIRED_TERMINAL

                assert self.modules.deck_consumer and r["contract"] == PAIRED_TERMINAL
                assert len(r["worlds"]) == (
                    r["budget"] + len(r["action_bits"]) - 1
                ) // len(r["action_bits"]) and r["worlds"].shape[1:] == (5,)
                assert r["temperature"] == 1.0 and np.array_equal(
                    r["order"], np.arange(len(r["action_bits"]))
                )
            if "mirror" in r:
                self.mirror.validate(*r["mirror"])
            else:
                assert (
                    r["eligible"]
                    and r["snapshot"]["portable"]
                    and r["snapshot"]["input_state"] in (1, 2)
                )
            assert (
                r["snapshot"]["input_state"] in (1, 2)
                and r["snapshot"]["outcome"] == 0
                and len(r["semantic"]) == len(r["action_bits"])
            )
            assert (
                1 <= r["budget"] <= self.budget_cap
                and 0 <= r["depth_limit"] <= 200
                and r["max_hp"] > 0
            )
            assert np.isfinite(r["temperature"]) and r["temperature"] > 0
            na = len(r["action_bits"])
            assert 1 <= na <= self.action_width and sorted(r["order"]) == list(
                range(na)
            )
            assert len(r["snapshot"]["words"]) <= 8192
            if needs_inventory:
                inv = r["inventory"]
                assert set(inv) == {"ids", "zones", "monsters", "numbers"}
                assert len(inv["ids"]) == len(inv["zones"]) == len(inv["monsters"]) == len(inv["numbers"])
        handles = self.ledger.claim(rows.keys())
        try:
            self.prepare_pages(handles, rows)
        except BaseException:
            for h in handles:
                self.ledger.release(h)
            raise
        root_ids = self.upload([h.slot for h in handles], np.int32)
        indices = root_ids.long()
        count = len(handles)
        if self.deck_consumer:
            from sts2.game import encode

            values = list(rows.values())
            self.root_stop_turn.index_copy_(
                0,
                indices,
                self.upload([r.get("stop_turn", 0) for r in values], np.int32),
            )
            anchors = None
            token_policy = self.flat.consumer == "token-playout"
            if token_policy:
                context = None
            elif getattr(self.flat, "prefix_bank", None) is not None:
                context = self.root_inputs.new_zeros((count, 68))
                context[:, 64:] = self.upload([np.concatenate((r["observation"]["run_keys"],
                    r["observation"]["ascension"])) for r in values], np.float32)
            elif "context_inputs" in values[0]:
                context = self.upload([r["context_inputs"] for r in values], np.float32)
            else:
                data = {
                    key: np.stack([r["observation"][key] for r in values])
                    for key in self.flat.core.context.keys
                }
                combat, anchors = self.flat.inference.search_context_arrays(data)
                extra = self.upload(
                    [
                        np.concatenate(
                            (
                                r["observation"]["run_keys"],
                                r["observation"]["ascension"],
                            )
                        )
                        for r in values
                    ],
                    np.float32,
                )
                context = torch.cat(
                    (torch.as_tensor(combat, device=extra.device), extra), 1
                )
            for i, h in enumerate(handles):
                self.anchor_projections[h.slot] = (
                    anchors[i].copy()
                    if anchors is not None and self.flat.inference.deck.worker_snapshot
                    else None
                )
            if context is not None:
                self.root_inputs.index_copy_(0, indices, context)
                self.chain_inputs.view(self.m, self.budget_cap, 68).index_copy_(
                    0, indices, context[:, None, :].expand(-1, self.budget_cap, -1)
                )
            width = max(len(r["worlds"]) for r in values)
            worlds = np.zeros((count, width, 5), np.uint64)
            for j, r in enumerate(values):
                worlds[j, : len(r["worlds"])] = r["worlds"]
            self.paired_words[:, :width].index_copy_(0, indices, self.upload(worlds))
            dynamic = [
                bool(
                    np.any(
                        r["observation"]["deck_ids"]
                        == encode._card_id_idx("Ritual Dagger")
                    )
                )
                for r in values
            ]
            # The token student checks its own cached K/V against public fields.
            # Both value heads need the native permanent-card reader at the exit.
            if not token_policy:
                self.context_roots.index_copy_(0, indices, self.upload(dynamic, np.int32))
            self.dynamic_context_roots.update(
                h.slot for h, changed in zip(handles, dynamic) if changed
            )
            self.root_misc.index_copy_(
                0,
                indices,
                self.upload(
                    [r["observation"]["outer_deck_misc"] for r in values], np.float32
                ),
            )
            for name, key, dtype in [
                ("root_prefix", "prefix", np.int32),
                ("root_relics", "relics", np.int32),
                ("root_counters", "relic_counters", np.float32),
            ]:
                getattr(self, name).index_copy_(
                    0, indices, self.upload([r[key] for r in values], dtype)
                )
        self.launch(
            "stream_clear",
            [self.arena, self.constructed, self.alive, root_ids],
            [count, self.budget_cap],
            grid=count * self.budget_cap,
        )
        if needs_inventory:
            self.grow_inventory(max(len(r["inventory"]["ids"]) for r in rows.values()))
        entries = list(zip(handles, rows.values()))
        # The native kernels index each row through its own action count.
        width = max(len(r["action_bits"]) for _, r in entries)
        ordered = np.zeros((count, width), np.uint32)
        semantics = np.zeros((count, width), np.uint64)
        imported = []
        mirrored = []
        for k, (h, r) in enumerate(entries):
            self.bank[h.slot] = r
            ordered[k, : len(r["order"])] = np.asarray(r["action_bits"], np.uint32)[
                r["order"]
            ]
            semantics[k, : len(r["order"])] = np.asarray(r["semantic"], np.uint64)[
                r["order"]
            ]
            (mirrored if "mirror" in r else imported).append(k)
        if imported:
            lengths = [len(entries[k][1]["snapshot"]["words"]) for k in imported]
            stride = max(lengths)
            host_words = np.zeros((len(imported), stride), np.uint64)
            destination = []
            for j, k in enumerate(imported):
                h, r = entries[k]
                w = r["snapshot"]["words"]
                host_words[j, : len(w)] = w
                destination.append(h.slot)
            uploaded = self.upload(host_words)
            if stride < 8192:
                # The reader consumes lengths[k] words at a fixed device stride.
                # Only the occupied host prefix needs to cross PCIe.
                staging = getattr(self, "_snapshot_staging", None)
                if staging is None or staging.shape[0] < len(imported):
                    staging = self._snapshot_staging = uploaded.new_empty((self.m, 8192))
                staging[:len(imported), :stride].copy_(uploaded)
                uploaded = staging
            self.launch(
                "stream_load",
                [
                    self.roots,
                    self.root_constructed,
                    self.upload(destination, np.int32),
                    uploaded,
                    self.upload(lengths, np.int32),
                ],
                [len(imported)],
                grid=len(imported),
            )
        if mirrored:
            source = [entries[k][1]["mirror"] for k in mirrored]
            destination = [entries[k][0].slot for k in mirrored]
            self.launch(
                "battle_copy",
                [
                    self.mirror.arena,
                    self.mirror.constructed,
                    self.mirror.epochs,
                    self.mirror.revisions,
                    self.upload([v[0] for v in source], np.int32),
                    self.upload([v[1] for v in source], np.uint64),
                    self.upload([v[2] for v in source], np.uint64),
                    self.roots,
                    self.root_constructed,
                    self.upload(destination, np.int32),
                ],
                [len(mirrored)],
                grid=len(mirrored),
            )
        self.ordered_semantic[:, :width].index_copy_(0, indices, self.upload(semantics))
        for name, key, dtype in [
            ("root_nonce", "nonce", np.uint64),
            ("budgets", "budget", np.int32),
            ("root_boss", "boss", np.int32),
            ("root_maximum", "max_hp", np.int32),
            ("root_limits", "depth_limit", np.int32),
            ("temperatures", "temperature", np.float64),
        ]:
            getattr(self, name).index_copy_(
                0, indices, self.upload([r[key] for r in rows.values()], dtype)
            )
        self.action_counts.index_copy_(
            0,
            indices,
            self.upload([len(r["action_bits"]) for r in rows.values()], np.int32),
        )
        self.root_generation.index_copy_(
            0, indices, self.upload([h.generation for h in handles], np.uint64)
        )
        self.root_done[indices] = 0
        self.ordered_bits[:, :width].index_copy_(0, indices, self.upload(ordered))
        if needs_inventory:
            self.deck.index_copy_(0, indices, self.upload([r["master_deck_size"] for r in rows.values()], np.int32))
            for k, (name, tail, dtype) in enumerate([
                ("ids", (), np.int32), ("zones", (), np.int32),
                ("monsters", (), np.int32), ("numbers", (16,), np.float32),
            ]):
                v = np.zeros((count, self.I) + tail, dtype)
                for j, r in enumerate(rows.values()):
                    v[j, : len(r["inventory"][name])] = r["inventory"][name]
                self.inv[k].index_copy_(0, indices, self.upload(v))
            self.inv[4].index_copy_(
                0, indices, self.upload([len(r["inventory"]["ids"]) for r in rows.values()], np.int32)
            )
            self.launch("pool_inventory_slots", self.inv + [self.inv_slots], [self.m, self.I], grid=self.m)
        self.launch(
            "stream_start",
            [
                self.roots,
                self.arena,
                root_ids,
                self.job_generation,
                self.root_generation,
                self.root_nonce,
                self.budgets,
                self.action_counts,
                self.ordered_bits,
                self.stats,
                self.constructed,
                self.alive,
                self.world_seeds,
                self.policy_seeds,
                self.initial_bits,
            ],
            [count, self.budget_cap, self.action_width],
            grid=count * self.budget_cap,
        )
        if self.deck_consumer:
            if not hasattr(self, "step_status"):
                self.refresh()
            self.frame_pipeline.score_roots(handles)
        self.launch(
            "stream_begin",
            [
                self.arena,
                root_ids,
                self.budgets,
                self.initial_bits,
                self.stats,
                self.alive,
                self.outcomes,
                self.values,
                self.root_boss,
                self.root_maximum,
                self.root_limits,
                self.root_done,
                self.ordered_semantic,
                self.action_counts,
                self.root_executed,
            ],
            [count, self.budget_cap, self.action_width],
            grid=count * self.budget_cap,
        )
        self.refresh()
        return {h.key: h for h in handles}
