"""Run the token teacher and a paired policy through the production root queue and branch pool."""

from collections import Counter
from collections.abc import Mapping

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from .dispatch import RootQueue
from .finite_plan import paired_worlds
from .inference import ObservationBuffers
from .token_leaf import read_pool_exits


class ObservationRow(Mapping):
    """Read one environment's fields on demand. A queued root owns only that row."""

    def __init__(self, batch, index):
        self.batch = batch
        self.index = index

    def __getitem__(self, key):
        return self.batch[key][self.index]

    def __len__(self):
        return len(self.batch)

    def __iter__(self):
        return iter(self.batch)

    def __reduce__(self):
        return dict, (dict(self),)


def order_request(plan, buttons, permutation, nonce, budget):
    """The native paired engine takes actions in array order, including the final partial world."""
    ids = np.asarray(buttons)
    if len(ids) != len(plan["action_bits"]) or not np.array_equal(
        np.sort(permutation), np.arange(len(ids))
    ):
        raise ValueError("invalid mapping between public buttons and native choices")
    for key in ("action_bits", "semantic"):
        plan[key] = plan[key][permutation]
    plan.update(budget=budget, worlds=paired_worlds(nonce, len(ids), budget))
    return ids[permutation]


class PairedTokenRoots:
    # The original packed-student replay requires a BF16 prefix. The entity backend uses FP32.
    bf16_prefix = True

    def teacher_precision(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16_prefix)

    def live_observations(self, chosen, owners):
        """Decode selected live native pages without consuming an action or a branch RNG draw."""
        from sts2.search.token_search import TokenLeafDecoder, TokenObservationKernels

        if self.cutoff_decoder is None:
            self.cutoff_decoder = TokenLeafDecoder("cuda")
        decoder, kernels = self.cutoff_decoder, TokenObservationKernels()
        words, meta, _ = self.pool.snapshot(chosen)
        n = len(chosen)

        def empty(*shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device="cuda")

        states = empty(n, 16864, dtype=torch.uint8)
        lanes = torch.arange(n, device="cuda", dtype=torch.int32)
        made = torch.zeros_like(lanes)
        kernels.call(
            "stream_load",
            [
                states,
                made,
                lanes,
                torch.as_tensor(words.view(np.int64), device="cuda"),
                torch.as_tensor(meta[:, 0].copy(), device="cuda"),
            ],
            n,
        )
        try:
            selection = self.pool.selection_prefix[chosen.long()].contiguous()
            counts = torch.full((n, 3), 200, dtype=torch.int32, device="cuda")
            cat = empty(n, decoder.layout["categorical_width"])
            scalars = empty(n, decoder.layout["scalar_width"], dtype=torch.float32)
            piles = empty(n, 6, decoder.layout["card_count"], dtype=torch.float32)
            bits, misc, status = empty(n, 198), empty(n, 96, dtype=torch.int64), empty(n)
            kernels.call(
                "token_frame",
                [
                    states,
                    lanes,
                    selection,
                    counts,
                    status,
                    bits,
                    cat,
                    scalars,
                    piles,
                    misc,
                    empty(n),
                    empty(n, dtype=torch.float64),
                    empty(n, 4, dtype=torch.int64),
                ],
                n,
                200,
            )
            if not (status == 4).all():
                raise ValueError("the retained cutoff page is not a live depth-200 leaf")
            obs = decoder.decode(
                self.roots,
                owners,
                scalars,
                cat,
                piles,
                misc,
                bits != -1,
                selection,
                status,
                self.roots.keys(),
            )
            return obs
        finally:
            kernels.call("token_free", [states], n)

    def cutoff_values(self, chosen, owners):
        return self.teacher._combat(self.live_observations(chosen, owners), value_only=True)[1].flatten().float()

    def complete_values(self, handles):
        """Copy public resources before each lease is released. Values never influence a sibling rollout."""
        pool = self.pool
        jobs = np.concatenate(
            [h.slot * pool.budget_cap + np.arange(pool.bank[h.slot]["budget"]) for h in handles]
        )
        target = np.concatenate(
            [
                pool.bank[h.slot]["leaf_offset"] + np.arange(pool.bank[h.slot]["budget"])
                for h in handles
            ]
        )
        jobs = pool.upload(jobs, np.int32)
        target = pool.upload(target, np.int64)
        physical = pool.job_roots[jobs.long()]
        outcomes = pool.outcomes[jobs.long()]
        won = torch.where((outcomes == 1) | (outcomes == 3))[0]
        cutoff = torch.where(outcomes == 0)[0]
        self.values[target[outcomes == 2]] = 0
        if len(won):
            chosen, source = jobs[won], physical[won]
            owners = self.owners[target[won]]
            observed = read_pool_exits(pool, chosen, source, pool.flat.input_tables.bindings,
                                       any(h.slot in pool.dynamic_context_roots for h in handles))
            self.exits.add(target[won], owners, observed)
            if self.steps % 64 == 1 and self.audit_rows is None:
                idx = torch.linspace(0, len(won) - 1, min(32, len(won)), device="cuda").long()
                self.audit_rows = target[won][idx]
                dense = {key: value[owners[idx]] for key, value in self.roots.items()}
                dense.update({key: value[idx] for key, value in observed.items()})
                with self.teacher_precision():
                    self.audit_values = self.teacher.value(dense, EXIT).flatten().float()
                self.checked_exits += len(idx)
        if len(cutoff):
            with self.teacher_precision():
                live = self.cutoff_values(jobs[cutoff], self.owners[target[cutoff]])
            self.values[target[cutoff]] = live
            pool.values[jobs[cutoff].long()] = live.to(pool.values.dtype)
        self.counts.update(search_exit=len(won), search_cutoff=len(cutoff))

    @torch.no_grad()
    def __call__(self, games, observation):
        from sts2.search.decision import root_request

        legal = observation["combat_legal"]
        self.steps += 1
        means = np.zeros_like(legal, dtype=np.float32)
        visits = np.zeros_like(legal, dtype=np.int32)
        live = (observation["phase"][:, 0] == EXIT) & ~observation["combat_exit_anchor"].any(1)
        slots = [
            s
            for s in np.flatnonzero(live & (legal.sum(1) > 1))
            if "Runic Dome" not in games[s].env.thick.gc.relic_ids()
        ]
        self.counts = Counter()
        if not slots:
            return means, visits, self.counts
        layout = tuple((key, value.shape[1:], value.dtype) for key, value in observation.items())
        if getattr(self, "_root_layout", None) != layout or len(slots) > self._root_upload.capacity:
            self._root_upload = ObservationBuffers(observation, len(legal), "cuda")
            self._root_layout = layout
        self.roots = self._root_upload.upload(observation, slots)
        self.prepare_roots(slots, observation)
        self.audit_rows = None
        requests, all_buttons, budgets, offsets = {}, [], [], []
        total = 0
        boss = observation["combat_is_boss"][slots].any(1)
        for owner, slot in enumerate(slots):
            env = games[slot].env
            budget = self.cfg.boss_budget if boss[owner] else self.cfg.normal_budget
            nonce = int(self.random.integers(2**63 - 1))
            buttons = np.flatnonzero(legal[slot])
            buttons = buttons[self.random.permutation(len(buttons))]
            plan = root_request(env, ObservationRow(observation, slot), nonce, budget,
                                boss=bool(boss[owner]), button_order=buttons.tolist(),
                                include_inventory=self.entity_bank is None)
            if not plan["eligible"]:
                raise ValueError("native dispatch and public root legality differ")
            all_buttons.append(buttons)
            budgets.append(budget)
            offsets.append(total)
            plan["leaf_offset"] = total
            plan["token_training_stats"] = True
            total += budget
            requests[owner] = plan
        self.owners = torch.repeat_interleave(torch.as_tensor(budgets, device="cuda"), output_size=total)
        self.values = torch.full((total,), torch.nan, dtype=torch.float32, device="cuda")
        # A root's hidden world and action assignments were fixed before scheduling.
        queue = RootQueue(self.pool.m)
        on_ready = getattr(self, "_on_root_results", None)
        delivery = None
        if (on_ready is not None and self.entity_bank is not None and self.batch_completed_roots
                and len(slots) <= self.pool.m):
            from .completed_roots import CompletedRoots
            delivery = CompletedRoots(self.exits, self.values, budgets)

        def send(command, rows):
            self.pool.submit(rows)

        def accept(finished):
            for result in finished.values():
                self.counts.update(
                    search_roots=1,
                    search_leaves=result["simulations"],
                    search_decisions=result["nonforced_decisions"],
                    search_transitions=result["actual_transitions"],
                    search_game_actions=result["atomic_decisions"],
                )
            queue.complete(finished, send)
            if delivery is None or not finished:
                return
            from .root_totals import action_means
            with self.teacher_precision():
                ready = delivery.receive(finished)
            if not len(ready):
                return
            owners, buttons, counts, scores = action_means(
                self.values, [offsets[i] for i in ready], [all_buttons[i] for i in ready],
                [budgets[i] for i in ready],
            )
            real_slots = np.asarray(slots)[ready]
            indices = real_slots[owners], buttons
            means[indices] = scores
            visits[indices] = counts
            if queue.outstanding:
                real_means, real_visits = means[real_slots], visits[real_slots]
                frame = self.pool.frame_pipeline
                if self.pool.active_count and frame.host_work is None:
                    # tick() submits the next device graph before servicing this
                    # callback. The real game can advance while sibling rules run.
                    frame.host_work = lambda: on_ready(real_slots, real_means, real_visits)
                else:
                    on_ready(real_slots, real_means, real_visits)

        def completed_wave():
            accept(self.pool.reap(defer_cutoffs=bool(self.pool.active_count)))

        queue.submit(requests, send)
        while queue.outstanding:
            if getattr(self, "batch_completed_roots", False) and not queue.waiting:
                # No waiting root needs a slot. Finished games keep their
                # leases and immutable final pages while the others play on.
                if self.entity_bank is not None:
                    frame = self.pool.frame_pipeline
                    frame.host_work = getattr(self, "idle_host_work", None)
                    self.idle_host_work = None
                    try:
                        if delivery is None:
                            frame.drain()
                        else:
                            frame.drain(completed_wave)
                    finally:
                        frame.host_work = None
                else:
                    while self.pool.active_count:
                        self.pool.tick()
            if queue.outstanding:
                accept(self.pool.receive())
        with self.teacher_precision():
            self.counts["search_distinct_exits"] = (self.exits.finish(self.values) if delivery is None
                                                    else delivery.finish())
        if self.audit_rows is not None:
            self.max_exit_error = max(
                self.max_exit_error,
                float((self.values[self.audit_rows] - self.audit_values).abs().max()),
            )
            if self.max_exit_error > 0.002:
                raise ValueError(f"cached exit differs from dense teacher by {self.max_exit_error}")
        if delivery is None:
            from .root_totals import action_means
            owners, buttons, counts, scores = action_means(self.values, offsets, all_buttons, budgets)
            indices = np.asarray(slots)[owners], buttons
            means[indices] = scores
            visits[indices] = counts
        self.counts["search_boss_roots"] = int(boss.sum())
        return means, visits, self.counts
