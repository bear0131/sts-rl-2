"""Timing adapter for the frozen compact combat policy with the token teacher's actual values."""

from collections import Counter

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from sts2.search.finite_plan import paired_worlds
from sts2.search.token_leaf import ExitValues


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


def exit_inputs(packed, relics, deck_misc):
    """Public inputs written by deck_anchor_inputs and deck_context_misc."""
    if packed.shape[1] != 10 + relics.shape[1]:
        raise ValueError("native exit resource width differs from the root observation")
    return dict(
        player_scalars=packed[:, :2],
        potions=packed[:, 2:7].long(),
        gold=packed[:, 7:8],
        combat_exit_anchor=packed[:, 8:10],
        relics=relics,
        relic_counters=packed[:, 10:],
        outer_deck_misc=deck_misc,
    )


class ExitScopes:
    """A persistent ID for identical static teacher inputs in each real environment."""

    def __init__(self):
        self.slots = {}
        self.serial = 0

    def select(self, slots, source, run_keys):
        ids = []
        for slot, static, keys in zip(slots, source, run_keys, strict=True):
            key = static.tobytes(), keys.tobytes()
            if slot not in self.slots or self.slots[slot][0] != key:
                self.serial += 1
                self.slots[slot] = key, self.serial
            ids.append(self.slots[slot][1])
        return np.asarray(ids, np.int64)


class CachedTokenExits(ExitValues):
    """Use the native exact-value cache across steps of the frozen teacher."""

    def __init__(self, teacher, prefix, roots, cache, scopes):
        super().__init__(teacher, prefix, roots)
        self.cache, self.scopes = cache, scopes

    def score_features(self, features):
        rows = features.cpu().numpy()
        order = np.argsort(self.scopes)
        sorted_scopes = self.scopes[order]
        evaluate = super().score_features

        def score(missing):
            owners = order[np.searchsorted(sorted_scopes, missing["context"])]
            restored = np.column_stack((owners.astype(np.float32), missing["resources"]))
            return evaluate(torch.as_tensor(restored, device=features.device)).cpu().numpy()

        scored = self.cache.forward_arrays(
            dict(context=self.scopes[rows[:, 0].astype(np.int64)], resources=rows[:, 1:]), score
        )
        return torch.as_tensor(scored, device=features.device)


class CompressedReplaySearch:
    """Run the existing fused lower inside the fixed-action benchmark only."""

    @torch.no_grad()
    def __init__(self, agent, cfg, random, generation, rank, prototype, *, cache_exits=False):
        from sts2.policy import restore_policy
        from sts2.search.combo_model import DeckWeights
        from sts2.search.combo_runtime import BattleArena, BattlePool
        from sts2.search.deck_inputs import DeckInputTables
        from sts2.search.dispatch import search_slots
        from sts2.search.upper import UpperPolicyInference

        self.cfg, self.random, self.teacher = cfg, random, agent.teacher
        self.cutoff_decoder = None
        torch.set_float32_matmul_precision("highest")
        core, _ = restore_policy(generation, rank, "cuda", optimizer=False)
        core.eval()
        self.context = UpperPolicyInference(core, "cuda", worker_snapshot=True)
        self.arena = BattleArena(cfg.slots, deck=True)
        try:
            flat = DeckWeights(core)
            flat.input_tables = DeckInputTables(core, prototype)
            flat.inference = self.context
            self.pool = BattlePool(
                self.arena,
                cfg.boss_budget,
                search_slots=search_slots(cfg.slots, calibrated=False),
                net=core.combat,
                flat=flat,
                frame=min(cfg.slots * 1024, 32768),
                tile=16384,
                step_batch=4,
            )
        except BaseException:
            self.arena.close()
            self.context.__exit__(None, None, None)
            raise
        # The real root policy lives in collect_tokens and consumes our teacher-valued search evidence.
        self.pool.frame_pipeline.score_roots = lambda handles: None
        self.pool.frame_pipeline.complete_values = self.complete_values
        self.checked_exits = 0
        self.max_exit_error = 0.0
        self.steps = 0
        self.exit_scopes = ExitScopes() if cache_exits else None
        if cache_exits and not self.context.deck.native_anchor_cache:
            raise ValueError("the native exact array cache is required")

    def close(self):
        if not self.pool.closed:
            self.pool.close()
            self.arena.close()
            self.context.__exit__(None, None, None)

    def cutoff_values(self, chosen, owners):
        """Decode the actual live leaf at the depth limit with the production token observer."""
        from sts2.search.token_search import TokenLeafDecoder, WaveKernels

        if self.cutoff_decoder is None:
            self.cutoff_decoder = TokenLeafDecoder("cuda")
        decoder, kernels = self.cutoff_decoder, WaveKernels()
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
            return self.teacher._combat(obs, value_only=True)[1].flatten().float()
        finally:
            kernels.call("token_free", [states], n)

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
            width = pool.root_relics.shape[1]
            packed = torch.empty((len(won), 10 + width), device="cuda")
            pool.frame_pipeline.modules.launch(
                "deck_anchor_inputs",
                [
                    pool.arena,
                    chosen,
                    source,
                    pool.flat.input_tables.bindings,
                    pool.root_relics,
                    pool.root_counters,
                    packed,
                ],
                [len(won)],
                (len(won) + 31) // 32,
            )
            if any(h.slot in pool.dynamic_context_roots for h in handles):
                misc = torch.empty((len(won), pool.root_misc.shape[1]), device="cuda")
                pool.frame_pipeline.modules.launch(
                    "deck_context_misc",
                    [pool.arena, chosen, source, pool.root_misc, misc],
                    [len(won), misc.shape[1]],
                    (len(won) + 31) // 32,
                )
            else:
                misc = self.roots["outer_deck_misc"][owners]
            observed = exit_inputs(packed, self.roots["relics"][owners], misc)
            self.exits.add(target[won], owners, observed)
            if self.steps % 64 == 1 and self.audit_rows is None:
                idx = torch.linspace(0, len(won) - 1, min(32, len(won)), device="cuda").long()
                self.audit_rows = target[won][idx]
                dense = {key: value[owners[idx]] for key, value in self.roots.items()}
                dense.update({key: value[idx] for key, value in observed.items()})
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    self.audit_values = self.teacher.value(dense, EXIT).flatten().float()
                self.checked_exits += len(idx)
        if len(cutoff):
            with torch.autocast("cuda", dtype=torch.bfloat16):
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
        self.roots = {
            key: torch.as_tensor(value[slots], device="cuda") for key, value in observation.items()
        }
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = self.teacher.prepare_prefix(self.roots, EXIT)
        if self.exit_scopes is None:
            self.exits = ExitValues(self.teacher, prefix, self.roots)
        else:
            scopes = self.exit_scopes.select(
                slots, prefix.source.cpu().numpy(), observation["run_keys"][slots]
            )
            self.exits = CachedTokenExits(
                self.teacher, prefix, self.roots, self.context.deck.anchor_cache, scopes
            )
        self.audit_rows = None
        requests, all_buttons, budgets = {}, [], []
        total = 0
        boss = observation["combat_is_boss"][slots].any(1)
        for owner, slot in enumerate(slots):
            env = games[slot].env
            budget = self.cfg.boss_budget if boss[owner] else self.cfg.normal_budget
            nonce = int(self.random.integers(2**63 - 1))
            obs = {key: value[slot] for key, value in observation.items()}
            plan = root_request(env, obs, nonce, budget, boss=bool(boss[owner]))
            buttons = np.flatnonzero(legal[slot])
            if (
                not plan["eligible"]
                or [i for i, _ in sorted(env._joint_policy_actions())] != buttons.tolist()
            ):
                raise ValueError("native dispatch and public root legality differ")
            buttons = order_request(
                plan, buttons, self.random.permutation(len(buttons)), nonce, budget
            )
            all_buttons.append(np.resize(buttons, budget))
            budgets.append(budget)
            plan["leaf_offset"] = total
            total += budget
            requests[owner] = plan
        owners = np.repeat(np.arange(len(slots)), budgets)
        self.owners = torch.as_tensor(owners, device="cuda")
        self.values = torch.full((total,), torch.nan, dtype=torch.float32, device="cuda")
        # A root's hidden world and action assignments were fixed before scheduling.
        for start in range(0, len(slots), self.pool.m):
            self.pool.submit(
                {k: requests[k] for k in range(start, min(start + self.pool.m, len(slots)))}
            )
            while self.pool.pending:
                for owner, result in self.pool.receive().items():
                    ids = all_buttons[owner][: len(result["action_bits"])]
                    visits[slots[owner], ids] = result["visits"]
                    self.counts.update(
                        search_roots=1,
                        search_leaves=result["simulations"],
                        search_decisions=result["nonforced_decisions"],
                        search_transitions=result["actual_transitions"],
                        search_game_actions=result["atomic_decisions"],
                    )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            self.counts["search_distinct_exits"] = self.exits.finish(self.values)
        if self.audit_rows is not None:
            self.max_exit_error = max(
                self.max_exit_error,
                float((self.values[self.audit_rows] - self.audit_values).abs().max()),
            )
            if self.max_exit_error > 0.002:
                raise ValueError(f"cached exit differs from dense teacher by {self.max_exit_error}")
        values = self.values.cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError("nonfinite token teacher search value")
        indices = np.asarray(slots)[owners], np.concatenate(all_buttons)
        sums = np.zeros_like(means, dtype=np.float64)
        np.add.at(sums, indices, values)
        np.divide(sums, visits, out=means, where=visits > 0)
        self.counts["search_boss_roots"] = int(boss.sum())
        return means, visits, self.counts
