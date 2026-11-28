"""Start the next real step's paired branches in retired slots of the current arena."""

from copy import copy, deepcopy
from types import SimpleNamespace

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from .root_ledger import RootLedger


class SuccessorOpenings:
    """Only a contiguous prefix has a provable position in the archived rank RNG."""

    def __init__(self, search, build, submit):
        self.search, self.build, self.submit = search, build, submit
        self.next_step = 0
        self.view = self.ready = None
        self.stream = torch.cuda.Stream()
        self.plans = {}
        self.receipts = []
        self.coverage = []
        self.adopted = self.adopted_leaves = 0

    # The callback may run inside a captured frame's inference context. Its
    # storage is also mutated by the following ordinary no-grad admission.
    @torch.inference_mode(False)
    @torch.no_grad()
    def offer(self, games, advanced, observations, live_rows):
        search = self.search
        pool = search.pool
        if pool is None or not pool.pending:
            return
        if self.next_step != search.steps + 1:
            if self.plans:
                raise RuntimeError("previous successor roots were not consumed")
            self.next_step = search.steps + 1
            self.cursor = self.leaf_offset = 0
            self.rng = deepcopy(search.random)
            self.published = set()
        self.published.update(slot for slot, (_, _, term, trunc, _) in advanced.items() if not term and not trunc)
        requests = {}
        while self.cursor < len(games) and self.cursor in advanced:
            slot = self.cursor
            obs, _, terminated, truncated, _ = advanced[slot]
            if terminated or truncated:
                break  # The ordinary collector owns episode reset.
            if obs is None:
                published = {slot: observations[slot]}
                live_rows.publish([slot], games, published)
                obs = published[slot]
            env = games[slot].env
            buttons = np.flatnonzero(obs["combat_legal"])
            eligible = (obs["phase"][0] == EXIT and not obs["combat_exit_anchor"].any()
                        and len(buttons) > 1 and "Runic Dome" not in env.thick.gc.relic_ids())
            if eligible:
                owner = len(self.plans)
                # The ordinary whole-rank admission claims slots in this same order.
                if owner in pool.page_leases:
                    break
                nonce = int(self.rng.integers(2**63 - 1))
                ordered = buttons[self.rng.permutation(len(buttons))].tolist()
                boss = bool(obs["combat_is_boss"].any())
                budget = search.cfg.boss_budget if boss else search.cfg.normal_budget
                plan = self.build(env, obs, nonce, budget, boss=boss, button_order=ordered, include_inventory=False)
                plan.update(leaf_offset=self.leaf_offset, token_training_stats=True)
                requests[owner] = plan
                self.plans[owner] = (slot, ordered, plan)
                self.leaf_offset += budget
            self.cursor += 1
        if not requests:
            return
        # Old compaction may still be running. The newly opened rows have their
        # own alive and completion flags until the next step claims their leases.
        self.stream.wait_stream(torch.cuda.default_stream())
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            if self.view is None:
                view = self.view = copy(pool)
                view.alive = torch.zeros_like(pool.alive)
                view.root_done = torch.zeros_like(pool.root_done)
                view.page_leases = {}
                view.ledger = RootLedger(pool.m)
                view.dynamic_context_roots = set()
                view._snapshot_staging = None
                view.frame_pipeline = SimpleNamespace(score_roots=lambda handles: None)
                view.refresh = lambda: None
            view = self.view
            for owner in requests:
                view.ledger.generations[owner] = pool.ledger.generations[owner]
            handles = self.submit(view, requests)
            if any(h.slot != owner for owner, h in handles.items()):
                raise RuntimeError("next-step root occupied an unexpected physical slot")
            prior = list(pool.ledger.pending.values())
            indices = pool.upload([h.slot for h in prior], np.int64)
            prior_budgets = [int(pool.bank[h.slot]["budget"]) for h in prior]
            # Sample on the opening's stream, after the original first rule for every leaf.
            completed = pool.root_done.index_select(0, indices)
            self.receipts.append((self.next_step, list(requests), prior_budgets, completed))
            self.ready = self.stream.record_event()

    def admit(self, pool, requests):
        if self.next_step != self.search.steps:
            return self.submit(pool, requests)
        prefix = 0
        while prefix in self.published:
            prefix += 1
        published = [r for r in requests.values() if r["observation"].index in self.published]
        ordered = [r for r in published if r["observation"].index < prefix]
        self.coverage.append(dict(step=self.next_step, total=len(requests), published=len(published), prefix=len(ordered),
                                  opened=len(self.plans), next_leaves=sum(r["budget"] for r in requests.values()),
                                  published_leaves=sum(r["budget"] for r in published),
                                  prefix_leaves=sum(r["budget"] for r in ordered)))
        if not self.plans:
            return self.submit(pool, requests)
        if pool.pending:
            raise RuntimeError("cannot adopt a successor into an unfinished previous step")
        owners = list(self.plans)
        if list(requests)[:len(owners)] != owners:
            raise RuntimeError("next-step prefix differs from the ordinary root list")
        for owner, (slot, order, plan) in self.plans.items():
            actual = requests[owner]
            if not (actual["observation"].index == slot and int(actual["nonce"]) == int(plan["nonce"])
                    and actual["budget"] == plan["budget"] and actual["leaf_offset"] == plan["leaf_offset"]
                    and actual["prefix"] == plan["prefix"] and actual["boss"] == plan["boss"]
                    and all(np.array_equal(actual[key], plan[key]) for key in ("action_bits", "semantic", "worlds"))
                    and np.array_equal(actual["snapshot"]["words"], plan["snapshot"]["words"])):
                raise RuntimeError(f"early search input differs at step {self.next_step} slot {slot}")
        torch.cuda.current_stream().wait_event(self.ready)
        view = self.view
        if sorted(pool.ledger.free)[:len(owners)] != owners or any(
            view.ledger.pending[k].slot != k or view.ledger.pending[k].generation != pool.ledger.generations[k] + 1
            or k not in view.page_leases or k in pool.page_leases for k in owners
        ):
            raise RuntimeError("physical slot generation changed before adoption")
        handles = pool.ledger.claim(owners)
        for h in handles:
            pool.page_leases[h.slot] = view.page_leases.pop(h.slot)
            pool.bank[h.slot] = requests[h.key]
            view.ledger.release(h)
        indices = pool.upload(owners, np.int64)
        active = view.alive.view(pool.m, pool.budget_cap)
        pool.alive.view(pool.m, pool.budget_cap).index_copy_(0, indices, active.index_select(0, indices))
        active.index_fill_(0, indices, 0)
        pool.root_done.index_copy_(0, indices, view.root_done.index_select(0, indices))
        pool.dynamic_context_roots.update(view.dynamic_context_roots)
        view.dynamic_context_roots.clear()
        pool.frame_pipeline.score_roots(handles)  # Original next-step teacher prefix is now bound.
        self.adopted += len(handles)
        self.adopted_leaves += sum(requests[h.key]["budget"] for h in handles)
        self.plans.clear()
        rest = {k: r for k, r in requests.items() if k >= len(handles)}
        result = {h.key: h for h in handles}
        if rest:
            result.update(self.submit(pool, rest))
        else:
            pool.refresh()
        return result

    def report(self):
        if self.plans or (self.view is not None and self.view.page_leases):
            raise RuntimeError("unconsumed next-step opening")
        waves = []
        for step, owners, budgets, done in self.receipts:
            done = done.tolist()
            waves.append(dict(step=step, roots=len(owners), unfinished=sum(x < b for x,b in zip(done,budgets,strict=True)),
                              remaining_leaves=sum(b-x for x,b in zip(done,budgets,strict=True))))
        return dict(adopted=self.adopted, leaves=self.adopted_leaves, waves=waves, coverage=self.coverage)
