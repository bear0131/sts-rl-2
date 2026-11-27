"""Supply the token student's public observations and scores to the existing StepPipeline."""

from collections import Counter

import numpy as np
import torch

from .shared_policy import token_representatives
from .step_pipeline import StepPipeline
from .token_branch_frame import TokenBranchFrame
from .token_leaf import read_pool_exits


class TokenPolicyFrame(StepPipeline):
    """The existing step driver calls the new model between its prepare and apply operations."""

    def __init__(self, pool, search):
        from .deck_inputs import native_input_lookups

        if pool.modules.training_battle:
            raise ValueError("Training-battle pages require the entity playout student")
        self.pool, self.search = pool, search
        self.F = pool.frame_cap
        self.counts = Counter()
        self.inference_stream = torch.cuda.Stream()
        self.observe_graph = self.apply_graph = None
        self.buffers = {
            "live": pool.arr(self.F), "worlds": pool.arr(self.F), "dispatch": pool.arr(1),
            "summary": pool.arr(10).zero_(),
        }
        self.owners = pool.arr(pool.m, torch.long)
        self.exit_tables = native_input_lookups(search.decoder.lut, self.owners.device)
        self.exit_bindings = self.owners.new_tensor([v.data_ptr() for v in self.exit_tables.values()])
        layout = search.decoder.layout
        size, actions = self.F, 198
        self.raw = (pool.arr((size, layout["scalar_width"]), torch.float32),
                    pool.arr((size, layout["categorical_width"])),
                    pool.arr((size, 6, layout["card_count"]), torch.float32),
                    pool.arr((size, 96), torch.int64), pool.arr((size, actions)), pool.arr(size))
        pool.bits = pool.arr((size, actions))
        pool.scores = pool.arr((size, actions), torch.float32)
        self.button_ids = pool.arr((size, actions)).zero_()

    def score_roots(self, handles):
        p = self.pool
        self.owners[p.upload([h.slot for h in handles], np.int64)] = p.upload(
            [h.key for h in handles], np.int64)

    def observe(self, live, dispatch, *, exits=False, capacity=None):
        p = self.pool
        scalar, cat, piles, misc, dense, status = self.raw
        self.search.native.call("token_pool_observe", [
            p.arena, live, dispatch, p.selection_prefix, p.meta, p.bits, self.button_ids,
            dense, cat, scalar, piles, misc, status,
        ], self.F if capacity is None else capacity, int(exits))

    def observe_frame(self):
        self.prepare_frame()
        self.observe(self.buffers["live"], self.buffers["dispatch"])
        n = self.pool.meta[:self.F, 0]
        summary = self.buffers["summary"]
        summary[0] = n.sum()
        summary[9] = (n > 1).sum()

    def ensure_step_graph(self):
        if self.observe_graph is not None:
            return
        p = self.pool
        p.step_status[2].zero_()
        try:
            self.observe_frame()
            self.apply_frame()
            torch.cuda.synchronize()
            self.observe_graph, self.apply_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.observe_graph):
                self.observe_frame()
            with torch.cuda.graph(self.apply_graph):
                self.apply_frame()
        finally:
            p.step_status[2].fill_(1)
        self.counts["step_captures"] += 1

    def replay_step(self):
        self.observe_graph.replay()
        p, branch = self.pool, self.search
        active = torch.where(p.meta[:self.F, 0] > 1)[0]
        duplicate = None
        chosen = active
        if len(active) >= 256:
            jobs = self.buffers["live"][active].long()
            owners = self.owners[p.job_roots[jobs].long()]
            representatives = token_representatives(active, owners, p.selection_prefix[jobs], self.raw)
            duplicate = representatives != torch.arange(len(active), device=active.device)
            chosen = active[~duplicate]
        self.search.counts["search_shared_student_rows"] += len(active) - len(chosen)
        self.search.counts["search_computed_student_rows"] += len(chosen)
        for ix in chosen.split(branch.frame_size):
            if not len(ix):
                continue
            jobs = self.buffers["live"][ix].long()
            owners = self.owners[p.job_roots[jobs].long()]
            bucket = branch.frame_bucket(len(ix))
            if bucket not in branch.native_frames:
                branch.native_frames[bucket] = TokenBranchFrame(
                    bucket, self.raw, branch.decoder, branch.frame_roots, tuple(branch.frame_roots))
            frame = branch.native_frames[bucket]
            frame.load(self.raw, ix, owners, p.selection_prefix[jobs])
            obs = frame.prepare(branch.fast, branch.student, branch.bound_prefix)
            logits = self.search.score_student(branch.bound_prefix, obs, owners)
            p.scores[ix] = logits.gather(1, self.button_ids[ix].long()).float()
        if len(chosen) != len(active):
            p.scores[active[duplicate]] = p.scores[active[representatives[duplicate]]]
        self.apply_graph.replay()

    def complete_values(self, handles):
        p, search = self.pool, self.search
        offsets = [np.arange(p.bank[h.slot]["budget"]) for h in handles]
        jobs = p.upload(np.concatenate([x + h.slot * p.budget_cap for h, x in zip(handles, offsets)]), np.int32)
        target = p.upload(np.concatenate([x + p.bank[h.slot]["leaf_offset"] for h, x in zip(handles, offsets)]), np.int64)
        dynamic_deck = any(h.slot in p.dynamic_context_roots for h in handles)
        outcome = p.outcomes[jobs.long()]
        search.values[target[outcome == 2]] = 0
        for cutoff, mask in ((False, (outcome == 1) | (outcome == 3)), (True, outcome == 0)):
            selected = torch.where(mask)[0]
            search.counts["search_cutoff" if cutoff else "search_exit"] += len(selected)
            for ix in selected.split(128 if cutoff else self.F):
                n = len(ix)
                if not n:
                    continue
                lanes = jobs[ix].contiguous()
                physical = p.job_roots[lanes.long()]
                owners = self.owners[physical.long()]
                if cutoff:
                    self.observe(lanes, lanes.new_tensor([n]), exits=True, capacity=n)
                    f, c, piles, misc, bits, status = (v[:n] for v in self.raw)
                    decoder = search.decoder
                    obs = decoder.decode(search.roots, owners, f, c, piles, misc, bits != -1,
                                         p.selection_prefix[lanes.long()], status, search.roots.keys())
                    value = search.teacher._combat(obs, value_only=True)[1].flatten()
                    search.values[target[ix]] = value.to(search.values.dtype)
                    p.values[lanes.long()] = value.to(p.values.dtype)
                else:
                    obs = read_pool_exits(p, lanes, physical, self.exit_bindings, dynamic_deck)
                    search.exits.add(target[ix], owners, obs)

    def refresh_contexts(self, selected=None):
        # A permanent state change travels with the decoded branch into the token scorer.
        # The scorer compares it to the actual teacher prefix before reusing its keys.
        pass

    def release(self):
        for graph in (self.observe_graph, self.apply_graph):
            if graph is not None:
                graph.reset()
        self.observe_graph = self.apply_graph = None

    def close(self):
        self.release()
        self.search = self.pool = None
