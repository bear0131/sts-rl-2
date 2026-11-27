"""Replay original student logits by logical branch and decision, independent of slot and wave order."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

import torch
import triton
import triton.language as tl


@triton.jit
def copy_choices(LIVE, META, DISPATCH, SUMMARY, ROOT_IDS, BASE, POS, OFFSETS, TAPE,
                 SCORES, FAILED, BUDGET: tl.constexpr, MODE: tl.constexpr,
                 B: tl.constexpr, A: tl.constexpr):
    if tl.load(SUMMARY + 2) == 0:
        n = tl.load(DISPATCH)
        for first in range(tl.program_id(0) * B, n, tl.num_programs(0) * B):
            row = first + tl.arange(0, B)
            choices = tl.load(META + row * 4, row < n, 0)
            live = (row < n) & (choices > 1)
            lane = tl.load(LIVE + row, live, 0)
            owner = tl.load(ROOT_IDS + lane // BUDGET, live, 0)
            branch = tl.load(BASE + owner, live, 0) + lane % BUDGET
            cursor = tl.load(POS + branch, live, 0)
            if MODE != 0:
                base = tl.load(OFFSETS + branch, live, 0)
                limit = tl.load(OFFSETS + branch + 1, live, 0)
                within = base + cursor + choices <= limit
                if tl.sum((live & ~within).to(tl.int32), 0) != 0:
                    tl.atomic_or(FAILED, 1)
                start = tl.load(META + row * 4 + 2, live, 0)
                for index in range(0, tl.max(choices, 0), A):
                    col = index + tl.arange(0, A)
                    valid = (live & within)[:, None] & (col[None, :] < choices[:, None])
                    old = SCORES + start[:, None] + col[None, :]
                    new = TAPE + (base + cursor)[:, None] + col[None, :]
                    if MODE == 1:
                        tl.store(new, tl.load(old, valid, 0.), valid)
                    else:
                        tl.store(old, tl.load(new, valid, 0.), valid)
            tl.store(POS + branch, cursor + choices, live)


class ScoreTape:
    def __init__(self, search, budgets):
        self.search = search
        self.frame = search.pool.frame_pipeline
        self.bases = torch.tensor([0, *budgets], device='cuda', dtype=torch.int32).cumsum(0, dtype=torch.int32)
        self.positions = torch.zeros(sum(budgets), device='cuda', dtype=torch.int32)
        self.failed = self.positions.new_zeros(1)
        self.offsets = self.failed
        self.scores = self.failed.float()
        self.sizes = None

    def reset(self):
        self.positions.zero_()
        self.failed.zero_()

    def allocate(self):
        self.sizes = self.positions.clone()
        self.offsets = torch.cat((self.positions.new_zeros(1), self.sizes.cumsum(0, dtype=torch.int32)))
        self.scores = torch.empty(int(self.offsets[-1]), device='cuda', dtype=torch.float32)

    def check(self):
        if self.failed.item() or not torch.equal(self.positions, self.sizes):
            raise ValueError('a branch consumed a different number of scores')

    @contextmanager
    def mode(self, mode):
        f = self.frame
        finish = f.finish_branch_scores

        def score(rows):
            # Shared rows temporarily advertise a single choice. Restore their
            # full action counts before counting, recording, or replaying. A
            # different batch can legitimately choose different representatives.
            finish(rows)
            w = f.buffers
            copy_choices[(min(triton.cdiv(rows, 16), f.model.sms * 12),)](
                w['live'], f.pool.meta, w['dispatch'], w['summary'], self.search.entity_bank.root_ids,
                self.bases, self.positions, self.offsets, self.scores, f.pool.scores, self.failed,
                f.pool.budget_cap, mode, 16, 16)

        f.release()
        with ExitStack() as stack:
            stack.enter_context(patch.object(f, 'finish_branch_scores', score))
            if mode == 2:
                stack.enter_context(patch.object(f.model, 'execute', lambda *a, **kw: None))
            try:
                yield
            finally:
                f.release()
