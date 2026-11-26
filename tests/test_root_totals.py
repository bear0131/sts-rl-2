import unittest
from importlib.util import find_spec
from types import SimpleNamespace

import numpy as np
import torch


@unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "requires CUDA and Triton")
class PairedRootTotals(unittest.TestCase):
    def test_active_compaction_across_tiles_keeps_order_and_dirty_boundary(self):
        from sts2.search.step_pipeline import compact

        n = 8192
        active = torch.arange(1, 5001, 3, device="cuda", dtype=torch.int32)
        kept = active[active % 7 != 0]
        def pool():
            def zeros(length, dtype=torch.int32):
                return torch.zeros(length, device="cuda", dtype=dtype)
            obj = SimpleNamespace(n=n, budget_cap=512, deck_consumer=True, live=zeros(n),
                                  logical_ids=zeros(n), step_candidates=zeros(n), context_dirty=zeros(n),
                                  alive=zeros(n), step_prefix=zeros(n), step_totals=zeros(16),
                                  step_status=zeros(32, torch.int64))
            obj.live[:len(active)] = active
            obj.alive[kept.long()] = 1
            obj.context_dirty[kept[-1].long()] = 1
            obj.step_status[0] = len(active)
            obj.step_status[4] = 1
            return obj
        full, sparse = pool(), pool()
        compact(full)
        compact(sparse, 2048)
        torch.testing.assert_close(full.step_status, sparse.step_status)
        self.assertEqual(int(sparse.step_status[0]), len(kept))
        self.assertEqual(int(sparse.step_status[27]), 1)
        torch.testing.assert_close(sparse.live[:len(kept)], kept)
        torch.testing.assert_close(sparse.logical_ids[:len(kept)], kept // 512)

    def test_partial_worlds_and_widely_separated_values(self):
        from sts2.search.root_totals import action_means

        buttons = [np.array([12, 0, 6]), np.array([8, 2, 1, 4]), np.array([7])]
        budgets = [8, 2, 4]
        leaves = np.array([.25, .5, .75, -.5, 1, 0, .125, .875, 1, -1, 1.e20, 1, -1.e20, 1], np.float32)
        values = torch.as_tensor(leaves, device="cuda")
        roots, ids, visits, means = action_means(values, [0, 8, 10], buttons, budgets)
        np.testing.assert_array_equal(roots, [0, 0, 0, 1, 1, 2])
        np.testing.assert_array_equal(ids, [12, 0, 6, 8, 2, 7])
        np.testing.assert_array_equal(visits, [3, 3, 2, 1, 1, 4])
        np.testing.assert_array_equal(means, np.float32([-.125/3, 2.375/3, .375, 1, -1, .25]))
        values[9] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            action_means(values, [0, 8, 10], buttons, budgets)

    def test_training_counters_ignore_padding_and_released_slots(self):
        from sts2.search.root_totals import training_stats

        stats = np.arange(3*7*12, dtype=np.int64).reshape(3, 7, 12) + 2**32
        outcomes = np.arange(21, dtype=np.int32).reshape(3, 7) % 4
        def as_gpu(x):
            return torch.as_tensor(x, device="cuda")
        pool = SimpleNamespace(stats=as_gpu(stats.reshape(-1, 12)), outcomes=as_gpu(outcomes.ravel()),
                               budgets=as_gpu([5, 1, 7]), budget_cap=7)
        wanted = []
        for slot, budget in [(2, 7), (0, 5)]:
            sums = stats[slot, :budget].sum(0)
            wanted.append([*sums[[1, 2, 7, 11]], int(sum(outcomes[slot, :budget] == 0))])
        self.assertEqual(training_stats(pool, as_gpu([2, 0]), 7), wanted)
