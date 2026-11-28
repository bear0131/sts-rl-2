import unittest
from unittest.mock import patch

import numpy as np
import torch

from sts2.search.completed_roots import CompletedRoots
from sts2.search.token_leaf import CachedTokenExits, ExitValues


class Cache:
    def __init__(self):
        self.entries = {(55, 0.0): np.float32(12.5)}
        self.commits = []

    def keys(self, inputs):
        return [(int(scope), float(row[0])) for scope, row in zip(
            inputs["context"], inputs["resources"], strict=True)]

    def probe_arrays(self, inputs):
        return np.array([self.entries.get(k, np.nan) for k in self.keys(inputs)], np.float32)

    def forward_arrays(self, inputs, score):
        keys = self.keys(inputs)
        self.commits.append(keys)
        missing = np.array([k not in self.entries for k in keys])
        if missing.any():
            predicted = score({k: v[missing] for k, v in inputs.items()})
            self.entries.update(zip((k for k, m in zip(keys, missing) if m), predicted, strict=True))
        return np.array([self.entries[k] for k in keys], np.float32)


def block_scores(exits, features):
    outputs = []
    for rows in features.split(128):
        exits.blocks.append(rows.tolist())
        # A change to the original batch boundaries produces different values.
        outputs.append(rows[:, 1] + rows[0, 0] * 256 + rows[-1, 1] + len(rows))
    return torch.cat(outputs)


class CompletedRootTests(unittest.TestCase):
    def test_original_miss_blocks_and_lru_commit_survive_reversed_completion(self):
        budgets = [70, 80, 150, 9, 2]
        offsets = np.r_[0, np.cumsum(budgets)]

        def make():
            exits = CachedTokenExits(None, None, {}, Cache(), np.array([93, 12, 71, 55, 3]))
            exits.blocks = []
            return exits

        def add(exits, owners):
            for owner in owners:
                n = budgets[owner]
                if owner == 4:  # loss or a separately valued cutoff
                    continue
                raw = (torch.arange(n) % max(1, n - 3)).flip((0,)).float()
                if owner == 3:
                    raw.zero_()
                exits.rows.append(torch.arange(offsets[owner], offsets[owner + 1]))
                exits.features.append(torch.stack((torch.full_like(raw, owner), raw), 1))

        with patch.object(ExitValues, "score_features", block_scores):
            ref = make()
            wanted = torch.zeros(int(offsets[-1]))
            add(ref, range(5))
            count = ref.finish(wanted)
            candidate = make()
            actual = torch.zeros_like(wanted)
            stream = CompletedRoots(candidate, actual, budgets)

            def receive(ids):
                add(candidate, ids)
                return stream.receive(ids).tolist()

            self.assertEqual(receive([3, 4]), [3, 4])
            self.assertEqual(receive([2]), [])
            self.assertEqual(receive([0]), [])
            self.assertFalse(candidate.cache.commits)
            self.assertEqual(receive([1]), [0, 1, 2])
            self.assertEqual(stream.finish(), count)
            self.assertTrue(torch.equal(actual, wanted))
            self.assertEqual(candidate.blocks, ref.blocks)
            self.assertEqual(candidate.cache.commits, ref.cache.commits)
            self.assertEqual(candidate.cache.entries, ref.cache.entries)

    def test_a_full_block_can_release_its_root_with_a_later_root_still_outstanding(self):
        exits = ExitValues(None, None, {})
        exits.blocks = []
        result = torch.zeros(131)
        stream = CompletedRoots(exits, result, [128, 3])
        exits.features.append(torch.stack((torch.zeros(128), torch.arange(128).float()), 1))
        exits.rows.append(torch.arange(128))
        with patch.object(ExitValues, "score_features", block_scores):
            self.assertEqual(stream.receive([0]).tolist(), [0])
            self.assertEqual(len(exits.blocks[0]), 128)
            with self.assertRaisesRegex(RuntimeError, "unresolved"):
                stream.finish()
            self.assertEqual(stream.receive([1]).tolist(), [1])
            self.assertEqual(stream.finish(), 128)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_device_loop_yields_once_for_each_completed_budget(self):
        from sts2.search.step_kernels import compact_finish

        totals = torch.tensor([4, 0], dtype=torch.int32, device="cuda")
        state = torch.zeros(32, dtype=torch.int64, device="cuda")
        due = torch.tensor([8, 0, 12], dtype=torch.int32, device="cuda")
        done = torch.tensor([8, 5, 11], dtype=torch.int32, device="cuda")
        for tick, expected in ((13, 13), (14, 128), (15, 15)):
            state[4], state[5], state[28] = 1, tick, 128
            if tick == 15:
                done[2] = 12
            compact_finish[(1,)](totals, state, 1, 1, done, due, 3, 4)
            self.assertEqual(int(state[28].item()), expected)
        self.assertEqual(due.tolist(), [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
