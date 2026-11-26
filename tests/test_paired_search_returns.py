"""The paired experiment changes only how visited Qs are assigned to actions."""

from types import SimpleNamespace
import unittest

import numpy as np

from tools.paired_search_returns import RootStreams, shuffle_scores, stream


class PairedSearchReturns(unittest.TestCase):
    def test_shuffle_keeps_visited_scores_and_missing_positions(self):
        means = np.asarray([0.4, 0.0, 0.4, -0.1, 0.0, 0.8], dtype=np.float32)
        visits = np.asarray([65, 0, 64, 63, 0, 64])
        mask = visits > 0
        shuffled = shuffle_scores(means, visits, stream(41, 15, 2))
        self.assertFalse(np.array_equal(shuffled, means))
        np.testing.assert_array_equal(np.sort(shuffled[mask]), np.sort(means[mask]))
        np.testing.assert_array_equal(shuffled[~mask], means[~mask])

    def test_root_draws_are_independent_of_batch_order(self):
        def draw_in_order(seeds, purpose=1):
            rs = RootStreams([SimpleNamespace(seed=s, actions=[0] * 15) for s in seeds], purpose)
            results = {
                s: (int(rs.integers(2**63 - 1)), rs.permutation(4).tolist())
                for s in seeds
            }
            rs.check()
            return results

        self.assertEqual(draw_in_order([41, 32]), draw_in_order([32, 41]))
        self.assertNotEqual(draw_in_order([41]), draw_in_order([41], 2))
        expected = stream(41, 15, 1)
        self.assertEqual(
            draw_in_order([41])[41],
            (int(expected.integers(2**63 - 1)), expected.permutation(4).tolist()),
        )


if __name__ == "__main__":
    unittest.main()
