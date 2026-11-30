import unittest

import numpy as np

from summarize_native_rule_work import root_work


def record(action, loops=0, rng=0, draw=False):
    return ((0x80000000 | (int(draw) << 28) | (rng << 22) | loops) << 32) | action


class RuleWorkTest(unittest.TestCase):
    def setUp(self):
        self.rows = np.zeros((3, 5), dtype="<u8")
        self.picks = np.zeros((3, 5), dtype=np.uint8)
        # The first two leaves use the same card, then the student picks
        # a source in place and executes its forced target. Only the
        # first leaf consumes a game RNG on that final transition.
        self.rows[:2, 0] = record(3, 4)
        self.picks[:2, 1] = 13  # public button 12, hand slot 1
        self.rows[0, 2] = record(1, 8, rng=1)
        self.rows[1, 2] = record(1, 6)
        self.rows[2, 0] = record(4 << 29, 17, draw=True)

    def test_work_and_sharing(self):
        n, counts, bounds = root_work(self.rows, self.picks)
        self.assertEqual(n, 3)
        self.assertEqual(counts[0].tolist(), [4, 22, 1, 0])
        self.assertEqual(counts[4].tolist(), [1, 17, 0, 1])
        self.assertEqual(counts[7].tolist(), [2, 0, 0, 0])
        self.assertEqual(bounds.tolist(), [[2, 12], [1, 4]])

    def test_missing_or_wrong_source(self):
        for pick in (0, 8, 19):
            with self.subTest(pick=pick):
                self.picks[0, 1] = pick
                with self.assertRaises(ValueError):
                    root_work(self.rows, self.picks)

    def test_impossible_policy_and_trailing_draw(self):
        self.rows[2, 0] = record(7 << 29, 3)
        with self.assertRaises(ValueError):
            root_work(self.rows, self.picks)
        self.rows[2, 0] = record(4 << 29, 17)
        self.picks[2, 4] = 1
        with self.assertRaises(ValueError):
            root_work(self.rows, self.picks)


if __name__ == "__main__":
    unittest.main()
