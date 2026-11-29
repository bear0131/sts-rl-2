import unittest

import numpy as np

from tools.recover_round_568_actors import recover_slot


def game(seed, actions):
    return {"backend_seed": seed, "actions": [{"kind": "thin", "action": a} for a in actions]}


class RecoverActorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.PCG64(12)
        self.start = rng.state
        self.raw = rng.random_raw(3)
        self.end = rng.state

    def test_uninterrupted_journal(self):
        raw, actions = recover_slot(self.start, self.end, game(4, [0]), game(4, [0, 7, 0, 3]), 3)
        np.testing.assert_array_equal(raw, self.raw)
        np.testing.assert_array_equal(actions, [7, 0, 3])

    def test_reset_keeps_only_suffix(self):
        for journal, expected in [([4, 5], [-1, 4, 5]), ([], [-1, -1, -1])]:
            with self.subTest(journal=journal):
                _, actions = recover_slot(self.start, self.end, game(4, [1]), game(5, journal), 3)
                np.testing.assert_array_equal(actions, expected)

    def test_rejects_wrong_stream_and_corrupt_journals(self):
        for end, closed in [(self.start, game(2, [])), (self.end, game(1, [5, 3, 2, 1])),
                            (self.end, game(2, [198])), (self.end, game(2, [1, 2, 3, 4]))]:
            with self.subTest(closed=closed), self.assertRaises(ValueError):
                recover_slot(self.start, end, game(1, [0]), closed, 3)
