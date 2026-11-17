import unittest
import numpy as np
from sts2.learning.update import context_ids


class ContextTest(unittest.TestCase):
    def test_only_merge_equal_consecutive_rows_of_the_same_game(self):
        phase = np.array([[0, 0], [1, 0], [0, 0], [0, 1]])[..., None]
        deck = np.array([[3, 3], [3, 4], [3, 4], [3, 4]])[..., None]
        maps = np.zeros((4, 2, 2, 3))
        maps[2:, 0, 1, 2] = 1
        obs = dict(phase=phase, deck=deck, maps=maps)
        np.testing.assert_array_equal(
            context_ids(obs, ("deck", "maps")), [[1, 3], [1, 4], [2, 4], [2, 4]]
        )
