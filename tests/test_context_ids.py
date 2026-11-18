import unittest
import numpy as np
from sts2.learning.update import context_chunks, context_ids, context_widths


class ContextTest(unittest.TestCase):
    def test_widths_preserve_holes_feature_only_rooms_and_partial_chunk(self):
        obs = dict(
            phase=np.zeros((1, 3, 1)),
            deck_ids=np.array([[[0, 0, 0], [3, 0, 9], [0, 0, 0]]]),
            relics=np.array([[[0, 0], [0, 2], [0, 0]]]),
            map_full_rooms=np.array([[[0, 1], [0, 0], [0, 1]]]),
            map_full_features=np.zeros((1, 3, 2, 4)),
        )
        obs["map_full_features"][0, 1, 0, 2] = -0.5
        widths = context_widths(obs)[0]
        np.testing.assert_array_equal(widths, [[1, 1, 2], [3, 2, 5], [1, 1, 2]])
        plans = list(context_chunks(np.array([5, 2, 5]), widths, 2, "cpu"))
        for (_, (first, inverse, shape)), (f, i, s) in zip(
            plans, [([1, 0], [1, 0], (3, 2, 5)), ([0], [0], (1, 1, 2))], strict=True
        ):
            np.testing.assert_array_equal(first, f)
            np.testing.assert_array_equal(inverse, i)
            self.assertEqual(shape, s)

    def test_only_merge_equal_consecutive_rows_of_the_same_game(self):
        phase = np.array([[0, 0], [1, 0], [0, 0], [0, 1]])[..., None]
        deck = np.array([[3, 3], [3, 4], [3, 4], [3, 4]])[..., None]
        maps = np.zeros((4, 2, 2, 3))
        maps[2:, 0, 1, 2] = 1
        obs = dict(phase=phase, deck=deck, maps=maps)
        np.testing.assert_array_equal(
            context_ids(obs, ("deck", "maps")), [[1, 3], [1, 4], [2, 4], [2, 4]]
        )
