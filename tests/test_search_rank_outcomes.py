import unittest

from tools.search_rank_outcomes import rank_actions, summarize


class SearchRanking(unittest.TestCase):
    def test_ties_ids_and_independent_outcomes(self):
        r = rank_actions([0.9, 0.9, 0.1], [0.1, 0.2, 0.7], [4, 2, 2])
        self.assertEqual(
            (r["pairs"], r["search_accuracy"], r["prior_accuracy"]), (2, 0.75, 0)
        )
        self.assertEqual((r["opposing_pairs"], r["opposing_search_accuracy"]), (1, 1))
        self.assertEqual(r["top_gain"], 1)
        flat = rank_actions([0, 1], [0.6, 0.4], [3, 3])
        result = summarize([dict(r, slot=0), dict(flat, slot=1)])
        self.assertEqual(result["search"]["roots"], 1)
        self.assertEqual(
            (result["top_better"], result["top_worse"], result["top_tied"]), (1, 0, 1)
        )
        self.assertEqual(result["conflicting_top"]["mean"], 0.5)
        with self.assertRaises(ValueError):
            rank_actions([1, 2], [1], [3, 4])
