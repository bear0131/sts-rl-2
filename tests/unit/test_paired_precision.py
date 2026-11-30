import unittest

import numpy as np

from research.search.policies import PairedPrecisionPolicy
from research.search.sandbox import RootQuerySession


def allocate(values, budget):
    values = np.array(values, np.float32)
    n, w = values.shape
    session = RootQuerySession(root_id=0, n_actions=n, w_search=w, is_boss=False,
                               budget=budget, no_search_logp=np.zeros(n), meta={}, search_values=values)
    return PairedPrecisionPolicy().run(session)


class PairedPrecisionTests(unittest.TestCase):
    def test_shared_fluctuations_cancel_without_changing_teacher_means(self):
        world = np.tile([0.1, 0.8], 30)
        result = allocate([world, world + 0.2], 119)
        np.testing.assert_array_equal(result.visits, [18, 18])
        np.testing.assert_allclose(result.means, [.45, .65], atol=1e-6)
        self.assertEqual(result.leaves_used, 36)

    def test_uncertain_contrasts_and_unseen_rare_wins_finish_partial_world(self):
        for pilot in (np.zeros(18), np.tile([0., 1.], 9)):
            first = np.r_[pilot, np.ones(12)]
            result = allocate([first, np.zeros(30)], 51)
            self.assertEqual(result.leaves_used, 51)
            np.testing.assert_array_equal(result.visits, [26, 25])
            np.testing.assert_allclose(result.means, [first[:26].mean(), 0], atol=1e-6)

    def test_budget_below_action_count_or_pilot_preserves_uniform_tail(self):
        rows = np.arange(15).reshape(3, 5) / 20
        for budget, visits in [(2, [1, 1, 0]), (8, [3, 3, 2]), (15, [5, 5, 5])]:
            result = allocate(rows, budget)
            np.testing.assert_array_equal(result.visits, visits)
            for a, v in enumerate(visits):
                self.assertAlmostEqual(result.means[a], rows[a, :v].mean() if v else 0)
