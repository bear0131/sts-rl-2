import unittest

import numpy as np

from sts2.learning.returns import completed_episode_reward_sum


class EpisodeRewards(unittest.TestCase):
    def test_cross_round_rewards_settle_once_and_exclude_time_limits(self):
        running = np.array([.5, 1.])
        lengths = np.array([2, 3])
        starts = np.array([[False, False], [False, True]])
        finished = np.array([True, False])
        events = [dict(slot=1, rollout_step=0, truncated=True),
                  dict(slot=0, rollout_step=1, truncated=False)]
        total = completed_episode_reward_sum(
            np.array([[.1, .8], [1., .25]]), starts, finished, events, running, lengths)
        self.assertAlmostEqual(total, 1.6)
        np.testing.assert_allclose(running, [0, .25])
        np.testing.assert_array_equal(lengths, [0, 1])
        total = completed_episode_reward_sum(
            np.array([[.5, .5]]), finished[None], np.array([False, True]),
            [dict(slot=1, rollout_step=0, truncated=False)], running, lengths)
        self.assertAlmostEqual(total, .75)
        np.testing.assert_allclose(running, [.5, 0])
        np.testing.assert_array_equal(lengths, [1, 0])
