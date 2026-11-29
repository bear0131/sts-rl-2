import unittest

import numpy as np

from tools.count_target_searches import count


class TargetSearchTests(unittest.TestCase):
    def test_pairs_require_two_observed_searches_in_the_same_slot(self):
        search = np.array([[1, 1], [1, 0], [0, 1], [1, 1]], dtype=bool)
        boss = np.array([[1, 0]] * 4, dtype=bool)
        card = np.array([[1, 0], [0, 4], [0, 0], [0, 1]])
        potion = np.array([[0, 0], [2, 0], [0, 0], [0, 0]])
        actions = np.array([[72, 24], [1, 3], [0, 6], [0, 1]])
        legal = np.array([[2, 3], [3, 1], [1, 2], [3, 2]])
        result = count(search, boss, card, potion, legal, actions, 256, 1024)
        self.assertEqual(result["roots"], 6)
        self.assertEqual(result["target_roots"], 3)
        self.assertEqual(result["target_roots_at_window_start"], 1)
        self.assertEqual(result["back_to_back_searches"], 2)
        self.assertEqual(result["second_root_leaves"], 1280)
        self.assertEqual(result["forced_target_steps"], 1)
        self.assertEqual(result["leaves"], 3840)
        self.assertEqual(result["paired_worlds"], 1538)
        self.assertEqual(result["repeated_world_initializations"], 2302)
        actions[2, 1] = 1
        with self.assertRaisesRegex(ValueError, "preceding"):
            count(search, boss, card, potion, legal, actions, 256, 1024)
