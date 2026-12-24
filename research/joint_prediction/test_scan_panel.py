import unittest

import numpy as np
from scan_panel import summarize


class TestPanel(unittest.TestCase):
    def test_common(self):
        s=summarize(np.array([[1,2],[-2,-1],[1,2]],float))
        self.assertEqual(s["bias_flips"],2)
        self.assertEqual(s["row_wrong_both_sides_rate"],1)
        self.assertAlmostEqual(s["mean_delta_cos"],-1)
        self.assertAlmostEqual(s["common_energy_share"],1)

    def test_zero_mean_swings(self):
        s=summarize(np.array([[1,-1],[-1,1],[1,-1]],float))
        self.assertEqual(s["bias_flips"],0)
        self.assertEqual(s["row_wrong_both_sides_rate"],1)
        self.assertAlmostEqual(s["mean_delta_cos"],-1)
        self.assertAlmostEqual(s["common_energy_share"],0)

    def test_small(self):
        s=summarize(np.array([[.2],[-.2],[.2]],float))
        self.assertEqual(s["row_sign_flip_rate"],1)
        self.assertEqual(s["row_wrong_both_sides_rate"],0)
        self.assertEqual(summarize(np.zeros((3,0))),{"n":0})
        with self.assertRaises(ValueError):
            summarize(np.full((7,2),np.nan))
