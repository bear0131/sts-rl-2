import unittest

from sts2.train import full_search_config


class SearchConfiguration(unittest.TestCase):
    def test_converted_generation_and_ordinary_resume(self):
        legacy = dict(normal_budget=64, boss_budget=256)
        new = full_search_config(legacy)
        self.assertEqual((new["normal_budget"], new["boss_budget"]), (256, 1024))
        self.assertEqual(new["action_value_tolerance"], 0.005)
        self.assertNotIn("action_value_tolerance", legacy)
        saved = dict(new, action_value_tolerance=0.05)
        self.assertEqual(full_search_config(saved), saved)
        self.assertEqual(full_search_config(saved, 0.005), new)
        self.assertEqual(full_search_config(saved, 0)["action_value_tolerance"], 0)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                full_search_config(saved, invalid)
