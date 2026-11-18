import unittest

import torch

from sts2.train import configure_learning_rate, full_search_config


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

    def test_rate_override_keeps_adam_history_and_survives_serialization(self):
        weight = torch.nn.Parameter(torch.ones(1))
        adam = torch.optim.Adam([weight], lr=5e-5)
        weight.square().sum().backward()
        adam.step()
        moment = adam.state[weight]["exp_avg"].clone()
        model = {"learning_rate": 5e-5}
        self.assertEqual(configure_learning_rate(model, adam, None), [5e-5])
        self.assertEqual(model, {"learning_rate": 5e-5})
        self.assertEqual(configure_learning_rate(model, adam, 2.5e-5), [2.5e-5])
        self.assertEqual(model["lr_schedule"]["value"], model["learning_rate"])
        restored = torch.optim.Adam([weight])
        restored.load_state_dict(adam.state_dict())
        self.assertEqual(configure_learning_rate(model, restored, None), [2.5e-5])
        self.assertTrue(torch.equal(restored.state[weight]["exp_avg"], moment))
        self.assertEqual(restored.state[weight]["step"], 1)
        with self.assertRaisesRegex(ValueError, "learning rate"):
            configure_learning_rate(model, restored, float("nan"))
