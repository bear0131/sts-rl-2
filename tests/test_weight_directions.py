import unittest

import torch

from tools.weight_directions import compare


class WeightDirectionsTest(unittest.TestCase):
    def test_adjacent_displacements_count_a_shared_weight_once(self):
        def state(x, y):
            shared = torch.tensor([x], dtype=torch.float32)
            return {"core.context.card": shared, "core.combat.card": shared,
                    "core.combat.other": torch.tensor([y], dtype=torch.float32)}

        a, b, c = state(1, 1), state(2, 2), state(3, 1)
        result = compare(a, b, b, c)
        self.assertEqual(result["all"]["parameters"], 2)
        self.assertAlmostEqual(result["all"]["cosine"], 0.)
        self.assertAlmostEqual(result["context"]["cosine"], 1.)
        self.assertAlmostEqual(result["combat"]["cosine"], -1.)
        self.assertIsNone(compare(a, a, b, c)["all"]["cosine"])
        c["core.combat.card"] = c["core.combat.card"].clone()
        with self.assertRaisesRegex(ValueError, "tied weights differ"):
            compare(a, b, b, c)
