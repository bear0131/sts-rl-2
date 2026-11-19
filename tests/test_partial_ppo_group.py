import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sts2.learning.update import update


class PartialPpoGroupTest(unittest.TestCase):
    def test_last_group_uses_each_available_row_and_its_actual_denominator(self):
        shape = (1, 5)
        values = np.zeros(shape, np.float32)
        obs = {k: np.zeros((*shape, 1), np.int64) for k in
               ("phase", "deck_ids", "relics", "map_full_rooms")}
        obs["map_full_features"] = np.zeros((*shape, 1, 1), np.float32)
        batch = SimpleNamespace(values=values, obs=obs, advantages=values, returns=values,
                                masks=values, actions=np.arange(5).reshape(shape), logp=values,
                                searched=np.array([[1, 0, 0, 1, 1]]), targets=values)
        core = torch.nn.Linear(1, 1, bias=False)
        core.context = SimpleNamespace(keys=())
        with torch.no_grad():
            core.weight.zero_()
        optimizer = torch.optim.SGD(core.parameters(), lr=0.1)
        seen = []
        def objective(core, obs, masks, actions, *args, teacher_scale, **kwargs):
            seen.append((actions.tolist(), teacher_scale))
            return core.weight.sum()
        settings = dict(clip_range={"value": .2}, vf_coef=1., ent_coef=0., max_grad_norm=10.,
                        deck_search_config={"coefficient": 1.})
        with patch("sts2.learning.update.loss", objective), \
             patch("sts2.learning.update.np.random.permutation", side_effect=np.arange):
            losses = update(core, optimizer, batch, settings, group=4, microbatch=2)
        self.assertEqual(seen, [([0, 1], 2.), ([2, 3], 2.), ([4], 1.)])
        self.assertEqual(len(losses), 2)
        self.assertAlmostEqual(core.weight.item(), -0.2)
