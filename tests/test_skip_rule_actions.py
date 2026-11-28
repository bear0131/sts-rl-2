import unittest

import numpy as np
import torch

from tests.integration.skip_rule_actions import loop_counter, masks, pair_orders, work_masks


class ArchivedActionComparisons(unittest.TestCase):
    def test_simple_and_random_controls_skip_equal_counts_at_each_depth(self):
        active = np.ones((4, 80), dtype=bool)
        active[2, 7:] = False
        active[3] = False
        quiet = active.copy()
        quiet[:, 1::3] = False
        selected = masks(active, quiet, 568)
        for pct in (25, 50, 75, 100):
            np.testing.assert_array_equal(selected[f"simple{pct}"].sum(1), selected[f"matched{pct}"].sum(1))
            self.assertFalse(np.any(selected[f"simple{pct}"] & ~quiet))
        for previous, current in zip((25, 50, 75), (50, 75, 100)):
            self.assertFalse(np.any(selected[f"simple{previous}"] & ~selected[f"simple{current}"]))
        np.testing.assert_array_equal(selected["random100"], active)
        with self.assertRaises(ValueError):
            masks(quiet, active, 568)

    def test_rank_and_type_ablation_use_only_real_work(self):
        costs = np.zeros((2, 100), dtype=[("iterations", "<i4"), ("type", "u1")])
        costs["iterations"][0] = np.arange(100)
        costs["iterations"][1, :15] = 4
        costs["type"][0, 80:] = 4
        active = costs["iterations"] > 0
        selected = work_masks(costs, active, 568)
        for pct in (1, 10, 25, 50, 90):
            for group in ("short", "long", "random"):
                chosen = selected[f"{group}{pct}"]
                np.testing.assert_array_equal(chosen.sum(1), active.sum(1) * pct // 100)
                self.assertFalse(np.any(chosen & ~active))
        self.assertEqual(np.flatnonzero(selected["long10"][0]).tolist(), list(range(91, 100)))
        self.assertEqual(np.flatnonzero(selected["short10"][0]).tolist(), list(range(1, 10)))
        self.assertEqual(int(selected["end_turn"].sum()), 20)
        with self.assertRaises(ValueError):
            work_masks(costs, ~active, 568)

    def test_pairing_keeps_holes_singletons_and_every_action_in_its_tile(self):
        lengths = np.tile(np.arange(1, 38), (4, 1))
        lengths[1, ::5] = 0
        lengths[3] = 0
        layouts = pair_orders(lengths, 17, tile=12)
        for layout in layouts.values():
            for depth, order in enumerate(layout):
                np.testing.assert_array_equal(np.sort(order), np.arange(37))
                np.testing.assert_array_equal(order // 12, np.arange(37) // 12)
                live = lengths[depth] > 0
                np.testing.assert_array_equal(live[order], live)
                fixed = np.zeros(37, dtype=bool)
                fixed[:-1] = np.repeat(~live[:-1].reshape(-1, 2).all(axis=1), 2)
                fixed[-1] = True
                np.testing.assert_array_equal(order[fixed], np.flatnonzero(fixed))
        def gap(name):
            values = lengths[0, layouts[name][0, :-1]].reshape(-1, 2)
            return np.abs(values[:, 0] - values[:, 1]).sum()
        self.assertLess(gap("similar"), gap("mixed"))

    def test_native_loop_field_is_resolved_on_all_rows(self):
        states = torch.zeros((6, 32), dtype=torch.int32)
        counter = torch.arange(100, 106, dtype=torch.int32)
        states[:, 6] = counter
        raw = states.view(torch.uint8).flatten()
        torch.testing.assert_close(loop_counter(raw, 6, counter), counter)
        states[:, 3] = counter
        with self.assertRaises(ValueError):
            loop_counter(raw, 6, counter)
