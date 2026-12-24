import tempfile
import unittest
from pathlib import Path

import numpy as np

import packing_response as probe
from health_response import trunk_precision


class PackingTests(unittest.TestCase):
    def test_shuffles_and_inverse(self):
        rng = [np.random.default_rng(4), np.random.default_rng(8)]
        trials = dict(probe.orders(13, 5, 12, rng))
        rows = np.arange(13) * 3
        self.assertTrue(np.array_equal(trials["base"], trials["repeat"]))
        self.assertFalse(np.array_equal(trials["shuffle1"], trials["shuffle2"]))
        for i in range(0, 13, 5):
            sl = slice(i, i + 5)
            np.testing.assert_array_equal(np.sort(trials["within"][sl]), trials["base"][sl])
        for perm in trials.values():
            np.testing.assert_array_equal(probe.restore(rows[perm], perm), rows)
        for bad in (np.zeros(13, dtype=int), np.arange(12), np.arange(13, dtype=float)):
            with self.assertRaises(ValueError):
                probe.restore(rows, bad)
        with self.assertRaises(ValueError):
            probe.restore(np.array([3.0, np.nan]), np.array([1, 0]))

    def test_directions_and_rounding_boundary(self):
        y = np.array([420, 9, 7, 3, 5])
        a = np.array([420.51123, 9, 8, 3, 7.0])
        b = np.array([420.49652, 8.4, 6, 3.5 - 1.e-8, 7.4])
        r = probe.summarize(a, np.stack([b, a]), y)
        self.assertAlmostEqual(r["flips"], 0.3)
        self.assertAlmostEqual(r["mixed_correct"], 0.4)
        self.assertAlmostEqual(r["always_correct"], 0.2)
        self.assertAlmostEqual(r["exact"], r["alternative_exact"])
        for key in ("lost", "gained", "wrong_changed"):
            self.assertAlmostEqual(r[key], 0.1)
        for invalid in (y + 0.5, y[:3], y * np.nan):
            with self.assertRaises(ValueError):
                probe.summarize(a, b[None], invalid)

    def test_high_single_enemy_rows_before_splitting(self):
        names = ["sum_enemy_hp"] + [f"e{i}_hp" for i in range(5)]
        x = np.array([[200, 200, 0], [201, 0, 201], [190, 190, 0],
                      [300, 150, 150], [400, 400, 0]])
        x = np.pad(x, ((0, 0), (0, 3)))
        y, mask = x.copy(), np.ones_like(x)
        mask[-1, 0] = 0
        y[1, 0] -= 10
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / "panel.npz"

            def write(game):
                np.savez(p, first_seed=900, games=2, ex_cur=x, ex_nxt=y, ex_mask=mask, ex_game_id=game)
            write([1, 0, 1, 1, 0])
            seeds, part = probe.eligible(p, "ex", names, len(x))
            self.assertEqual(list(seeds), [900, 901])
            np.testing.assert_array_equal(part["game_seed"], [901, 900])
            np.testing.assert_array_equal(part["row"], [0, 1])
            np.testing.assert_array_equal(part["target"], [200, 191])
            write([0, 2, 0, 1, 0])
            with self.assertRaises(ValueError):
                probe.eligible(p, "ex", names, len(x))


try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "PyTorch required")
class TrunkTests(unittest.TestCase):
    def test_restores_all_flags_on_error(self):
        from types import SimpleNamespace

        class Net:
            training = False
            fp32_res_stream = False

            def _prefix_stack(self):
                return "prefix"

            def _decision_stack(self):
                return "decision"

        net = Net()
        net.blocks = [SimpleNamespace(fp32_res_stream=False, _infer_fwd_rms384=True)
                      for _ in range(8)]
        with self.assertRaisesRegex(ValueError, "FP32 CUDA"):
            with trunk_precision(net, True):
                self.assertTrue(net.fp32_res_stream)
                self.assertTrue(all(b.fp32_res_stream and not b._infer_fwd_rms384 for b in net.blocks))
                net._prefix_stack(torch.zeros(4).bfloat16())
        self.assertFalse(net.fp32_res_stream)
        self.assertTrue(all(not b.fp32_res_stream and b._infer_fwd_rms384 for b in net.blocks))
        self.assertEqual(net._prefix_stack(), "prefix")
        self.assertEqual(net._decision_stack(), "decision")
        net._compiled_varlen_prefix_blocks = object()
        with self.assertRaisesRegex(ValueError, "eager"):
            with trunk_precision(net, False):
                self.fail("compiled path must fail closed")
