"""Precision and HP-column controls without a simulator or trained parameters."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    import health_response as hr
finally:
    sys.path.pop(0)


class HealthResponseTests(unittest.TestCase):
    def setUp(self):
        self.hp = np.array([200, 500], dtype=np.float32)
        self.mx = np.array([230, 900], dtype=np.float32)
        self.logs = np.log1p(np.arange(501, dtype=np.float32)) / 7
        self.slot = np.array([2, 0])
        f = np.zeros((2, 5, 63), dtype=np.float32)
        for i, k in enumerate(self.slot):
            n = self.hp[i]
            f[i, k, :8] = [1., 1., n/200., self.logs[int(n)], self.mx[i]/200.,
                           np.log1p(self.mx[i])/7, n/self.mx[i], 1.]
        self.f = f

    def test_log_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "panel.npz"
            np.savez(p, ex__enemy_flt=self.f)
            log_values = hr.public_log_values([p])
            np.testing.assert_array_equal(log_values[self.hp.astype(int)], self.logs[self.hp.astype(int)])
            self.assertTrue(np.isnan(log_values[199]))
            self.f[1, 0, 3] += .01
            np.savez(p, ex__enemy_flt=self.f)
            with self.assertRaisesRegex(ValueError, "encoding"):
                hr.public_log_values([p])

    def test_edit_only_live_slot_and_consistent_columns(self):
        original = self.f.copy()
        np.testing.assert_array_equal(hr.edit(self.f, self.slot, self.hp, self.logs, 0), original)
        dec = hr.edit(self.f, self.slot, self.hp, self.logs, 1)
        np.testing.assert_array_equal(self.f, original)
        np.testing.assert_array_equal(np.transpose((dec != original).nonzero()),
                                      [[0, 2, 2], [0, 2, 3], [0, 2, 6], [1, 0, 2], [1, 0, 3], [1, 0, 6]])
        np.testing.assert_allclose(dec[np.arange(2), self.slot, 2]*200, self.hp-1)
        np.testing.assert_allclose(dec[np.arange(2), self.slot, 6]*self.mx, self.hp-1)
        self.logs[200] = np.nextafter(self.logs[200], np.float32(2))
        with self.assertRaisesRegex(ValueError, "No-op"):
            hr.edit(self.f, self.slot, self.hp, self.logs, 0)
        self.logs[199] = np.nan
        with self.assertRaisesRegex(ValueError, "missing"):
            hr.edit(self.f, self.slot, self.hp, self.logs, 1)

    def test_filter_before_selection(self):
        names = ["sum_enemy_hp", "p_turn", "n_alive_enemies", *[f"e{i}_hp" for i in range(5)]]
        x = np.array([[200, 1, 1, 0, 0, 200, 0, 0]] * 8)
        x[2, 3] = 90
        x[3, [0, 5]] = 190
        self.logs[189] = np.nan
        y = x.copy()
        y[4, 1] += 1
        y[5, 0] = 0
        y[7, 0] -= 10
        mask = np.ones_like(x, dtype=bool)
        mask[6, 0] = False
        ds = dict(obs=dict(legal_verb=np.array([[1], [0], [1], [1], [2], [2], [2], [2]])),
                  act_idx=np.zeros(8, dtype=int))
        ids, slots = hr.choose(ds, x, y, mask, names, self.logs, 1, 73)
        np.testing.assert_array_equal(ids, [0, 7])
        np.testing.assert_array_equal(slots, [2, 2])

    def test_response_is_not_absolute_accuracy(self):
        r = hr.summarize(np.array([99.8, 108.2]), np.array([98.9, 107.1]), np.array([102., 110.]))
        self.assertEqual(r["natural_exact"], 0.)
        self.assertEqual(r["rounded_one"], 1.)
        self.assertAlmostEqual(r["mean_response"], 1.)

    def test_round_each_estimate_before_subtracting(self):
        # Both pairs were observed on the held-out R11040 HP panel.
        a = np.array([503.5703125, 927.4995727539062])
        b = np.array([503.43524169921875, 926.5022583007812])
        r = hr.summarize(a, b, np.array([504., 927.]))
        self.assertEqual(r["natural_exact"], 1.)
        self.assertEqual(r["rounded_one"], 0.5)
        self.assertEqual(r["response_within_0_1"], 0.5)
        self.assertEqual(r["rounded_one_outside_0_1"], 1)
        self.assertEqual(r["rounded_miss_within_0_1"], 1)
        self.assertAlmostEqual(r["response_mae"], 1. - (a - b).mean())
        r = hr.summarize(np.array([4.5, 5.5]), np.array([3.5, 4.5]), np.array([4., 6.]))
        self.assertEqual(r["rounded_one"], 0.)
        self.assertEqual(r["response_within_0_1"], 1.)

    def test_hp_and_other_columns_are_complementary(self):
        x = torch.linspace(1.003, 3.001, 2 * 189).view(1, 2, 189)
        before = x.clone()
        hp = hr.gate_round(x, "round_gate_hp")
        rest = hr.gate_round(x, "round_gate_other")
        one = hr.gate_round(x, "round_gate_current")
        which = torch.zeros(189, dtype=torch.bool)
        which[[2, 3, 6, 65, 66, 69, 128, 129, 132]] = True
        self.assertTrue(torch.equal(hp, torch.where(which, x.bfloat16().float(), x)))
        self.assertTrue(torch.equal(rest, torch.where(which, x, x.bfloat16().float())))
        self.assertTrue(torch.equal(one[..., 2], x[..., 2].bfloat16().float()))
        self.assertTrue(torch.equal(one[..., 3:], x[..., 3:]))
        self.assertTrue(torch.equal(hr.gate_round(x, "fp16_round_gate"), x.half().float()))
        self.assertTrue(torch.equal(x, before))
        with self.assertRaises(ValueError):
            hr.gate_round(x[..., :99], "round_gate_hp")
        with self.assertRaises(ValueError):
            hr.gate_round(x.half(), "round_gate_hp")

    def test_rounding_after_projection_not_before_it(self):
        model = torch.nn.Module()
        proj = model.enemy_proj = torch.nn.Module()
        layer = proj.flt_proj = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            layer.weight.fill_(1.003)
        x = torch.tensor([[1.003]])
        before = layer(x)
        with hr.precision(model, "round_enemy_out") as mixed:
            self.assertFalse(mixed)
            self.assertTrue(torch.equal(layer(x), before.bfloat16().float()))
            self.assertFalse(torch.equal(layer(x), before))
        self.assertTrue(torch.equal(layer(x), before))
        with self.assertRaises(ValueError):
            with hr.precision(model, "round_numeric_out"):
                pass

    def test_only_round_requested_combat_residual(self):
        from types import SimpleNamespace

        class Block(torch.nn.Module):
            def forward_varlen(self, x, meta):
                return x + 0.0025

        model = torch.nn.Module()
        model.blocks = torch.nn.ModuleList(Block() for _ in range(8))
        model.enemy_proj = torch.nn.Linear(1, 1)
        model.blocks[0].use_bf16_gemm = True
        original = torch.tensor([1.004])

        def run(combat):
            current = original
            for block in model.blocks:
                current = block.forward_varlen(current, SimpleNamespace(has_prefix=combat))
            return current

        before = run(True)
        for which in (0, 1, 4, 8, None):
            key = "round_each_residual" if which is None else f"round_l{which}"
            expected = original
            for i in range(9):
                if i:
                    expected = expected + .0025
                if which is None or which == i:
                    expected = expected.bfloat16().float()
            with hr.precision(model, key) as mixed:
                self.assertFalse(mixed)
                self.assertFalse(model.blocks[0].use_bf16_gemm)
                self.assertTrue(torch.equal(run(True), expected))
                self.assertTrue(torch.equal(run(False), before))
            self.assertTrue(model.blocks[0].use_bf16_gemm)
            self.assertTrue(torch.equal(run(True), before))
            self.assertTrue(all("forward_varlen" not in b.__dict__ for b in model.blocks))

        with self.assertRaisesRegex(RuntimeError, "Did not observe"):
            with hr.precision(model, "round_l4"):
                run(False)
        with self.assertRaisesRegex(ValueError, "FP32"):
            with hr.precision(model, "round_l0"):
                model.blocks[0].forward_varlen(original.half(), SimpleNamespace(has_prefix=True))
        self.assertTrue(torch.equal(run(True), before))

    def test_precision_is_restored_on_exception(self):
        model = torch.nn.Module()
        proj = model.enemy_proj = torch.nn.Module()
        layer = proj.flt_proj = torch.nn.Module()
        layer.use_bf16_gemm = True
        layer.lin_path = torch.nn.Identity()
        x = torch.tensor([1.00003])
        with self.assertRaisesRegex(RuntimeError, "done"):
            with hr.precision(model, "round_linear") as mixed:
                self.assertFalse(mixed)
                self.assertFalse(layer.use_bf16_gemm)
                torch.testing.assert_close(layer.lin_path(x), x.bfloat16().float())
                raise RuntimeError("done")
        self.assertTrue(layer.use_bf16_gemm)
        self.assertTrue(torch.equal(layer.lin_path(x), x))
        with hr.precision(model, "enemy_fp32") as mixed:
            self.assertTrue(mixed)
            self.assertIn("forward", proj.__dict__)
        self.assertNotIn("forward", proj.__dict__)


if __name__ == "__main__":
    unittest.main()
