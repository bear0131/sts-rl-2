"""Attribution against direct, per-field differentiation. No game or checkpoint needed."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    import readout_projection as rp
finally:
    sys.path.pop(0)


class ProjectionTests(unittest.TestCase):
    def test_compare_all_fields_with_direct_gradient(self):
        torch.manual_seed(21)
        x = torch.randn(5, 3, dtype=torch.double, requires_grad=True)
        w = torch.randn(3, 4, dtype=torch.double, requires_grad=True)
        y = (x @ w).tanh()
        v = torch.randn_like(y)
        masks = [torch.arange(4)[None].expand_as(y) == j for j in (0, 2, 3)]
        per_field = [torch.autograd.grad((y[:, j] * v[:, j]).sum(), (x, w),
                                         retain_graph=True) for j in range(4)]
        for i, (norm, credit, gram) in enumerate(rp.projection(y, (x, w), v, masks)):
            component = torch.stack([row[i].flatten() for row in per_field])
            total = component.sum(0)
            expected = component @ total / total.square().sum()
            self.assertAlmostEqual(norm, total.norm().item())
            torch.testing.assert_close(credit.sum(0), expected)
            selected = component[[0, 2, 3]]
            torch.testing.assert_close(gram, selected @ selected.T)

    def test_opposing_fields_and_guards(self):
        x = torch.tensor([[1.]], requires_grad=True)
        y = torch.cat([x, -.5 * x], dim=1)
        (_, signed, gram), = rp.projection(y, [x], torch.ones_like(y), [])
        self.assertIsNone(gram)
        self.assertEqual(signed.tolist(), [[2., -1.]])
        with self.assertRaisesRegex(ValueError, "zero total"):
            rp.projection(y, [x], torch.zeros_like(y), [])
        with self.assertRaisesRegex(ValueError, "Boolean"):
            rp.projection(y, [x], torch.ones_like(y), [torch.ones_like(y)])
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            rp.projection(y, [x], torch.full_like(y, float("nan")), [])

    def test_three_gradients(self):
        orth = rp.alignment(torch.eye(3))
        self.assertEqual(orth["cos"], [0.] * 3)
        self.assertEqual(orth["norm_over_orthogonal"], 1.)
        parallel = rp.alignment(torch.ones(3, 3, dtype=torch.double))
        self.assertEqual(parallel["cos"], [1.] * 3)
        self.assertAlmostEqual(parallel["norm_over_orthogonal"], 3. ** .5)
        self.assertIsNone(rp.alignment(torch.diag(torch.tensor([0., 1., 1.]))))
        with self.assertRaises(ValueError):
            rp.alignment(torch.eye(2))

    def test_single_enemy_can_be_in_later_slot(self):
        names = ["sum_enemy_hp", "target_hp", "n_alive_enemies", *[f"e{i}_hp" for i in range(5)]]
        x = torch.tensor([[200, 200, 1, 0, 0, 0, 200, 0]] * 7)
        x[1, [0, 1, 6]] = 199
        x[2, 2] = 2
        x[3, 3] = 1
        x[4, 1] = 180
        y = x.clone()
        y[:, [0, 1, 6]] -= 5
        y[5, 6] = 190
        valid = torch.ones_like(x, dtype=torch.bool)
        valid[6, 1] = False
        groups, masks = rp.masks_for_health(x, y, valid, names)
        self.assertEqual(groups["triple"].sum(1).tolist(), [3, 3, 0, 0, 0, 0, 0])
        self.assertEqual(groups["triplehigh"].sum().item(), 3)
        self.assertEqual([torch.nonzero(m).tolist() for m in masks],
                         [[[0, 0]], [[0, 1]], [[0, 6]]])


if __name__ == "__main__":
    unittest.main()
