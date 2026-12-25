"""Only the requested part of the dense combat mask may change."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from action_attention import ablate_edges, changes, readout
finally:
    sys.path.pop(0)


class MaskTests(unittest.TestCase):
    def test_what_is_removed(self):
        allow = torch.ones(2, 1, 6, 8, dtype=torch.bool)
        allow[:, :, :-1, -1] = False
        allow[:, :, :2, 4:7] = False
        allow[:, :, -1, 4:7] = False
        allow[1, :, :, 6] = False
        original = allow.clone()
        for mode in ["none", "others", "all", "self"]:
            m = ablate_edges(allow, 3, mode)
            expected = allow.clone()
            for k in range(3):
                for j in range(3):
                    if mode == "all" or (mode == "self" and k == j) or (mode == "others" and k != j):
                        expected[:, :, 2+k, 4+j] = False
            self.assertTrue(torch.equal(expected, m))
            self.assertTrue(torch.equal(original, allow))
        with self.assertRaises(ValueError):
            ablate_edges(allow, 3, "unknown")
        with self.assertRaises(ValueError):
            ablate_edges(original.logical_not(), 3, "all")

    def test_singletons_and_ties(self):
        base = dict(policy=torch.tensor([[.8, .2], [1., 0.]]), value=torch.ones(2, 1),
                    pred=torch.tensor([[5., 2.], [1., 1.]]))
        test = dict(base, policy=torch.tensor([[.2, .8], [1., 0.]]),
                    pred=torch.tensor([[5.51, 3.], [1., 1.]]))
        multi = torch.tensor([True,False])
        valid = torch.ones(2, 2, dtype=torch.bool)
        moving = valid.clone()
        moving[0, 1] = False
        args = multi, base["pred"], valid, moving
        r = changes(base, test, *args, single_invariant=True)
        self.assertEqual(r["top_change"].sum(), 1)
        self.assertEqual(r["changed_base"].sum(), 1)
        self.assertEqual(r["changed_new"].sum(), 0)
        self.assertEqual(r["unchanged_n"].sum(), 1)
        self.assertAlmostEqual(float(r["tv"].sum()), .6)
        test["pred"][1, 1] += 1
        with self.assertRaises(ValueError):
            changes(base, test, *args, single_invariant=True)
        with self.assertRaises(ValueError):
            changes(base, dict(test, value=base["value"]+1), *args, single_invariant=False)

    def test_exception_removes_hooks(self):
        class Fail(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = torch.nn.ModuleList([torch.nn.Identity()])

            def forward_combat_prior(self, prefix, obs):
                raise RuntimeError("failure during forward")
        model = Fail().eval()
        obs = {"legal_verb": torch.ones(1, 3)}
        with self.assertRaisesRegex(RuntimeError, "failure during forward"):
            readout(model, None, obs, torch.zeros(1, dtype=torch.long), [0], "others")
        self.assertFalse(model.blocks[0]._forward_hooks)
        self.assertFalse(model.blocks[0]._forward_pre_hooks)


if __name__ == "__main__":
    unittest.main()
