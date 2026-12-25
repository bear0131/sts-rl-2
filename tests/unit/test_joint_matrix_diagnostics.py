"""Numerical invariants and negative controls for checkpoint diagnostics."""
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from matrix_diagnostics import action_attention, embedding_geometry, matrices, movement, spectrum
finally:
    sys.path.pop(0)


class MatrixChecks(unittest.TestCase):
    def test_spectrum_and_direction(self):
        self.assertEqual(spectrum(torch.zeros(2, 2))["effective"], 0)
        self.assertEqual(spectrum(torch.eye(4))["effective"], 4)
        self.assertAlmostEqual(spectrum(torch.ones(3, 7))["stable"], 1)
        d = movement(torch.eye(2), -torch.eye(2))
        self.assertAlmostEqual(d["cosine"], -1)
        self.assertAlmostEqual(d["relative"], 2)
        self.assertIsNone(movement(torch.zeros(2), torch.ones(2))["relative"])
        with self.assertRaises(ValueError):
            movement(torch.ones(2), torch.ones(3))
        with self.assertRaises(ValueError):
            spectrum(torch.ones(2))
        with self.assertRaises(ValueError):
            spectrum(torch.tensor([[float("inf")]]))

    def test_padding_and_active_rows(self):
        x = torch.tensor([[1., 2.], [1., 0.], [-1., 0.], [0., 0.]])
        stats = embedding_geometry(x, padding_idx=0)
        self.assertEqual(stats["active_rows"], 2)
        self.assertEqual(stats["mean_cosine"], -1)
        self.assertEqual(stats["centered"]["effective"], 1)
        net = nn.Sequential(nn.Embedding.from_pretrained(x, padding_idx=0), nn.Linear(2, 2))
        report = matrices(net, net.state_dict())
        self.assertEqual(report["0.weight"]["embedding"], stats)
        self.assertEqual(report["1.weight"]["movement"]["delta"], 0.)
        self.assertNotIn("1.bias", report)

    def test_attention_mask_and_prefix(self):
        blk = nn.Module()
        blk.n_heads, blk.head_dim = 2, 2
        blk.q_norm = blk.k_norm = blk.norm1 = nn.Identity()
        blk.qkv = nn.Linear(4, 12, bias=False)
        with torch.no_grad():
            blk.qkv.weight.zero_()
            blk.qkv.weight[8:].copy_(torch.eye(4))
        # 2 static tokens, 2 board tokens, 3 action slots and 1 value token.
        x = torch.ones(2, 6, 4)
        kv = torch.zeros(2, 2, 2, 2)
        mask = torch.ones(2, 1, 6, 8, dtype=torch.bool)
        mask[:, :, :, -1] = False
        mask[0, :, :, 1] = False
        mask[0, :, :, 5] = False
        sel = torch.tensor([0, 1])
        expected = torch.tensor([[4/5]*4, [5/7]*4])
        out = action_attention(blk, x, (kv, kv), mask, sel, 3, expected)
        ones = torch.ones(2, 2)
        torch.testing.assert_close(out["entropy"], ones)
        torch.testing.assert_close(sum(out[k] for k in ("prefix","player","other_state","actions")), ones)
        torch.testing.assert_close(out["prefix"], torch.tensor([[.2]*2, [2/7]*2]))
        with self.assertRaises(AssertionError):
            action_attention(blk, x, (kv, kv), mask, sel, 3, expected+1)
        with self.assertRaises(ValueError):
            action_attention(blk, x, (kv, kv), mask, sel+1, 3, expected)


if __name__ == "__main__":
    unittest.main()
