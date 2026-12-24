"""Pair two inference paths on the same samples and optionally the same model."""
import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from paired_accuracy import compare
finally:
    sys.path.pop(0)


class PrecisionCompare(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.panel = self.base / "sample.npz"
        self.names = ["p_block", "p_dex", "p_frail", "sum_enemy_hp"] + [f"e{j}_hp" for j in range(5)]
        cur = np.zeros((4, len(self.names)), np.float32)
        cur[:, 3:5] = np.array([610, 200, 50, 400])[:, None]
        self.y = cur.copy()
        self.y[:, 3:5] -= 2
        mask = np.zeros_like(cur)
        mask[:3, 3] = 1
        np.savez(self.panel, first_seed=900, games=2, truncations=0, ex_cur=cur, ex_nxt=self.y,
                 ex_mask=mask, ex_game_id=[0, 1, 0, 1])
        self.reference = self.y.copy()
        self.reference[[0, 2], 3] += 1
        self.store("bf", self.reference)
        self.store("fp32_float", self.y)

    def store(self, mode, value, h="a", tag=None):
        np.savez(self.base / f"sample_ex_raw_{mode}.npz", pred=value, model="raw", arm="ex",
                 names=self.names, model_sha=h * 64, precision=tag or mode,
                 panel_sha=hashlib.sha256(self.panel.read_bytes()).hexdigest())

    def compare(self, same=True, **kwargs):
        return compare([self.panel], "ex", self.base, self.base, "raw", new_precision="fp32_float",
                       precision="bf", same_weights=same, **kwargs)

    def test_modes_and_thresholds(self):
        r = self.compare()
        self.assertIsNone(r["precision"])
        self.assertEqual(r["inference_precisions"], ["bf", "fp32_float"])
        high = r["metrics"]["changed/single_ge200"]
        self.assertEqual((high["n"], high["games"], high["fixed"], high["broken"]), (2, 2, 1, 0))
        self.assertEqual(high["diff_pp"], 50.)
        self.assertEqual(self.compare(tolerance=1)["metrics"]["changed"]["diff_pp"], 0.)
        original = compare([self.panel], "ex", self.base, self.base, "raw", "bf")
        self.assertEqual(original["precision"], "bf")

    def test_mislabelled_predictions(self):
        self.store("fp32_float", self.y, tag="bf")
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            self.compare()

    def test_training_vs_inference(self):
        self.store("fp32_float", self.y, h="c")
        with self.assertRaisesRegex(ValueError, "identical"):
            self.compare()
        self.assertEqual(self.compare(same=False)["metrics"]["changed"]["fixed"], 2)
