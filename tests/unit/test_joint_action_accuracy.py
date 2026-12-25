"""Prediction denominators are actions, even if several HP slots encode one change."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/joint_prediction"))
try:
    from action_accuracy import count_actions, evaluate, summarize
finally:
    sys.path.pop(0)


class ActionAccuracyTests(unittest.TestCase):
    def setUp(self):
        self.names = ["e0_hp", "e1_hp", "e2_hp", "e3_hp", "e4_hp",
                      "target_hp", "sum_enemy_hp", "p_block"]
        self.cur = np.zeros((5, 8), dtype=np.float32)
        self.cur[:2, [0, 5, 6]] = 200
        self.nxt = self.cur.copy()
        self.nxt[:2, [0, 5, 6]] -= 3
        self.nxt[1:3, 7] = 6
        self.old = self.nxt.copy()
        self.new = self.nxt.copy()
        self.old[0, [0, 5, 6]] += 1.49
        self.new[0, 7] = 1.0  # Incorrect unchanged field.
        self.old[1, 7] -= 2
        self.new[1, 6] += 1.50  # 198.50 rounds to 198, within one.
        self.new[2, 7] += 1.5
        self.new[3, 7] += 2
        self.mask = np.ones_like(self.cur, dtype=bool)
        self.mask[3, 7] = False
        self.mask[4] = False
        self.game = np.array([0, 0, 1, 1, 1])

    def count(self):
        return count_actions(self.cur, self.nxt, self.mask, self.game, 2, self.names, self.old, self.new)

    def test_empty_rows_unchanged_fields_and_dependent_labels(self):
        stats = summarize(self.count())
        self.assertEqual(stats["changed"]["n"], 3)
        self.assertEqual(stats["changed"]["hits"], [1, 1])
        self.assertEqual(stats["changed"]["fixed"], 1)
        self.assertEqual(stats["changed"]["broken"], 1)
        self.assertEqual(stats["all_valid"]["n"], 4)
        self.assertEqual(stats["all_valid"]["hits"], [2, 1])
        self.assertEqual(stats["enemy_hp_changed"]["n"], 2)
        self.assertEqual(stats["enemy_hp_changed"]["hits"], [1, 1])
        self.assertEqual(stats["other_changed"]["n"], 2)
        self.assertEqual(stats["high_single_hp_within_one"]["hits"], [2, 2])
        self.assertEqual(stats["high_single_all_changed"]["hits"], [0, 1])
        self.assertNotIn("ci95_pp", stats["high_single_all_changed"])
        self.assertEqual(stats["remaining_all_changed"]["hits"], [1, 0])
        counts = self.count()
        np.testing.assert_array_equal(
            counts["changed"],
            counts["remaining_all_changed"] + counts["high_single_all_changed"])
        self.assertEqual(stats["changed"]["ci95_pp"], [-100, 50])

    def test_invalid_action_layout(self):
        self.game[0] = -1
        with self.assertRaises(ValueError):
            self.count()
        self.game[0] = 0
        self.old[4, 0] = np.nan
        with self.assertRaises(ValueError):
            self.count()

    def write_pair(self, folder, change_model=False):
        p = folder/"games.npz"
        data = dict(cur=self.cur, nxt=self.nxt, mask=self.mask, game_id=self.game)
        fields = {arm+"_"+k: v for arm in ("ex", "cf") for k, v in data.items()}
        np.savez(p, first_seed=40, truncations=0, games=2, **fields)
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        for arm in ("ex", "cf"):
            for mode, pred in [("bf", self.old), ("fp32_float", self.new)]:
                sha = "b"*64 if change_model and arm == "cf" and mode == "bf" else "a"*64
                np.savez(folder/f"games_{arm}_raw_{mode}.npz",
                         names=self.names, model_sha=sha, panel_sha=digest,
                         model="raw", arm=arm, precision=mode, pred=pred)
        return p

    def test_arms_are_clustered_together(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            path = self.write_pair(base)
            report = evaluate([path], base)
            self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
            for arm in ("ex", "cf", "combined"):
                s = report["metrics"][arm]["changed"]
                self.assertEqual(s["games"], 2)
                self.assertEqual(s["n"], 6 if arm == "combined" else 3)
                self.assertEqual(s["ci95_pp"], [-100, 50])
            with self.assertRaises(ValueError):
                evaluate([path, path], base)
            self.write_pair(base, change_model=True)
            with self.assertRaises(ValueError):
                evaluate([path], base)
