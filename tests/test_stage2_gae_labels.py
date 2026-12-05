"""Check the paired terminal and critic-target distributions against the archived rollouts."""

import json
from pathlib import Path
import unittest


class GAEPairedTargetsTest(unittest.TestCase):
    def test_episode_identity_and_soft_target_mixture(self):
        folder = Path(__file__).resolve().parents[1] / "worklog"
        parents = json.loads(
            (folder / "stage2-return-modes-r450-20261205.json").read_bytes()
        )
        data = json.loads(
            (folder / "stage2-gae-labels-r450-20261205.json").read_bytes()
        )
        self.assertEqual(data["checkpoint_sha256"], parents["checkpoint_sha256"])
        self.assertEqual(set(data["results"]), set(parents["results"]))
        for key, r in data["results"].items():
            before = parents["results"][key]
            self.assertEqual(r["critic_probs"], before["prediction"]["probs"])
            self.assertEqual(len(r["trials"]), len(before["samples"]))
            for row, s in zip(r["trials"], before["samples"], strict=True):
                for field in ("trial", "outcome", "steps", "return_to_go"):
                    self.assertEqual(row[field], s[field])
                self.assertLess(row["steps"], data["settings"]["horizon"])
                self.assertLess(abs(row["gae"] - row["gae_fp32"]), 0.003)
                self.assertTrue(0 <= row["terminal_coefficient"] <= 1)
            size = len(r["trials"])
            for col in ("gae_hl", "gae_hist", "monte_carlo_hist"):
                self.assertEqual(len(r[col]), 64)
                self.assertAlmostEqual(sum(r[col]), 1, places=5)
            for j in range(64):
                self.assertAlmostEqual(
                    r["gae_hl"][j],
                    sum(g["n"] * g["smooth"][j] / size for g in r["groups"].values()),
                    places=7,
                )
            for k, g in r["groups"].items():
                rows = [x["gae"] for x in r["trials"] if x["outcome"] == k]
                self.assertEqual(g["n"], len(rows))
                self.assertAlmostEqual(g["mean"], sum(rows) / len(rows))
            if r["floor"] == 55:
                self.assertTrue(
                    all(x["terminal_coefficient"] == 0 for x in r["trials"])
                )
            else:
                self.assertTrue(all(x["terminal_coefficient"] > 0 for x in r["trials"]))
