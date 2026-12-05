"""Paired trajectory, probability, and dual-clock contracts for the R450 distributional replay."""

import json
from pathlib import Path
import unittest

import numpy as np


class DistributionalLabelsTest(unittest.TestCase):
    def test_pairing_and_stop_mass(self):
        folder = Path(__file__).resolve().parents[1] / "worklog"
        old = json.loads((folder / "stage2-gae-labels-r450-20261205.json").read_bytes())
        new = json.loads(
            (folder / "stage2-distributional-labels-r450-20261205.json").read_bytes()
        )
        self.assertEqual(new["checkpoint_sha256"], old["checkpoint_sha256"])
        self.assertEqual(new["gae_source_sha256"], old["gae_source_sha256"])
        self.assertEqual(
            new["settings"], {k: old["settings"][k] for k in new["settings"]}
        )
        self.assertEqual(new["results"].keys(), old["results"].keys())
        self.assertEqual(len(new["results"]), 4)
        for k, case in new["results"].items():
            prev = old["results"][k]
            for key, src in (
                ("prediction", "critic_probs"),
                ("old", "gae_hl"),
                ("actual", "monte_carlo_hist"),
            ):
                self.assertEqual(case[key], prev[src])
            self.assertEqual(len(case["trials"]), 256)
            centers = np.array(case["centers"])
            band = abs(centers - case["win_target"]) <= new["band_halfwidth"]
            targets = np.array([s["target"] for s in case["trials"]])
            self.assertEqual(targets.shape, (256, 64))
            self.assertTrue(np.all(targets >= 0))
            np.testing.assert_allclose(targets.sum(axis=1), 1, atol=3e-7)
            np.testing.assert_allclose(targets.mean(axis=0), case["new"], atol=1e-12)
            components = np.array(list(case["new_by_source"].values()))
            np.testing.assert_allclose(components.sum(axis=0), case["new"], atol=1e-12)
            for name in ("prediction", "old", "new", "actual", *case["new_by_source"]):
                p = case[name] if name in case else case["new_by_source"][name]
                self.assertAlmostEqual(
                    np.array(p)[band].sum(), case["near_win"][name], places=8
                )
            for before, after in zip(prev["trials"], case["trials"], strict=True):
                self.assertEqual(before["trial"], after["trial"])
                self.assertEqual(before["outcome"], after["outcome"])
                self.assertAlmostEqual(before["gae"], after["raw_mean"], places=5)
                self.assertAlmostEqual(
                    before["terminal_coefficient"], after["terminal_weight"], places=6
                )
                if case["floor"] == 55:
                    self.assertEqual(after["terminal_weight"], 0)
                    self.assertGreater(after["boundary_weight"], 0)
                else:
                    self.assertEqual(after["boundary_weight"], 0)
