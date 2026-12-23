"""Sparse block holdouts never flow into training or historical transfer curves."""
import json
from pathlib import Path
import unittest

from tools.report_monitor_publisher import (
    DEFAULT_BEIJING_RUNS, attach_block_samples, compact_run_rows,
)


class PredictionMonitorTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1]
        s = json.loads((root/"research/monitor-8773/ironclad-block-samples.json").read_text())
        self.samples = dict(run_id=s["run_id"], rollout=[s["rollout"][0]], transfer=s["transfer"][:1])
        self.run = dict(run_id=self.samples["run_id"], rows=[
            dict(rollout_round=r, global_timesteps=min(r, 1920)*65536+max(r-1920, 0)*262144)
            for r in range(1, 3601)
        ])

    def test_matched_only(self):
        key = "v2/rollout_block_"
        self.assertIn(self.run["run_id"], [s["run_id"] for s in DEFAULT_BEIJING_RUNS if s.get("block_samples")])
        self.samples["rollout"][0].update(path="unpublished", token=1234)
        attach_block_samples(self.run, self.samples)
        rows = compact_run_rows(self.run["rows"], max_dense=5)
        p = [x for x in rows if key+"games" in x]
        self.assertEqual(len(p), 1)
        self.assertEqual(p[0]["rollout_round"], 3360)
        self.assertAlmostEqual(p[0][key+"raw_acc"], 3138/4479, places=4)
        self.assertAlmostEqual(p[0][key+"cf_ema_acc"], 2432/3400, places=4)
        self.assertNotIn(key+"path", p[0])
        self.assertNotIn(key+"token", p[0])
        self.assertNotIn("v2/transfer_block_ema_acc", p[0])
        self.assertEqual([x["rollout_round"] for x in rows if "v2/transfer_block_games" in x], [32])

    def test_no_cross_run_or_step(self):
        attach_block_samples(self.run, dict(self.samples, run_id="another"))
        self.assertFalse(any(len(x) > 2 for x in self.run["rows"]))
        self.run["rows"][3359]["global_timesteps"] += 1
        attach_block_samples(self.run, self.samples)
        self.assertEqual(len(self.run["rows"][3359]), 2)

    def test_no_bad_or_missing_denominator(self):
        for key, bad in (("n", 0), ("cf_n", -1), ("ema_hits", 4480), ("raw_mae", float("nan"))):
            row = dict(self.samples["rollout"][0])
            row[key] = bad
            attach_block_samples(self.run, dict(self.samples, rollout=[row]))
            self.assertEqual(len(self.run["rows"][3359]), 2)
