"""Same-distribution (IID) prediction holdouts are strictly separated from training batches and OOD data is forbidden."""
import json
from pathlib import Path
import unittest

from tools.report_monitor_publisher import (
    DEFAULT_BEIJING_RUNS, attach_block_samples, compact_run_rows,
)
from tools.stage2_monitor import project


class PredictionMonitorTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parents[1]
        self.samples_path = self.root / "research/monitor-8773/ironclad-block-samples.json"
        s = json.loads(self.samples_path.read_text(encoding="utf-8"))
        self.samples = dict(run_id=s["run_id"], rollout=[s["rollout"][0]])
        self.run = dict(run_id=self.samples["run_id"], rows=[
            dict(rollout_round=r, global_timesteps=min(r, 1920)*65536+max(r-1920, 0)*262144)
            for r in range(1, 3601)
        ])

    def test_no_ood_transfer_or_cross_model_anywhere(self):
        raw_samples = json.loads(self.samples_path.read_text(encoding="utf-8"))
        self.assertNotIn("transfer", raw_samples)
        for item in raw_samples["rollout"]:
            for banned in ("g1_hits", "g1_mae", "r7_hits", "r7_mae", "cf_g1_hits", "cf_r7_hits"):
                self.assertNotIn(banned, item)
        for rel in ("tools/v2_monitor_dashboard.js", "tools/monitor_web/workspace.js"):
            txt = (self.root / rel).read_text(encoding="utf-8")
            self.assertNotIn("transfer_block", txt)
            self.assertNotIn("R16380", txt)
            self.assertNotIn("跨策略", txt)
        dash = (self.root / "tools/v2_monitor_dashboard.js").read_text(encoding="utf-8")
        self.assertIn("独立测试准确率（同分布新局）", dash)
        self.assertIn("训练时准确率（训练批）", dash)

    def test_matched_only_and_ignores_transfer_if_passed(self):
        key = "v2/rollout_block_"
        self.assertIn(self.run["run_id"], [s["run_id"] for s in DEFAULT_BEIJING_RUNS if s.get("block_samples")])
        self.samples["rollout"][0].update(path="unpublished", token=1234, g1_hits=100, g1_mae=0.1)
        self.samples["transfer"] = [dict(round=32, steps=2097152, games=32, raw_acc=0.27, raw_mae=12.0, ema_acc=0.28, ema_mae=12.0)]
        attach_block_samples(self.run, self.samples)
        rows = compact_run_rows(self.run["rows"], max_dense=5)
        p = [x for x in rows if key+"games" in x]
        self.assertEqual(len(p), 1)
        self.assertEqual(p[0]["rollout_round"], 3360)
        self.assertAlmostEqual(p[0][key+"raw_acc"], 3138/4479, places=4)
        self.assertAlmostEqual(p[0][key+"cf_ema_acc"], 2432/3400, places=4)
        self.assertNotIn(key+"path", p[0])
        self.assertNotIn(key+"token", p[0])
        self.assertNotIn(key+"g1_acc", p[0])
        self.assertFalse(any("v2/transfer_block_games" in x for x in rows))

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

    def test_stage2_monitor_projects_iid_pred91_jsonl(self):
        ref = dict(run_id="test_w0p034", label="test", ascension=20)
        data = dict(
            history=dict(world_size=4, args=dict(out_dir="/tmp/test_w0p034", w_max=0, num_envs=128, horizon=128), rounds=[], evals=[]),
            tail=[],
            profiles=[],
            journal=[dict(
                round=1, global_timesteps=65536, n_steps=16, col_s=1.5, upd_s=2.5,
                ep_n=10, ep_fl=20.0, ep_a1=5, ep_a2=1, ep_a3=0, ep_hw=0, ep_tr=0,
                pred91_blk_acc=82.5, pred91_hp_acc=60.0, pred91_cf_blk_acc=85.0, pred91_cf_thp_acc=50.0,
            )],
            iid_pred91=[dict(
                round=1, global_timesteps=65536, games=32,
                raw=dict(
                    executed=dict(
                        p_block=dict(n=1000, hits=750, mae=0.65),
                        p_hp=dict(n=800, hits=400, mae=1.10),
                        target_hp=dict(n=900, hits=450, mae=1.20),
                    ),
                    counterfactual=dict(
                        p_block=dict(n=700, hits=560, mae=0.50),
                        target_hp=dict(n=600, hits=300, mae=1.00),
                    ),
                ),
                ema=dict(
                    executed=dict(
                        p_block=dict(n=1000, hits=800, mae=0.55),
                        p_hp=dict(n=800, hits=440, mae=0.95),
                        target_hp=dict(n=900, hits=495, mae=1.05),
                    ),
                    counterfactual=dict(
                        p_block=dict(n=700, hits=595, mae=0.45),
                        target_hp=dict(n=600, hits=330, mae=0.90),
                    ),
                ),
            )],
            devices={},
            active=[0, 1, 2, 3],
            saved=1,
        )
        proj = project(ref, data)
        r0 = proj["rows"][0]
        self.assertEqual(r0["v2/rollout_block_games"], 32)
        self.assertAlmostEqual(r0["v2/rollout_block_raw_acc"], 0.75)
        self.assertAlmostEqual(r0["v2/rollout_block_ema_acc"], 0.80)
        self.assertAlmostEqual(r0["v2/rollout_block_cf_ema_acc"], 0.85)
        self.assertAlmostEqual(r0["v2/rollout_pred91_ema_php_acc"], 0.55)
        self.assertAlmostEqual(r0["v2/rollout_pred91_cf_ema_thp_acc"], 0.55)
        self.assertAlmostEqual(r0["v2/stage2_pred91_blk_acc"], 0.825)


if __name__ == "__main__":
    unittest.main()
