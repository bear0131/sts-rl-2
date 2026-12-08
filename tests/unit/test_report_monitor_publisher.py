"""Unit tests for tools/report_monitor_publisher.py."""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import tempfile
import unittest

from tools.report_monitor_publisher import (
    DEFAULT_HISTORY_DIR,
    build_public_bundle,
    load_archived_runs,
    sanitize_public_payload,
    sanitize_text,
    select_default_run,
    write_bundle_atomic,
)


class TestReportMonitorPublisher(unittest.TestCase):
    def test_select_default_run_prefers_latest_running_over_stopped(self) -> None:
        runs = [
            {
                "run_id": "v22",
                "training_start_bjt": "2026-12-05T14:39",
                "training_activity": {"state": "stopped", "source": "archive"},
                "rows": [{"rollout_round": 1200}],
            },
            {
                "run_id": "v24",
                "training_start_bjt": "2026-12-06T21:30",
                "training_activity": {"state": "running", "source": "ranks"},
                "rows": [{"rollout_round": 80}],
            },
            {
                "run_id": "v25_archived",
                "training_start_bjt": "2026-12-07T01:00",
                "training_activity": {"state": "stopped", "source": "archive"},
                "rows": [{"rollout_round": 10}],
            },
        ]
        self.assertEqual(select_default_run(runs)["run_id"], "v24")

    def test_select_default_run_falls_back_to_latest_started_when_all_stopped(self) -> None:
        runs = [
            {
                "run_id": "v22",
                "training_start_bjt": "2026-12-05T14:39",
                "training_activity": {"state": "stopped", "source": "archive"},
                "rows": [{"rollout_round": 1200}],
            },
            {
                "run_id": "v23",
                "training_start_bjt": "2026-12-06T15:43",
                "training_activity": {"state": "stopped", "source": "archive"},
                "rows": [{"rollout_round": 336}],
            },
        ]
        self.assertEqual(select_default_run(runs)["run_id"], "v23")

    def test_sanitize_public_payload_redacts_secrets_ips_and_paths(self) -> None:
        raw = {
            "run_id": "stage2_ddp4_v24_hlgauss_pure_ppo",
            "label": "北京 v24 HL-Gauss",
            "poll_error": "ssh -i /root/.ssh/key root@1.2.3.4 failed",
            "directory": "/root/autodl-tmp/sts-rl-2-v23/runs/v24",
            "ssh": {"host": "1.2.3.4"},
            "note": "path /root/secret/file at 10.20.30.40",
            "leak": "Authorization: Bearer super_secret_token_123456",
            "zero_metric": 0.0,
            "missing_metric": None,
        }
        cleaned = sanitize_public_payload(raw)
        self.assertIsNone(cleaned["poll_error"])
        self.assertNotIn("directory", cleaned)
        self.assertNotIn("ssh", cleaned)
        self.assertNotIn("/root/", cleaned["note"])
        self.assertNotIn("10.20.30.40", cleaned["note"])
        self.assertEqual(cleaned["leak"], "[redacted]")
        self.assertEqual(cleaned["zero_metric"], 0.0)
        self.assertIsNone(cleaned["missing_metric"])
        self.assertEqual(sanitize_text("ssh -p 2222 user@host"), "[redacted]")

    def test_build_and_write_bundle_atomic(self) -> None:
        runs = [
            {
                "run_id": "stage2_ddp4_v24_hlgauss_pure_ppo",
                "label": "北京 v24 HL-Gauss",
                "training_short_name": "北京 v24 HL-Gauss",
                "training_start_bjt": "2026-12-06T21:30",
                "training_activity": {"state": "running", "source": "ranks", "checked_at": 1796568000.0},
                "rows": [{"rollout_round": 1, "training_win_rate": 0.0}],
            },
            {
                "run_id": "stage2_ddp4_v2aligned_pure_ppo_24h",
                "label": "北京 v22 四卡纯 PPO",
                "training_short_name": "北京 v22 纯 PPO",
                "training_start_bjt": "2026-12-05T14:39",
                "training_activity": {"state": "stopped", "source": "archive", "checked_at": 1796568000.0},
                "rows": [{"rollout_round": 1, "training_win_rate": 0.0}],
            },
        ]
        inv = {
            "stage2_ddp4_v24_hlgauss_pure_ppo": {
                "schema_version": 2,
                "run_id": "stage2_ddp4_v24_hlgauss_pure_ppo",
                "rollout_round": 80,
                "rows": [],
            }
        }
        curves = build_public_bundle(runs, inv)
        self.assertEqual(curves["default_monitor_run"], "stage2_ddp4_v24_hlgauss_pure_ppo")
        self.assertTrue(curves["inventory_available"])
        self.assertEqual(len(curves["comparisons"]), 1)
        self.assertFalse(curves["comparisons"][0]["inventory_available"])

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            write_bundle_atomic(out, curves, inv)
            loaded = json.loads((out / "curves.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["default_monitor_run"], "stage2_ddp4_v24_hlgauss_pure_ppo")
            self.assertTrue((out / "trajectories" / "stage2_ddp4_v24_hlgauss_pure_ppo.json").is_file())
            manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest["runs"]), 2)

    def test_load_tracked_pre_v22_history_archives(self) -> None:
        runs = {r["run_id"]: r for r in load_archived_runs((DEFAULT_HISTORY_DIR,))}
        expected = {
            "a20heart-v2-r1",
            "a20heart-v2-r2",
            "stage2_ddp2_nosearch_200r",
            "stage2_ddp2_v2aligned_pure_ppo_gmac",
            "stage2_ddp2_v2aligned_pure_ppo_gmac128",
            "stage2_ddp4_v23_pure_ppo_24h_pre_softplus",
        }
        self.assertTrue(expected <= set(runs), f"Missing archives: {expected - set(runs)}")
        for rid in expected:
            run = runs[rid]
            self.assertEqual(run["monitor_kind"], "v2")
            self.assertTrue(run["archived"])
            self.assertEqual(run["training_activity"]["state"], "stopped")
            self.assertEqual(run["training_activity"]["source"], "archive")
            self.assertTrue(run.get("training_start_bjt"))
            self.assertIsNone(run["poll_error"])
            rows = run["rows"]
            self.assertGreater(len(rows), 0)
            prev_r, prev_s = 0, 0
            for row in rows:
                self.assertGreater(row["rollout_round"], prev_r)
                self.assertGreater(row["global_timesteps"], prev_s)
                prev_r, prev_s = row["rollout_round"], row["global_timesteps"]
                for val in row.values():
                    if isinstance(val, float):
                        self.assertTrue(math.isfinite(val))
        # Spot-check exact verified anchor points
        for rid, last_round in (("a20heart-v2-r1", 924), ("a20heart-v2-r2", 1038)):
            rows = runs[rid]["rows"]
            self.assertEqual([r["rollout_round"] for r in rows], list(range(1, last_round + 1)))
            self.assertTrue(all("training_games" in r for r in rows))
        r2 = {r["rollout_round"]: r for r in runs["a20heart-v2-r2"]["rows"]}
        self.assertEqual(r2[1000]["global_timesteps"], 1148583936)
        self.assertEqual(r2[1000]["v2/eval_heart_wins"], 35)
        self.assertEqual(r2[1000]["v2/eval_games"], 256)
        self.assertEqual(r2[1038]["global_timesteps"], 1193410560)
        self.assertEqual((r2[1038]["training_wins"], r2[1038]["training_games"]), (178, 1687))
        for rid, start, end in (("a20heart-v2-r1-pre-rollback-400", 400, 430),
                                ("a20heart-v2-r1-before-second-rollback", 401, 432)):
            self.assertEqual([r["rollout_round"] for r in runs[rid]["rows"]], list(range(start, end + 1)))

    def test_load_archived_runs_merges_full_dropin_and_preserves_evals(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            d1, d2 = Path(td1), Path(td2)
            milestone = {
                "run_id": "a20heart-v2-r1",
                "label": "R1 里程碑",
                "training_short_name": "战士 R1",
                "training_start_bjt": "2026-12-01",
                "rows": [
                    {"rollout_round": 25, "global_timesteps": 25 * 262144, "v2/eval_games": 128, "v2/eval_floor": 13.68},
                    {"rollout_round": 50, "global_timesteps": 50 * 262144, "v2/eval_games": 128, "v2/eval_floor": 15.55},
                ],
            }
            full_8773 = {
                "run_id": "a20heart-v2-r1",
                "label": "R1 完整逐轮",
                "rows": [
                    {"rollout_round": r, "global_timesteps": r * 262144, "game/floor_mean": 3.0 + 0.2 * r, "training_games": 1000, "training_wins": 0}
                    for r in range(1, 51)
                ],
            }
            (d1 / "a20heart-v2-r1.json.gz").write_bytes(gzip.compress(json.dumps(milestone).encode()))
            (d2 / "a20heart-v2-r1.json").write_text(json.dumps(full_8773), encoding="utf-8")

            loaded = load_archived_runs((d1, d2))
            self.assertEqual(len(loaded), 1)
            run = loaded[0]
            self.assertEqual(len(run["rows"]), 50)
            self.assertEqual(run["training_start_bjt"], "2026-12-01")
            self.assertEqual(run["training_short_name"], "战士 R1")
            by_r = {r["rollout_round"]: r for r in run["rows"]}
            self.assertEqual(by_r[25]["v2/eval_floor"], 13.68)
            self.assertEqual(by_r[25]["training_games"], 1000)
            self.assertEqual(by_r[50]["v2/eval_floor"], 15.55)

    def test_load_archived_runs_hardening_against_malformed_and_leaked_dropins(self) -> None:
        with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
            d1, d2 = Path(td1), Path(td2)
            # 1. NaN / Infinity file must be skipped, not poison snapshot
            (d1 / "bad_nan.json").write_text(
                '{"run_id":"bad_nan","rows":[{"rollout_round":1,"global_timesteps":100,"game/floor_mean":NaN}]}',
                encoding="utf-8",
            )
            # 2. Truncated gzip (EOFError) must be skipped
            good_gz = gzip.compress(b'{"run_id":"trunc","rows":[{"rollout_round":1}]}')
            (d1 / "trunc.json.gz").write_bytes(good_gz[:-6])
            # 3. Unknown secret top-level & row keys must be stripped; valid ascension=0 preserved
            (d1 / "a0_base.json").write_text(
                json.dumps(
                    {
                        "run_id": "a0_run",
                        "ascension": 0,
                        "password": "opaque-secret-value",
                        "rows": [
                            {"rollout_round": 3, "global_timesteps": 300, "v2/eval_games": 64, "v2/eval_floor": None, "secret_ip": "2001:db8::1"},
                            {"rollout_round": 1, "global_timesteps": 100, "game/floor_mean": 5.0},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            # 4. Second archive has a real eval at R3 (replaces None); third has internally valid R2 (step=400 > R3's 300 -> rejected on merge)
            (d2 / "a0_eval_fix.json").write_text(
                json.dumps(
                    {
                        "run_id": "a0_run",
                        "ascension": 20,
                        "rows": [
                            {"rollout_round": 3, "global_timesteps": 300, "v2/eval_games": 64, "v2/eval_floor": 18.5},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (d2 / "a0_bad_merge.json").write_text(
                json.dumps(
                    {
                        "run_id": "a0_run",
                        "rows": [
                            {"rollout_round": 2, "global_timesteps": 400, "game/floor_mean": 9.0},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            loaded = load_archived_runs((d1, d2))
            self.assertEqual([r["run_id"] for r in loaded], ["a0_run"])
            run = loaded[0]
            self.assertNotIn("password", run)
            self.assertEqual(run["ascension"], 0)
            self.assertEqual([r["rollout_round"] for r in run["rows"]], [1, 3])
            self.assertEqual([r["global_timesteps"] for r in run["rows"]], [100, 300])
            self.assertEqual(run["rows"][1]["v2/eval_floor"], 18.5)
            self.assertNotIn("secret_ip", run["rows"][1])


if __name__ == "__main__":
    unittest.main()
