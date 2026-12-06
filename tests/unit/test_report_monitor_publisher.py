"""Unit tests for tools/report_monitor_publisher.py."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from tools.report_monitor_publisher import (
    build_public_bundle,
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


if __name__ == "__main__":
    unittest.main()
