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
    load_history_catalog,
    reconcile_live_and_archived,
    sanitize_public_payload,
    sanitize_text,
    select_default_run,
    write_bundle_atomic,
)


class TestReportMonitorPublisher(unittest.TestCase):
    def test_owned_rows_preserve_sanitized_output_and_live_revisions(self):
        from copy import deepcopy
        from unittest.mock import patch
        from tools.report_monitor_publisher import split_public_curves_bundle

        runs = [
            dict(run_id=rid, label="中文", training_start_bjt=rid, directory="/tmp/internal",
                 rows=[{"rollout_round": i, "bad": float("nan"), "poll_error": "x",
                        "detail": {"python": "internal", "file": "/root/private"}}
                       for i in range(1, 21)])
            for rid in ("a", "b")
        ]
        with patch("tools.report_monitor_publisher.time.time", return_value=1):
            expected = build_public_bundle(deepcopy(runs))
            owned = build_public_bundle(runs, consume_rows=True)
        self.assertEqual(json.dumps(owned, allow_nan=False), json.dumps(expected, allow_nan=False))
        slim, all_runs = split_public_curves_bundle(expected)
        self.assertEqual(len(all_runs), 2)
        self.assertEqual(split_public_curves_bundle(owned, retain_run_curves=False), (slim, {}))
        with tempfile.TemporaryDirectory() as tmp:
            write_bundle_atomic(Path(tmp), owned, {})
            self.assertEqual(json.loads((Path(tmp) / "curves.json").read_bytes()), expected)

    def test_alias_in_previous_cache_is_not_a_second_run(self):
        old = dict(run_id="old", training_start_bjt="2026-12-24", rows=[{}])
        named = dict(run_id="named", run_aliases=["old"], default_peer="baseline", rows=[{}])
        data = build_public_bundle([old, named, dict(run_id="baseline", rows=[])])
        self.assertEqual(data["default_monitor_run"], "named")
        self.assertEqual(data["run_aliases"], ["old"])
        self.assertEqual(data["default_peer"], "baseline")
        self.assertEqual([r["run_id"] for r in data["comparisons"]], ["baseline"])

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

    def test_full_72_run_catalog_and_eval_mode_isolation(self) -> None:
        runs = load_archived_runs((DEFAULT_HISTORY_DIR,))
        by_id = {r["run_id"]: r for r in runs}
        catalog = load_history_catalog(DEFAULT_HISTORY_DIR, available_runs=runs)
        self.assertEqual(len(catalog), 72)
        self.assertEqual(len(by_id), 70)
        cat_by_id = {c["run_id"]: c for c in catalog}
        # Non-plottable benchmark/window-only runs remain transparently indexed
        self.assertFalse(cat_by_id["smoke5090"]["plottable"])
        self.assertEqual(len(cat_by_id["smoke5090"]["benchmarks"]), 2)
        self.assertFalse(cat_by_id["cont600_map_cs_bind"]["plottable"])
        self.assertEqual(len(cat_by_id["cont600_map_cs_bind"]["windows"]), 1)
        # Dual-mode Stage-2 WMT experiment keeps zero-search and search evals strictly separate
        loweta = {r["rollout_round"]: r for r in by_id["stage2_ddp2_loweta_isppo_200r"]["rows"]}
        self.assertEqual(loweta[15]["v2/eval_games"], 256)
        self.assertEqual(loweta[15]["v2/eval_act1_clears"], 14)
        self.assertEqual(loweta[15]["v2/eval_search_games"], 256)
        self.assertEqual(loweta[15]["v2/eval_search_act1_clears"], 16)
        # Wave-WMT closed-loop search eval NEVER populates zero-search v2/eval_games or Stage 2 combat PPO fields
        wmt = {r["rollout_round"]: r for r in by_id["v22b_closed_b8_s12_30r"]["rows"]}
        self.assertNotIn("v2/eval_games", wmt[15])
        self.assertEqual(wmt[15]["v2/eval_search_games"], 256)
        self.assertEqual(wmt[15]["v2/eval_search_heart_wins"], 40)
        self.assertIn("v2/wmt_pg_loss", wmt[1])
        self.assertIn("v2/wmt_vf_loss", wmt[1])
        self.assertIn("v2/wmt_ent", wmt[1])
        self.assertNotIn("v2/stage2_c_pg", wmt[1])
        self.assertNotIn("v2/stage2_c_vf", wmt[1])
        self.assertNotIn("v2/stage2_ent_c", wmt[1])
        self.assertIn("base_eval", cat_by_id["v22b_closed_b8_s12_30r"])
        # Multi-character reported points keep all 3 modes strictly separate & expose real round gaps
        silent = {r["rollout_round"]: r for r in by_id["a20heart-v2-silent"]["rows"]}
        self.assertEqual(silent[500]["v2/eval_games"], 256)
        self.assertEqual(silent[500]["v2/eval_act1_clears"], 182)
        self.assertEqual(silent[500]["v2/eval_adaptive_games"], 256)
        self.assertEqual(silent[500]["v2/eval_search_games"], 256)
        self.assertEqual(len(cat_by_id["a20heart-v2-silent"]["windows"]), 2)
        self.assertEqual(cat_by_id["a20heart-v2-silent"]["gaps"], [[148, 219], [221, 499]])
        # Reconcile live stale cache with fuller archive & keep live state + archive-only evals
        stale_live = [
            {
                "run_id": "v31_test",
                "label": "Live v31",
                "training_activity": {"state": "unknown", "source": "ranks", "checked_at": 100.0},
                "archived": False,
                "ranks": [{"rank": 0, "alive": True}],
                "rows": [{"rollout_round": 1, "global_timesteps": 100, "game/floor_mean": 5.0}],
            }
        ]
        newer_arch = [
            {
                "run_id": "v31_test",
                "label": "Arch v31",
                "training_activity": {"state": "stopped", "source": "archive", "checked_at": 90.0},
                "archived": True,
                "ranks": [],
                "rows": [
                    {"rollout_round": 1, "global_timesteps": 100, "game/floor_mean": 5.0, "v2/eval_games": 64, "v2/eval_floor": 12.0},
                    {"rollout_round": 2, "global_timesteps": 200, "game/floor_mean": 6.0},
                ],
            }
        ]
        rec = reconcile_live_and_archived(stale_live, newer_arch)
        self.assertEqual(len(rec), 1)
        self.assertEqual(len(rec[0]["rows"]), 2)
        self.assertEqual(rec[0]["rows"][0]["v2/eval_floor"], 12.0)
        self.assertEqual(rec[0]["training_activity"]["state"], "unknown")
        self.assertFalse(rec[0]["archived"])
        # Overflowed float becomes None in sanitize_public_payload
        self.assertIsNone(sanitize_public_payload({"bad": float("inf")})["bad"])
        # Full bundle serializes as strict JSON with zero NaN/Inf
        bundle = build_public_bundle(runs, history_catalog=catalog)
        encoded = json.dumps(bundle, ensure_ascii=False, allow_nan=False)
        self.assertGreater(len(encoded), 100000)

    def test_stitch_branch_lineage_rebases_totals_idempotently_and_multihop(self) -> None:
        from tools.report_monitor_publisher import stitch_branch_lineage

        parent = {
            "run_id": "v35",
            "label": "Parent v35",
            "branch_round": 0,
            "branch_step": 0,
            "rows": [
                {
                    "rollout_round": r,
                    "global_timesteps": r * 100,
                    "training_source": "v35",
                    "v2/completed_total": r * 10,
                    "v2/heart_wins_total": r,
                    "v2/truncated_total": 0,
                    "game/floor_mean": 10.0 + r,
                }
                for r in range(1, 5)
            ],
        }
        child = {
            "run_id": "v35c",
            "label": "Child v35c",
            "branch_round": 3,
            "branch_step": 300,
            "rows": [
                {
                    "rollout_round": 4,
                    "global_timesteps": 400,
                    "training_source": "v35c",
                    "v2/completed_total": 12,
                    "v2/heart_wins_total": 2,
                    "v2/truncated_total": 1,
                    "game/floor_mean": 44.0,
                },
                {
                    "rollout_round": 5,
                    "global_timesteps": 500,
                    "training_source": "v35c",
                    "v2/completed_total": 25,
                    "v2/heart_wins_total": 4,
                    "v2/truncated_total": 1,
                    "game/floor_mean": 45.0,
                },
            ],
        }
        grandchild = {
            "run_id": "v35d",
            "label": "Grandchild v35d",
            "branch_round": 4,
            "branch_step": 400,
            "rows": [
                {
                    "rollout_round": 5,
                    "global_timesteps": 500,
                    "training_source": "v35d",
                    "v2/completed_total": 15,
                    "v2/heart_wins_total": 3,
                    "v2/truncated_total": 0,
                    "game/floor_mean": 46.0,
                }
            ],
        }
        specs = (
            {"run_id": "v35d", "parent_run_id": "v35c"},
            {"run_id": "v35c", "parent_run_id": "v35"},
            {"run_id": "v35"},
        )
        out = {r["run_id"]: r for r in stitch_branch_lineage([grandchild, child, parent], specs)}
        c_rows = out["v35c"]["rows"]
        self.assertEqual([r["rollout_round"] for r in c_rows], [1, 2, 3, 4, 5])
        self.assertEqual(out["v35c"]["branch_round"], 3)
        self.assertEqual(out["v35c"]["branch_step"], 300)
        # R1..R3 from parent (total=30, hw=3); R4..R5 rebased cleanly (+30, +3)
        self.assertEqual([r["v2/completed_total"] for r in c_rows], [10, 20, 30, 42, 55])
        self.assertEqual([r["v2/heart_wins_total"] for r in c_rows], [1, 2, 3, 5, 7])
        self.assertEqual([r["v2/truncated_total"] for r in c_rows], [0, 0, 0, 1, 1])
        self.assertTrue(all(r["training_source"] == "v35c" for r in c_rows))
        # Multi-hop grandchild inherits R1..R3 (v35) + R4 (v35c) + R5 (v35d)
        g_rows = out["v35d"]["rows"]
        self.assertEqual([r["rollout_round"] for r in g_rows], [1, 2, 3, 4, 5])
        self.assertEqual([r["v2/completed_total"] for r in g_rows], [10, 20, 30, 42, 57])
        self.assertEqual(g_rows[3]["game/floor_mean"], 44.0)
        self.assertEqual(g_rows[4]["game/floor_mean"], 46.0)
        # Idempotent: calling twice MUST NOT double-count cumulative totals
        out2 = {r["run_id"]: r for r in stitch_branch_lineage(list(out.values()), specs)}
        self.assertEqual(out2["v35c"]["rows"], c_rows)
        self.assertEqual(out2["v35d"]["rows"], g_rows)

    def test_fetch_beijing_inventory_supports_forked_run_starting_after_round_1(self) -> None:
        from unittest import mock
        from tools.report_monitor_publisher import fetch_beijing_inventory

        spec = {
            "run_id": "v35c_test",
            "directory": "/tmp/fake_v35c",
            "python": "/usr/bin/python3",
            "native_dir": "/tmp/build",
        }
        projected = {
            "run_id": "v35c_test",
            "label": "v35c",
            "ascension": 20,
            "ranks": [{"rank": i, "alive": True, "saved_round": 495} for i in range(4)],
            "rows": [
                {"rollout_round": 481, "global_timesteps": 1008730112},
                {"rollout_round": 495, "global_timesteps": 1038090240},
            ],
        }
        fake_inv = {
            "captured_at": 1796780000.0,
            "rows": [
                {"rank": 0, "slot": 0, "floor": 35, "hp": 50, "max_hp": 80, "gold": 120,
                 "keys": 2, "current_return": 0.0, "actions": 200, "terminal": False,
                 "deck": [["Strike", 0], ["Bash", 1]],
                 "relics": ["Burning Blood"]},
            ],
            "catalog": {"cards": {}, "relics": {}},
        }
        fake_proc = mock.Mock(
            returncode=0,
            stdout=gzip.compress(json.dumps(fake_inv).encode("utf-8")),
        )
        with mock.patch("tools.report_monitor_publisher.subprocess.run", return_value=fake_proc):
            inv = fetch_beijing_inventory(spec, projected, max_rows=32)
        self.assertIsNotNone(inv)
        assert inv is not None
        self.assertEqual(inv["rollout_round"], 495)
        self.assertEqual(inv["global_step"], 1038090240)
        self.assertEqual(projected["rows"][1]["v2/inventory_slots"], 1)
        self.assertEqual(projected["rows"][1]["v2/inventory_floor"], 35.0)

        # The rolling symlink can advance between the curve and inventory SSH calls.
        spec["rolling_latest"] = True
        fake_inv.update(round=496, global_step=1038352384)
        fake_proc.stdout = gzip.compress(json.dumps(fake_inv).encode())
        with mock.patch("tools.report_monitor_publisher.subprocess.run", return_value=fake_proc) as call:
            other = fetch_beijing_inventory(spec, projected, max_rows=32)
        self.assertIn(b"'latest'", call.call_args.kwargs["input"])
        self.assertEqual((other["rollout_round"], other["global_step"]), (496, 1038352384))
        fake_inv.pop("global_step")
        fake_proc.stdout = gzip.compress(json.dumps(fake_inv).encode())
        with mock.patch("tools.report_monitor_publisher.subprocess.run", return_value=fake_proc):
            self.assertIsNone(fetch_beijing_inventory(spec, projected, max_rows=32))

    def test_fetch_beijing_inventory_preserves_completed_rows_and_accurate_counts(self) -> None:
        from unittest import mock
        from tools.report_monitor_publisher import fetch_beijing_inventory

        spec = {
            "run_id": "v22_test",
            "directory": "/tmp/fake_v22",
            "python": "/usr/bin/python3",
            "native_dir": "/tmp/build",
        }
        projected = {
            "run_id": "v22_test",
            "label": "v22",
            "ascension": 20,
            "ranks": [{"rank": i, "alive": False, "saved_round": 1200} for i in range(4)],
            "rows": [{"rollout_round": 1200, "global_timesteps": 1000000}],
        }
        live_rows = [
            {"rank": 0, "slot": i, "floor": 10 + i, "hp": 50, "max_hp": 80, "gold": 100,
             "keys": 1, "current_return": 0.0, "actions": 50, "terminal": False,
             "result": "running", "deck": [["Strike_R", 0]], "relics": ["Burning Blood"]}
            for i in range(10)
        ]
        term_rows = [
            {"rank": 0, "slot": i, "floor": 20 + i, "hp": 0, "max_hp": 80, "gold": 10,
             "actions": 100, "terminal": True, "result": "lost", "finished_at": 100.0 + i,
             "deck": [["Strike_R", 0]], "relics": ["Burning Blood"]}
            for i in range(8)
        ] + [
            {"rank": 1, "slot": 0, "floor": 56, "hp": 42, "max_hp": 80, "gold": 99,
             "actions": 300, "terminal": True, "result": "won", "finished_at": 200.0,
             "deck": [["Strike_R", 1]], "relics": ["Burning Blood"]},
            {"rank": 2, "slot": 0, "floor": 56, "hp": 11, "max_hp": 80, "gold": 88,
             "actions": 310, "terminal": True, "result": "won", "finished_at": 150.0,
             "deck": [["Strike_R", 1]], "relics": ["Burning Blood"]},
        ]
        fake_inv = {
            "captured_at": 1796780000.0,
            "rows": live_rows + term_rows,
            "catalog": {"cards": {}, "relics": {}},
        }
        fake_proc = mock.Mock(
            returncode=0,
            stdout=gzip.compress(json.dumps(fake_inv).encode("utf-8")),
        )
        with mock.patch("tools.report_monitor_publisher.subprocess.run", return_value=fake_proc):
            inv = fetch_beijing_inventory(spec, projected, max_rows=8)
        self.assertIsNotNone(inv)
        assert inv is not None
        rows = inv["rows"]
        live_out = [r for r in rows if not r.get("terminal")]
        term_out = [r for r in rows if r.get("terminal")]
        self.assertEqual(len(rows), 8)
        self.assertEqual(len(live_out), 4)
        self.assertEqual(len(term_out), 4)
        self.assertEqual(inv["terminal_count"], 4)
        self.assertEqual(inv["total_live_slots"], 10)
        self.assertEqual(inv["total_terminal_slots"], 10)
        self.assertEqual(inv["total_snapshot_slots"], 20)
        # Wins must be ranked ahead of losses in completed rows, then highest floors
        self.assertEqual([r["result"] for r in term_out[:2]], ["won", "won"])
        self.assertEqual([r["floor"] for r in term_out[2:]], [27, 26])
        self.assertEqual([r["floor"] for r in live_out], [19, 18, 17, 16])

    def test_compact_and_split_public_curves_bundle_preserves_key_events_and_defers_stopped(self) -> None:
        from tools.report_monitor_publisher import compact_run_rows, split_public_curves_bundle

        rows = []
        for r in range(1, 2001):
            row = {
                "rollout_round": r,
                "global_timesteps": r * 262144,
                "ascension": 0 if r < 10 else 20,
                "training_win_rate": 0.1234567891234567,
                "v2/stage2_lr": 0.000075123456,
                "v2/stage2_sps": 34123.456789,
                "v2/completed_total": r * 100,
                "unused_null": None,
            }
            if r == 50:
                row["v2/mean_return"] = 1.23456789
            if r == 75:
                row["v2/card_opportunities"] = 42
            if r in (240, 960):
                row["v2/eval_games"] = 256
                row["v2/eval_heart_wins_rate"] = 0.5
            if r == 500:
                row["v2/inventory_slots"] = 128
            rows.append(row)

        compacted = compact_run_rows(rows, branch_round=400, max_dense=200, tail_full=60)
        self.assertLess(len(compacted), 320)
        rounds = [r["rollout_round"] for r in compacted]
        # Must preserve first, last, full tail 1941..2000, evals, inventory, branch, ascension change, first return/card_opp
        self.assertEqual(rounds[0], 1)
        self.assertEqual(rounds[-60:], list(range(1941, 2001)))
        for must_keep in (1, 10, 50, 75, 240, 400, 401, 500, 960, 2000):
            self.assertIn(must_keep, rounds)
        # Null stripped & floats rounded
        sample = next(r for r in compacted if r["rollout_round"] == 2000)
        self.assertNotIn("unused_null", sample)
        self.assertEqual(sample["training_win_rate"], 0.12346)
        self.assertEqual(sample["v2/stage2_sps"], 34123.46)
        self.assertAlmostEqual(sample["v2/stage2_lr"], 7.512e-5, places=9)

        full_bundle = build_public_bundle(
            [
                {
                    "run_id": "primary_live",
                    "label": "Live Primary",
                    "training_start_bjt": "2026-12-13T10:00",
                    "training_activity": {"state": "running", "source": "ranks", "checked_at": 100.0},
                    "branch_round": 400,
                    "rows": rows,
                },
                {
                    "run_id": "stopped_long",
                    "label": "Stopped Long",
                    "training_start_bjt": "2026-12-12T10:00",
                    "training_activity": {"state": "stopped", "source": "archive", "checked_at": 90.0},
                    "branch_round": 400,
                    "rows": rows,
                },
                {
                    "run_id": "stopped_tiny",
                    "label": "Stopped Tiny",
                    "training_start_bjt": "2026-12-11T10:00",
                    "training_activity": {"state": "stopped", "source": "archive", "checked_at": 80.0},
                    "rows": rows[:3],
                },
            ]
        )
        slim, per_run = split_public_curves_bundle(full_bundle, max_dense=200, tail_full=60)
        self.assertFalse(slim["rows_deferred"])
        self.assertEqual(slim["row_count"], 2000)
        self.assertEqual(len(slim["rows"]), len(compacted))
        by_id = {c["run_id"]: c for c in slim["comparisons"]}
        # Long stopped comparison is deferred with tiny preview rows; full compacted curve in per_run
        self.assertTrue(by_id["stopped_long"]["rows_deferred"])
        self.assertEqual(by_id["stopped_long"]["row_count"], 2000)
        self.assertLessEqual(len(by_id["stopped_long"]["rows"]), 6)
        self.assertEqual(by_id["stopped_long"]["rows"][-1]["rollout_round"], 2000)
        self.assertEqual(len(per_run["stopped_long"]["rows"]), len(compacted))
        # Tiny comparison stays inline
        self.assertFalse(by_id["stopped_tiny"]["rows_deferred"])
        self.assertEqual(len(by_id["stopped_tiny"]["rows"]), 3)

    def test_fresh_and_stale_num_envs_leave_adjacent_counters_authoritative(self):
        from tools.report_monitor_publisher import project_experiment_archive
        from tools.stage2_monitor import project

        ref = dict(run_id="stage2_resize", label="Astra", ascension=20)
        pt = dict(ep_n=100, ep_hw=0, ep_a1=0, ep_a2=0, ep_a3=0, ep_tr=0, ep_fl=20.0,
                  col_s=2.0, upd_s=6.0, n_steps=16)
        rows = [dict(pt, round=i, rollout_horizon=h, global_timesteps=g)
                for i, (h, g) in enumerate([(128, 65536), (128, 131072), (256, 393216)], 1)]
        for width in (128, 256):
            cfg = dict(num_envs=width, horizon=width, world_size=4, out_dir="stage2_resize", w_max=0)
            live = project(ref, dict(history=dict(args=cfg, world_size=4, rounds=rows[:2], evals=[]),
                                     journal=rows[2:], tail=[], active=[], saved=2))
            archive = project_experiment_archive(dict(run_id=ref["run_id"], config=cfg, rounds=rows),
                                                 checked_at=0)
            for result in (live, archive):
                self.assertEqual(result["iteration_steps"], 262144)
                for r, size in zip(result["rows"], (65536, 65536, 262144), strict=True):
                    self.assertEqual(r["v2/sampling_rows"], size)
                    self.assertEqual(r["v2/stage2_sps"], size / 8)
                    self.assertEqual(r["v2/stage2_collect_sps"], size / 2)
        gap = project_experiment_archive(dict(run_id=ref["run_id"], config=cfg, rounds=rows[::2]),
                                         checked_at=0)
        self.assertEqual(gap["rows"][1]["v2/sampling_rows"], 262144)

    def test_stage2_monitor_variable_horizon_uses_per_round_steps_for_sps(self):
        from tools.stage2_monitor import project

        ref = {"run_id": "autoresearch_astra_18m", "source_run_id": "astra_18m", "label": "Astra 18M", "ascension": 20}
        base_round = {
            "ep_n": 100, "ep_fl": 20.0, "ep_a1": 50, "ep_a2": 5, "ep_a3": 0, "ep_hw": 0, "ep_tr": 0,
            "col_s": 2.0, "upd_s": 3.0, "n_steps": 32,
        }
        data = {
            "history": {
                "world_size": 4,
                "args": {"out_dir": "/root/autoresearch_runs/astra_18m", "w_max": 0, "num_envs": 512, "horizon": 256},
                "rounds": [
                    {**base_round, "round": 1, "rollout_horizon": 64, "global_timesteps": 131072},
                    {**base_round, "round": 2, "rollout_horizon": 93, "global_timesteps": 321536},
                ],
                "evals": [],
            },
            "journal": [],
            "profiles": [],
            "tail": [],
            "active": [0, 1, 2, 3],
            "saved": 0,
        }
        projected = project(ref, data)
        r1, r2 = projected["rows"]
        self.assertEqual(r1["v2/sampling_rows"], 131072)
        self.assertAlmostEqual(r1["v2/stage2_sps"], 131072 / 5.0, places=3)
        self.assertAlmostEqual(r1["v2/stage2_collect_sps"], 131072 / 2.0, places=3)
        self.assertEqual(r2["v2/sampling_rows"], 190464)
        self.assertAlmostEqual(r2["v2/stage2_sps"], 190464 / 5.0, places=3)
        self.assertAlmostEqual(r2["v2/stage2_collect_sps"], 190464 / 2.0, places=3)
        self.assertEqual(projected["iteration_steps"], 190464)


if __name__ == "__main__":
    unittest.main()
