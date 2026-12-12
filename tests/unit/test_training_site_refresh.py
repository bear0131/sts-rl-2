"""Check live/history separation with the same on-disk format as the systemd timers."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "research/monitor-8773/publish_site.py"
spec = importlib.util.spec_from_file_location("training_site", SCRIPT)
site = importlib.util.module_from_spec(spec)
spec.loader.exec_module(site)
monitor = site.monitor


def run(rid, number, active=False):
    return dict(run_id=rid, label=rid, archived=not active, training_start_bjt="2026-01-01T00:00",
                training_activity=dict(state="running" if active else "stopped", checked_at=1),
                ranks=[dict(alive=active, saved_round=number)],
                rows=[{"rollout_round": number, "global_timesteps": number * 64,
                       "v2/completed_total": 5}])


class SiteTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        access = root / "access.json"
        access.write_text("{}")
        for ctx in (
            patch.multiple(site, STATE=root / "snapshot", HISTORY=root / "cache", ACCESS=access),
            patch.object(monitor, "DEFAULT_BEIJING_RUNS", (
                dict(run_id="current", parent_run_id="parent", directory="current"),
                dict(run_id="parent", directory="parent"),
            )),
            patch.object(monitor, "load_history_catalog", return_value=[]),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        self.inv = {"parent": dict(run_id="parent", rollout_round=1, rows=[])}
        self.cache = monitor.build_public_bundle(
            [run("current", 2), run("parent", 1), run("archived", 3)], self.inv)
        self.cache["rows"][0]["v2/eval_games"] = 256
        monitor.write_bundle_atomic(site.STATE, self.cache, self.inv)

    def test_live_only_polls_primary_and_preserves_cached_lineage(self):
        current = run("current", 2, True)
        current["directory"] = "private"
        with patch.object(monitor, "fetch_beijing_run", return_value=current) as fetch, \
             patch.object(monitor, "fetch_beijing_inventory", side_effect=AssertionError), \
             patch.object(monitor, "load_archived_runs", side_effect=AssertionError), \
             patch.object(site, "upload") as upload, patch("sys.argv", ["publish", "--live"]):
            site.main()
        fetch.assert_called_once()
        upload.assert_called_once()
        endpoint, rid, raw, _ = upload.call_args.args
        self.assertEqual((endpoint, rid), ("/api/monitor/curves", "current"))
        data = json.loads(raw)
        self.assertNotIn("directory", data)
        self.assertEqual([r["v2/completed_total"] for r in data["rows"]], [5, 10])
        self.assertEqual({r["run_id"] for r in data["comparisons"]}, {"archived", "parent"})
        self.assertEqual(data["training_activity"]["state"], "running")
        self.assertEqual(data["rows"][-1]["v2/eval_games"], 256)

    def test_live_uses_new_history_cache(self):
        cache = monitor.build_public_bundle(
            [run("current", 2), run("parent", 1), run("extra", 3)], self.inv)
        monitor.write_bundle_atomic(site.HISTORY, cache, self.inv)
        with patch.object(monitor, "fetch_beijing_run", return_value=run("current", 2, True)):
            data, _ = site.refresh(live=True)
        self.assertEqual({r["run_id"] for r in data["comparisons"]}, {"parent", "extra"})

    def test_secondary_failure_does_not_block_the_primary(self):
        parent = run("parent", 1, True)
        parent["training_activity"]["checked_at"] = 4
        monitor.write_bundle_atomic(site.HISTORY, monitor.build_public_bundle(
            [run("current", 2, True), parent], self.inv), self.inv)
        with patch.object(monitor, "fetch_beijing_run", side_effect=[run("current", 2, True), OSError()]):
            data, _ = site.refresh(live=True)
        self.assertEqual(data["run_id"], "current")
        activity = data["comparisons"][0]["training_activity"]
        self.assertEqual((activity["state"], activity["checked_at"]), ("unknown", 4))

    def test_history_never_publishes_curves_or_replaces_live_snapshot(self):
        with patch.object(site, "refresh", return_value=(self.cache, self.inv)), \
             patch.object(site, "upload") as upload, patch("sys.argv", ["publish", "--history"]):
            site.main()
            site.main()
        upload.assert_called_once()
        self.assertEqual(upload.call_args.args[0], "/api/monitor/trajectories/parent")
        self.assertTrue((site.HISTORY / "curves.json").exists())
        self.assertEqual(json.loads((site.STATE / "curves.json").read_bytes()), self.cache)

    def test_failed_put_is_retried_and_same_round_corrections_are_sent(self):
        with patch.object(site, "upload", side_effect=[OSError(), None, None]) as upload:
            with self.assertRaises(OSError):
                site.upload_inventories(self.inv, {})
            site.upload_inventories(self.inv, {})
            site.upload_inventories(self.inv, {})
            self.inv["parent"]["rows"].append({"floor": 5})
            site.upload_inventories(self.inv, {})
            self.assertEqual(upload.call_count, 3)

    def test_failed_live_read_never_restamps_an_old_curve(self):
        with patch.object(monitor, "fetch_beijing_run", side_effect=RuntimeError), \
             patch.object(site, "upload") as upload, patch("sys.argv", ["publish", "--live"]):
            with self.assertRaises(RuntimeError):
                site.main()
        upload.assert_not_called()
        self.assertEqual(json.loads((site.STATE / "curves.json").read_bytes()), self.cache)

    def test_live_detects_start_bjt_for_new_primary_run_and_skips_trajectory_rewrite(self):
        traj_path = site.STATE / "trajectories" / "parent.json"
        before_stat = traj_path.stat()
        new_specs = (
            dict(run_id="brand_new", directory="brand_new", python="python3"),
            dict(run_id="current", parent_run_id="parent", directory="current", python="python3"),
            dict(run_id="parent", directory="parent", python="python3"),
        )
        new_run = run("brand_new", 1, True)
        new_run["training_start_bjt"] = "2026-12-12T19:00"
        with patch.object(monitor, "DEFAULT_BEIJING_RUNS", new_specs), \
             patch.object(monitor, "_detect_start_epoch_remote", return_value={"brand_new": 1797073200.0}) as detect, \
             patch.object(monitor, "fetch_beijing_run", return_value=new_run) as fetch, \
             patch.object(site, "upload") as upload, patch("sys.argv", ["publish", "--live"]):
            site.main()
        detect.assert_called_once()
        self.assertEqual(detect.call_args.args[3], ["brand_new"])
        self.assertEqual(fetch.call_args.kwargs["start_bjt"], "2026-12-12T19:00")
        upload.assert_called_once()
        self.assertEqual(upload.call_args.args[1], "brand_new")
        after_stat = traj_path.stat()
        self.assertEqual((after_stat.st_ino, after_stat.st_mtime_ns), (before_stat.st_ino, before_stat.st_mtime_ns))
