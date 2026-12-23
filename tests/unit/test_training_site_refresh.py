"""Check live/history separation with the same on-disk format as the systemd timers."""
import fcntl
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

    def test_only_slow_history_poll_allows_concurrent_live_refresh(self):
        def busy():
            with (site.HISTORY.parent / ".publish-peak.lock").open("a+") as other:
                try:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
                return False

        original = monitor.stitch_branch_lineage
        def stitch(*args):
            self.assertTrue(busy())
            return original(*args)

        for mode in ("--history", "--live"):
            def poll(spec, **kwargs):
                self.assertEqual(busy(), mode == "--live")
                return run(spec["run_id"], 2 if spec["run_id"] == "current" else 1)

            with patch.object(monitor, "fetch_beijing_run", side_effect=poll) as fetch, \
                 patch.object(monitor, "fetch_beijing_inventory", return_value=None), \
                 patch.object(monitor, "load_archived_runs", return_value=[]), \
                 patch.object(monitor, "stitch_branch_lineage", side_effect=stitch) as merge, \
                 patch.object(site, "upload"), patch("sys.argv", ["publish", mode]):
                site.main()
                self.assertTrue(fetch.called and merge.called)
            self.assertFalse(busy())

    def test_live_only_polls_primary_and_preserves_cached_lineage(self):
        # When primary inventory already matches saved_round, live poll skips inventory SSH.
        inv_both = {**self.inv, "current": dict(run_id="current", rollout_round=2, rows=[])}
        cache = monitor.build_public_bundle(
            [run("current", 2), run("parent", 1), run("archived", 3)], inv_both)
        cache["rows"][0]["v2/eval_games"] = 256
        monitor.write_bundle_atomic(site.STATE, cache, inv_both)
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
        self.assertTrue(data["inventory_available"])
        self.assertEqual([r["v2/completed_total"] for r in data["rows"]], [5, 10])
        self.assertEqual({r["run_id"] for r in data["comparisons"]}, {"archived", "parent"})
        self.assertEqual(data["training_activity"]["state"], "running")
        self.assertEqual(data["rows"][-1]["v2/eval_games"], 256)

    def test_live_uses_new_history_cache(self):
        cache = monitor.build_public_bundle(
            [run("current", 2), run("parent", 1), run("extra", 3)], self.inv)
        monitor.write_bundle_atomic(site.HISTORY, cache, self.inv)
        with patch.object(monitor, "fetch_beijing_run", return_value=run("current", 2, True)), \
             patch.object(monitor, "fetch_beijing_inventory", return_value=None):
            data, _ = site.refresh(live=True)
        self.assertEqual({r["run_id"] for r in data["comparisons"]}, {"parent", "extra"})

    def test_secondary_failure_does_not_block_the_primary(self):
        parent = run("parent", 1, True)
        parent["training_activity"]["checked_at"] = 4
        monitor.write_bundle_atomic(site.HISTORY, monitor.build_public_bundle(
            [run("current", 2, True), parent], self.inv), self.inv)
        with patch.object(monitor, "fetch_beijing_run", side_effect=[run("current", 2, True), OSError()]), \
             patch.object(monitor, "fetch_beijing_inventory", return_value=None):
            data, _ = site.refresh(live=True)
        self.assertEqual(data["run_id"], "current")
        activity = data["comparisons"][0]["training_activity"]
        self.assertEqual((activity["state"], activity["checked_at"]), ("unknown", 4))

    def test_history_never_publishes_curves_or_replaces_live_snapshot(self):
        with patch.object(site, "refresh", return_value=(self.cache, self.inv)), \
             patch.object(site, "upload") as upload, patch("sys.argv", ["publish", "--history"]):
            site.main()
            site.main()
        endpoints = [c.args[0] for c in upload.call_args_list]
        self.assertNotIn("/api/monitor/curves", endpoints)
        # First pass uploads trajectory + 3 per-run curves; second pass deduplicates everything (0 uploads).
        self.assertEqual(
            set(endpoints),
            {
                "/api/monitor/trajectories/parent",
                "/api/monitor/run-curves/current",
                "/api/monitor/run-curves/parent",
                "/api/monitor/run-curves/archived",
            },
        )
        self.assertEqual(len(endpoints), 4)
        self.assertTrue((site.HISTORY / "curves.json").exists())
        self.assertEqual(json.loads((site.STATE / "curves.json").read_bytes()), self.cache)

    def test_history_unstitches_cache_and_live_restitches_cleanly(self):
        parent_rows = [
            {"rollout_round": r, "global_timesteps": r * 100, "v2/completed_total": r * 10}
            for r in range(1, 5)
        ]
        child_rows = [
            {"rollout_round": r, "global_timesteps": r * 100, "v2/completed_total": (r - 4) * 15}
            for r in range(5, 8)
        ]
        parent = dict(run("parent", 4, False), rows=parent_rows)
        child = dict(run("current", 7, True), branch_round=4, rows=child_rows)
        stitched = monitor.stitch_branch_lineage([child, parent], monitor.DEFAULT_BEIJING_RUNS)
        full_bundle = monitor.build_public_bundle(stitched, self.inv)
        with patch.object(site, "refresh", return_value=(full_bundle, self.inv)), \
             patch.object(site, "upload"), patch("sys.argv", ["publish", "--history"]):
            site.main()
        # History cache stores child un-stitched (only R5..R7) to prevent quadratic disk bloat.
        cached = json.loads((site.HISTORY / "curves.json").read_text())
        self.assertEqual([r["rollout_round"] for r in cached["rows"]], [5, 6, 7])
        self.assertEqual([r["v2/completed_total"] for r in cached["rows"]], [15, 30, 45])
        # Live refresh re-stitches parent R1..R4 + child R5..R7 with exact cumulative totals.
        live_child = dict(child, rows=child_rows + [{"rollout_round": 8, "global_timesteps": 800, "v2/completed_total": 60}])
        with patch.object(monitor, "fetch_beijing_run", return_value=live_child), \
             patch.object(monitor, "fetch_beijing_inventory", return_value=None):
            live_bundle, _ = site.refresh(live=True)
        self.assertEqual([r["rollout_round"] for r in live_bundle["rows"]], list(range(1, 9)))
        self.assertEqual([r["v2/completed_total"] for r in live_bundle["rows"]], [10, 20, 30, 40, 55, 70, 85, 100])

    def test_existing_keeps_newer_state_primary_and_hydrates_deferred_comparisons(self):
        long_rows = [{"rollout_round": r, "global_timesteps": r * 64, "v2/completed_total": r * 10} for r in range(1, 31)]
        newer_primary = dict(run("current", 12, True), rows=long_rows[:12], updated_at=999.0)
        older_primary = dict(run("current", 10, True), rows=long_rows[:10], updated_at=500.0)
        stopped_comp = dict(run("parent", 30, False), rows=long_rows)
        full_newer = monitor.build_public_bundle([newer_primary, stopped_comp], self.inv)
        slim_newer, rc_newer = monitor.split_public_curves_bundle(full_newer, defer_threshold=5)
        self.assertTrue(slim_newer["comparisons"][0]["rows_deferred"])
        site.write_live_curves_atomic(site.STATE, slim_newer)
        site.write_run_curves_atomic(site.STATE, rc_newer)
        monitor.write_bundle_atomic(site.HISTORY, monitor.build_public_bundle([older_primary, stopped_comp], self.inv), self.inv)
        with patch.object(site, "upload") as upload, patch("sys.argv", ["publish", "--existing"]):
            site.main()
        by_ep = {c.args[0]: json.loads(c.args[2]) for c in upload.call_args_list}
        # Primary stays at newer R12 from STATE (not rolled back to HISTORY R10), and parent keeps all 30 rows!
        self.assertEqual(by_ep["/api/monitor/curves"]["rows"][-1]["rollout_round"], 12)
        self.assertEqual(len(by_ep["/api/monitor/run-curves/parent"]["rows"]), 30)

    def test_slow_inventory_does_not_overwrite_newer_or_lose_pending_means(self):
        def snap(r):
            return dict(run_id="current", rollout_round=r, global_step=64*r,
                        slot_means=dict(floor=10+r, slots=512), rows=[dict(floor=0)])
        newest = snap(8)
        site.write_trajectory_atomic(site.STATE, "current", newest)
        old = dict(current=snap(7))
        with patch.object(monitor, "DEFAULT_BEIJING_RUNS", (dict(run_id="current", rolling_latest=True),)):
            with site.cache_lock(exclusive=True):
                site.reconcile_rolling_snapshots(old)
        self.assertEqual(old["current"], newest)
        missing = run("current", 6, True)
        site.attach_rolling_means(missing)
        self.assertNotIn("v2/inventory_floor", missing["rows"][0])
        later = run("current", 7, True)
        later["rows"].extend(run("current", 8)["rows"])
        site.attach_rolling_means(later)
        self.assertEqual([r["v2/inventory_floor"] for r in later["rows"]], [17, 18])
        self.assertEqual(later["rows"][0]["v2/inventory_slots"], 512)
        wrong = run("current", 7)
        wrong["rows"][0]["global_timesteps"] += 1
        site.attach_rolling_means(wrong)
        self.assertNotIn("v2/inventory_slots", wrong["rows"][0])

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
             patch.object(monitor, "fetch_beijing_inventory", return_value=None), \
             patch.object(site, "upload") as upload, patch("sys.argv", ["publish", "--live"]):
            site.main()
        detect.assert_called_once()
        self.assertEqual(detect.call_args.args[3], ["brand_new"])
        self.assertEqual(fetch.call_args.kwargs["start_bjt"], "2026-12-12T19:00")
        upload.assert_called_once()
        self.assertEqual(upload.call_args.args[1], "brand_new")
        after_stat = traj_path.stat()
        self.assertEqual((after_stat.st_ino, after_stat.st_mtime_ns), (before_stat.st_ino, before_stat.st_mtime_ns))

    def test_live_fetches_and_uploads_missing_primary_inventory_with_rolling_fallback_and_caches_it(self):
        parent_traj = site.STATE / "trajectories" / "parent.json"
        before_stat = parent_traj.stat()
        new_specs = (
            dict(run_id="brand_new", directory="brand_new", python="python3"),
            dict(run_id="current", parent_run_id="parent", directory="current", python="python3"),
            dict(run_id="parent", directory="parent", python="python3"),
        )
        # saved_round=0 simulates a brand-new branch before its first save_every=120 checkpoint.
        fresh_run = dict(run("brand_new", 3, True), ranks=[dict(alive=True, saved_round=0)])
        rolling_inv = dict(run_id="brand_new", rollout_round=3, rows=[{"floor": 12, "terminal": False}], terminal_count=0)
        with patch.object(monitor, "DEFAULT_BEIJING_RUNS", new_specs), \
             patch.object(monitor, "_detect_start_epoch_remote", return_value={"brand_new": 1797073200.0}), \
             patch.object(monitor, "fetch_beijing_run", return_value=fresh_run), \
             patch.object(monitor, "fetch_beijing_inventory", return_value=rolling_inv) as fetch_inv, \
             patch.object(site, "upload") as upload, patch("sys.argv", ["publish", "--live"]):
            site.main()
        fetch_inv.assert_called_once()
        self.assertTrue(fetch_inv.call_args.kwargs["allow_latest_rolling"])
        endpoints = [c.args[0] for c in upload.call_args_list]
        self.assertEqual(endpoints, ["/api/monitor/trajectories/brand_new", "/api/monitor/curves"])
        curves_payload = json.loads(upload.call_args_list[1].args[2])
        self.assertTrue(curves_payload["inventory_available"])
        self.assertTrue((site.STATE / "trajectories" / "brand_new.json").is_file())
        # Unchanged parent trajectory must remain untouched on disk.
        after_stat = parent_traj.stat()
        self.assertEqual((after_stat.st_ino, after_stat.st_mtime_ns), (before_stat.st_ino, before_stat.st_mtime_ns))
        # Second live tick reuses cached rolling inventory without hitting SSH again.
        with patch.object(monitor, "DEFAULT_BEIJING_RUNS", new_specs), \
             patch.object(monitor, "fetch_beijing_run", return_value=fresh_run), \
             patch.object(monitor, "fetch_beijing_inventory", side_effect=AssertionError), \
             patch.object(site, "upload") as upload2, patch("sys.argv", ["publish", "--live"]):
            site.main()
        self.assertEqual([c.args[0] for c in upload2.call_args_list], ["/api/monitor/curves"])
        self.assertTrue(json.loads(upload2.call_args_list[0].args[2])["inventory_available"])
