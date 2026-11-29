import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from tools.training_watchdog import assess, debounce, training_windows, trend, volumes, wake_executable, wake_if_unattended, write_json


def rows(wins):
    return [dict(rollout_round=i + 1, training_wins=w, training_games=400, training_source="run",
                 optimizer_steps=16, **{"game/floor_mean": 43., "pure_rl/value_pre/all/explained_variance": .55})
            for i, w in enumerate(wins)]


class TrainingWatchdogTest(unittest.TestCase):
    def test_updated_desktop_package_resolves_after_the_configured_version_disappears(self):
        import os

        installed = os.path.abspath("new-desktop-version")
        exe = os.path.join(installed, "app", "resources", "codex.exe")
        found = subprocess.CompletedProcess([], 0, stdout=installed + "\n")
        with patch("tools.training_watchdog.os.name", "nt"), \
             patch("tools.training_watchdog.shutil.which", side_effect=lambda p: p if p == exe else None), \
             patch("tools.training_watchdog.subprocess.run", return_value=found) as probe:
            self.assertEqual(wake_executable(["superseded.exe"]), exe)
            probe.assert_called_once()

    def test_ack_accepts_the_delivered_timestamp_or_exact_time_but_rejects_a_neighbor(self):
        event = {"at": 1795485840.4595768, "round": 240}
        displayed = f"{event['at']:.6f}"
        self.assertNotEqual(float(displayed), event["at"])
        for accepted in (displayed, str(event["at"])):
            with self.subTest(accepted=accepted), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                pending = root / "pending.json"
                write_json(pending, event)
                command = [sys.executable, "-m", "tools.training_watchdog", "ack", tmp, "--event-at"]
                rejected = subprocess.run([*command, "1795485840.459578"], capture_output=True)
                self.assertNotEqual(rejected.returncode, 0)
                self.assertEqual(json.loads(pending.read_bytes()), event)
                subprocess.run([*command, accepted], check=True, capture_output=True)
                self.assertFalse(pending.exists())
                self.assertEqual(json.loads((root / f"handled-{displayed}.json").read_bytes()), event)

    def test_persistent_trend_alerts_once_for_each_completed_window(self):
        state = {}
        issue = {'trend': [{'end': 120}]}
        self.assertEqual(debounce(issue, state, 1, 120), issue)
        state['notified'].append('trend')
        self.assertFalse(debounce(issue, state, 200, 120))
        next_issue = {'trend': [{'end': 144}]}
        self.assertEqual(debounce(next_issue, state, 201, 120), next_issue)

    def test_full_search_budget_and_slow_unfinished_sampling(self):
        c = dict(run_id="run", first_round=1, target_round=None, ranks=1, stall_seconds=1200,
                 numeric_keys=[], win_window=400, optimizer_steps=16, sampling_limit=335.9,
                 trend_window=12, anchor_round=1, normal_budget=256, boss_budget=1024)
        data = rows([0])
        data[0].update({"token/search_roots": 3, "token/search_boss_roots": 1, "token/search_leaves": 1536})
        rank = dict(rank=0, alive=True, saved_round=1, progress=dict(round=2, event="sampling"))
        page = dict(run_id="run", rows=data, ranks=[rank], updated_at=1)
        state = {}
        self.assertFalse(assess(c, page, state, 1))
        c["combat_return"] = "room-gae"
        self.assertIn("combat_return", assess(c, page, state, 1))
        data[0]["token/combat_return"] = "room-gae"
        self.assertFalse(assess(c, page, state, 1))
        c["search_profile_keys"] = ["token/profile_student"]
        self.assertEqual(assess(c, page, state, 1)["curves"]["missing"], c["search_profile_keys"])
        data[0].update({"token/profile_student": .41, "token/profile_sampled_batches": 12})
        page["updated_at"] = 340
        self.assertEqual(assess(c, page, state, 340)["sampling"]["profile"], {"token/profile_student": .41})
        rank["progress"]["event"] = "update"
        data[0]["token/search_leaves"] -= 1
        issues = assess(c, page, state, 341)
        self.assertIn("search_phase", issues)
        self.assertNotIn("sampling", issues)

    def test_all_endings_windows_use_disjoint_games_and_rewards(self):
        data = rows([120, 120, 200, 200, 280, 280, 320])
        for row, games, wins, reward in zip(data, [300, 100] * 3 + [250],
                                            [100, 40] * 3 + [220], [180., 80.] * 3 + [300.]):
            row.update({"game/round_completed_games": games, "game/round_completed_wins": wins,
                        "game/episode_return_games": games, "game/episode_return_sum": reward})
        self.assertIsNone(trend(data, 2))
        windows = training_windows(data, 2, all_endings=True)
        self.assertEqual([(w["end"], w["wins"], w["games"]) for w in windows],
                         [(2, 140, 400), (4, 140, 400), (6, 140, 400)])
        self.assertEqual(windows[0]["mean_reward"], .65)
        self.assertEqual((windows[0]["floor"], windows[0]["floor_scope"]), (43., "recent_games"))
        self.assertEqual(trend(data, 2, all_endings=True), windows)
        data[0]["game/episode_return_games"] = 299
        with self.assertRaisesRegex(ValueError, "round 1"):
            training_windows(data, 2, all_endings=True)

    def test_all_endings_trend_weights_floors_and_rechecks_the_persisted_window(self):
        data = rows([0] * 6)
        for i, row in enumerate(data):
            count = (300, 100)[i % 2]
            floor = (14., 17.)[i % 2] + (0.52 if i >= 4 else 0.)
            row.update({"game/round_completed_games": count, "game/round_completed_wins": int(i == 5),
                        "game/episode_return_games": count, "game/round_floor_mean": floor,
                        "game/episode_return_sum": count * (.052 if i >= 4 else .047)})
        windows = training_windows(data, 2, all_endings=True)
        self.assertAlmostEqual(windows[0]["floor"], 14.75)
        self.assertAlmostEqual(windows[-1]["floor"], 15.27)
        self.assertEqual(windows[-1]["floor_scope"], "all_endings")
        c = dict(run_id="run", first_round=1, target_round=None, ranks=1, stall_seconds=1200,
                 numeric_keys=[], win_window=400, optimizer_steps=16, sampling_limit=335.9,
                 trend_window=2, trend_all_endings=True, consider_reward_and_floor=True)
        page = dict(run_id="run", rows=data, ranks=[dict(rank=0, alive=True, saved_round=6)], updated_at=10)
        state = dict(trend_round=6, trend=windows)
        self.assertEqual(assess(c, page, state, 10), {})
        self.assertIsNone(state["trend"])
        for row in data[-2:]:
            row["game/round_floor_mean"] -= .52
        self.assertIn("trend", assess(c, page, {}, 10))
        data[0].pop("game/round_floor_mean")
        with self.assertRaisesRegex(ValueError, "floors in round 1"):
            training_windows(data, 2, all_endings=True)
        data[0].update({"game/round_completed_games": 0, "game/episode_return_games": 0,
                        "game/episode_return_sum": 0.})
        self.assertEqual(training_windows(data, 2, all_endings=True)[0]["floor"], 17.)

    def test_unattended_event_resumes_only_the_same_thread_once(self):
        with tempfile.TemporaryDirectory() as temp, patch("tools.training_watchdog.subprocess.run") as start:
            root = Path(temp)
            config = dict(wake_thread="53820c5e-67c4-467a-95a0-193b9b35bfae", codex_cli="codex", workspace=temp)
            event = dict(at=100., issues={"trainer": "stopped"})
            start.return_value = subprocess.CompletedProcess([], 0, b'Queued message.\n', b'')
            wake_if_unattended(root, event, config, 101.)
            start.assert_not_called()
            wake_if_unattended(root, event, config, 200.)
            wake_if_unattended(root, event, config, 300.)
            self.assertEqual(start.call_count, 1)
            self.assertEqual(start.call_args.args[0][:5], ["codex", "queue", "--thread", config["wake_thread"], "--message"])
            self.assertEqual(start.call_args.args[0][-1], "--resume")
            self.assertIn("queued and resumed", (root / 'delivery-100.000000').read_text())
            config['codex_cli'] = ['missing-codex-executable', sys.executable]
            wake_if_unattended(root, dict(event, at=105.), config, 210.)
            self.assertEqual(start.call_args.args[0][0],sys.executable)

    def test_queue_without_resume_remains_claimable_by_the_sleeping_chat(self):
        from tools.training_watchdog import wait
        with tempfile.TemporaryDirectory() as temp, patch('tools.training_watchdog.subprocess.run') as send:
            root = Path(temp)
            config = dict(wake_thread='53820c5e-67c4-467a-95a0-193b9b35bfae', codex_cli='codex', workspace=temp)
            event = dict(at=100., issues={'trainer':'stopped'})
            write_json(root/'pending.json', event)
            send.return_value = subprocess.CompletedProcess([], 1, b'', b'failed to queue')
            with self.assertRaises(OSError):
                wake_if_unattended(root, event, config, 200.)
            self.assertFalse((root/'delivery-100.000000').exists())
            send.return_value = subprocess.CompletedProcess([], 0, b'Queued message', b'Warning: message was queued, but could not resume thread')
            wake_if_unattended(root, event, config, 245.)
            wake_if_unattended(root, event, config, 290.)
            self.assertEqual(send.call_count, 2)
            self.assertFalse((root/'delivery-100.000000').exists())
            with patch('builtins.print') as reply:
                wait(root)
            self.assertEqual(json.loads(reply.call_args.args[0]), event)

    def test_windows_desktop_fallback_opens_the_named_chat_only_once_per_event(self):
        from tools.training_watchdog import open_queued_chat
        with tempfile.TemporaryDirectory() as temp, patch('tools.training_watchdog.os.startfile', create=True) as open_link:
            queued = Path(temp)/'queued-100.000000'
            thread = '53820c5e-67c4-467a-95a0-193b9b35bfae'
            open_queued_chat(queued, thread)
            open_queued_chat(queued, thread)
            open_link.assert_called_once_with(f'codex://threads/{thread}', 'open', show_cmd=0)
            self.assertFalse((queued.parent/'delivery-100.000000').exists())

    def test_stall_disconnect_metrics_and_terminal_checkpoint(self):
        config = dict(run_id="run", first_round=1, target_round=3, ranks=2, stall_seconds=1000,
                      numeric_keys=["game/floor_mean"], win_window=400, optimizer_steps=16,
                      sampling_limit=335.9, trend_window=12)
        machines = [dict(rank=i, alive=True, saved_round=2) for i in range(2)]
        page = dict(run_id="run", rows=rows([160, 162]), ranks=machines, updated_at=20)
        state = {}
        self.assertEqual(assess(config, page, state, 20), {})
        page["rows"][-1]["monitor/slowest/rollout_sec"] = 350
        self.assertIn("sampling", assess(config, page, state, 20))
        page["rows"][-1]["monitor/slowest/rollout_sec"] = 300
        machines[0].update(alive=False, connection_error="read timeout")
        self.assertEqual(set(assess(config, page, state, 20)), {"connection"})
        machines[0]["connection_error"] = "SSH exit 1: IndentationError: unexpected indent"
        self.assertIn("collector_code", debounce(assess(config,page,state,20),{},20,120))
        machines[0].pop("connection_error")
        self.assertIn("trainer", assess(config, page, state, 20))
        self.assertNotIn("stalled", assess(config, page, state, 1021))
        page["updated_at"] = 1022
        self.assertNotIn("stalled", assess(config, page, state, 1022))
        page["updated_at"] = 2023
        self.assertIn("stalled", assess(config, page, state, 2023))
        page.update(rows=rows([160, 162, 165]), updated_at=2024)
        for m in machines:
            m.update(alive=False, saved_round=3)
        self.assertEqual(set(assess(config, page, state, 2024)), {"finished"})
        self.assertEqual(set(assess(dict(config,target_round=None), page, state, 2024)), {"trainer"})
        del page["rows"][-1]["game/floor_mean"]
        self.assertIn("curves", assess(config, page, state, 2025))

    def test_desktop_poll_gap_and_remote_progress_do_not_report_frozen_chart_as_stalled(self):
        c = dict(run_id="run", first_round=1, target_round=None, ranks=2, stall_seconds=1000,
                 numeric_keys=[], win_window=400, optimizer_steps=16, sampling_limit=335.9,
                 trend_window=12, poll_seconds=45)
        ranks = [dict(rank=i, alive=True, saved_round=1) for i in range(2)]
        page = dict(run_id="run", rows=rows([0]), ranks=ranks, updated_at=10)
        state = {"checked_at": 10}
        self.assertFalse(assess(c, page, state, 10))
        page["updated_at"] = 1321
        self.assertNotIn("stalled", assess(c, page, state, 1321))
        state["checked_at"] = 2290
        page["updated_at"] = 2332
        for r in ranks:
            r["saved_round"] = 5
        self.assertNotIn("stalled", assess(c, page, state, 2332))
        state["checked_at"] = 3300
        page["updated_at"] = 3333
        self.assertEqual(assess(c, page, state, 3333)["stalled"]["last_saved"], 5)

    def test_completed_round_wall_uses_the_slowest_rank_and_keeps_missed_rounds(self):
        limit = 337.636
        config = dict(run_id="run", first_round=1, target_round=None, ranks=2, stall_seconds=1000,
                      numeric_keys=[], win_window=400, optimizer_steps=16, sampling_limit=335.9,
                      trend_window=12, round_wall_limit=limit)
        ranks = [dict(rank=i, alive=True, saved_round=3) for i in range(2)]
        page = dict(run_id="run", rows=rows([160, 162, 164]), ranks=ranks, updated_at=10)
        first, second, third = page["rows"]
        first.update(iteration_wall_sec=320, **{"monitor/slowest/iteration_wall_sec": 350})
        second["iteration_wall_sec"] = 340
        third["iteration_wall_sec"] = limit
        state = {}
        report = assess(config, page, state, 10)["round_wall"]
        self.assertEqual(report, {"rounds": [{"round": 1, "seconds": 350}, {"round": 2, "seconds": 340}],
                                  "seconds_limit": limit})
        self.assertIn("round_wall", debounce({"round_wall": report}, state, 10, 120))
        self.assertEqual(assess(config, page, state, 11)["round_wall"], report)
        state["wall_reported_through"] = 2
        self.assertNotIn("round_wall", assess(config, page, state, 12))

    def test_speed_alerts_off_ignores_live_and_completed_times_but_reports_trainer_failure(self):
        config = dict(run_id="run", first_round=1, target_round=None, ranks=2, stall_seconds=1000,
                      numeric_keys=[], win_window=400, optimizer_steps=16, trend_window=12,
                      anchor_round=1, normal_budget=256, sampling_limit=None, round_wall_limit=None)
        row = rows([160])[0]
        row.update(rollout_sec=800, iteration_wall_sec=900,
                   **{"token/search_roots": 1, "token/search_leaves": 256})
        ranks = [dict(rank=0, alive=True, saved_round=1, progress=dict(event="sampling", round=2)),
                 dict(rank=1, alive=False, saved_round=1)]
        page = dict(run_id="run", rows=[row], ranks=ranks, updated_at=900)
        state = dict(sampling_since={"0/2": 1}, checked_at=890)
        self.assertEqual(set(assess(config, page, state, 900)), {"trainer"})
        self.assertFalse(state.get("sampling_since"))

    def test_trend_uses_complete_windows_and_rearms_after_recovery(self):
        flat = rows([160] * 36)
        self.assertIsNone(trend(flat[:35], 12))
        self.assertEqual([v["end"] for v in trend(flat, 12)], [12, 24, 36])
        self.assertIsNone(trend(rows([160] * 24 + [172] * 12), 12))
        state = {}
        self.assertFalse(debounce({"connection": "timeout"}, state, 1, 120))
        self.assertFalse(debounce({}, state, 50, 120))
        self.assertFalse(debounce({"connection": "timeout"}, state, 60, 120))
        self.assertIn("connection", debounce({"connection": "timeout"}, state, 180, 120))
        state["notified"].append("connection")
        self.assertFalse(debounce({"connection": "timeout"}, state, 300, 120))
        debounce({}, state, 310, 120)
        self.assertFalse(state["notified"])

    def test_whole_game_watch_uses_actual_actions_and_the_natural_game_endpoint(self):
        c = dict(run_id="run", first_round=1, target_round=None, ranks=2, stall_seconds=1000,
                 numeric_keys=["game/floor_mean"], win_window=400, optimizer_steps=24, sampling_limit=335.9,
                 trend_window=12, collection_unit="games", games_per_round=512, target_step=1000, target_min_round=2)
        ranks = [dict(rank=i, alive=True, saved_round=2) for i in range(2)]
        page = dict(run_id="run", rows=rows([160, 162]), ranks=ranks, updated_at=20)
        row = page["rows"][-1]
        row.update(optimizer_steps=17, global_timesteps=1010, transitions_global=510)
        row.update({"episode_rollout/assigned_updates": 17, "episode_rollout/training_rows_global": 510,
                    "episode_rollout/completed_games_global": 512, "episode_rollout/censored_games_global": 0,
                    "episode_rollout/tail_bootstraps_global": 0})
        self.assertEqual(assess(c, page, {}, 20), {})
        for k in ("episode_rollout/censored_games_global", "episode_rollout/tail_bootstraps_global",
                  "episode_rollout/training_rows_global", "episode_rollout/completed_games_global"):
            row[k] += 1
            self.assertIn("complete_games", assess(c, page, {}, 20))
            row[k] -= 1
        for rank in ranks:
            rank["alive"] = False
        self.assertEqual(set(assess(c, page, {}, 20)), {"finished"})
        row["global_timesteps"] = 999
        self.assertEqual(set(assess(c, page, {}, 20)), {"trainer"})

    def test_disk_alert_rearms_only_after_a_complete_healthy_sample(self):
        def machine(rank, free):
            return dict(rank=rank, volumes={v: dict(total=100, free=free) for v in ("system", "data")})

        def read(machines, checked_at=100):
            return volumes(dict(checked_at=checked_at, ranks=machines), 101, 2)

        low, healthy = machine(0, 24), machine(1, 25)
        warning = read([low, healthy])
        state = {}
        self.assertEqual(debounce(warning, state, 100, 120), warning)
        state["notified"].append("disk")
        disconnected = dict(machine(0, 30), connection_error="SSH closed")
        missing_volume = dict(rank=0, volumes={"system": {"total": 100, "free": 30}})
        for unknown in (read([disconnected, healthy]), read([healthy]), read([healthy, healthy]),
                        read([missing_volume, healthy]), read([machine(0, 30), healthy], checked_at=-300)):
            self.assertIn("disk_monitor", unknown)
            debounce(unknown, state, 101, 120)
            self.assertIn("disk", state["notified"])
            self.assertNotIn("disk", debounce(warning, state, 102, 120))
        for unavailable in (disconnected, dict(rank=0, volumes=None), dict(rank=0, volumes={"data": None})):
            partial = read([unavailable, machine(1, 20)])
            self.assertEqual(partial["disk"], [[1, "system", 20.0], [1, "data", 20.0]])
            self.assertIn("disk_monitor", partial)
        debounce(read([machine(0, 25), healthy]), state, 103, 120)
        self.assertNotIn("disk", state["notified"])
        self.assertEqual(debounce(warning, state, 104, 120), warning)

    def test_low_disk_reaches_waiter_without_invoking_an_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "volumes.json"
            machines = [dict(rank=0, volumes={"system": {"total": 100, "free": 25},
                                              "data": {"total": 100, "free": 24}})]
            write_json(path, dict(checked_at=100, ranks=machines))
            issue = volumes(path, 101, 1)
            self.assertEqual(issue, {"disk": [[0, "data", 24.0]]})
            state = {}
            self.assertEqual(debounce(issue, state, 101, 120), issue)
            event = dict(at=time.time(), issues=issue)
            waiter = subprocess.Popen([sys.executable, "-m", "tools.training_watchdog", "wait", tmp],
                                      stdout=subprocess.PIPE, text=True)
            try:
                write_json(root / "pending.json", event)
                self.assertEqual(json.loads(waiter.communicate(timeout=10)[0]), event)
                self.assertEqual(waiter.returncode, 0)
            finally:
                if waiter.poll() is None:
                    waiter.kill()
                    waiter.wait()

