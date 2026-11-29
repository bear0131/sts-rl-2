import errno
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from tools import monitor_snapshot


class MonitorStub:
    def __init__(self, config, output, interval):
        self.config, self.output = config, output
        self.stop = Event()
        self.state = json.loads(output.read_bytes()) if output.exists() else {"run_id": config["run_id"]}
        self.state["comparisons"] = [
            {"run_id": ref["run_id"], "rows": json.loads(Path(ref["history_file"]).read_bytes())}
            for ref in config["comparisons"]
        ] + [h for h in self.state.get("comparisons", []) if h.get("followed")]


class MonitorSnapshotTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "state.json"
        archive = self.path.with_name("archive.json")
        archive.write_text('[{"score":123}]')
        self.config = {"run_id": "current", "comparisons": [{"run_id": "past", "history_file": str(archive)}]}
        self.monitor = monitor_snapshot.monitor_with_recovery(MonitorStub, lambda v: v)

    def test_disk_full_then_restart_and_retry(self):
        m = self.monitor(self.config, self.path, 30)
        m.state.update(rows=[1], title="训练")
        m.state["comparisons"].append({"run_id": "past", "followed": True, "rows": [8]})
        m.save_locked()
        original = self.path.read_bytes()
        m.state["rows"].append(2)
        replace = os.replace

        def full_export_fails(src, dst):
            if dst == self.path:
                raise OSError(errno.ENOSPC, "disk is full")
            replace(src, dst)

        with patch.object(os, "replace", full_export_fails), self.assertLogs(level="WARNING"):
            m.save_locked()
        self.assertTrue(m.full_export_delayed)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(json.loads(m.recovery_file.read_bytes())["comparisons"], [m.state["comparisons"][1]])
        recovered = self.monitor(self.config, self.path, 30)
        self.assertEqual(recovered.state, m.state)
        recovered.save_locked()
        self.assertEqual(json.loads(self.path.read_bytes()), m.state)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_invalid_new_journal_keeps_complete_export(self):
        m = self.monitor(self.config, self.path, 30)
        m.state["rows"] = [4]
        m.save_locked()
        m.recovery_file.write_text("{")
        with self.assertLogs(level="WARNING"):
            recovered = self.monitor(self.config, self.path, 30)
        self.assertEqual(recovered.state, m.state)

    def test_transient_ssh_read_retries_only_the_failed_rank_once(self):
        m = self.monitor(self.config, self.path, 30)
        closed = {"rank": 1, "saved_round": 839, "connection_error": "SSH exit 255: Connection closed by host"}
        okay = {"rank": 1, "saved_round": 840, "rows": [840], "connection_error": None}
        denied = dict(closed, connection_error="SSH exit 255: Permission denied (publickey).")
        for replies, expected in (([closed, okay], okay), ([closed, closed], closed), ([denied], denied), ([okay], okay)):
            with self.subTest(replies=replies), patch.object(
                MonitorStub, "read_rank", create=True, side_effect=replies
            ) as read, patch.object(m.stop, "wait", return_value=False):
                self.assertIs(m.read_rank(1), expected)
                self.assertEqual([call.args for call in read.call_args_list], [(1,)] * len(replies))
        m.stop.set()
        with patch.object(MonitorStub, "read_rank", create=True, return_value=closed) as read:
            self.assertIs(m.read_rank(1), closed)
            read.assert_called_once_with(1)

    def test_two_hosts_resume_at_their_own_cursor(self):
        from threading import Lock
        from unittest.mock import Mock
        cfg = dict(self.config, format="token_ppo", hosts=["root@east", "root@west"], ports=[100, 200],
                   ssh_key="fixture-key", ssh_known_hosts="clone-hosts")
        m = self.monitor(cfg, self.path, 30)
        m.lock, m.lineage = Lock(), Mock()
        m.state["ranks"] = [{"rank": 1, "cursor": {"round": 987}}]
        m.lineage.rank_command.return_value = "test\r\n"
        with patch.object(monitor_snapshot.subprocess, "run",
                          return_value=Mock(returncode=0, stdout=b'{"rank":1}')) as read:
            self.assertEqual(m.read_rank(1), {"rank": 1, "connection_error": None})
        m.lineage.rank_command.assert_called_once_with(cfg, 1, {"round": 987})
        self.assertEqual(read.call_args.args[0][-4:], ["-p", "200", "root@west", "bash -se"])
        self.assertIn("UserKnownHostsFile=clone-hosts", read.call_args.args[0])
        self.assertEqual(read.call_args.kwargs["input"], b"test\n")

    def test_failed_recovery_write_leaves_both_committed_files(self):
        m = self.monitor(self.config, self.path, 30)
        m.save_locked()
        full, journal = self.path.read_bytes(), m.recovery_file.read_bytes()
        with patch.object(os, "replace", side_effect=OSError(errno.ENOSPC, "disk is full")):
            with self.assertRaises(OSError):
                m.save_locked()
        self.assertEqual(self.path.read_bytes(), full)
        self.assertEqual(m.recovery_file.read_bytes(), journal)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))

    def test_follows_changed_target_and_ignores_foreign_run(self):
        m = self.monitor(self.config, self.path, 30)
        m.state.update(run_id="next", active_target={"run_id": "next"}, rows=[9])
        monitor_snapshot.write_state(m.recovery_file, m.state, lambda value: value)
        self.assertNotIn("rows", self.monitor(self.config, self.path, 30).state)
        live = self.monitor(dict(self.config, follow_active=True), self.path, 30)
        self.assertEqual(live.state["rows"], [9])
