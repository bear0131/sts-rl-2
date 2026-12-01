import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import agy_session_reports as reports


class AgySessionReportsTest(unittest.TestCase):
    def test_live_locks_follow_processes_in_the_checkout(self):
        first = "10000000-0000-0000-0000-000000000001"
        second = "20000000-0000-0000-0000-000000000002"
        other = "30000000-0000-0000-0000-000000000003"

        def proc(pid, folder, sid):
            lock = reports.AGY / "presence" / (sid + ".lock")
            return f"p{pid}\nfcwd\nn{folder}\nf12\nn{lock}\n"

        a = proc(1, reports.PROJECT, first)
        b = proc(2, reports.PROJECT / "src", second)
        c = proc(3, reports.PROJECT.parent / (reports.PROJECT.name + "-old"), other)
        for output, expected in [(a+c, [first]), (a+b+c, [first, second]), (b+c, [second]), (c, []), ("", [])]:
            with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0 if output else 1, stdout=output, stderr=""
            )):
                self.assertEqual(reports.active_locks(), expected)

    def test_only_completed_assistant_text_reaches_the_site(self):
        base = dict(source="MODEL", type="PLANNER_RESPONSE", status="DONE", created_at="2026-11-30T17:00:00Z")
        rows = [dict(base, content="可见报告", thinking="private", tool_calls=["private"]),
                dict(base, type="GENERIC", content="tool output"),
                dict(base, source="USER_EXPLICIT", type="USER_INPUT", content="user input"),
                dict(base, status="RUNNING", content="partial"),
                dict(base, content="password=hunter2")]
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "transcript.jsonl"
            p.write_text("\n".join(json.dumps(row) for row in rows) + '\n{"partial":')
            visible = reports.visible_reports(p)
        self.assertEqual([row["text"] for row in visible], ["此条报告含有疑似凭据信息，已隐藏。", "可见报告"])
        self.assertTrue(all(set(row) == {"time", "text"} for row in visible))

    def test_child_reports_belong_to_parent_and_respect_visibility(self):
        parent = "10000000-0000-0000-0000-000000000001"
        child = "20000000-0000-0000-0000-000000000002"
        with tempfile.TemporaryDirectory() as folder, patch.object(reports, "AGY", Path(folder)):
            base = Path(folder) / "brain" / parent / ".system_generated"
            (base / "subagents").mkdir(parents=True)
            (base / "messages").mkdir()
            descriptor = {"conversationId": child, "workspaceUris": [reports.PROJECT.as_uri()],
                          "subagentDescriptor": {"role": "research"}, "state": "SUBAGENT_STATE_ALIVE"}
            (base / "subagents" / (child + ".json")).write_text(json.dumps(descriptor))
            message = {"sender": child, "recipient": parent, "content": "调研结果", "timestamp": "2026-12-01T00:00:00Z",
                       "sourceMetadata": {"conversationId": child, "contentKind": "CONTENT_KIND_CONVERSATION",
                                          "tool": {"toolCall": {"name": "send_message"}}}}
            for i, fields in enumerate([{}, {"hideFromUser": True}, {"recipient": child}, {"sender": parent}]):
                (base / "messages" / f"{i}.json").write_text(json.dumps(dict(message, **fields)))
            states = {child: ("CASCADE_RUN_STATUS_IDLE", False)}
            entry, = reports.session_data(parent, states, {parent})["children"]
            self.assertEqual((entry["role"], entry["state"]), ("research", "空闲"))
            self.assertEqual(entry["deliveries"], [{"time": message["timestamp"], "text": "调研结果"}])
            descriptor["workspaceUris"] = [reports.PROJECT.parent.as_uri()]
            (base / "subagents" / (child + ".json")).write_text(json.dumps(descriptor))
            self.assertEqual(reports.session_data(parent, states, {parent})["children"], [])

    def test_inbox_requires_native_session_and_current_project_lock(self):
        sid = "10000000-0000-0000-0000-000000000001"
        with tempfile.TemporaryDirectory() as temp, patch.object(reports, "KEY", Path(temp) / "writer"):
            reports.KEY.touch()
            with patch.dict(reports.os.environ, {}, clear=True):
                self.assertFalse(reports.attach_receiver(sid))
            native = dict(ANTIGRAVITY_CONVERSATION_ID=sid, ANTIGRAVITY_LS_ADDRESS="localhost:1",
                          ANTIGRAVITY_CSRF_TOKEN="fixture")
            with patch.dict(reports.os.environ, native), patch.object(reports, "active_locks", return_value=[]):
                self.assertFalse(reports.attach_receiver(sid))

    def test_public_human_messages_exclude_wrappers_secrets_and_unrelated_mail(self):
        sid = "root"
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            (base / "logs").mkdir()
            (base / "messages").mkdir()
            event = dict(type="USER_INPUT", source="USER_EXPLICIT", status="DONE", created_at="2026-12-01T01:00:00Z")
            bodies = ["<USER_REQUEST>owner text</USER_REQUEST><ADDITIONAL_METADATA>private context</ADDITIONAL_METADATA>",
                      "<USER_REQUEST>ssh -p 22 me@example.org fixture-password</USER_REQUEST>",
                      "<USER_REQUEST>incomplete", "system text"]
            rows = [dict(event, content=b) for b in bodies]
            rows.append(dict(rows[0], hideFromUser=True))
            rows.append(dict(rows[0], type="SYSTEM_MESSAGE"))
            (base / "logs/transcript.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
            peer = dict(sender=sid, recipient=sid, timestamp="2026-12-01T01:02:03.456Z",
                        content=reports.PEER_PREFIX + "classmate text", renderDetails={"messageTitle": "同学留言"},
                        sourceMetadata={"conversationId": sid, "contentKind": "CONTENT_KIND_CONVERSATION"})
            for i, overrides in enumerate([{}, {"sender": "other"}, {"hideFromUser": True}, {"content": "system text"},
                                           {"recipient": "other"}, {"renderDetails": {"messageTitle": "任务"}}]):
                (base / "messages" / f"{i}.json").write_text(json.dumps(dict(peer, **overrides)))
            messages = reports.human_messages(base, sid)
        self.assertEqual([(m["source"], m["text"]) for m in messages], [
            ("local", "owner text"), ("local", "此条报告含有疑似凭据信息，已隐藏。"), ("classmate", "classmate text")
        ])

    def test_same_conversation_interleaved_runs_only_show_terminal_reports(self):
        base = dict(source="MODEL", type="PLANNER_RESPONSE", status="DONE")
        inputs = [(3263, "20:29:52", "已正常上卡运行"), (3176, "20:29:58", "另一条执行说锁忙"),
                  (3265, "20:30:01", "150 秒后回来查 `CAMP`"), (3178, "20:30:12", "stdout 有缓冲")]
        events = [dict(base, step_index=i, created_at=t, content=body) for i, t, body in inputs]
        history = reports.display_text("已正常上卡运行\nScheduled timer\n150 秒后\n 回来查 CAMP\n")
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "transcript.jsonl"
            p.write_text("\n".join(json.dumps(e) for e in events))
            self.assertEqual([r["time"] for r in reports.visible_reports(p, history)], ["20:30:01", "20:29:52"])
            self.assertEqual(reports.visible_reports(p, ""), [])
            self.assertEqual(len(reports.visible_reports(p)), 4)

    def test_terminal_mapping_uses_the_agy_process_owning_each_lock(self):
        sid = "10000000-0000-0000-0000-000000000001"
        def proc(pid, cwd, tty):
            return f"p{pid}\nfcwd\nn{cwd}\nf0\nn{tty}\nf9\nn{reports.AGY}/presence/{sid}.lock\n"
        output = proc(1, reports.PROJECT, "/dev/ttys004") + proc(2, reports.PROJECT.parent, "/dev/ttys003")
        with patch.object(subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=output, stderr="")):
            self.assertEqual(reports.active_terminals(), {sid: {"/dev/ttys004"}})
