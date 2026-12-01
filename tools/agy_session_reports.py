"""Publish user-visible agy reports for live sessions in this macOS checkout."""
import collections
import datetime
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PROJECT = Path(__file__).resolve().parents[1]
AGY = Path.home() / ".gemini/antigravity-cli"
SITE = "https://sts-rl-2-agy-reports.bear0131188746.chatgpt.site"
KEY = Path.home() / ".config/sts-agy-reports/writer"
SENSITIVE = re.compile(
    r"(?i)-----BEGIN [^-]*PRIVATE KEY|(?:authorization|cookie)\s*:|"
    r"(?:password|passwd|api[_-]?key|access[_-]?token|secret|密码|密钥)\s*[:=：]|"
    r"(?:https?|ssh)://[^\s/]+@|[?&](?:token|key|signature|sig)=|"
    r"(?:gh[pousr]_|github_pat_|sk-|AKIA|ASIA|ya29\.|Bearer\s+)[A-Za-z0-9._-]{12,}"
)


def active_terminals():
    # lsof associates the cwd and open presence locks in one process snapshot.
    result = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-a", "-u", str(os.getuid()), "-c", "/^agy$/", "-F", "pfn"],
        capture_output=True, text=True, timeout=15,
    )
    if result.returncode == 1 and not result.stdout and not result.stderr:
        return {}
    result.check_returncode()
    processes = []
    for line in result.stdout.splitlines():
        kind, value = line[:1], line[1:]
        if kind == "p":
            process = {"locks": set(), "cwd": None, "tty": None}
            processes.append(process)
            fd = ""
        elif kind == "f":
            fd = value
        elif kind == "n":
            path = Path(value)
            if fd == "cwd":
                process["cwd"] = path
            elif fd == "0" and re.fullmatch(r"/dev/tty[\w]+", value):
                process["tty"] = value
            elif path.parent == AGY / "presence" and re.fullmatch(
                r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\.lock", path.name
            ):
                process["locks"].add(path.stem)
    sessions = collections.defaultdict(set)
    for p in processes:
        if p["cwd"] and (p["cwd"] == PROJECT or PROJECT in p["cwd"].parents):
            for sid in p["locks"]:
                sessions[sid].add(p["tty"])
    return sessions


def active_locks():
    return sorted(active_terminals())


@functools.lru_cache(maxsize=1)
def local_credentials():
    return tuple(path.read_text().strip() for path in (KEY, KEY.parent / "同学邀请码.txt") if path.is_file())


# Prompts sometimes paste an SSH login followed by an unlabelled password.
LOGIN_DETAILS = re.compile(
    r"(?i)\b(?:ssh(?:pass)?|scp|sftp)\s+[^\n]*(?:@|(?:^|\s)-[pi]\s)|"
    r"(?:密码|口令|邀请码|令牌|password|passphrase|token|secret)\s*(?:是|为|[:=：])\s*\S+"
)
PEER_PREFIX = "来自报告页同学的留言：\n"


def public_text(body, limit):
    if SENSITIVE.search(body) or LOGIN_DETAILS.search(body) or any(secret and secret in body for secret in local_credentials()):
        return "此条报告含有疑似凭据信息，已隐藏。"
    body = body.replace(str(Path.home()) + "/", "~/").strip()
    return body if len(body) <= limit else body[:limit] + "\n…（节选）"


TERMINAL_HISTORY = """
on run argv
    if application "Terminal" is not running then return ""
    with timeout of 5 seconds
        tell application "Terminal"
            repeat with w in windows
                repeat with i from 1 to (count of tabs of w)
                    if tty of tab i of w is (item 1 of argv) then return history of tab i of w
                end repeat
            end repeat
        end tell
    end timeout
    return ""
end run
"""


def display_text(text):
    # Ignore Markdown styling, indentation and TUI line wrapping; retain signs and digits.
    return re.sub(r"[\s`*|]+", "", text)


def terminal_history(tty):
    try:
        result = subprocess.run(["/usr/bin/osascript", "-e", TERMINAL_HISTORY, tty],
                                capture_output=True, text=True, timeout=8)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return display_text(result.stdout) if result.returncode == 0 else ""


def shown_in_terminal(body, history):
    if not history:
        return False
    # Terminal shows a Markdown link's label, while the saved report retains its URL.
    text = re.sub(r"\[([^\]\n]+)\]\([^()\n]*\)", r"\1", body)
    flat = display_text(text)
    if flat and flat in history:
        return True
    # List markers, table borders and paragraph margins may separate visible lines.
    lines = [display_text(line) for line in text.splitlines()]
    lines = [line for line in lines if line and not re.fullmatch(r"[-:]+", line)]
    if len(lines) < 2:
        return False
    anchor = max(lines, key=len)
    if len(anchor) < 12:
        return False
    at = history.rfind(anchor)
    if at < 0:
        return False
    span = sum(map(len, lines)) + 64 * len(lines)
    start, stop = max(0, at - span), min(len(history), at + span)
    for line in lines:
        found = history.find(line, start, stop)
        if found < 0:
            return False
        start = found + len(line)
    return True


def visible_reports(path, history=None):
    if history == "":
        return []
    reports = []
    try:
        with path.open("rb") as stream:
            # Bound resource use on long sessions; discard any partial first line.
            size = os.fstat(stream.fileno()).st_size
            if size > 8_000_000:
                stream.seek(size - 8_000_000)
                stream.readline()
            for line in reversed(stream.readlines()):
                try:
                    event = json.loads(line)
                except (UnicodeError, ValueError):
                    continue
                if (event.get("source"), event.get("type"), event.get("status")) != (
                    "MODEL", "PLANNER_RESPONSE", "DONE"
                ):
                    continue
                body = event.get("content")
                if not isinstance(body, str) or not body.strip():
                    continue
                if history is not None and not shown_in_terminal(body, history):
                    continue
                reports.append({"time": event["created_at"], "text": public_text(body, 6000)})
                if len(reports) == 60:
                    break
    except FileNotFoundError:
        pass
    return reports


def load_json(path):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return {}


def human_messages(base, sid):
    messages = []
    path = base / "logs/transcript.jsonl"
    try:
        with path.open("rb") as transcript:
            for line in transcript:
                if b'"USER_INPUT"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except (UnicodeError, ValueError):
                    continue
                if (event.get("source"), event.get("type"), event.get("status")) != (
                    "USER_EXPLICIT", "USER_INPUT", "DONE"
                ) or event.get("hideFromUser"):
                    continue
                body = event.get("content")
                if not isinstance(body, str) or not body.startswith("<USER_REQUEST>"):
                    continue
                request, end, _ = body[len("<USER_REQUEST>"):].partition("</USER_REQUEST>")
                if end and request.strip() and event.get("created_at"):
                    messages.append({"time": event["created_at"], "source": "local",
                                     "text": public_text(request, 120000)})
    except FileNotFoundError:
        pass
    for path in (base / "messages").glob("*.json"):
        msg = load_json(path)
        body = msg.get("content")
        if (msg.get("sender") == sid == msg.get("recipient") and not msg.get("hideFromUser")
                and msg.get("renderDetails", {}).get("messageTitle") == "同学留言"
                and msg.get("sourceMetadata", {}).get("conversationId") == sid
                and msg.get("sourceMetadata", {}).get("contentKind") == "CONTENT_KIND_CONVERSATION"
                and isinstance(body, str) and body.startswith(PEER_PREFIX) and msg.get("timestamp")):
            messages.append({"time": msg["timestamp"], "source": "classmate",
                             "text": public_text(body[len(PEER_PREFIX):], 120000)})
    return messages


def workspace_matches(uris):
    for uri in uris:
        parsed = urllib.parse.urlsplit(uri)
        path = Path(urllib.parse.unquote(parsed.path)).resolve()
        if parsed.scheme == "file" and not parsed.netloc and (path == PROJECT or PROJECT in path.parents):
            return True
    return False


def child_states():
    db = AGY / "conversation_summaries.db"
    # Some CLI builds remove the shared-memory files between writes.
    for mode in ["?mode=ro", "?mode=ro&immutable=1"]:
        if "immutable" in mode and Path(str(db) + "-wal").exists():
            break
        try:
            conn = sqlite3.connect(db.as_uri() + mode, uri=True, timeout=0.5)
            try:
                return {sid: (status, killed) for sid, status, killed in conn.execute(
                    "SELECT conversation_id, status, killed FROM conversation_summaries WHERE nesting_depth > 0"
                )}
            finally:
                conn.close()
        except sqlite3.Error:
            continue
    return {}


def session_data(sid, states, seen, history=None):
    base = AGY / "brain" / sid / ".system_generated"
    node = {"id": hashlib.sha256(sid.encode()).hexdigest()[:12],
            "reports": visible_reports(base / "logs/transcript.jsonl", history), "children": []}
    children = {}
    for p in sorted((base / "subagents").glob("*.json")):
        meta = load_json(p)
        child = meta.get("conversationId")
        if (not child or child != p.stem or not re.fullmatch(r"[0-9a-f-]{36}", child)
                or child in seen or not workspace_matches(meta.get("workspaceUris", []))):
            continue
        seen.add(child)
        entry = session_data(child, states, seen)
        status, killed = states.get(child, ("", False))
        label = {"CASCADE_RUN_STATUS_IDLE": "空闲", "CASCADE_RUN_STATUS_RUNNING": "执行中"}.get(status, "状态待确认")
        if killed or meta.get("state") in {"SUBAGENT_STATE_DEAD", "SUBAGENT_STATE_TERMINATED"}:
            label = "已结束"
        role = meta.get("subagentDescriptor", {}).get("role") or "子会话"
        entry.update(role=public_text(role, 100), state=label, deliveries=[])
        children[child] = entry
    if children:
        for p in (base / "messages").glob("*.json"):
            msg = load_json(p)
            sender = msg.get("sender")
            source = msg.get("sourceMetadata", {})
            tool = source.get("tool", {}).get("toolCall", {})
            if (sender in children and msg.get("recipient") == sid and not msg.get("hideFromUser")
                    and tool.get("name") == "send_message" and source.get("conversationId") == sender
                    and source.get("contentKind") == "CONTENT_KIND_CONVERSATION"
                    and isinstance(msg.get("content"), str) and msg.get("timestamp")):
                children[sender]["deliveries"].append({"time": msg["timestamp"],
                                                       "text": public_text(msg["content"], 120000)})
    for entry in children.values():
        entry["deliveries"].sort(key=lambda r: r["time"], reverse=True)
        node["children"].append(entry)
    return node


def snapshot():
    live = active_terminals()
    states = child_states() if live else {}
    sessions = []
    for sid in sorted(live):
        ttys = live[sid]
        history = None
        if ttys != {None}:
            history = terminal_history(next(iter(ttys))) if len(ttys) == 1 else ""
        session = session_data(sid, states, {sid}, history)
        session["reportSource"] = ("会话记录" if history is None else
                                   "已核对终端滚屏" if history else "终端滚屏暂不可读")
        session["messages"] = human_messages(AGY / "brain" / sid / ".system_generated", sid)
        sessions.append(session)
        marker = KEY.parent / "inbox" / session["id"] / "connected"
        try:
            session["canMessage"] = time.time() - marker.stat().st_mtime < 40
        except FileNotFoundError:
            session["canMessage"] = False
    return {"observed": datetime.datetime.now(datetime.timezone.utc).isoformat(), "sessions": sessions}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def site_request(path, method="GET", body=None):
    request = urllib.request.Request(
        SITE + path, method=method, data=json.dumps(body, ensure_ascii=False).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "User-Agent": "sts-rl-2-report-publisher/1.0",
                 "Authorization": "Bearer " + KEY.read_text().strip()},
    )
    proxy = KEY.parent / "https-proxy"
    handlers = [NoRedirect]
    if proxy.exists():
        handlers.append(urllib.request.ProxyHandler({"https": proxy.read_text().strip()}))
    return urllib.request.build_opener(*handlers).open(request, timeout=12)


def attach_receiver(sid):
    if (not KEY.exists() or not re.fullmatch(r"[a-f0-9-]{36}", sid)
            or sid != os.environ.get("ANTIGRAVITY_CONVERSATION_ID")
            or not all(os.environ.get(k) for k in ("ANTIGRAVITY_LS_ADDRESS", "ANTIGRAVITY_CSRF_TOKEN"))):
        return False
    folder = KEY.parent / "inbox" / hashlib.sha256(sid.encode()).hexdigest()[:12]
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / "receiver.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        if sid not in active_locks():
            return False
        # The child inherits only its own agy session context and the held lock.
        subprocess.Popen([sys.executable, __file__, "--receive", sid, str(lock.fileno())],
                         cwd=PROJECT, start_new_session=True, pass_fds=(lock.fileno(),),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


def receive(sid, lock_fd):
    os.fstat(lock_fd)
    target = hashlib.sha256(sid.encode()).hexdigest()[:12]
    path = "/api/inbox/" + target
    marker = KEY.parent / "inbox" / target / "connected"
    agentapi = AGY / "bin/agentapi"
    revision = Path(__file__).stat().st_mtime_ns
    try:
        while sid in active_locks():
            if Path(__file__).stat().st_mtime_ns != revision:
                os.set_inheritable(lock_fd, True)
                os.execv(sys.executable, [sys.executable, __file__, "--receive", sid, str(lock_fd)])
            try:
                with site_request(path) as response:
                    item = json.load(response)
                marker.touch()
                if item.get("state") == "queued" and sid in active_locks():
                    change = {"id": item["id"], "state": "sending"}
                    with site_request(path, "PATCH", change):
                        pass
                    # Claim first. An ambiguous response cannot cause a second delivery.
                    try:
                        result = subprocess.run([str(agentapi), "send-message", "--title=同学留言", sid,
                                                 PEER_PREFIX + item["text"]],
                                                capture_output=True, timeout=12)
                        change["state"] = "sent" if result.returncode == 0 else "failed"
                    except (OSError, subprocess.TimeoutExpired):
                        change["state"] = "failed"
                    with site_request(path, "PATCH", change):
                        pass
            except (OSError, ValueError) as error:
                (marker.parent / "last-error").write_text(type(error).__name__ + " " + str(getattr(error, "code", "")))
            time.sleep(5)
    finally:
        marker.unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--inbox-hook"]:
        event = json.load(sys.stdin)
        if str(PROJECT) in event.get("workspacePaths", []):
            attach_receiver(event.get("conversationId", ""))
        print("{}")
        sys.exit()
    if sys.argv[1:] == ["--attach-inbox"]:
        attached = attach_receiver(os.environ.get("ANTIGRAVITY_CONVERSATION_ID", ""))
        print("已接通当前主会话" if attached else "请在本项目 agy 主会话的 run_command 中执行")
        sys.exit(0 if attached else 1)
    if len(sys.argv) == 4 and sys.argv[1] == "--receive":
        receive(sys.argv[2], int(sys.argv[3]))
        sys.exit()
    data = snapshot()
    if sys.argv[1:] == ["--check"]:
        print("sessions", len(data["sessions"]), "reports", [len(s["reports"]) for s in data["sessions"]])
    elif not sys.argv[1:]:
        with site_request("/api/report", "PUT", data) as response:
            if response.status != 204:
                raise RuntimeError("Unexpected report update response")
    else:
        sys.exit("Usage: agy_session_reports.py [--check]")
