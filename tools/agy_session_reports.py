"""Publish user-visible agy reports for live sessions in this macOS checkout."""
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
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


def active_locks():
    # lsof associates the cwd and open presence locks in one process snapshot.
    result = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-a", "-u", str(os.getuid()), "-c", "/^agy$/", "-F", "pfn"],
        capture_output=True, text=True, timeout=15,
    )
    if result.returncode == 1 and not result.stdout and not result.stderr:
        return []
    result.check_returncode()
    processes = []
    for line in result.stdout.splitlines():
        kind, value = line[:1], line[1:]
        if kind == "p":
            process = {"locks": set(), "cwd": None}
            processes.append(process)
            fd = ""
        elif kind == "f":
            fd = value
        elif kind == "n":
            path = Path(value)
            if fd == "cwd":
                process["cwd"] = path
            elif path.parent == AGY / "presence" and re.fullmatch(
                r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\.lock", path.name
            ):
                process["locks"].add(path.stem)
    return sorted({
        sid for p in processes if p["cwd"] and (p["cwd"] == PROJECT or PROJECT in p["cwd"].parents)
        for sid in p["locks"]
    })


def public_text(body, limit):
    if SENSITIVE.search(body):
        return "此条报告含有疑似凭据信息，已隐藏。"
    body = body.replace(str(Path.home()) + "/", "~/").strip()
    return body if len(body) <= limit else body[:limit] + "\n…（节选）"


def visible_reports(path):
    reports = collections.deque(maxlen=60)
    try:
        with path.open("rb") as stream:
            # Bound resource use on long sessions; discard any partial first line.
            size = os.fstat(stream.fileno()).st_size
            if size > 8_000_000:
                stream.seek(size - 8_000_000)
                stream.readline()
            for line in stream:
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
                reports.append({"time": event["created_at"], "text": public_text(body, 6000)})
    except FileNotFoundError:
        pass
    return list(reversed(reports))


def load_json(path):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return {}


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


def session_data(sid, states, seen):
    base = AGY / "brain" / sid / ".system_generated"
    node = {"id": hashlib.sha256(sid.encode()).hexdigest()[:12],
            "reports": visible_reports(base / "logs/transcript.jsonl"), "children": []}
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
    live = active_locks()
    states = child_states() if live else {}
    return {"observed": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "sessions": [session_data(sid, states, {sid}) for sid in live]}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


if __name__ == "__main__":
    data = snapshot()
    if sys.argv[1:] == ["--check"]:
        print("sessions", len(data["sessions"]), "reports", [len(s["reports"]) for s in data["sessions"]])
    elif not sys.argv[1:]:
        request = urllib.request.Request(
            SITE + "/api/report", method="PUT", data=json.dumps(data, ensure_ascii=False).encode(),
            headers={
                "Content-Type": "application/json", "User-Agent": "sts-rl-2-report-publisher/1.0",
                "Authorization": "Bearer " + KEY.read_text().strip(),
            },
        )
        with urllib.request.build_opener(NoRedirect).open(request, timeout=15) as response:
            if response.status != 204:
                raise RuntimeError("Unexpected report update response")
    else:
        sys.exit("Usage: agy_session_reports.py [--check]")
