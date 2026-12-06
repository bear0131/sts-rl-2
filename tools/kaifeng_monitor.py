"""Read Stage 2 curves from the course's authenticated Jupyter Contents API."""
import base64
from html.parser import HTMLParser
import json
import logging
from pathlib import Path
import re
import subprocess
from urllib.parse import quote

import requests

if __package__:
    from .stage2_monitor import project
    from .token_trajectories import write_json
else:
    from stage2_monitor import project
    from token_trajectories import write_json


PORTAL = "https://llmcourse.kaifeng.ac"


def slurm_activity(payload, username, name):
    """The portal's jobs table contains this user's current Slurm jobs."""
    queue = payload["jobs"]
    unknown = dict(state="unknown", source="slurm")
    if (payload["username"] != username or queue["error"] or queue["stale"]
            or not isinstance(queue["updated"], (int, float)) or not isinstance(queue["data"], list)):
        return unknown
    matches = [j for j in queue["data"] if j["username"] == username and j["name"] == name]
    activity = dict(source="slurm", checked_at=queue["updated"])
    for status, label in (("RUNNING", "running"), ("PENDING", "pending"), ("CONFIGURING", "pending")):
        for job in matches:
            if job["state"] == status:
                return dict(activity, state=label, job_id=str(job["id"]))
    return dict(activity, state="unknown" if matches else "stopped")


class LoginFields(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hidden = {}

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "input" and attrs.get("type") == "hidden" and attrs.get("name"):
            self.hidden[attrs["name"]] = attrs.get("value", "")


def portal_credential(username, password=None):
    # Isolate this monitor's credential from other users of the same portal.
    fields = f"protocol=https\nhost=llmcourse.kaifeng.ac\npath=8773-monitor\nusername={username}\n"
    if password is not None:
        fields += "password=" + password + "\n"
    cmd = ["git", "-c", "credential.provider=generic", "-c", "credential.credentialStore=wincredman",
           "-c", "credential.useHttpPath=true", "-c", "credential.interactive=false",
           "credential-manager", "store" if password is not None else "get"]
    result = subprocess.run(cmd, input=fields + "\n", text=True, capture_output=True, timeout=15)
    if result.returncode:
        raise RuntimeError("开封 8773 的 Windows 凭据不可用")
    if password is None:
        return dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)["password"]


class PortalLogs:
    def __init__(self, ref):
        self.ref = ref
        self.username = ref["portal_user"]
        self.session = requests.Session()
        self.session.headers["Accept-Encoding"] = "gzip, deflate"
        self.signed_in = False

    def login(self, password=None):
        url = PORTAL + "/login"
        page = self.session.get(url, timeout=20)
        page.raise_for_status()
        form = LoginFields()
        form.feed(page.text)
        data = dict(form.hidden, username=self.username,
                    password=portal_credential(self.username) if password is None else password)
        response = self.session.post(url, data=data, headers={"Referer": url},
                                     allow_redirects=False, timeout=20)
        response.raise_for_status()
        if not response.is_redirect:
            raise ValueError("开封课程平台未接受监控登录")
        self.session.get(PORTAL + "/jupyter/hub/session", timeout=25).raise_for_status()
        self.signed_in = True

    def file(self, filename):
        path = "/".join(quote(p, safe="") for p in ("storage", "sts-rl-2", "runs", self.ref["run_id"], filename))
        url = f"{PORTAL}/jupyter/user/{quote(self.username, safe='')}/api/contents/{path}"
        for attempt in range(2):
            if not self.signed_in:
                self.login()
            response = self.session.get(url, params={"content": 1}, timeout=25, allow_redirects=False)
            if response.is_redirect or response.status_code in (401, 403) or "text/html" in response.headers.get("Content-Type", ""):
                self.signed_in = False
                if attempt == 0:
                    continue
                raise ValueError("开封 Jupyter 会话无法读取训练文件")
            response.raise_for_status()
            item = response.json()
            content = item["content"]
            if item.get("format") == "base64":
                return base64.b64decode(content).decode("utf8")
            return content

    def snapshot(self):
        history = json.loads(self.file("history.json"))
        log = self.file("train.log")
        manifest = json.loads(self.file("latest_committed.json"))
        return project_files(self.ref, history, log, manifest)

    def activity(self):
        if not self.signed_in:
            self.login()
        response = self.session.get(PORTAL + "/monitor-data", timeout=15, allow_redirects=False)
        response.raise_for_status()
        if response.is_redirect:
            self.signed_in = False
            raise ValueError("开封调度会话已过期")
        return slurm_activity(response.json(), self.username, self.ref["slurm_job_name"])


def project_files(ref, history, log, manifest):
    if history["args"].get("critic_target_mode") != "gmac" or history["world_size"] != manifest["world_size"]:
        raise ValueError("开封训练配置与 GMAC 共同存档不一致")
    expected_bins = ref.get("value_bins")
    if expected_bins is not None and history["args"].get("value_bins", 64) != expected_bins:
        raise ValueError("开封训练价值头档数与监控配置不一致")
    saved_history = history["rounds"][-1]["round"] if history["rounds"] else 0
    # A resumed job can append to or replace its log. Discard abandoned tail rounds.
    tail = {}
    for line in log.splitlines():
        start = re.search(r"\bstart_round=(\d+)", line)
        if start:
            tail = {r: text for r, text in tail.items() if r < int(start[1])}
        match = re.match(r"^\[R(\d+)\]", line)
        if match and int(match[1]) > saved_history:
            tail[int(match[1])] = line
    state = project(ref, dict(history=history, tail=tail.values(), active=[],
                              saved=manifest["round"]))
    state["inventory_available"] = False
    # Shared storage gives us the checkpoint round, but not OS process liveness.
    for rank in state["ranks"]:
        rank["alive"] = None
    return state


def watch_portal(ref, interval, stop):
    path = Path(ref["state_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    client = PortalLogs(ref)
    try:
        while not stop.is_set():
            try:
                state = client.snapshot()
            except Exception as exc:
                logging.exception("Could not refresh Kaifeng training curves")
                state = dict(json.loads(path.read_bytes()), poll_error=str(exc)) if path.is_file() else None
            if state is not None:
                if ref.get("slurm_job_name"):
                    try:
                        state["training_activity"] = client.activity()
                    except (requests.RequestException, ValueError, KeyError, RuntimeError, subprocess.TimeoutExpired):
                        logging.exception("Could not refresh Kaifeng Slurm job status")
                        state["training_activity"] = dict(state="unknown", source="slurm")
                try:
                    write_json(path, state)
                except OSError:
                    logging.exception("Could not publish Kaifeng training curves")
            stop.wait(interval)
    finally:
        client.session.close()
