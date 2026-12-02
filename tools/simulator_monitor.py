"""Same-origin simulator routes for the 8773 training monitor."""

import base64
import json
from pathlib import Path, PurePosixPath
import queue
import runpy
import secrets
import shlex
import subprocess
import threading
import zipfile


HERE = Path(__file__).resolve().parent
BOOT = """import json,os,sys
from pathlib import Path
launch=json.loads((Path(sys.argv[1])/'launch.json').read_bytes())
os.chdir(launch['cwd'])
loader="import base64,sys;exec(compile(base64.b64decode(sys.stdin.buffer.readline()),'<watch-worker>','exec'))"
os.execve(sys.executable,[sys.executable,'-u','-c',loader,*sys.argv[1:]],dict(os.environ,**launch['env']))
"""
STATIC = {
    "/simulator": ("index.html", "text/html"),
    "/simulator/": ("index.html", "text/html"),
    "/simulator/watch.js": ("watch.js", "text/javascript"),
    "/simulator/watch.css": ("watch.css", "text/css"),
}


class Worker:
    def __init__(self, config, log):
        self.config, self.log = config, log
        self.lock = threading.Lock()
        self.process = None
        self.timer = None

    def stop(self):
        if self.timer:
            self.timer.cancel()
            self.timer = None
        p, self.process = self.process, None
        if p:
            try:
                p.stdin.close()
                p.wait(timeout=3)
            except (OSError, subprocess.TimeoutExpired):
                p.kill()

    def expire(self, old):
        with self.lock:
            if self.timer is old:
                self.stop()

    def start(self):
        c = self.config
        rank = 0
        remote = shlex.join(
            [c["monitor_python"], "-c", BOOT, str(PurePosixPath(c["root"]) / c["run_id"]), str(rank)]
        )
        cmd = [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=8",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=2",
            "-i",
            c["ssh_key"],
            "-p",
            str(c["ports"][rank]),
            (c.get("hosts") or [c["host"]])[rank],
            remote,
        ]
        if c.get("ssh_known_hosts"):
            cmd[1:1] = ["-o", "UserKnownHostsFile=" + c["ssh_known_hosts"]]
        with self.log.open("ab") as log:
            p = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        self.process, self.replies = p, queue.Queue()

        def read(replies):
            try:
                for line in p.stdout:
                    if line.startswith(b"SIM "):
                        replies.put(json.loads(line[4:]))
            finally:
                replies.put(None)

        threading.Thread(target=read, args=(self.replies,), daemon=True).start()
        p.stdin.write(base64.b64encode((HERE / "simulator_worker.py").read_bytes()) + b"\n")
        p.stdin.flush()

    def request(self, msg):
        if not self.lock.acquire(timeout=35):
            return 429, {"error": "模拟器正在计算另一个局面，请稍后重试"}
        try:
            if self.timer:
                self.timer.cancel()
            if self.process is None or self.process.poll() is not None:
                self.stop()
                if msg["op"] != "new":
                    return 410, {"error": "本局已过期，请重新开局"}
                self.start()
            self.process.stdin.write(json.dumps(msg).encode() + b"\n")
            self.process.stdin.flush()
            response = self.replies.get(timeout=120)
            if response is None:
                raise OSError("worker exited")
            return response
        except (OSError, queue.Empty):
            self.stop()
            return 503, {"error": "推理连接中断，请重新开局"}
        finally:
            if self.process:
                timer = threading.Timer(1800, lambda: self.expire(timer))
                timer.daemon = True
                self.timer = timer
                timer.start()
            self.lock.release()


def catalog(config):
    settings = config.get("trajectories") or {}
    data = {}
    if settings.get("game_jar") and Path(settings["game_jar"]).is_file():
        with zipfile.ZipFile(settings["game_jar"]) as jar:
            for kind in ("cards", "relics", "potions", "monsters", "powers"):
                entries = json.loads(jar.read(f"localization/zhs/{kind}.json").decode("utf-8-sig"))
                data[kind] = {i: {"name": v["NAME"]} for i, v in entries.items() if v.get("NAME")}
    if settings.get("directory"):
        source = Path(settings["directory"]) / "state.json"
        if source.is_file():
            for kind, rows in json.loads(source.read_bytes()).get("catalog", {}).items():
                data.setdefault(kind, {}).update(rows)
    cards = data.setdefault("cards", {})
    materials = runpy.run_path(str(HERE.parent / "sts2/game/ironclad_cards.py"))["IRONCLAD_CARDS"]
    for cid, info in materials.items():
        card = cards.setdefault(cid, {"name": info.name_zh})
        card.update(kind=info.kind, cost=info.cost, effect=info.effect_zh)
    return data


def validate(msg):
    if not isinstance(msg, dict) or msg.get("op") not in ("new", "view", "step", "world"):
        raise ValueError("无效操作")
    op = msg["op"]
    permitted = {"op", "game"}
    permitted.update(
        {
            "new": ["seed"],
            "view": ["index", "after"],
            "step": ["index", "action", "after"],
            "world": ["index", "world"],
        }[op]
    )
    if set(msg) - permitted:
        raise ValueError("请求字段有误")
    if op != "new" or "game" in msg:
        if not isinstance(msg.get("game"), str) or len(msg["game"]) != 32:
            raise ValueError("本局标识无效")
    for k, lo, hi in (
        ("seed", 0, 2**32 - 1),
        ("index", 0, 6000),
        ("after", -1, 6000),
        ("action", 0, 197),
        ("world", 0, 1023),
    ):
        if k in msg and (type(msg[k]) is not int or not lo <= msg[k] <= hi):
            raise ValueError(f"参数 {k} 越界")
    if (op in ("step", "world") and "index" not in msg) or (op == "world" and "world" not in msg):
        raise ValueError("缺少节点编号")


class Simulator:
    def __init__(self, monitor):
        self.monitor = monitor
        self.worker = Worker(monitor.config, monitor.output.with_suffix(".simulator.log"))
        self.names = None

    def latest(self):
        with self.monitor.lock:
            rows = self.monitor.state["rows"]
            name = self.monitor.config["run_id"]
            return {
                "schema_version": 1,
                "run": name,
                "round": next(
                    (r["rollout_round"] for r in reversed(rows) if r.get("training_source") == name), None
                ),
            }

    def handle(self, handler, method):
        path = handler.path.split("?", 1)[0]
        if method == "GET" and path in ("/", "/training.html"):
            # The legacy page handler matches the literal path. Keep the query in the browser.
            handler.path = path
            return False
        if method == "GET" and path in ("/trajectories", "/trajectories.html", "/api/trajectories") and self.monitor.config.get("v2_comparison"):
            from apps import training_monitor
            if __package__:
                from .v2_trajectories import handle as handle_inventory
            else:
                from v2_trajectories import handle as handle_inventory
            template = Path(training_monitor.__file__).with_name("dashboard_static") / "trajectories.html"
            if handle_inventory(handler, self.monitor.config, template):
                return True
        if path not in STATIC and path not in ("/api/simulator", "/simulator/catalog.json"):
            return False
        status, content = 200, "application/json"
        if method == "GET" and path in STATIC:
            filename, content = STATIC[path]
            body = (HERE / "simulator_web" / filename).read_bytes()
        else:
            result = {}
            try:
                if method == "GET" and path == "/api/simulator":
                    result = self.latest()
                elif method == "GET" and path == "/simulator/catalog.json":
                    if self.names is None:
                        self.names = catalog(self.monitor.config)
                    result = self.names
                elif method == "POST" and path == "/api/simulator":
                    origin, host = handler.headers.get("Origin"), handler.headers.get("Host")
                    if (
                        (origin is not None and origin != "http://" + str(host))
                        or handler.headers.get("X-Simulator") != "1"
                        or handler.headers.get_content_type() != "application/json"
                    ):
                        status, result = 403, {"error": "只接受本监控页面的请求"}
                    else:
                        size = int(handler.headers.get("Content-Length", 0))
                        if not 0 < size <= 1024:
                            raise ValueError("请求大小有误")
                        handler.connection.settimeout(20)
                        msg = json.loads(handler.rfile.read(size))
                        validate(msg)
                        if msg["op"] == "new":
                            msg["round"] = self.latest()["round"]
                            msg.setdefault("seed", secrets.randbits(32))
                        if msg.get("round", 1) is None:
                            status, result = 503, {"error": "正在等待四卡首次共同存档"}
                        else:
                            status, result = self.worker.request(msg)
                else:
                    status, result = 405, {"error": "请求方法无效"}
            except (ValueError, UnicodeError):
                status, result = 400, {"error": "模拟器请求格式或参数无效"}
            body = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
        handler.send_response(status)
        handler.send_header("Content-Type", content + "; charset=utf-8")
        handler.send_header("Content-Length", str(len(body)))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("X-Content-Type-Options", "nosniff")
        handler.end_headers()
        handler.wfile.write(body)
        return True
