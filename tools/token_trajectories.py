"""Publish live inventories and the latest finished game per slot from token PPO checkpoints."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
import inspect
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def rank_ssh(config, rank):
    hosts = config.get("hosts") or [config["host"]] * len(config["ports"])
    if config.get("session_ssh_python"):
        return [config["session_ssh_python"], str(Path(__file__).with_name("monitor_session_ssh.py")),
                hosts[rank], str(config["ports"][rank]), config["ssh_known_hosts"]]
    ssh = [
        "ssh",
        "-i",
        config["ssh_key"],
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=8",
        "-o",
        "ServerAliveInterval=10",
    ]
    if config.get("ssh_known_hosts"):
        ssh.extend(["-o", "UserKnownHostsFile=" + config["ssh_known_hosts"]])
    return [*ssh, "-p", str(config["ports"][rank]), hosts[rank]]


def write_json(path, value):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(
                value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
            encoding="utf8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_games(root, name, rank, number):
    """Runs on the training host. Return only journals and public terminal inventories."""
    import gzip
    import json
    import os
    from pathlib import Path
    import sys

    os.nice(15)
    import numpy as np
    import torch

    torch.set_num_threads(1)
    folder = Path(root) / name / f"rank{rank}"
    report_file = folder / f"round-{number}.json"
    report = json.loads(report_file.read_bytes())
    cp = torch.load(
        folder / f"checkpoint-{number}.pt",
        weights_only=False,
        mmap=True,
        map_location="cpu",
    )
    if (report["run_id"], report["rank"], report["round"], cp["rank"], cp["round"]) != (
        name,
        rank,
        number,
        rank,
        number,
    ):
        raise ValueError("inventory checkpoint identity mismatch")

    def encode(value):
        if isinstance(value, tuple):
            return {"$tuple": [encode(x) for x in value]}
        if isinstance(value, np.ndarray):
            return {"$array": value.tolist(), "dtype": value.dtype.str}
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, list):
            return [encode(x) for x in value]
        if isinstance(value, dict):
            return {k: encode(v) for k, v in value.items()}
        return value

    games = []
    for game in cp["games"]:
        last = game.get("last_completed_trajectory")
        if last:
            stats = last.get("run_stats") or {}
            last = dict(last, run_stats={k: stats.get(k) for k in ("outcome", "act")})
        games.append(
            dict(
                ascension=cp["signature"].get("ascension", 0),
                base=encode(game["base"]),
                visible=game["visible_observation_sha256"],
                last=last,
            )
        )
    payload = dict(
        run=name,
        round=number,
        rank=rank,
        weights=report["weight_sha256"],
        captured_at=report_file.stat().st_mtime,
        games=games,
    )
    sys.stdout.buffer.write(
        gzip.compress(
            json.dumps(payload, separators=(",", ":")).encode(),
            compresslevel=2,
            mtime=0,
        )
    )


def read_host(config, rank, number):
    name, root = config["run_id"], config["root"]
    # Load torch with the training release's Python and libraries. The monitor
    # exchanges JSON with the site and never deserializes a remote pickle locally.
    program = (
        inspect.getsource(checkpoint_games)
        + f"\ncheckpoint_games({root!r},{name!r},{rank},{number})"
    )
    launch = str(Path(root) / name / "launch.json").replace("\\", "/")
    init = (
        "import json,os,subprocess\nfrom pathlib import Path\n"
        f"cfg=json.loads(Path({launch!r}).read_bytes())\n"
        "env=dict(os.environ)|cfg['env']|dict(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')\n"
        f"subprocess.run([cfg['args'][0],'-c',{program!r}],cwd=cfg['cwd'],env=env,check=True)\n"
    )
    script = f"{shlex.quote(config['monitor_python'])} - <<'PY_GAMES'\n{init}PY_GAMES\n"
    args = [*rank_ssh(config, rank), "bash -se"]
    for attempt in range(3):
        call = subprocess.run(
            args,
            input=script.replace("\r\n", "\n").encode(),
            capture_output=True,
            timeout=50,
        )
        if call.returncode != 255 or attempt == 2:
            break
        time.sleep(2**attempt + rank)
    if call.returncode:
        raise RuntimeError(
            f"机器 {rank + 1} 读取第 {number} 轮存档失败。{call.stderr.decode('utf8', 'replace')[-350:]}"
        )
    return json.loads(gzip.decompress(call.stdout))


def decode(value):
    if isinstance(value, dict):
        if "$tuple" in value:
            return tuple(decode(x) for x in value["$tuple"])
        if "$array" in value:
            import numpy as np

            return np.asarray(value["$array"], dtype=value["dtype"])
        return {k: decode(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode(x) for x in value]
    return value


def init_replay(native, dll_dirs):
    global _dlls
    paths = [native, *dll_dirs] if native else dll_dirs
    if os.name == "nt":
        _dlls = [os.add_dll_directory(str(Path(d).resolve())) for d in paths]
        os.environ["PATH"] = os.pathsep.join([*paths, os.environ["PATH"]])
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), *paths]


def terminal_row(last, rank, slot):
    if last is None:
        return None
    if last.get("schema_version") != 1 or not (last["terminated"] or last["truncated"]):
        raise ValueError("invalid completed game snapshot")
    stats = last.get("run_stats") or {}
    if last["truncated"] and not last["terminated"]:
        result = "truncated"
    elif stats.get("outcome") == "PLAYER_VICTORY" or (stats.get("act") or 0) > 3:
        result = "won"
    elif stats.get("outcome") == "PLAYER_LOSS":
        result = "lost"
    else:
        result = "ended"
    row = {
        k: last[k]
        for k in (
            "seed",
            "act",
            "floor",
            "hp",
            "max_hp",
            "gold",
            "deck",
            "relics",
            "phase",
            "actions",
            "finished_at",
        )
    }
    if (
        not isinstance(row["seed"], str)
        or not isinstance(row["deck"], list)
        or not isinstance(row["relics"], list)
    ):
        raise ValueError("completed game is missing its inventory")
    return dict(
        row, rank=rank, slot=slot, terminal=True, source="last_completed", result=result
    )


def replay_slot(item):
    from sts2.checkpoint import observation_digest
    from sts2.session import Session

    rank, slot, game = item
    base = decode(game["base"])
    session = Session(None, ascension=game.get("ascension", 0), split_targets=base.get("split_targets", False))
    try:
        env = session.env
        env._token_rollout_info = env._defer_normal_for_batch = True
        env._emit_nosl_value_observations = False
        obs, _ = env.restore_training_state(base)
        if observation_digest({k: obs[k] for k in session.keys}) != game["visible"]:
            raise ValueError("live inventory replay differs from saved observation")
        view = env.thick.obs_canonical()
        state = view.get("global", view)
        live = {
            k: state[k]
            for k in ("act", "floor", "hp", "max_hp", "gold", "deck", "relics")
        }
        live.update(
            rank=rank,
            slot=slot,
            seed=str(base["backend_seed"]),
            phase=view["phase"],
            terminal=False,
            actions=len(base["actions"]),
            source="live",
            result="running",
        )
        last = terminal_row(game["last"], rank, slot)
        return [live] if last is None else [live, last]
    finally:
        session.close()


def validate_bundles(bundles, config, number):
    n = len(config["ports"])
    if (
        len(bundles) != n
        or {b["rank"] for b in bundles} != set(range(n))
        or len({b["weights"] for b in bundles}) != 1
    ):
        raise ValueError("training machines disagree on checkpoint")
    if any(
        b["run"] != config["run_id"] or b["round"] != number or not b["games"]
        for b in bundles
    ):
        raise ValueError("trajectory snapshots are from different runs or rounds")


def collect(config, number):
    if __package__:
        from .v2_trajectories import build_inventory_catalog
    else:
        from v2_trajectories import build_inventory_catalog

    settings = config["trajectories"]
    directory = Path(settings["directory"])
    directory.mkdir(exist_ok=True, parents=True)
    started = time.monotonic()
    with ThreadPoolExecutor(len(config["ports"])) as hosts:
        bundles = list(
            hosts.map(
                lambda r: read_host(config, r, number), range(len(config["ports"]))
            )
        )
    validate_bundles(bundles, config, number)
    tasks = (
        (b["rank"], slot, game) for b in bundles for slot, game in enumerate(b["games"])
    )
    with ProcessPoolExecutor(
        max_workers=settings.get("workers", 4),
        initializer=init_replay,
        initargs=(settings.get("native"), settings.get("dll_dirs", [])),
    ) as workers:
        rows = [
            row
            for group in workers.map(replay_slot, tasks, chunksize=4)
            for row in group
        ]
    catalog = build_inventory_catalog(settings["game_jar"], directory / "assets", rows)
    write_json(
        directory / "state.json",
        dict(
            schema_version=2,
            run_id=config["run_id"],
            label=config.get("label", config["run_id"]),
            kind="checkpoint_live_and_latest_completed",
            rollout_round=number,
            global_step=number * config["iteration_steps"],
            captured_at=min(b["captured_at"] for b in bundles),
            updated_at=time.time(),
            extraction_seconds=time.monotonic() - started,
            rows=rows,
            catalog=catalog,
        ),
    )


def token_feed(base):
    class Feed(base):
        def watch(self, monitor):
            if self.config.get("kind") != "token_checkpoints":
                return super().watch(monitor)
            if not self.config.get("collect"):
                return
            self.directory.mkdir(exist_ok=True, parents=True)
            published = None
            try:
                previous = json.loads((self.directory / "state.json").read_bytes())
                if previous["run_id"] == monitor.config["run_id"]:
                    published = previous["rollout_round"]
            except (OSError, ValueError, KeyError):
                pass
            while not monitor.stop.is_set():
                with monitor.lock:
                    ranks = monitor.state.get("ranks", [])
                    number = min((r.get("saved_round") or 0 for r in ranks), default=0)
                    ready = len(ranks) == len(monitor.config["ports"]) and number > (
                        published or 0
                    )
                if ready:
                    status = dict(
                        run_id=monitor.config["run_id"], refreshing=True, error=None
                    )
                    try:
                        write_json(self.directory / "status.json", status)
                        command = [
                            self.config["python"],
                            str(Path(__file__).resolve()),
                            str(number),
                        ]
                        result = subprocess.run(
                            command,
                            input=json.dumps(monitor.config).encode(),
                            capture_output=True,
                            timeout=205,
                            cwd=Path.cwd(),
                        )
                        if result.returncode:
                            (self.directory / "worker-error.log").write_bytes(
                                result.stderr[-8000:]
                            )
                            raise RuntimeError("轨迹同步失败，保留上次快照，稍后重试")
                        published = number
                    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                        status["error"] = (
                            str(exc)
                            if isinstance(exc, RuntimeError)
                            else "轨迹读取中断，稍后重试"
                        )
                    finally:
                        write_json(
                            self.directory / "status.json",
                            dict(status, refreshing=False, checked_at=time.time()),
                        )
                monitor.stop.wait(30)

    return Feed


if __name__ == "__main__":
    sys.path.insert(0, str(Path.cwd()))
    collect(json.load(sys.stdin.buffer), int(sys.argv[1]))
