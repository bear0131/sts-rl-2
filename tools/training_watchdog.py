"""Wait locally for a training incident or the requested checkpoint. Healthy polls stay silent."""
import argparse
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from urllib.request import build_opener, ProxyHandler, Request
from uuid import UUID

opener = build_opener(ProxyHandler({}))


def write_json(path, value):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    os.replace(temp, path)


def fetch(url, *, timeout=20):
    request = Request(url, headers={"Accept-Encoding": "gzip"})
    with opener.open(request, timeout=timeout) as reply:
        raw = reply.read()
        if reply.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
    return json.loads(raw)


def training_windows(rows, size, *, all_endings=False):
    """Summarize complete, nonoverlapping windows on one training lineage."""
    games_key, wins_key = "training_games", "training_wins"
    if all_endings:
        games_key, wins_key = "game/round_completed_games", "game/round_completed_wins"
    windows = []
    for i in range(len(rows) // size):
        group = rows[i * size:(i + 1) * size]
        games = sum(r[games_key] for r in group)
        wins = sum(r[wins_key] for r in group)
        natural_floors = all_endings and any("game/round_floor_mean" in r for r in group)
        window = dict(start=group[0]["rollout_round"], end=group[-1]["rollout_round"],
                      win=wins / games if games else None,
                      explained=sum(r["pure_rl/value_pre/all/explained_variance"] for r in group) / size)
        if not natural_floors:
            window["floor"] = sum(r["game/floor_mean"] for r in group) / size
        if all_endings:
            floor_sum = 0.
            for row in group:
                count, won, reward = row[games_key], row[wins_key], row["game/episode_return_sum"]
                if (count != row["game/episode_return_games"] or not 0 <= won <= count
                        or not math.isfinite(reward) or (count == 0 and reward != 0)):
                    raise ValueError(f'inconsistent natural endings in round {row["rollout_round"]}')
                if natural_floors and count:
                    floor = row.get("game/round_floor_mean")
                    if floor is None or not math.isfinite(floor):
                        raise ValueError(f'incomplete natural ending floors in round {row["rollout_round"]}')
                    floor_sum += count * floor
            if natural_floors:
                window["floor"] = floor_sum / games if games else None
            window.update(games=games, wins=wins,
                          floor_scope="all_endings" if natural_floors else "recent_games",
                          mean_reward=sum(r["game/episode_return_sum"] for r in group) / games if games else None)
        windows.append(window)
    return windows


def trend(rows, size, *, all_endings=False):
    windows = training_windows(rows, size, all_endings=all_endings)
    if len(windows) < 2:
        return None
    if any(w["win"] is None for w in windows[-3:]):
        return None
    previous, latest = windows[-2:]
    drop = latest["win"] - previous["win"]
    same_floors = latest.get("floor_scope") == previous.get("floor_scope")
    if drop <= -.02 and (not same_floors or latest["floor"] <= previous["floor"]):
        return windows[-3:]
    if len(windows) >= 3 and drop <= .005 and previous["win"] - windows[-3]["win"] <= .005:
        return windows[-3:]
    return None


def assess(config, page, state, now):
    first, target = config["first_round"], config["target_round"]
    if page.get("run_id") != config["run_id"]:
        return {"lineage": "8773 reports a different run"}
    rows = [r for r in page["rows"] if r["rollout_round"] >= first]
    n = rows[-1]["rollout_round"] if rows else first - 1
    if config.get("target_step") and rows and n >= config["target_min_round"] and rows[-1]["global_timesteps"] >= config["target_step"]:
        target = n
    state["round"] = n
    issues = {}
    if [r["rollout_round"] for r in rows] != list(range(first, n + 1)) or any(
            r.get("training_source") != config["run_id"] for r in rows):
        issues["lineage"] = "missing, repeated or mixed training rounds"
    ranks = page["ranks"]
    if now - page.get("updated_at", 0) > 180 or len(ranks) != config["ranks"]:
        issues["monitor"] = "8773 has stale or incomplete machine status"
    read_errors = [r["connection_error"] for r in ranks if r.get("connection_error")]
    invalid_reader = next((s for s in read_errors if "IndentationError:" in s or "SyntaxError:" in s), None)
    if invalid_reader:
        issues["collector_code"] = invalid_reader
    elif read_errors:
        issues["connection"] = "one or more machine status reads failed"
    stopped = [r["rank"] for r in ranks if not r.get("connection_error") and
               (r.get("errors") or not r.get("alive") and (target is None or r.get("saved_round", 0) < target))]
    if stopped:
        issues["trainer"] = {"stopped_or_error_ranks": stopped}
    fresh = "monitor" not in issues and not read_errors
    poll_gap = now - state.get("checked_at", now) > max(180, 3 * config.get("poll_seconds", 45))
    if fresh and ranks:
        common = min(r.get("saved_round", n) for r in ranks)
        if state.get("observed_common_round") != common or poll_gap:
            state.update(observed_common_round=common, moved_at=now)
        if (target is None or common < target) and now - state["moved_at"] > config["stall_seconds"]:
            issues["stalled"] = {"last_saved": common, "seconds": int(now - state["moved_at"])}
    else:
        state.pop("observed_common_round", None)
    if poll_gap or not fresh:
        state["sampling_since"] = {}
    if rows:
        r = rows[-1]
        wall_limit = config.get("round_wall_limit")
        if wall_limit is not None:
            after = state.get("wall_reported_through", first - 1)
            overruns = []
            for row in rows:
                number = row["rollout_round"]
                seconds = row.get("monitor/slowest/iteration_wall_sec", row.get("iteration_wall_sec"))
                if number > after and isinstance(seconds, (int, float)) and seconds > wall_limit:
                    overruns.append({"round": number, "seconds": seconds})
            if overruns:
                issues["round_wall"] = {"rounds": overruns, "seconds_limit": wall_limit}
        expected_return = config.get("combat_return")
        if expected_return and r.get("token/combat_return") != expected_return:
            issues["combat_return"] = {"round": n, "expected": expected_return, "observed": r.get("token/combat_return")}
        required = config["numeric_keys"]
        if config.get("anchor_round") and n >= config["anchor_round"] and r.get("token/search_roots"):
            required = [*required, *config.get("search_profile_keys", ())]
        missing = [k for k in required if not isinstance(r.get(k), (float, int))
                   or not math.isfinite(r[k])]
        if missing:
            issues["curves"] = {"round": n, "missing": missing}
        expected_steps = config.get("optimizer_steps")
        if config.get("collection_unit") == "games":
            expected_steps = r.get("episode_rollout/assigned_updates")
            if (not expected_steps or r.get("episode_rollout/training_rows_global") != r.get("transitions_global")
                    or r.get("episode_rollout/completed_games_global") != config["games_per_round"]
                    or r.get("episode_rollout/censored_games_global") != 0 or r.get("episode_rollout/tail_bootstraps_global") != 0):
                issues["complete_games"] = "incomplete games, inconsistent action counts or a bootstrapped rollout tail"
        if r.get("training_games") != config["win_window"] or r.get("optimizer_steps") != expected_steps:
            issues["counts"] = {"training_games": r.get("training_games"), "optimizer_steps": r.get("optimizer_steps")}
        if config.get("anchor_round"):
            roots, leaves = r.get("token/search_roots"), r.get("token/search_leaves")
            active = n >= config["anchor_round"]
            bosses = r.get("token/search_boss_roots")
            wrong_budget = roots is None or leaves is None
            if active and not wrong_budget:
                wrong_budget = roots <= 0 or leaves < config["normal_budget"] * roots
                if bosses is not None and "boss_budget" in config:
                    expected = (roots - bosses) * config["normal_budget"] + bosses * config["boss_budget"]
                    wrong_budget |= not 0 <= bosses <= roots or leaves != expected
            if wrong_budget or (not active and (roots or leaves)):
                issues["search_phase"] = {"round": n, "expected_search": active, "roots": roots, "leaves": leaves}
        limit = config.get("sampling_limit")
        if limit is None:
            state.pop("sampling_since", None)
        elif config.get("anchor_round"):
            active_sampling = {}
            for rank in ranks if fresh else ():
                progress = rank.get("progress", {})
                number = progress.get("round", 0)
                if (not rank.get("alive") or rank.get("connection_error")
                        or progress.get("event") != "sampling" or number < config["anchor_round"]):
                    continue
                key = f"{rank['rank']}/{number}"
                since = state.get("sampling_since", {}).get(key, now)
                active_sampling[key] = since
                if now - since >= limit:
                    issues["sampling"] = {"round": number, "rank": rank["rank"],
                                          "observed_seconds": int(now - since), "seconds_limit": limit}
            state["sampling_since"] = active_sampling
        if limit is not None and max((r.get(k) or 0) for k in (
                "rollout_sec", "monitor/second_slowest/rollout_sec", "monitor/slowest/rollout_sec")) > limit:
            issues["sampling"] = {"seconds_limit": limit}
        if "sampling" in issues and config.get("search_profile_keys") and r.get("token/profile_sampled_batches"):
            issues["sampling"]["profile_round"] = n
            issues["sampling"]["profile"] = {key: r.get(key) for key in config["search_profile_keys"]}
        if not missing and "lineage" not in issues and "counts" not in issues:
            since = (len(rows) // config["trend_window"]) * config["trend_window"]
            if since and (state.get("trend_round") != since or state.get("trend_version") != 2):
                try:
                    state["trend"] = trend(rows[:since], config["trend_window"],
                                          all_endings=config.get("trend_all_endings", False))
                    if state["trend"] and config.get("consider_reward_and_floor"):
                        before, after = state["trend"][-2:]
                        if (after.get("floor_scope") == before.get("floor_scope") and
                                after["mean_reward"] > before["mean_reward"] + .002 and
                                after["floor"] > before["floor"] + .5 and after["win"] >= before["win"]):
                            state["trend"] = None
                except (KeyError, ValueError, TypeError) as exc:
                    issues["curves"] = {"through": rows[since - 1]["rollout_round"], "error": str(exc)}
                else:
                    state.update(trend_round=since, trend_version=2)
            if state.get("trend") and "curves" not in issues:
                issues["trend"] = state["trend"]
    if target is not None and n >= target and len(ranks) == config["ranks"] and all(
            r.get("saved_round") == target and not r.get("alive") and not r.get("connection_error") for r in ranks):
        if "trainer" not in issues:
            issues["finished"] = {"saved_by_all_ranks": target}
    return issues


def volumes(path, now, ranks):
    try:
        data = path if isinstance(path, dict) else json.loads(path.read_bytes())
        unavailable = {"disk_monitor": "disk measurements are stale or incomplete"}
        if now - data["checked_at"] > 300:
            return unavailable
        machines = [m for m in data["ranks"] if not m.get("connection_error")]
        complete = len(machines) == ranks and len({m["rank"] for m in machines}) == ranks
        low = []
        for machine in machines:
            for name in ("system", "data"):
                v = (machine.get("volumes") or {}).get(name) or {}
                free, total = v.get("free"), v.get("total")
                if free is None or not total or not 0 <= free <= total:
                    complete = False
                elif free * 4 < total:
                    low.append([machine["rank"], name, round(free / total * 100, 3)])
        issues = {} if complete else unavailable
        if low:
            issues["disk"] = low
        return issues
    except (AttributeError, OSError, ValueError, KeyError, TypeError):
        return {"disk_monitor": "disk measurements are unavailable"}


def debounce(issues, state, now, grace):
    since = state.setdefault("since", {})
    notified = state.setdefault("notified", [])
    if windows := issues.get("trend"):
        end = windows[-1]["end"]
        if state.get("trend_event_end", end) != end and "trend" in notified:
            notified.remove("trend")
        state["trend_event_end"] = end
    for key in list(since):
        if key == "disk" and "disk_monitor" in issues:
            # The last known shortage ends only after all disks have fresh readings.
            continue
        if key not in issues and ("monitor" not in issues or key in {"monitor", "disk", "disk_monitor"}):
            del since[key]
    notified[:] = [key for key in notified if key in since]
    ready = {}
    for key, detail in issues.items():
        age = now - since.setdefault(key, now)
        if key == "round_wall":
            # Completed receipts are final. A pending incident can delay delivery.
            ready[key] = detail
            continue
        if key not in notified and (key in {"disk", "finished", "trend", "stalled", "collector_code"} or age >= grace):
            ready[key] = detail
    return ready


def open_queued_chat(queued, thread):
    opened = queued.with_name(queued.name.replace("queued-", "opened-", 1))
    if not opened.exists():
        os.startfile(f"codex://threads/{thread}", "open", show_cmd=0)
        opened.write_text(f"requested desktop chat {thread}", encoding="utf8")


def wake_executable(configured):
    if isinstance(configured, str):
        return configured
    for candidate in configured:
        if shutil.which(candidate):
            return candidate
    if os.name == "nt":
        # Desktop updates change the versioned WindowsApps directory.
        result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
                                 "(Get-AppxPackage -Name OpenAI.Codex).InstallLocation"],
                                capture_output=True, text=True, timeout=15,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode == 0:
            for location in result.stdout.splitlines():
                candidate = os.path.join(location.strip(), "app", "resources", "codex.exe")
                if os.path.isabs(location.strip()) and shutil.which(candidate):
                    return candidate
    raise FileNotFoundError("configured Codex executable is unavailable")


def wake_if_unattended(directory, event, config, now):
    if not config.get("wake_thread") or now - event["at"] < 90:
        return
    thread = str(UUID(config["wake_thread"]))
    marker = directory / f"delivery-{event['at']:.6f}"
    if marker.exists():
        return
    queued = directory / f"queued-{event['at']:.6f}"
    open_desktop = os.name == "nt" and config.get("open_queued_chat", False)
    if queued.exists():
        if open_desktop:
            open_queued_chat(queued, thread)
        return
    executable = wake_executable(config["codex_cli"])
    try:
        marker.touch(exist_ok=False)
    except FileExistsError:
        return
    prompt = (f"训练监守事件 {event['at']:.6f}，事件文件 {directory.resolve() / 'pending.json'}。"
              "请先核对该时间戳，已处理的同一事件无需再次接手。"
              "先读取事件并核实当前状态，按本聊天最新要求修复训练或监控。"
              "事件处理完毕按时间戳确认，正常时交回本机监守并休眠。")
    try:
        result = subprocess.run([executable, "queue", "--thread", thread, "--message", prompt, "--resume"],
                                cwd=config["workspace"], stdin=subprocess.DEVNULL, capture_output=True,
                                timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        with (directory / "wake.log").open("ab") as log:
            log.write(result.stdout + result.stderr)
        if result.returncode:
            raise OSError(f"Codex queue exited {result.returncode}: {result.stderr.decode(errors='replace')[-400:]}")
        if b"could not resume" in result.stderr.lower():
            # The CLI persisted the input but could not wake an idle server. An attached waiter can still claim it.
            queued.write_bytes(result.stdout + result.stderr)
            marker.unlink()
            if open_desktop:
                open_queued_chat(queued, thread)
            return
        marker.write_text(f"queued and resumed {thread}", encoding="utf8")
    except (OSError, subprocess.TimeoutExpired):
        marker.unlink(missing_ok=True)
        raise


def run(config, directory):
    directory.mkdir(exist_ok=True, parents=True)
    statefile = directory / "status.json"
    pending = directory / "pending.json"
    state = json.loads(statefile.read_bytes()) if statefile.exists() else {}
    if state.get("run_id", config["run_id"]) != config["run_id"]:
        raise ValueError("use a separate state directory for each run")
    state.update(run_id=config["run_id"], pid=os.getpid())
    while True:
        now = time.time()
        page = {}
        try:
            page = fetch(config["url"], timeout=config.get("request_timeout_seconds", 20))
            issues = assess(config, page, state, now)
        except Exception as exc:
            issues = {"monitor": f"{type(exc).__name__}: {str(exc)[:180]}"}
        volume_source = (Path(config["volume_file"]) if config.get("volume_file") else
                         {"checked_at": page.get("updated_at") or 0, "ranks": page.get("ranks", [])})
        issues.update(volumes(volume_source, now, config["ranks"]))
        ready = debounce(issues, state, now, config["grace_seconds"])
        if not pending.exists():
            state.pop("wake_error", None)
        state.update(checked_at=now, checks=state.get("checks", 0) + 1, issues=list(issues))
        if ready and not pending.exists():
            event = dict(run_id=config["run_id"], round=state.get("round"), at=now, issues=ready)
            write_json(pending, event)
            with (directory / "events.jsonl").open("a", encoding="utf8") as log:
                log.write(json.dumps(event, ensure_ascii=False) + "\n")
            if "round_wall" in ready:
                state["wall_reported_through"] = ready["round_wall"]["rounds"][-1]["round"]
            state["notified"].extend(key for key in ready if key != "round_wall")
        write_json(statefile, state)
        try:
            event = json.loads(pending.read_bytes())
        except FileNotFoundError:
            event = None
        if event is not None:
            try:
                wake_if_unattended(directory, event, config, now)
            except (OSError, subprocess.TimeoutExpired) as exc:
                state["wake_error"] = str(exc)
                write_json(statefile, state)
            if "finished" in event["issues"] and (directory / f"delivery-{event['at']:.6f}").exists():
                return
        elif "finished" in state["notified"]:
            return
        time.sleep(config["poll_seconds"])


def claim(stream):
    stream.seek(0, os.SEEK_END)
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def wait(directory):
    while True:
        pending = directory / "pending.json"
        try:
            event = json.loads(pending.read_bytes())
        except FileNotFoundError:
            event = None
        if event is not None:
            marker = directory / f"delivery-{event['at']:.6f}"
            try:
                with marker.open("x", encoding="utf8") as stream:
                    stream.write("active chat tool wait")
            except FileExistsError:
                if not marker.read_text(encoding="utf8").startswith("active chat"):
                    time.sleep(3)
                    continue
            print(json.dumps(event, ensure_ascii=False), flush=True)
            return
        path = directory / "status.json"
        if path.exists() and time.time() - path.stat().st_mtime > 210:
            print(json.dumps({"issues": {"watchdog": "no local heartbeat for 210 seconds"}}), flush=True)
            return
        time.sleep(3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "wait", "ack"))
    parser.add_argument("state_dir", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--event-at", type=float)
    args = parser.parse_args()
    if args.mode == "run":
        if args.config is None:
            parser.error("run needs --config")
        args.state_dir.mkdir(exist_ok=True, parents=True)
        with (args.state_dir / "supervisor.lock").open("a+b") as lock:
            claim(lock)
            run(json.loads(args.config.read_bytes()), args.state_dir)
    elif args.mode == "ack":
        pending = args.state_dir / "pending.json"
        current = json.loads(pending.read_bytes())
        displayed_at = f"{current['at']:.6f}"
        if args.event_at not in (current["at"], float(displayed_at)):
            parser.error("ack needs the timestamp of the handled event")
        os.replace(pending, args.state_dir / f"handled-{displayed_at}.json")
    else:
        wait(args.state_dir)
