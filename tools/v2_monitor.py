"""Read V2 training receipts as a live comparison on the existing 8773 monitor."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import inspect
import json
import logging
import math
from pathlib import Path
import shlex
import subprocess
import time

if __package__:
    from .token_trajectories import rank_ssh, write_json
else:
    from token_trajectories import rank_ssh, write_json


def read_rank(directory, name, rank, after, proc_root="/proc"):
    """Runs on the training host with only the Python standard library."""
    import json
    import os
    from pathlib import Path
    import time

    run = Path(directory) / name
    folder = run / f"rank{rank}"
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    indices = sorted(int(p.stem.split("-")[1]) for p in folder.glob("round-*.json"))
    latest = indices[-1] if indices else 0
    reports = []
    for n in range(after + 1, min(latest, after + 256) + 1):
        path = folder / f"round-{n}.json"
        try:
            report = json.loads(path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            if n == latest:
                latest = n - 1
                break  # A V2 receipt can be visible before its write completes.
            raise
        if (report["run_id"], report["rank"], report["round"]) != (name, rank, n):
            raise ValueError(f"incorrect V2 receipt identity at round {n}")
        reports.append(report)
    pid = None
    for proc in Path(proc_root).glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if b"-m" not in args or args[args.index(b"-m") + 1:][:1] != [b"sts2.v2.train"]:
            continue
        if b"--run-id" not in args or args[args.index(b"--run-id") + 1:][:1] != [name.encode()]:
            continue
        actual_rank = 0
        if b"--cluster" in args:
            try:
                cluster = proc / "cwd" / os.fsdecode(args[args.index(b"--cluster") + 1])
                actual_rank = int(json.loads(cluster.read_bytes())["rank"])
            except (OSError, ValueError, KeyError, IndexError):
                continue
        if actual_rank == rank:
            pid = int(proc.name)
            break
    stamp = (folder / f"round-{latest}.json").stat().st_mtime if latest else None
    saved = max((int(p.stem.split("-")[1]) for p in folder.glob("checkpoint-*.pt")), default=0)
    inventories = {int(p.stem.split("-")[1]) for p in (folder / "inventories").glob("round-*.json")}
    return dict(rank=rank, alive=pid is not None, pid=pid, saved_round=saved, reported_round=latest,
                log_mtime=stamp, age_seconds=time.time() - stamp if stamp else None,
                inventory_rounds=[n for n in indices if n <= latest and n in inventories], reports=reports)


RANK_READER = inspect.getsource(read_rank)


def comparison_connection(config):
    ssh = config["v2_comparison"].get("ssh", {})
    return config | {key: ssh[key] for key in ("hosts", "ports", "ssh_key", "ssh_known_hosts", "session_ssh_python") if key in ssh}


def fetch_rank(config, ref, rank, after):
    args = (ref["root"], ref["run_id"], rank, after)
    script = (f"{shlex.quote(config['monitor_python'])} - <<'PY_V2'\n{RANK_READER}\n"
              f"import json\nprint(json.dumps(read_rank(*{args!r})))\nPY_V2\n")
    result = subprocess.run([*rank_ssh(config, rank), "bash -se"], input=script.encode(),
                            capture_output=True, timeout=25)
    if result.returncode:
        raise OSError(result.stderr.decode("utf8", "replace")[-300:])
    return json.loads(result.stdout)


def act_counts(episode, rewards):
    if "act1_clears" in episode and "act2_clears" in episode:
        return episode["act1_clears"], episode["act2_clears"]
    if not rewards:
        return None
    n = episode["count"]
    if not n:
        return 0, 0
    # The terminal act supplies A1+A2. The reward residual supplies b1*A1+b2*A2.
    # Refuse a rounded solution when the integer or the ordering is inconsistent.
    entries = episode["act4_entries"]
    crossed = n * (episode["avg_act"] - 1) - entries
    residual = n * (episode["avg_reward"] - rewards["floor_reward"] * episode["avg_floor"]
                    - rewards["key_bonus"] * episode["avg_keys"])
    residual -= (rewards["act3_bonus"] * episode["act3_clears"]
                 + rewards["act4_entry_bonus"] * entries + rewards["heart_bonus"] * episode["heart_wins"])
    difference = rewards["act2_bonus"] - rewards["act1_bonus"]
    if not difference:
        return None
    a2 = (residual - crossed * rewards["act1_bonus"]) / difference
    first, second = round(crossed) - round(a2), round(a2)
    if abs(crossed - round(crossed)) > 1e-5 or abs(a2 - second) > .002:
        return None
    return (first, second) if n >= first >= second >= episode["act3_clears"] else None


def combine(reports, expected_steps=None, reward_history=(), *, previous_steps=None):
    first = reports[0]
    n, world, name = first["round"], first["world"], first["run_id"]
    if sorted(r["rank"] for r in reports) != list(range(world)):
        raise ValueError(f"incomplete V2 ranks at round {n}")
    if expected_steps is None:
        budget = first["global_steps_per_sec"] * first["wall_sec"]
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError(f"invalid V2 sampling budget at round {n}")
        expected_steps = round(budget)
    identity = ("run_id", "round", "world", "ascension", "weight_sha256")
    for r in reports:
        if any(r[k] != first[k] for k in identity):
            raise ValueError(f"V2 receipt mismatch at round {n}")
        rollout = r["rollout"]
        if (r["train"]["updates"] != first["train"]["updates"] or expected_steps <= 0 or
                not math.isclose(r["wall_sec"] * r["global_steps_per_sec"], expected_steps, abs_tol=0.01) or
                ("game_actions" in rollout and "exit_anchors" in rollout and
                 world * (rollout["game_actions"] + rollout["exit_anchors"]) != expected_steps)):
            raise ValueError(f"V2 update or sampling budget mismatch at round {n}")
    episodes = [r["episodes_local"] for r in reports]
    counts = {k: sum(e[k] for e in episodes) for k in
              ("count", "heart_wins", "act3_clears", "act4_entries", "truncated")}
    for r in reports:
        if any(r["episodes_global"][k] != counts[k] for k in ("count", "heart_wins", "act3_clears", "act4_entries")):
            raise ValueError(f"V2 global and local episode counts disagree at round {n}")
    games = counts["count"]

    def mean_episode(key):
        return sum(e[key] * e["count"] for e in episodes) / games if games else None

    rollouts = [r["rollout"] for r in reports]

    def total(key):
        return sum(part[key] for part in rollouts)

    wall = max(r["wall_sec"] for r in reports)
    row = {
        "rollout_round": n, "global_timesteps": (n * expected_steps if previous_steps is None else previous_steps + expected_steps),
        "ascension": first["ascension"],
        "training_source": name, "training_win_scope": "v2_heart_completed",
        "training_games": games, "training_wins": counts["heart_wins"],
        "training_win_rate": counts["heart_wins"] / games if games else None,
        "game/floor_mean": mean_episode("avg_floor"), "v2/mean_keys": mean_episode("avg_keys"),
        "v2/mean_return": mean_episode("avg_reward"), "v2/truncated": counts["truncated"],
        "v2/act3_clears": counts["act3_clears"], "v2/act4_entries": counts["act4_entries"],
        "v2/act3_clear_rate": counts["act3_clears"] / games if games else None,
        "v2/act4_entry_rate": counts["act4_entries"] / games if games else None,
        "v2/heart_win_rate": counts["heart_wins"] / games if games else None,
        "iteration_wall_sec": wall, "v2/round_wall_sec": wall, "rollout_sec": max(p["rollout_sec"] for p in rollouts),
        "v2/update_sec": max(r["train"]["update_sec"] for r in reports),
        "sync_sec": max(r["train"]["sync_sec"] for r in reports),
        "optimizer_steps": first["train"]["updates"], "v2/sampling_rows": expected_steps,
        "v2/sampling_rows_per_sec": expected_steps / wall,
        "v2/search_mid_leaves": total("mcts_mid_evals"), "v2/search_exit_leaves": total("mcts_exit_evals"),
        "v2/searched_roots": total("searched_roots"), "v2/combat_multi_roots": total("combat_multi_roots"),
        "v2/weight_sha256": first["weight_sha256"],
    }
    leader = next(r for r in reports if r["rank"] == 0)
    rewards = next((s for s in reversed(reward_history) if s["first_round"] <= n), None)
    acts = [act_counts(r["episodes_local"], r.get("reward_settings", rewards)) for r in reports]
    if all(a is not None for a in acts):
        for i in (1, 2):
            count = sum(a[i - 1] for a in acts)
            row[f"v2/act{i}_clears"] = count
            row[f"v2/act{i}_clear_rate"] = count / games if games else None
        row["v2/act_count_source"] = "receipts" if all("act1_clears" in e for e in episodes) else "reward_and_end_act"
    for i in (1, 2, 3):
        row[f"game/act_{i}_won_mean"] = row.get(f"v2/act{i}_clear_rate")
    row["v2/mean_act"] = mean_episode("avg_act") if all("avg_act" in e for e in episodes) else None
    row["v2/mean_episode_steps"] = mean_episode("avg_steps") if all("avg_steps" in e for e in episodes) else None
    row.update({"v2/" + k: v for k, v in leader["probes"].items()})
    for k, value in leader["train"].items():
        row["v2/rank0_" + k] = value if isinstance(value, (int, float)) and math.isfinite(value) else None
    for key in ("env_sec", "nn_sec", "mcts_sec", "mcts_cpp_sec", "mcts_gpu_sec"):
        if all(key in p for p in rollouts):
            row["v2/max_" + key] = max(p[key] for p in rollouts)
    for key in ("voi_samples", "mcts_waves", "unique_prefixes"):
        if all(key in p for p in rollouts):
            row["v2/" + key] = total(key)
    for key in ("game_actions", "exit_anchors"):
        if all(key in p for p in rollouts):
            row["v2/" + key] = total(key)
    if all("peak_vram_gb" in r for r in reports):
        row["v2/peak_vram_gb"] = max(r["peak_vram_gb"] for r in reports)
    if all("budget_tier_counts" in p for p in rollouts):
        counts_by_tier = [sum(v) for v in zip(*(p["budget_tier_counts"] for p in rollouts), strict=True)]
        for tier, count in enumerate(counts_by_tier):
            row[f"v2/tier{tier}_roots"] = count
            row[f"v2/tier{tier}_rate"] = count / sum(counts_by_tier) if sum(counts_by_tier) else None
    for kind in ("gold", "potion", "relic", "card", "camp_fullhp", "camp_both", "boss_relic"):
        if not all(kind + "_opp" in r["behavior_local"] for r in reports):
            continue
        opp = sum(r["behavior_local"][kind + "_opp"] for r in reports)
        action = {"card": "skipped", "boss_relic": "skipped", "camp_fullhp": "smith", "camp_both": "smith"}.get(kind, "taken")
        taken = sum(r["behavior_local"][kind + "_" + action] for r in reports)
        row[f"v2/{kind}_opportunities"] = opp
        row[f"v2/{kind}_{action}"] = taken
        row[f"v2/{kind}_{action}_rate"] = taken / opp if opp else None
    if all("camp_recall_chosen" in r["behavior_local"] for r in reports):
        row["v2/camp_recall_chosen"] = sum(r["behavior_local"]["camp_recall_chosen"] for r in reports)
    return row


def refresh(config, previous, reader=fetch_rank):
    config = comparison_connection(config)
    ref = config["v2_comparison"]
    name = ref["run_id"]
    if previous and previous["run_id"] != name:
        raise ValueError("V2 comparison cache belongs to a different run")
    rows = list(previous.get("rows", []))
    after = rows[-1]["rollout_round"] if rows else 0
    old_ranks = {r["rank"]: r for r in previous.get("ranks", [])}
    ranks, batches = [], []
    with ThreadPoolExecutor(len(config["ports"])) as pool:
        futures = [pool.submit(reader, config, ref, i, after) for i in range(len(config["ports"]))]
        for i, job in enumerate(futures):
            try:
                rank = job.result()
                if rank["rank"] != i:
                    raise ValueError("V2 machine rank mismatch")
                batches.append(rank.pop("reports"))
                ranks.append(dict(rank, ssh_port=config["ports"][i], connection_error=None))
            except (OSError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
                ranks.append(dict(old_ranks.get(i, {}), rank=i, ssh_port=config["ports"][i], connection_error=str(exc)))
                batches.append([])
    error = None
    for group in zip(*batches):
        if any(r["run_id"] != name or r["round"] != after + 1 for r in group):
            error = f"nonconsecutive V2 receipts at round {after + 1}"
            break
        try:
            row = combine(group, reward_history=ref.get("reward_history", ()),
                          previous_steps=rows[-1]["global_timesteps"] if rows else 0)
        except (ValueError, KeyError) as exc:
            error = str(exc)
            break
        rows.append(row)
        after += 1
    current_steps = rows[-1].get("v2/sampling_rows", ref["iteration_steps"]) if rows else ref["iteration_steps"]
    return dict(run_id=name, label=ref["label"], monitor_kind="v2", iteration_steps=current_steps,
                ascension=rows[-1]["ascension"] if rows else ref["ascension"],
                rollout_mode="fixed_steps", branch_round=0, branch_step=0, updated_at=time.time(),
                rows=rows, ranks=ranks, poll_error=error,
                training_curve_scopes={"v2_heart_completed": "本轮全部结束局 · 击败心脏"})


def replay_from_checkpoint(config, previous, number, reader=fetch_rank):
    """Rebuild a same-run rollback from the four receipts at the shared checkpoint."""
    old_rows = previous["rows"]
    index = next((i for i, row in enumerate(old_rows) if row["rollout_round"] == number), None)
    if index is None:
        raise ValueError(f"round {number} is absent from the cached V2 curve")
    # Some ranks were migrated and no longer have the early receipts. Read the
    # shared round again, retaining its predecessors from the original curve.
    current = refresh(config, dict(run_id=previous["run_id"], rows=old_rows[:index]), reader)
    if current["poll_error"]:
        raise ValueError(current["poll_error"])
    rows = current["rows"]
    if len(rows) <= index:
        raise ValueError(f"missing V2 rank receipts for the shared checkpoint at round {number}")
    for key in ("rollout_round", "ascension", "v2/weight_sha256"):
        if rows[index][key] != old_rows[index][key]:
            raise ValueError(f"V2 checkpoint mismatch at round {number}: {key}")
    rows[index] = old_rows[index]
    return current


def watch_comparison(config, interval, stop):
    ref = config["v2_comparison"]
    path = Path(ref["state_file"])
    path.parent.mkdir(parents=True, exist_ok=True)
    if ref.get("format") == "stage2_pure_ppo":
        if __package__:
            from .stage2_monitor import refresh_stage2
            from .stage2_inventories import attach_inventory_means, publish_inventory
        else:
            from stage2_monitor import refresh_stage2
            from stage2_inventories import attach_inventory_means, publish_inventory
        inventory = Path(ref["inventory_file"]) if ref.get("inventory_file") and ref.get("native_dir") else None
        saved = json.loads(inventory.read_bytes()) if inventory and inventory.is_file() else {}
        while not stop.is_set():
            try:
                state = refresh_stage2(config, ref)
                attach_inventory_means(state, saved)
                write_json(path, state)
            except Exception as exc:
                logging.exception("Could not refresh Stage 2 history")
                if path.is_file():
                    previous = json.loads(path.read_bytes())
                    if previous.get("poll_error") != str(exc):
                        write_json(path, dict(previous, poll_error=str(exc)))
            else:
                if inventory:
                    try:
                        new_snapshot = publish_inventory(config, state, saved)
                        if new_snapshot is not saved:
                            saved = new_snapshot
                            attach_inventory_means(state, saved)
                            write_json(path, state)
                        if saved.get("error"):
                            saved.pop("error")
                            write_json(inventory, saved)
                    except Exception as exc:
                        logging.exception("Could not refresh Stage 2 inventory")
                        if saved.get("rows") and saved.get("error") != str(exc):
                            saved = dict(saved, error=str(exc))
                            write_json(inventory, saved)
            stop.wait(interval)
        return
    inventory = config["v2_comparison"].get("inventory_file")
    if inventory:
        if __package__:
            from .v2_trajectories import collect
        else:
            from v2_trajectories import collect
        complete = Path(inventory)
        complete.parent.mkdir(parents=True, exist_ok=True)
        inventory = Path(config["v2_comparison"].get("live_inventory_file", inventory))
        inventory.parent.mkdir(parents=True, exist_ok=True)
        last = inventory if inventory.is_file() else complete
        saved = json.loads(last.read_bytes()) if last.is_file() else {}
    while not stop.is_set():
        try:
            previous = json.loads(path.read_bytes()) if path.is_file() else {}
            current = refresh(config, previous)
            write_json(path, current)
            if inventory:
                saved = collect(config, current, inventory, saved, complete_path=complete if inventory != complete else None)
        except Exception:
            logging.exception("Could not refresh V2 training comparison")
        stop.wait(interval)
