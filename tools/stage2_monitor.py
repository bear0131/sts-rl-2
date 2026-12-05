"""Project Stage 2 pure-PPO history and intervening console rounds onto 8773."""
import inspect
import json
from pathlib import Path
import re
import shlex
import subprocess
import time

if __package__:
    from .token_trajectories import rank_ssh
else:
    from token_trajectories import rank_ssh


def read_remote(directory):
    """Runs with the standard library on the host containing all DDP ranks."""
    from pathlib import Path
    import json
    import re

    run = Path(directory)
    history = json.loads((run / "history.json").read_bytes())
    last = history["rounds"][-1]["round"] if history["rounds"] else 0
    active = set()
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if b"sts2.v2.wmt_stage2" not in args or b"--out-dir" not in args:
                continue
            if args[args.index(b"--out-dir") + 1] != str(run).encode():
                continue
            for entry in (proc / "environ").read_bytes().split(b"\0"):
                if entry.startswith(b"RANK="):
                    active.add(int(entry[5:]))
        except (OSError, IndexError, ValueError):
            continue
    log = (run / "train.log").read_text(errors="replace")
    tail = [line for line in log.splitlines() if (m := re.match(r"^\[R(\d+)\]", line)) and int(m[1]) > last]
    manifest = run / "latest_committed.json"
    saved = json.loads(manifest.read_bytes())["round"] if manifest.exists() else 0
    return dict(history=history, tail=tail, active=sorted(active), saved=saved)


ROUND = re.compile(
    r"^\[R(?P<round>\d+)\] col=(?P<col_s>[\d.]+)s upd=(?P<upd_s>[\d.]+)s \((?P<n_steps>\d+)st\)"
    r" \| ep=(?P<ep_n>\d+) fl=(?P<ep_fl>[\d.]+) a1=(?P<ep_a1>\d+) a2=(?P<ep_a2>\d+)"
    r" a3=(?P<ep_a3>\d+) hw=(?P<ep_hw>\d+) tr=(?P<ep_tr>\d+)"
    r" \| ev\(u/c/e\)=(?P<ev_u>\S+)/(?P<ev_c>\S+)/(?P<ev_e>\S+)"
    r" ent\(u/c\)=(?P<ent_u>\S+)/(?P<ent_c>\S+) kl=(?P<approx_kl>\S+) clp=(?P<clip_frac>\S+)"
    r" gn=(?P<grad_norm>\S+) lr=(?P<lr>\S+)"
    r"(?: ep_reward_sum=(?P<ep_reward_sum>\S+))?"
)


def project(ref, data):
    history = data["history"]
    args = history["args"]
    name = ref["run_id"]
    if Path(args["out_dir"]).name != name or args["w_max"] != 0:
        raise ValueError("Stage 2 history is not the configured pure PPO run")
    world = history["world_size"]
    steps = world * args["num_envs"] * args["horizon"]
    samples = {r["round"]: r for r in history["rounds"]}
    for line in data["tail"]:
        match = ROUND.match(line)
        if not match:
            raise ValueError(f"Unrecognised Stage 2 training line: {line[:100]}")
        point = {k: float(v) for k, v in match.groupdict().items() if v is not None}
        sync = re.search(r"\bupd\([^)]*\bsync=([\d.]+)", line)
        if sync:
            point["sync_s"] = float(sync[1])
        samples[int(point["round"])] = point
    evals = {e["round"]: e["no_search"] for e in history["evals"] if "no_search" in e}
    rows = []
    for n, point in sorted(samples.items()):
        if n != len(rows) + 1:
            raise ValueError(f"Missing Stage 2 round before {n}")
        games, wins = int(point["ep_n"]), int(point["ep_hw"])
        duration = point["col_s"] + point["upd_s"]
        row = dict(rollout_round=n, global_timesteps=n * steps, ascension=ref["ascension"],
                   training_source=name, training_win_scope="v2_heart_completed", training_games=games,
                   training_wins=wins, training_win_rate=wins / games if games else None,
                   iteration_wall_sec=duration, rollout_sec=point["col_s"], optimizer_steps=int(point["n_steps"]))
        row.update({"game/floor_mean": point["ep_fl"], "v2/stage2": 1, "v2/truncated": int(point["ep_tr"]),
                    "v2/sampling_rows": steps, "v2/stage2_sps": steps / duration if duration else None,
                    "v2/heart_win_rate": row["training_win_rate"]})
        if "ep_reward_sum" in point and games:
            row["v2/mean_return"] = point["ep_reward_sum"] / games
        for act in (1, 2, 3):
            count = int(point[f"ep_a{act}"])
            row[f"v2/act{act}_clears"] = count
            row[f"game/act_{act}_won_mean"] = row[f"v2/act{act}_clear_rate"] = count / games if games else None
        for key in ("col_s", "upd_s", "sync_s", "c_enc_s", "c_gpu_s", "c_step_s",
                    "flat_s", "upper_s", "combat_s", "exit_s", "opt_s", "ev_u", "ev_c", "ev_e",
                    "ent_u", "ent_c", "ent_coef", "grad_norm", "lr", "approx_kl", "clip_frac",
                    "u_pg", "c_pg", "u_vf", "c_vf", "e_vf", "val_mae", "val_bias"):
            if key in point:
                row["v2/stage2_" + key] = point[key]
        if n in evals:
            ev = evals[n]
            total = ev["games"]
            row["v2/eval_games"] = total
            for key in ("act1_clears", "act2_clears", "act3_clears", "heart_wins"):
                row["v2/eval_" + key] = ev[key]
                row["v2/eval_" + key + "_rate"] = ev[key] / total if total else None
            row["v2/eval_floor"] = ev["avg_floor"]
            row["v2/eval_return"] = ev["avg_reward"]
            for key in ("floor_p50", "wall_s"):
                if key in ev:
                    row["v2/eval_" + key] = ev[key]
        rows.append(row)
    return dict(run_id=name, label=ref["label"], monitor_kind="v2", iteration_steps=steps,
                rollout_mode="fixed_steps", ascension=ref["ascension"], updated_at=time.time(), poll_error=None,
                branch_round=0, branch_step=0, rows=rows,
                training_curve_scopes={"v2_heart_completed": "本轮全部结束局 · 击败心脏"},
                ranks=[dict(rank=i, alive=i in data["active"], saved_round=data["saved"], reported_round=len(rows))
                       for i in range(world)])


def refresh_stage2(config, ref):
    directory = str(ref["root"]).rstrip("/") + "/" + ref["run_id"]
    script = (f"{shlex.quote(ref['python'])} - <<'PY_STAGE2'\n{inspect.getsource(read_remote)}\n"
              f"import json\nprint(json.dumps(read_remote({directory!r})))\nPY_STAGE2\n")
    result = subprocess.run([*rank_ssh(config | ref["ssh"], 0), "bash -se"], input=script.encode(),
                            capture_output=True, timeout=30)
    if result.returncode:
        raise OSError(result.stderr.decode("utf8", "replace")[-300:])
    return project(ref, json.loads(result.stdout))
