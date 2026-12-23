"""Project Stage 2 pure-PPO history and intervening console rounds onto 8773."""
import inspect
import json
import math
from pathlib import Path
import re
import shlex
import subprocess
import time

if __package__:
    from .token_trajectories import rank_ssh
else:
    from token_trajectories import rank_ssh


def read_remote(directory, expected_inode=None, *, rolling_latest=False):
    """Runs with the standard library on the host containing all DDP ranks."""
    from pathlib import Path
    import json
    import re
    import subprocess

    run = Path(directory)
    inode = run.stat().st_ino
    if expected_inode is not None and inode != expected_inode:
        raise ValueError("Stage 2 training directory was replaced")
    history_file = run / "history.json"
    history = json.loads(history_file.read_bytes()) if history_file.is_file() else None
    active = set()
    devices = {}
    startup = None
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            args = (proc / "cmdline").read_bytes().split(b"\0")
            if b"sts2.v2.wmt_stage2" not in args:
                continue
            # Launch manifests can spell argparse options as --flag=value.
            options = (b"--out-dir=", b"--num-envs=", b"--horizon=", b"--w-max=")
            args = [part for arg in args for part in
                    (arg.split(b"=", 1) if arg.startswith(options) else [arg])]
            if b"--out-dir" not in args:
                continue
            raw_out = args[args.index(b"--out-dir") + 1].decode(errors="replace")
            out_path = Path(raw_out)
            if not out_path.is_absolute():
                out_path = (proc / "cwd").resolve() / out_path
            if out_path.resolve() != run.resolve():
                continue
            env = dict(item.split(b"=", 1) for item in (proc / "environ").read_bytes().split(b"\0") if b"=" in item)
            if b"RANK" in env:
                active.add(int(env[b"RANK"]))
                local = int(env.get(b"LOCAL_RANK", env[b"RANK"]))
                visible = env.get(b"CUDA_VISIBLE_DEVICES")
                devices[int(env[b"RANK"])] = visible.decode().split(",")[local].strip() if visible else str(local)
                if history is None:
                    startup = {key: int(args[args.index(flag) + 1]) for key, flag in (
                        ("num_envs", b"--num-envs"), ("horizon", b"--horizon"), ("w_max", b"--w-max"))}
                    startup["world_size"] = int(env[b"WORLD_SIZE"])
        except (OSError, IndexError, ValueError):
            continue
    log = (run / "train.log").read_text(errors="replace")
    if history is None:
        banner = re.search(r"From-Scratch \| world=(\d+) obs_v(\d+)", log)
        if startup is None and banner:
            launch_file = run / "launch.sh"
            launch_txt = launch_file.read_text(errors="replace") if launch_file.is_file() else ""
            m_ne = re.search(r"--num-envs[=\s]+(\d+)", launch_txt)
            m_hz = re.search(r"--horizon[=\s]+(\d+)", launch_txt)
            m_wm = re.search(r"--w-max[=\s]+(\d+)", launch_txt)
            if m_ne and m_hz:
                startup = {
                    "num_envs": int(m_ne[1]),
                    "horizon": int(m_hz[1]),
                    "w_max": int(m_wm[1]) if m_wm else 0,
                    "world_size": int(banner[1]),
                }
        if startup is None or not banner or startup["world_size"] != int(banner[1]):
            raise ValueError("Waiting for Stage 2 launch metadata or the first checkpoint")
        history = dict(world_size=startup.pop("world_size"), obs_version=int(banner[2]),
                       args=dict(startup, out_dir=str(run)), rounds=[], evals=[])
    # Joint learners keep the full journal in rounds.jsonl and write a
    # lightweight history index at the first scheduled evaluation.
    if "rounds" not in history and (run / "rounds.jsonl").is_file():
        history["rounds"] = []
    last = history["rounds"][-1]["round"] if history["rounds"] else 0
    console = {}
    log_evals = {}
    resumed_at = None
    pat_eval_ns = re.compile(
        r"\[EVAL R(\d+) NO-SEARCH\] A1=(\d+)/(\d+) \([^)]+\) A2=(\d+) A3=(\d+) HW=(\d+) "
        r"fl=([-+\d.]+) p50=([-+\d.]+) rew=([-+\d.]+)(?: \(([\d.]+)s\))?"
    )
    pat_eval_ema = re.compile(
        r"\[EVAL R(\d+) EMA\((\d+)\)\s*\] A1=(\d+)/(\d+) \([^)]+\) A2=(\d+) A3=(\d+) HW=(\d+) "
        r"fl=([-+\d.]+) p50=([-+\d.]+) rew=([-+\d.]+)"
    )
    for line in log.splitlines():
        resume = re.search(r"\bstart_round=(\d+)\b", line)
        if resume:
            resumed_at = int(resume[1])
            console = {n: text for n, text in console.items() if n < resumed_at}
            log_evals = {n: ev for n, ev in log_evals.items() if n < resumed_at}
        match = re.match(r"^\[R(\d+)\]", line)
        if match:
            console[int(match[1])] = line
            continue
        m_ns = pat_eval_ns.search(line)
        if m_ns:
            rn = int(m_ns[1])
            entry = log_evals.setdefault(rn, {"round": rn})
            ns_dict = {
                "games": int(m_ns[3]),
                "act1_clears": int(m_ns[2]),
                "act2_clears": int(m_ns[4]),
                "act3_clears": int(m_ns[5]),
                "heart_wins": int(m_ns[6]),
                "avg_floor": float(m_ns[7]),
                "floor_p50": float(m_ns[8]),
                "avg_reward": float(m_ns[9]),
            }
            if m_ns[10] is not None:
                ns_dict["wall_s"] = float(m_ns[10])
            entry["no_search"] = ns_dict
            continue
        m_em = pat_eval_ema.search(line)
        if m_em:
            rn = int(m_em[1])
            entry = log_evals.setdefault(rn, {"round": rn})
            entry["no_search_ema"] = {
                "ema_updates": int(m_em[2]),
                "games": int(m_em[4]),
                "act1_clears": int(m_em[3]),
                "act2_clears": int(m_em[5]),
                "act3_clears": int(m_em[6]),
                "heart_wins": int(m_em[7]),
                "avg_floor": float(m_em[8]),
                "floor_p50": float(m_em[9]),
                "avg_reward": float(m_em[10]),
            }
    if log_evals:
        existing_evals = {e["round"]: e for e in history.get("evals", ()) if isinstance(e, dict) and "round" in e}
        for rn, ev in sorted(log_evals.items()):
            cur = existing_evals.get(rn)
            if cur is None:
                existing_evals[rn] = ev
            else:
                if "no_search" not in cur and "no_search" in ev:
                    cur["no_search"] = ev["no_search"]
                if "no_search_ema" not in cur and "no_search_ema" in ev:
                    cur["no_search_ema"] = ev["no_search_ema"]
        history["evals"] = [existing_evals[k] for k in sorted(existing_evals)]
    tail = [line for n, line in console.items() if n > last]
    profiles = [line for n, line in console.items() if n <= last and "| prof:" in line]
    journal = {}
    hist_rounds = {r["round"] for r in history.get("rounds", ())}
    journal_file = run / "rounds.jsonl"
    if journal_file.is_file():
        with journal_file.open("rb") as stream:
            for record in stream:
                if not record.endswith(b"\n"):
                    break  # Writer is still appending the last record.
                row = json.loads(record)
                n = row["round"]
                if (n > last and (resumed_at is None or n < resumed_at or n in console)) or (
                    n <= last and n not in hist_rounds
                ):
                    journal[n] = row
    gpu = {}
    if devices:
        try:
            stats = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3, check=True)
            for line in stats.stdout.splitlines():
                index, uuid, util, used, total = map(str.strip, line.split(","))
                for rank, device in devices.items():
                    if device in (index, uuid):
                        gpu[str(rank)] = dict(gpu=index, util_pct=int(util), used_mib=int(used), total_mib=int(total))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    manifest = (run / "latest" if rolling_latest else run) / "latest_committed.json"
    if rolling_latest:
        # Compact joint snapshots have no in-flight games. Only count a published generation.
        try:
            saved = int(json.loads(manifest.read_bytes())["round"])
        except FileNotFoundError:
            saved = 0
    elif manifest.exists():
        saved = json.loads(manifest.read_bytes())["round"]
    else:
        ckpt_rounds = []
        for pat in ("ckpt_r*.pt", "stage2_r*.pt"):
            for cp in run.glob(pat):
                mc = re.search(r"_r(\d+)\.pt$", cp.name)
                if mc:
                    ckpt_rounds.append(int(mc[1]))
        saved = max(ckpt_rounds) if ckpt_rounds else 0
    iid_pred91 = {}
    iid_file = run / "eval_iid_pred91.jsonl"
    if iid_file.is_file():
        with iid_file.open("rb") as stream:
            for record in stream:
                if not record.endswith(b"\n"):
                    break
                try:
                    rec = json.loads(record)
                except ValueError:
                    continue
                if isinstance(rec, dict) and isinstance(rec.get("round"), int):
                    iid_pred91[rec["round"]] = rec
    if run.stat().st_ino != inode:
        raise ValueError("Stage 2 training directory changed during collection")
    return dict(history=history, tail=tail, profiles=profiles, journal=list(journal.values()),
                iid_pred91=list(iid_pred91.values()),
                devices=gpu, active=sorted(active), saved=saved)


_LEGACY_REWARD_PRESETS = {
    "legacy_annealed": (0.002, 0.10, 0.20, 0.30, 0.02, 0.0, 1.00),
    "static_heart25": (0.0001, 0.0045, 0.0100, 0.0150, 0.0010, 0.0020, 1.00),
    "ad_ladder_v1": (0.02, 0.25, 0.75, 1.50, 0.10, 0.50, 4.00),
}


def _legacy_dist_thresholds(point, args):
    """Reconstruct the legacy global `(hw_thr, mid_lo)` used when per-row calibration was absent."""
    preset = point.get("reward_preset") or args.get("reward_preset") or "legacy_annealed"
    params = _LEGACY_REWARD_PRESETS.get(str(preset))
    if params is None:
        return None, None
    fl, a1, a2, a3, key, a4, hb = params
    non_heart_cap = 57.0 * fl + a1 + a2 + a3 + 3.0 * key + a4
    tm = point.get("terminal_mix")
    if isinstance(tm, (int, float)) and not isinstance(tm, bool) and math.isfinite(tm):
        scale = max(0.0, min(1.0, 1.0 - float(tm)))
    else:
        scale = 1.0
    cap = non_heart_cap * scale
    return cap + 0.80 * hb, cap + 0.11 * hb


def console_round(line):
    summary = line.partition("| prof:")[0].partition("| mid(")[0]
    fields = dict(re.findall(r"([^\s=]+)=(\S+)", summary))
    point = {k: float(fields[key]) for key, k in (
        ("ep","ep_n"), ("fl","ep_fl"), ("rew","ep_reward_mean"), ("a1","ep_a1"),
        ("a2","ep_a2"), ("a3","ep_a3"), ("hw","ep_hw"), ("tr","ep_tr"), ("kl","approx_kl"),
        ("clp","clip_frac"), ("lr","lr"), ("shp","shaping_scale"),
        ("dm","dist_mean_mae"),
        ("ep_reward_sum","ep_reward_sum")) if key in fields}
    if "gn" in fields:
        m_gn = re.match(r"^[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", fields["gn"])
        if m_gn:
            point["grad_norm"] = float(m_gn.group(0))
        else:
            point["grad_norm"] = float(fields["gn"])
        if m_mmax := re.search(r"\bmmax=([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", fields["gn"]):
            point["max_muon_grad_norm_step"] = float(m_mmax.group(1))
    for key in ("col","upd"):
        if key in fields:
            point[key + "_s"] = float(fields[key].removesuffix("s"))
    if count := re.search(r"\((\d+)st\)", summary):
        point["n_steps"] = int(count[1])
    for key, names in (
        ("ev(u/c/e)", ("ev_u","ev_c","ev_e")),
        ("ev_s(u/c/e)", ("ev_sym_u","ev_sym_c","ev_sym_e")),
        ("hwm", ("hw_row_tgt_hw", "hw_row_pred_hw")),
        ("midm", ("hw_row_tgt_mid", "hw_row_pred_mid")),
        ("hwm_cal", ("dist_cal_hw_row_tgt_hw", "dist_cal_hw_row_pred_hw")),
        ("midm_cal", ("dist_cal_hw_row_tgt_mid", "dist_cal_hw_row_pred_mid")),
        ("cal_thr", ("dist_cal_hw_thr_mean", "dist_cal_mid_lo_mean")),
        ("ent(u/c)", ("ent_u","ent_c")),
        ("ascale", ("u_adv_scale","c_adv_scale")),
        ("astd", ("u_adv_std","c_adv_std")),
        ("shp_s", ("shaping_a1", "shaping_a2", "shaping_a3")),
    ):
        if key in fields:
            point.update(zip(names, map(float, fields[key].split("/")), strict=True))
    if "cal_sel" in fields and "/" in fields["cal_sel"]:
        sel_s, tot_s = fields["cal_sel"].split("/", 1)
        sel_n, tot_n = int(sel_s), int(tot_s)
        point["dist_cal_version"] = 2
        point["dist_cal_hw_row_cnt"] = sel_n
        point["dist_cal_rows"] = tot_n
        point["dist_cal_hw_row_frac"] = (sel_n / tot_n) if tot_n > 0 else 0.0
    if "hwm_cal" in fields or "midm_cal" in fields:
        point["dist_cal_version"] = 2
    if "| mid(" in line:
        mid_body = line.partition("| mid(")[2].partition(")")[0]
        if m_mhw := re.search(r"\bhw=(\d+)\b", mid_body):
            point["mid_ep_hw"] = int(m_mhw[1])
            if "ep_hw" in point:
                point["total_ep_hw"] = int(point["ep_hw"]) + int(m_mhw[1])
        if m_pool := re.search(r"\bpool=(\d+)/(\d+)/(\d+)\b", mid_body):
            point["pool_a2"] = int(m_pool[1])
            point["pool_a3"] = int(m_pool[2])
            point["pool_a4"] = int(m_pool[3])
    return point


def sampling_rows(point, previous, world, num_envs, fallback):
    """Prefer consecutive recorded counters. A single config can span a live resize."""
    n, total = point.get("round"), point.get("global_timesteps")
    if type(n) is int and type(total) is int and total > 0:
        if n == 1:
            return total
        if previous is not None and previous.get("round") == n - 1:
            last = previous.get("global_timesteps")
            if type(last) is int and 0 < last < total:
                return total - last
    horizon = point.get("rollout_horizon")
    if (type(horizon) in (int, float) and horizon > 0 and
            type(world) is int and world > 0 and type(num_envs) is int and num_envs > 0):
        return world * num_envs * int(horizon)
    return fallback


def project(ref, data):
    history = data["history"]
    args = history["args"]
    name = ref["run_id"]
    if Path(args["out_dir"]).name != ref.get("source_run_id", name) or args["w_max"] != 0:
        raise ValueError("Stage 2 history is not the configured pure PPO run")
    if "obs_version" in ref and history.get("obs_version") != ref["obs_version"]:
        raise ValueError("Stage 2 observation version differs from the configured run")
    world = history["world_size"]
    steps = world * args["num_envs"] * args["horizon"]
    samples = {r["round"]: dict(r) for r in history["rounds"]}
    journal = {r["round"]: r for r in data.get("journal", ())}
    for n, record in journal.items():
        samples.setdefault(n, dict(record))
    precise_rounds = set(samples)
    committed = history["rounds"][-1]["round"] if history["rounds"] else 0
    phases = {"col": {"enc":"c_enc_s", "pref":"c_pref_s", "u":"c_u_s", "c":"c_c_s", "e":"c_e_s", "step":"c_step_s"},
              "upd": {"flat":"flat_s", "u":"upper_s", "c":"combat_s", "e":"exit_s", "sync":"sync_s", "opt":"opt_s"}}
    for line in [*data.get("profiles", ()), *data["tail"]]:
        n = int(re.match(r"^\[R(\d+)\]", line)[1])
        try:
            point = console_round(line)
        except ValueError:
            if n in precise_rounds:
                continue  # A structured row already supplies the required metrics.
            raise
        for stage, body in re.findall(r"\b(col|upd)\(([^)]*)\)", line):
            for key, value in re.findall(r"(\w+)=([\d.]+)", body):
                if key in phases[stage]:
                    point[phases[stage][key]] = float(value)
        saved = samples.get(n)
        if saved is None:
            samples[n] = point
        elif (saved["ep_n"] == point.get("ep_n") and "col_s" in point and "upd_s" in point
              and abs(saved["col_s"]-point["col_s"]) < 0.051 and abs(saved["upd_s"]-point["upd_s"]) < 0.051):
            for key, value in point.items():
                saved.setdefault(key, value)
        elif n in journal and n > committed and {
                "ep_n", "ep_fl", "ep_a1", "ep_a2", "ep_a3", "ep_hw", "ep_tr", "col_s", "upd_s", "n_steps"} <= point.keys():
            # The new attempt printed a different round than the journal entry from before resume.
            samples[n] = point
            precise_rounds.discard(n)
    evals = {e["round"]: e for e in history["evals"] if "no_search" in e or "no_search_ema" in e}
    iid_by_round = {}
    for rec in data.get("iid_pred91") or ():
        if isinstance(rec, dict) and isinstance(rec.get("round"), int):
            iid_by_round[rec["round"]] = rec
    rows = []
    completed = heart_wins = truncated = opt_updates_total = 0
    first_round = None
    prev_g_steps = None
    last_row_steps = steps
    for n, point in sorted(samples.items()):
        if first_round is None:
            first_round = n
        elif n != first_round + len(rows):
            raise ValueError(f"Missing Stage 2 round before {n}")
        games, wins = int(point["ep_n"]), int(point["ep_hw"])
        completed += games
        heart_wins += wins
        truncated += int(point["ep_tr"])
        opt_updates_total += int(point["n_steps"])
        duration = point["col_s"] + point["upd_s"]
        raw_gs = point.get("global_timesteps")
        row_steps = sampling_rows(point, samples.get(n - 1), world, args["num_envs"], last_row_steps)
        if raw_gs is not None:
            g_steps = int(raw_gs)
        elif prev_g_steps is not None:
            g_steps = prev_g_steps + row_steps
        else:
            g_steps = n * row_steps
        prev_g_steps = g_steps
        last_row_steps = row_steps
        row = dict(rollout_round=n, global_timesteps=g_steps, ascension=ref["ascension"],
                   training_source=name, training_win_scope="v2_heart_completed", training_games=games,
                   training_wins=wins, training_win_rate=wins / games if games else None,
                   iteration_wall_sec=duration, rollout_sec=point["col_s"], optimizer_steps=int(point["n_steps"]))
        row.update({"game/floor_mean": point["ep_fl"], "v2/stage2": 1, "v2/truncated": int(point["ep_tr"]),
                    "v2/sampling_rows": row_steps, "v2/stage2_sps": row_steps / duration if duration else None,
                    "v2/heart_win_rate": row["training_win_rate"], "v2/completed_total": completed,
                    "v2/heart_wins_total": heart_wins, "v2/truncated_total": truncated,
                    "v2/optimizer_updates_total": opt_updates_total,
                    "v2/stage2_collect_sps": row_steps / point["col_s"] if point["col_s"] else None})
        if "ep_reward_sum" in point and games:
            row["v2/mean_return"] = point["ep_reward_sum"] / games
        elif "ep_reward_mean" in point and games:
            row["v2/mean_return"] = point["ep_reward_mean"]
        for source, metric in (("ep_steps_sum","mean_episode_steps"), ("ep_keys_sum","mean_keys")):
            if source in point and games:
                row["v2/" + metric] = point[source] / games
        if "n_upper_rows" in point and "n_combat_rows" in point:
            row["v2/upper_actions"] = point["n_upper_rows"]
            row["v2/combat_actions"] = point["n_combat_rows"]
            row["v2/game_actions"] = point["n_upper_rows"] + point["n_combat_rows"]
        if "n_exit_rows" in point:
            row["v2/exit_anchors"] = point["n_exit_rows"]
        for kind, action in (("gold","taken"), ("potion","taken"), ("relic","taken"), ("card","skipped"),
                             ("boss_relic","skipped"), ("camp_fullhp","smith"), ("camp_both","smith")):
            opp, count = point.get("beh_" + kind + "_opp"), point.get("beh_" + kind + "_" + action)
            if opp is not None and count is not None:
                row[f"v2/{kind}_opportunities"] = opp
                row[f"v2/{kind}_{action}"] = count
                row[f"v2/{kind}_{action}_rate"] = count / opp if opp else None
        if "beh_camp_recall_chosen" in point:
            row["v2/camp_recall_chosen"] = point["beh_camp_recall_chosen"]
        for kind in ("alloc","res"):
            for rank, mib in enumerate(point.get(f"cuda_peak_{kind}_mb_ranks") or ()):
                row[f"v2/stage2_rank{rank}_{kind}_mib"] = mib
        if point.get("cuda_peak_alloc_mb_max") is not None:
            row["v2/peak_vram_gb"] = point["cuda_peak_alloc_mb_max"] * 2**20 / 1e9
        for act in (1, 2, 3):
            count = int(point[f"ep_a{act}"])
            row[f"v2/act{act}_clears"] = count
            row[f"game/act_{act}_won_mean"] = row[f"v2/act{act}_clear_rate"] = count / games if games else None
        has_dist_cal = (
            (point.get("dist_cal_version") is not None and int(point["dist_cal_version"]) >= 2)
            or "dist_cal_hw_row_frac" in point
            or "dist_cal_hw_row_tgt_hw" in point
        )
        for key in ("col_s", "upd_s", "sync_s", "c_enc_s", "c_gpu_s", "c_step_s",
                    "flat_s", "upper_s", "combat_s", "exit_s", "opt_s", "ev_u", "ev_c", "ev_e",
                    "ev_sym_u", "ev_sym_c", "ev_sym_e", "u_adv_scale", "c_adv_scale", "u_adv_std", "c_adv_std",
                    "dist_mean_mae",
                    "mid_ep_hw", "total_ep_hw", "mid_row_frac", "pool_a2", "pool_a3", "pool_a4",
                    "max_grad_norm_step", "max_adam_grad_norm_step", "max_muon_grad_norm_step",
                    "adam_grad_norm", "muon_grad_norm", "grad_clip_frac",
                    "kl_u", "kl_c", "clip_u", "clip_c",
                    "pred91_loss", "pred91_cf_loss",
                    "max_u_adv_norm", "max_c_adv_norm",
                    "ent_u", "ent_c", "ent_coef", "grad_norm", "lr", "approx_kl", "clip_frac",
                    "u_pg", "c_pg", "u_vf", "c_vf", "e_vf", "val_mae", "val_bias", "shaping_scale",
                    "shaping_a1", "shaping_a2", "shaping_a3", "shaping_fl", "shaping_key",
                    "c_pref_s", "c_u_s", "c_c_s", "c_e_s", "eta", "nodes", "pct_zero", "w_qft", "s_adv", "c_dist"):
            if key in point:
                row["v2/stage2_" + key] = point[key]
        # Pred91 journals store percentages (0..100). Percentage charts expect ratios.
        for key in ("pred91_blk_acc", "pred91_hp_acc", "pred91_cf_blk_acc", "pred91_cf_thp_acc",
                    "pred91_cf_ep0_blk_acc", "pred91_cf_ep0_thp_acc"):
            if point.get(key) is not None:
                row["v2/stage2_" + key] = point[key] / 100.0
        if has_dist_cal:
            for key in ("dist_cal_version", "dist_cal_rows", "dist_cal_hw_row_cnt", "dist_cal_hw_row_frac",
                        "dist_cal_tgt_hw_mass", "dist_cal_pred_hw_mass", "dist_cal_tgt_mid_mass", "dist_cal_pred_mid_mass",
                        "dist_cal_hw_row_tgt_hw", "dist_cal_hw_row_pred_hw",
                        "dist_cal_hw_row_tgt_mid", "dist_cal_hw_row_pred_mid",
                        "dist_cal_hw_thr_mean", "dist_cal_mid_lo_mean",
                        "dist_cal_hw_thr_a1", "dist_cal_hw_thr_a2", "dist_cal_hw_thr_a3", "dist_cal_hw_thr_a4"):
                if key in point and point[key] is not None:
                    row["v2/stage2_" + key] = point[key]
        else:
            has_legacy_dist = any(
                k in point for k in ("hw_row_frac", "hw_row_tgt_hw", "hw_row_pred_hw", "hw_row_tgt_mid", "hw_row_pred_mid")
            )
            for key in ("tgt_hw_mass", "pred_hw_mass", "tgt_mid_mass", "pred_mid_mass",
                        "hw_row_frac", "hw_row_tgt_hw", "hw_row_pred_hw", "hw_row_tgt_mid", "hw_row_pred_mid"):
                if key in point:
                    row["v2/stage2_" + key] = point[key]
            if has_legacy_dist:
                denom_rows = int(point["dist_rows"]) if "dist_rows" in point else int(row_steps)
                row["v2/stage2_dist_rows"] = denom_rows
                if "hw_row_cnt" in point and point["hw_row_cnt"] is not None:
                    row["v2/stage2_hw_row_cnt"] = int(round(float(point["hw_row_cnt"])))
                elif "hw_row_frac" in point and point["hw_row_frac"] is not None:
                    row["v2/stage2_hw_row_cnt"] = int(round(float(point["hw_row_frac"]) * denom_rows))
                l_hw_thr, l_mid_lo = _legacy_dist_thresholds(point, args)
                if l_hw_thr is not None and l_mid_lo is not None:
                    row["v2/stage2_legacy_hw_thr"] = l_hw_thr
                    row["v2/stage2_legacy_mid_lo"] = l_mid_lo
        if "muon_lr" in point and point["muon_lr"] is not None:
            raw_muon_lr = point["muon_lr"]
            if (isinstance(raw_muon_lr, (int, float)) and not isinstance(raw_muon_lr, bool)
                    and math.isfinite(raw_muon_lr) and raw_muon_lr > 0):
                row["v2/stage2_muon_lr"] = float(raw_muon_lr)
        elif (n in precise_rounds and not args.get("no_muon", True)
                and args.get("lr_teacher") and args.get("muon_lr") is not None and "lr" in point):
            row["v2/stage2_muon_lr"] = point["lr"] * args["muon_lr"] / args["lr_teacher"]
        if n in evals:
            for ema_key in ("a2_ema", "a3_ema", "hw_ema"):
                if evals[n].get(ema_key) is not None:
                    row["v2/eval_" + ema_key] = evals[n][ema_key]
            ev = evals[n].get("no_search")
            if isinstance(ev, dict) and ev.get("games"):
                total = ev["games"]
                row["v2/eval_games"] = total
                for key in ("act1_clears", "act2_clears", "act3_clears", "heart_wins"):
                    row["v2/eval_" + key] = ev[key]
                    row["v2/eval_" + key + "_rate"] = ev[key] / total if total else None
                row["v2/eval_floor"] = ev["avg_floor"]
                row["v2/eval_return"] = ev["avg_reward"]
                for key in ("floor_p50", "wall_s", "avg_nodes", "avg_worlds", "pct_zero", "flip_pct"):
                    if key in ev:
                        row["v2/eval_" + key] = ev[key]
            ev_ema = evals[n].get("no_search_ema")
            if isinstance(ev_ema, dict) and ev_ema.get("games"):
                total_e = ev_ema["games"]
                row["v2/eval_ema_games"] = total_e
                for key in ("act1_clears", "act2_clears", "act3_clears", "heart_wins"):
                    if key in ev_ema:
                        row["v2/eval_ema_" + key] = ev_ema[key]
                        row["v2/eval_ema_" + key + "_rate"] = ev_ema[key] / total_e if total_e else None
                if "avg_floor" in ev_ema:
                    row["v2/eval_ema_floor"] = ev_ema["avg_floor"]
                if "floor_p50" in ev_ema:
                    row["v2/eval_ema_floor_p50"] = ev_ema["floor_p50"]
                if "avg_reward" in ev_ema:
                    row["v2/eval_ema_return"] = ev_ema["avg_reward"]
            if evals[n].get("shaping_scale") is not None:
                row["v2/eval_shaping_scale"] = evals[n]["shaping_scale"]
        iid = iid_by_round.get(n)
        if isinstance(iid, dict):
            iid_steps = iid.get("global_timesteps")
            iid_games = iid.get("games")
            if (isinstance(iid_steps, int) and not isinstance(iid_steps, bool)
                    and iid_steps == row["global_timesteps"]
                    and isinstance(iid_games, int) and not isinstance(iid_games, bool) and iid_games >= 1):
                def _ok_metric(m):
                    if not isinstance(m, dict):
                        return False
                    cnt, hits, mae = m.get("n"), m.get("hits"), m.get("mae")
                    return (type(cnt) is int and cnt >= 1 and type(hits) is int and 0 <= hits <= cnt
                            and type(mae) in (int, float) and math.isfinite(mae) and 0 <= mae < 100000)

                wrote_any = False
                for wt in ("raw", "ema"):
                    sec = iid.get(wt)
                    if not isinstance(sec, dict):
                        continue
                    for arm_key, pref in (("executed", ""), ("counterfactual", "cf_")):
                        arm = sec.get(arm_key)
                        if not isinstance(arm, dict):
                            continue
                        bm = arm.get("p_block")
                        if _ok_metric(bm):
                            if f"v2/rollout_block_{pref}n" not in row or row[f"v2/rollout_block_{pref}n"] == bm["n"]:
                                row[f"v2/rollout_block_{pref}n"] = bm["n"]
                                row[f"v2/rollout_block_{pref}{wt}_hits"] = bm["hits"]
                                row[f"v2/rollout_block_{pref}{wt}_acc"] = bm["hits"] / bm["n"]
                                row[f"v2/rollout_block_{pref}{wt}_mae"] = float(bm["mae"])
                                wrote_any = True
                        for tgt_key, short in (("p_hp", "php"), ("target_hp", "thp")):
                            if arm_key == "counterfactual" and tgt_key == "p_hp":
                                continue
                            tm = arm.get(tgt_key)
                            if _ok_metric(tm):
                                if f"v2/rollout_pred91_{pref}{short}_n" not in row or row[f"v2/rollout_pred91_{pref}{short}_n"] == tm["n"]:
                                    row[f"v2/rollout_pred91_{pref}{short}_n"] = tm["n"]
                                    row[f"v2/rollout_pred91_{pref}{wt}_{short}_acc"] = tm["hits"] / tm["n"]
                                    wrote_any = True
                if wrote_any:
                    row["v2/rollout_block_games"] = iid_games
        rows.append(row)
    branch_r = (first_round - 1) if (first_round is not None and first_round > 1) else 0
    first_row_steps = rows[0]["v2/sampling_rows"] if rows else steps
    branch_s = max(0, rows[0]["global_timesteps"] - first_row_steps) if (rows and branch_r > 0) else 0
    last_r = rows[-1]["rollout_round"] if rows else 0
    current_steps = rows[-1]["v2/sampling_rows"] if rows else steps
    return dict(run_id=name, label=ref["label"], monitor_kind="v2", iteration_steps=current_steps,
                rollout_mode="fixed_steps", ascension=ref["ascension"], updated_at=time.time(), poll_error=None,
                branch_round=branch_r, branch_step=branch_s, rows=rows,
                training_curve_scopes={"v2_heart_completed": "本轮全部结束局 · 击败心脏"},
                ranks=[dict(rank=i, alive=i in data["active"], saved_round=data["saved"], reported_round=last_r,
                            device=data.get("devices", {}).get(str(i)))
                       for i in range(world)])


def refresh_stage2(config, ref):
    directory = str(ref["root"]).rstrip("/") + "/" + ref.get("source_run_id", ref["run_id"])
    script = (f"{shlex.quote(ref['python'])} - <<'PY_STAGE2'\n{inspect.getsource(read_remote)}\n"
              f"import json\nprint(json.dumps(read_remote({directory!r}, {ref.get('source_inode')!r})))\nPY_STAGE2\n")
    result = subprocess.run([*rank_ssh(config | ref["ssh"], 0), "bash -se"], input=script.encode(),
                            capture_output=True, timeout=30)
    if result.returncode:
        raise OSError(result.stderr.decode("utf8", "replace")[-300:])
    return project(ref, json.loads(result.stdout))
