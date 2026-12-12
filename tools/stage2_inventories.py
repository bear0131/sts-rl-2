"""Recover Stage 2 deck/relic snapshots from one committed DDP checkpoint."""
import gzip
import inspect
import json
from pathlib import Path
import shlex
import subprocess
import time

if __package__:
    from .token_trajectories import rank_ssh, write_json
    from .v2_trajectories import catalog
else:
    from token_trajectories import rank_ssh, write_json
    from v2_trajectories import catalog


def collect_checkpoint_inventory_rows(env, round_notable=None, *, max_notable=64):
    """Collect bounded per-rank live + latest-completed + capped notable inventory rows for checkpointing."""
    base_rows = list(env.inventory_rows())
    extra_notable = list(round_notable or [])
    if extra_notable and max_notable > 0:
        extra_notable.sort(
            key=lambda r: (
                r.get("result") != "won",
                -(int(r.get("floor") or 0)),
                -(float(r.get("finished_at") or 0.0)),
                int(r.get("slot") or 0),
            )
        )
        extra_notable = extra_notable[:max_notable]
    elif max_notable <= 0:
        extra_notable = []
    has_slot_info = hasattr(env, "slot_info")
    unique = {}
    for row in base_rows + extra_notable:
        item = dict(row)
        item.pop("action_history", None)
        is_term = bool(item.get("terminal"))
        slot = int(item["slot"])
        if not is_term and "keys" not in item and has_slot_info:
            info = env.slot_info(slot)
            item["keys"] = int(info.get("red_key", 0)) + int(info.get("green_key", 0)) + int(info.get("blue_key", 0))
        key = (is_term, slot, str(item["seed"]), item.get("finished_at") if is_term else None)
        unique[key] = item
    return list(unique.values())


def read_checkpoint_inventories(directory, number, world, expected_inode=None):
    from pathlib import Path
    import torch
    import sts_v2_native as C

    torch.set_num_threads(1)
    run = Path(directory)
    inode = run.stat().st_ino
    if expected_inode is not None and inode != expected_inode:
        raise ValueError("Stage 2 inventory directory was replaced")
    rows, stamps = [], []
    for rank in range(world):
        path = run / f"rank{rank}" / f"stage2_r{number:03d}.pt"
        stamps.append(path.stat().st_mtime)
        ck = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
        if (ck["round"], ck["world_size"], ck["obs_version"]) != (number, world, C.OBS_VERSION):
            raise ValueError("Checkpoint identity or simulator version mismatch")
        replay = ck["env_replay"]
        values = ck.get("inventory_rows")
        if values is None:
            cfg = C.RewardConfig()
            cfg.enable_act4 = cfg.force_last_chance_keys = cfg.heavenly_punishment = True
            env = C.VecStsEnv(replay["num_envs"], ascension=replay["ascension"], base_seed=1,
                              num_threads=1, reward_config=cfg, character=replay["character"])
            env.enable_inventory()
            slot_replay = {k: v for k, v in replay.items() if not k.startswith("pool_")}
            env.load_replay_state(slot_replay)
            values = env.inventory_rows()
            for row in values:
                if not row["terminal"]:
                    info = env.slot_info(row["slot"])
                    row["keys"] = sum(info[k] for k in ("red_key", "green_key", "blue_key"))
            del env
        live = [row for row in values if not row["terminal"]]
        if sorted(r["slot"] for r in live) != list(range(replay["num_envs"])):
            raise ValueError("Incomplete live inventory slots")
        fork_steps = replay.get("fork_steps")
        for r in live:
            slot = r["slot"]
            if "episode_rewards" in replay:
                r["current_return"] = float(replay["episode_rewards"][slot])
            fork_off = int(fork_steps[slot]) if (fork_steps is not None and int(fork_steps[slot]) >= 0) else 0
            expected_actions = int(replay["action_offsets"][slot + 1] - replay["action_offsets"][slot]) - fork_off
            if int(r["seed"]) != int(replay["episode_seeds"][slot]) or r["actions"] != expected_actions:
                raise ValueError("Inventory seed or action count differs from the replay")
        for r in values:
            if not isinstance(r["deck"], list) or not isinstance(r["relics"], list):
                raise ValueError("Invalid deck or relic list")
            r.pop("action_history", None)
            rows.append(dict(r, rank=rank))
        del ck, replay
    if run.stat().st_ino != inode:
        raise ValueError("Stage 2 inventory directory changed during collection")
    return dict(rows=rows, captured_at=max(stamps), round=number)


def inventory_means(rows):
    live = [row for row in rows if not row["terminal"]]
    if not live:
        return {}
    metrics = {k: sum(r[k] for r in live) / len(live)
               for k in ("floor", "hp", "max_hp", "gold", "actions", "current_return", "keys")
               if all(r.get(k) is not None for r in live)}
    metrics.update(deck=sum(len(r["deck"]) for r in live) / len(live),
                   upgraded=sum(card[1] > 0 for r in live for card in r["deck"]) / len(live),
                   relics=sum(len(r["relics"]) for r in live) / len(live), slots=len(live))
    return metrics


def attach_inventory_means(state, snapshot):
    if snapshot.get("run_id") != state["run_id"]:
        return
    for key, values in snapshot.get("checkpoints", {}).items():
        n = int(key)
        if 0 < n <= len(state["rows"]) and state["rows"][n-1]["rollout_round"] == n:
            state["rows"][n-1].update({"v2/inventory_" + k: v for k, v in values.items()})


def publish_inventory(config, state, previous):
    ref = config["v2_comparison"]
    ranks = state["ranks"]
    n = min((r["saved_round"] for r in ranks), default=0)
    if not n or (previous.get("run_id") == state["run_id"] and previous.get("rollout_round") == n
                 and str(n) in previous.get("checkpoints", {})):
        return previous
    if n > len(state["rows"]):
        return previous
    run = ref["root"].rstrip("/") + "/" + ref.get("source_run_id", ref["run_id"])
    native = shlex.quote(ref["native_dir"])
    preload = f"export LD_PRELOAD={shlex.quote(ref['native_preload'])}\n" if ref.get("native_preload") else ""
    script = (preload + f"export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
              f"export PYTHONPATH={native}\n"
              f"nice -n 15 {shlex.quote(ref['python'])} - <<'PY_INV'\n{inspect.getsource(read_checkpoint_inventories)}\n"
              f"import gzip, json, sys\ndata=read_checkpoint_inventories({run!r}, {n}, {len(ranks)}, {ref.get('source_inode')!r})\n"
              "sys.stdout.buffer.write(gzip.compress(json.dumps(data,separators=(',',':')).encode(),compresslevel=1))\nPY_INV\n")
    proc = subprocess.run([*rank_ssh(config | ref["ssh"], 0), "bash -se"], input=script.encode(),
                          capture_output=True, timeout=90)
    if proc.returncode:
        raise OSError(proc.stderr.decode("utf8", "replace")[-600:])
    data = json.loads(gzip.decompress(proc.stdout))
    rows = data["rows"]
    result = dict(schema_version=2, kind="v2_training_inventories", run_id=state["run_id"],
                  label=f"A{state['ascension']} · {state['label']}", rollout_round=n,
                  global_step=state["rows"][n-1]["global_timesteps"], captured_at=data["captured_at"],
                  updated_at=time.time(), present_ranks=list(range(len(ranks))), total_ranks=len(ranks),
                  complete=True, last_complete_round=n, rows=rows,
                  terminal_count=sum(r["terminal"] for r in rows), checkpoint_snapshot=True,
                  catalog=catalog(config["trajectories"], rows, previous.get("catalog", {})))
    checkpoints = previous.get("checkpoints", {}) if previous.get("run_id") == state["run_id"] else {}
    result["checkpoints"] = {**checkpoints, str(n): inventory_means(rows)}
    write_json(Path(ref["inventory_file"]), result)
    return result
