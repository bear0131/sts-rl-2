"""Warm-start environment slot expansion for Stage 2 DDP checkpoints.

When expanding ``num_envs`` from ``old_n`` to ``new_n > old_n`` at a fork
checkpoint (USER-9c6cda27), cold-initializing the ``new_n - old_n`` added slots
at Act 1 Floor 1 creates two biases on early updates:
  1. Mid-start / act / floor / combat-vs-upper distributions shift sharply
     (e.g. ``mid_row_frac`` drops from 35% to 17.7% at 2x).
  2. All added slots march in phase lock-step from Floor 1 into Act 2, causing
     temporary rollout graph capacity spikes (``cap_over``).

This module preserves all ``old_n`` in-flight games and the saved
``mid_start_pool`` bit-for-bit, runs the ``new_n - old_n`` newly added slots
under the frozen fork policy with strictly disjoint seed streams and identical
game/mid-start rules (no PPO updates), staggers per-slot snapshots across a
uniform phase window after Markov burn-in, merges them into a valid ``new_n``
``env_replay`` dict, and audits old-vs-new state distributions before saving.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Any

import numpy as np

SLOT_KEYS: tuple[str, ...] = (
    "episode_seeds",
    "next_seeds",
    "heavenly_punishment_start_actions",
    "episode_rewards",
    "fork_steps",
    "fork_redet_nonces",
    "fork_redet_versions",
    "fork_prefix_hp_starts",
    "start_acts",
)

POOL_KEYS: tuple[str, ...] = (
    "mid_start_enabled",
    "mid_start_max_per_bucket",
    "mid_start_max_uses",
    "mid_start_min_bucket",
    "mid_start_rng_state",
    "mid_start_weights",
    "pool_action_history",
    "pool_action_offsets",
    "pool_acts",
    "pool_hp_starts",
    "pool_seeds",
    "pool_uses_left",
)


def _split_mid_mask(replay: dict[str, Any], n: int) -> tuple[list[int], list[int]]:
    if "mid_start_mask" not in replay:
        return list(range(n)), []
    mask = np.asarray(replay["mid_start_mask"], dtype=np.uint8) != 0
    if mask.size != n:
        raise ValueError(f"mid_start_mask size {mask.size} != num_envs {n}")
    return np.nonzero(~mask)[0].tolist(), np.nonzero(mask)[0].tolist()


def build_burnin_init_replay(
    loaded_env_replay: dict[str, Any],
    target_fresh: dict[str, Any],
    burn_fresh: dict[str, Any],
    *,
    burn_mid_rng_seed: int,
) -> tuple[dict[str, Any], int, int]:
    """Construct the initial ``env_replay`` for the standalone ``n_add`` burn-in env.

    Uses the exact disjoint seed slice ``[old_n:new_n]`` from ``target_fresh``,
    the exact count of newly added full/mid slots, and a read-only copy of the
    fork's ``mid_start_pool`` with a decorrelated RNG seed.
    """
    old_n = int(loaded_env_replay["num_envs"])
    new_n = int(target_fresh["num_envs"])
    n_add = int(burn_fresh["num_envs"])
    if new_n <= old_n or n_add != new_n - old_n:
        raise ValueError(f"Invalid expansion sizes: old_n={old_n}, new_n={new_n}, n_add={n_add}")

    old_full, old_mid = _split_mid_mask(loaded_env_replay, old_n)
    new_full, new_mid = _split_mid_mask(target_fresh, new_n)
    add_full = len(new_full) - len(old_full)
    add_mid = len(new_mid) - len(old_mid)
    if add_full < 0 or add_mid < 0 or (add_full + add_mid) != n_add:
        raise ValueError(
            f"Incompatible full/mid partition: old=({len(old_full)},{len(old_mid)}), "
            f"new=({len(new_full)},{len(new_mid)})"
        )

    old_next = np.asarray(loaded_env_replay["next_seeds"], dtype=np.uint64)
    fresh_ep = np.asarray(target_fresh["episode_seeds"], dtype=np.uint64)[old_n:new_n].copy()
    fresh_nx = np.asarray(target_fresh["next_seeds"], dtype=np.uint64)[old_n:new_n].copy()
    min_fresh = int(min(int(fresh_ep.min()), int(fresh_nx.min())))
    max_old_next = int(old_next.max())
    if max_old_next >= min_fresh:
        raise ValueError(
            f"Fresh seed range starting at {min_fresh} overlaps saved max next_seed {max_old_next}"
        )

    init = dict(burn_fresh)
    if "run_rules_version" in burn_fresh:
        init["run_rules_version"] = loaded_env_replay.get("run_rules_version", burn_fresh["run_rules_version"])
    init["episode_seeds"] = fresh_ep
    init["next_seeds"] = fresh_nx
    # Burn-in slots [0..add_full-1] are natural full-run slots; [add_full..n_add-1] are mid-start slots.
    burn_mask = np.zeros(n_add, dtype=np.uint8)
    if add_mid > 0:
        burn_mask[add_full:] = 1
    init["mid_start_mask"] = burn_mask

    # Copy fork's mid-start pool so burn-in mid slots immediately sample from the exact stationary pool.
    for pk in POOL_KEYS:
        if pk in loaded_env_replay:
            val = loaded_env_replay[pk]
            init[pk] = val.copy() if isinstance(val, np.ndarray) else val
    if "mid_start_rng_state" in init:
        init["mid_start_rng_state"] = int(burn_mid_rng_seed) & ((1 << 64) - 1)
    return init, add_full, add_mid


def merge_warm_env_replay(
    loaded_env_replay: dict[str, Any],
    target_fresh: dict[str, Any],
    burned_snapshots: list[dict[str, Any]],
    slot_snapshot_indices: list[int] | np.ndarray,
) -> tuple[dict[str, Any], list[int], list[int]]:
    """Merge ``old_n`` bit-exact original slots with ``n_add`` warm staggered burn-in slots.

    Returns ``(merged_replay, old_dst_indices, new_dst_indices)``.
    """
    old_n = int(loaded_env_replay["num_envs"])
    new_n = int(target_fresh["num_envs"])
    n_add = new_n - old_n
    if n_add <= 0:
        raise ValueError(f"Expected new_n ({new_n}) > old_n ({old_n})")
    if not burned_snapshots:
        raise ValueError("burned_snapshots must be non-empty")

    snap_idx = np.asarray(slot_snapshot_indices, dtype=np.int64)
    if snap_idx.shape != (n_add,):
        raise ValueError(f"slot_snapshot_indices shape {snap_idx.shape} != ({n_add},)")
    if int(snap_idx.min()) < 0 or int(snap_idx.max()) >= len(burned_snapshots):
        raise ValueError(f"slot_snapshot_indices out of range [0, {len(burned_snapshots)})")

    for k, sn in enumerate(burned_snapshots):
        if int(sn["num_envs"]) != n_add:
            raise ValueError(f"burned_snapshots[{k}].num_envs={sn['num_envs']} != {n_add}")

    old_full, old_mid = _split_mid_mask(loaded_env_replay, old_n)
    new_full, new_mid = _split_mid_mask(target_fresh, new_n)
    add_full = len(new_full) - len(old_full)
    add_mid = len(new_mid) - len(old_mid)
    if add_full < 0 or add_mid < 0 or (add_full + add_mid) != n_add:
        raise ValueError("Incompatible full/mid partition during merge")

    # Map every target slot in [0..new_n-1] to ("old", old_slot) or ("new", burn_slot).
    slot_src: list[tuple[str, int] | None] = [None] * new_n
    old_dsts: list[int] = []
    new_dsts: list[int] = []
    for dst, src in zip(new_full[: len(old_full)], old_full):
        slot_src[dst] = ("old", src)
        old_dsts.append(dst)
    for dst, src in zip(new_mid[: len(old_mid)], old_mid):
        slot_src[dst] = ("old", src)
        old_dsts.append(dst)
    # New full slots come from burn_slot [0..add_full-1]; new mid slots from [add_full..n_add-1].
    for j, dst in enumerate(new_full[len(old_full) :]):
        slot_src[dst] = ("new", j)
        new_dsts.append(dst)
    for j, dst in enumerate(new_mid[len(old_mid) :]):
        slot_src[dst] = ("new", add_full + j)
        new_dsts.append(dst)
    assert all(x is not None for x in slot_src)

    # Verify burn-in snapshot masks match expected full/mid assignment.
    for b_idx in range(n_add):
        sn = burned_snapshots[int(snap_idx[b_idx])]
        if "mid_start_mask" in sn:
            expected_mid = 1 if b_idx >= add_full else 0
            got_mid = int(np.asarray(sn["mid_start_mask"], dtype=np.uint8)[b_idx] != 0)
            if got_mid != expected_mid:
                raise ValueError(
                    f"Burn slot {b_idx} mid_start_mask={got_mid}, expected {expected_mid}"
                )

    out: dict[str, Any] = dict(target_fresh)
    if "run_rules_version" in target_fresh:
        out["run_rules_version"] = loaded_env_replay.get("run_rules_version", target_fresh["run_rules_version"])

    # Merge fixed-width per-slot arrays.
    for key in SLOT_KEYS:
        if key not in target_fresh:
            continue
        f_arr = np.asarray(target_fresh[key])
        o_arr = np.asarray(loaded_env_replay[key], dtype=f_arr.dtype)
        merged = np.empty_like(f_arr)
        for dst, entry in enumerate(slot_src):
            assert entry is not None
            tag, src_idx = entry
            if tag == "old":
                merged[dst] = o_arr[src_idx]
            else:
                sn = burned_snapshots[int(snap_idx[src_idx])]
                merged[dst] = np.asarray(sn[key], dtype=f_arr.dtype)[src_idx]
        out[key] = merged

    # Merge ragged action_history / action_offsets.
    old_offs = np.asarray(loaded_env_replay["action_offsets"], dtype=np.int32)
    old_acts = np.asarray(loaded_env_replay["action_history"], dtype=np.int32)
    new_offs = np.zeros(new_n + 1, dtype=np.int32)
    act_chunks: list[np.ndarray] = []
    pos = 0
    for dst, entry in enumerate(slot_src):
        assert entry is not None
        tag, src_idx = entry
        if tag == "old":
            a0, a1 = int(old_offs[src_idx]), int(old_offs[src_idx + 1])
            seg = old_acts[a0:a1]
        else:
            sn = burned_snapshots[int(snap_idx[src_idx])]
            b_offs = np.asarray(sn["action_offsets"], dtype=np.int32)
            b_acts = np.asarray(sn["action_history"], dtype=np.int32)
            a0, a1 = int(b_offs[src_idx]), int(b_offs[src_idx + 1])
            seg = b_acts[a0:a1]
        if seg.size > 0:
            act_chunks.append(seg)
            pos += int(seg.size)
        new_offs[dst + 1] = pos
    out["action_offsets"] = new_offs
    out["action_history"] = np.concatenate(act_chunks) if act_chunks else np.empty((0,), dtype=np.int32)

    # Preserve original R13481 mid_start_pool & RNG state bit-for-bit.
    for pk in POOL_KEYS:
        if pk in loaded_env_replay:
            val = loaded_env_replay[pk]
            out[pk] = val.copy() if isinstance(val, np.ndarray) else val

    # Strict seed disjointness and uniqueness checks across merged slots.
    ep_all = np.asarray(out["episode_seeds"], dtype=np.uint64)
    nx_all = np.asarray(out["next_seeds"], dtype=np.uint64)
    if np.unique(ep_all).size != new_n:
        # Note: mid-start episodes inherit a pool seed (from historical Act 2/3/4 snapshots),
        # so only check strict uniqueness on natural slots & next_seeds!
        start_acts = np.asarray(out["start_acts"], dtype=np.int32)
        nat_ep = ep_all[start_acts == 1]
        if np.unique(nat_ep).size != nat_ep.size:
            raise ValueError(
                f"Duplicate natural episode_seeds in merged replay: unique={np.unique(nat_ep).size}/{nat_ep.size}"
            )
    if np.unique(nx_all).size != new_n:
        raise ValueError(f"Duplicate next_seeds in merged replay: unique={np.unique(nx_all).size}/{new_n}")
    old_nx_max = int(np.asarray(loaded_env_replay["next_seeds"], dtype=np.uint64).max())
    new_nx_min = int(nx_all[np.asarray(new_dsts, dtype=np.int64)].min())
    if old_nx_max >= new_nx_min:
        raise ValueError(f"Merged new next_seeds min ({new_nx_min}) overlaps old next_seeds max ({old_nx_max})")

    return out, old_dsts, new_dsts


def stagger_warm_env_replay(
    burned_snapshots: list[dict[str, Any]],
    slot_snapshot_indices: list[int] | np.ndarray,
) -> dict[str, Any]:
    """Assemble a fresh full-batch ``env_replay`` by staggering all slots across snapshots.

    Used when upgrading simulator rules (``--refresh-all``) so every in-flight
    episode and every entry in ``mid_start_pool`` is generated purely under the
    new simulator with zero legacy action-history replay drift or cold-start
    phase lock-step.
    """
    if not burned_snapshots:
        raise ValueError("burned_snapshots must be non-empty")
    base = burned_snapshots[-1]
    n = int(base["num_envs"])
    snap_idx = np.asarray(slot_snapshot_indices, dtype=np.int64)
    if snap_idx.shape != (n,):
        raise ValueError(f"slot_snapshot_indices shape {snap_idx.shape} != ({n},)")
    if int(snap_idx.min()) < 0 or int(snap_idx.max()) >= len(burned_snapshots):
        raise ValueError(f"slot_snapshot_indices out of range [0, {len(burned_snapshots)})")
    for k, sn in enumerate(burned_snapshots):
        if int(sn["num_envs"]) != n:
            raise ValueError(f"burned_snapshots[{k}].num_envs={sn['num_envs']} != {n}")

    out: dict[str, Any] = {}
    for k, v in base.items():
        out[k] = v.copy() if isinstance(v, np.ndarray) else v

    for key in SLOT_KEYS:
        if key not in base:
            continue
        b_arr = np.asarray(base[key])
        merged = np.empty_like(b_arr)
        for i in range(n):
            sn = burned_snapshots[int(snap_idx[i])]
            merged[i] = np.asarray(sn[key], dtype=b_arr.dtype)[i]
        out[key] = merged

    new_offs = np.zeros(n + 1, dtype=np.int32)
    act_chunks: list[np.ndarray] = []
    pos = 0
    for i in range(n):
        sn = burned_snapshots[int(snap_idx[i])]
        b_offs = np.asarray(sn["action_offsets"], dtype=np.int32)
        b_acts = np.asarray(sn["action_history"], dtype=np.int32)
        a0, a1 = int(b_offs[i]), int(b_offs[i + 1])
        seg = b_acts[a0:a1]
        if seg.size > 0:
            act_chunks.append(seg)
            pos += int(seg.size)
        new_offs[i + 1] = pos
    out["action_offsets"] = new_offs
    out["action_history"] = np.concatenate(act_chunks) if act_chunks else np.empty((0,), dtype=np.int32)

    ep_all = np.asarray(out["episode_seeds"], dtype=np.uint64)
    nx_all = np.asarray(out["next_seeds"], dtype=np.uint64)
    if np.unique(ep_all).size != n:
        start_acts = np.asarray(out["start_acts"], dtype=np.int32)
        nat_ep = ep_all[start_acts == 1]
        if np.unique(nat_ep).size != nat_ep.size:
            raise ValueError(
                f"Duplicate natural episode_seeds in refreshed replay: unique={np.unique(nat_ep).size}/{nat_ep.size}"
            )
    if np.unique(nx_all).size != n:
        raise ValueError(f"Duplicate next_seeds in refreshed replay: unique={np.unique(nx_all).size}/{n}")
    return out


def summarize_slot_infos(infos: list[dict[str, Any]], action_lens: list[int]) -> dict[str, Any]:
    """Summarize act, floor, phase, start source, and diversity over a set of slots."""
    n = len(infos)
    if n == 0:
        return {"count": 0}
    acts = np.array([int(x["act"]) for x in infos], dtype=np.int32)
    floors = np.array([int(x["floor"]) for x in infos], dtype=np.float64)
    phases = np.array([int(x["phase"]) for x in infos], dtype=np.int32)
    starts = np.array([int(x["start_act"]) for x in infos], dtype=np.int32)
    alens = np.asarray(action_lens, dtype=np.float64)
    seeds = [int(x["seed"]) for x in infos]
    nat_seeds = [int(x["seed"]) for x in infos if int(x["start_act"]) == 1]
    sigs = {
        (int(x["seed"]), int(x["act"]), int(x["floor"]), int(x["hp"]), int(x["gold"]), int(x["phase"]), int(al))
        for x, al in zip(infos, action_lens)
    }
    return {
        "count": n,
        "act_pct": {str(a): round(float((acts == a).mean() * 100.0), 2) for a in (1, 2, 3, 4)},
        "floor": {
            "mean": round(float(floors.mean()), 2),
            "std": round(float(floors.std()), 2),
            "p10": round(float(np.percentile(floors, 10)), 1),
            "p25": round(float(np.percentile(floors, 25)), 1),
            "p50": round(float(np.percentile(floors, 50)), 1),
            "p75": round(float(np.percentile(floors, 75)), 1),
            "p90": round(float(np.percentile(floors, 90)), 1),
        },
        "phase_pct": {
            "upper": round(float((phases == 0).mean() * 100.0), 2),
            "combat": round(float((phases == 1).mean() * 100.0), 2),
            "exit": round(float((phases == 2).mean() * 100.0), 2),
        },
        "start_source_pct": {
            "natural_act1": round(float((starts == 1).mean() * 100.0), 2),
            "mid_total": round(float((starts > 1).mean() * 100.0), 2),
            "mid_act2": round(float((starts == 2).mean() * 100.0), 2),
            "mid_act3": round(float((starts == 3).mean() * 100.0), 2),
            "mid_act4": round(float((starts == 4).mean() * 100.0), 2),
        },
        "action_len_mean": round(float(alens.mean()), 1),
        "unique_seeds": len(set(seeds)),
        "unique_natural_seeds": len(set(nat_seeds)),
        "natural_count": len(nat_seeds),
        "unique_state_sigs": len(sigs),
        "state_diversity_pct": round(len(sigs) / n * 100.0, 2),
    }


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_warm_expand_cli(argv: list[str] | None = None) -> None:
    import torch
    import torch.distributed as dist

    parser = argparse.ArgumentParser(description="Warm-start env slot expansion for Stage 2 DDP checkpoints")
    parser.add_argument("--src-dir", required=True, help="Immutable 4-rank source checkpoint dir")
    parser.add_argument("--dst-dir", required=True, help="Output dir for warm-expanded 4-rank checkpoint")
    parser.add_argument("--round", type=int, required=True, help="Checkpoint round number (e.g. 13481)")
    parser.add_argument("--target-envs", type=int, required=True, help="Target num_envs per rank (e.g. 1024)")
    parser.add_argument("--env-seed", type=int, required=True, help="Training --env-seed (e.g. 690000000001)")
    parser.add_argument("--seed", type=int, default=2026121517, help="Training --seed")
    parser.add_argument("--mid-start-frac", type=float, default=0.35)
    parser.add_argument("--mid-start-pool-size", type=int, default=1024)
    parser.add_argument("--mid-start-min-bucket", type=int, default=16)
    parser.add_argument("--mid-start-max-uses", type=int, default=2)
    parser.add_argument("--reward-preset", type=str, default="ad_ladder_v1")
    parser.add_argument("--num-threads", type=int, default=16)
    parser.add_argument("--burn-steps", type=int, default=3072, help="Markov mixing steps before sampling")
    parser.add_argument("--stagger-steps", type=int, default=1024, help="Uniform phase-stagger window steps")
    parser.add_argument("--snapshot-every", type=int, default=32, help="Snapshot stride inside stagger window")
    parser.add_argument("--policy-temperature", type=float, default=1.0)
    parser.add_argument(
        "--refresh-all",
        action="store_true",
        help="Refresh all target_envs slots & mid_start_pool from scratch under the current simulator (e.g. after rule fixes)",
    )
    args = parser.parse_args(argv)

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group(backend="gloo")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    import sts_v2_native as C
    from sts2.v2 import wmt_stage2 as ws

    t0 = time.perf_counter()
    src_path = os.path.join(args.src_dir, f"rank{rank}", f"stage2_r{args.round}.pt")
    ck = torch.load(src_path, map_location="cpu", weights_only=False)
    loaded_er = ck["env_replay"]
    old_n = int(loaded_er["num_envs"])
    new_n = int(args.target_envs)
    refresh_all = bool(args.refresh_all)
    n_add = new_n if refresh_all else (new_n - old_n)
    if n_add <= 0:
        raise ValueError(f"target_envs ({new_n}) must exceed saved num_envs ({old_n}) unless --refresh-all")

    # Build frozen teacher model from exact checkpoint config/weights (NO PPO, NO weight mutation).
    mcfg_dict = ck.get("mcfg") or ck.get("model_cfg") or ck["teacher_cfg"]
    mcfg = ws.ModelConfig(**mcfg_dict) if isinstance(mcfg_dict, dict) else mcfg_dict
    teacher = ws.TeacherV2(mcfg).to(device)
    teacher.load_state_dict(ck["teacher"], strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Exact production reward config at fork (full terminal/shaping scales = 1.0 at R13481).
    base_rs = ws.get_reward_preset(args.reward_preset)
    rcfg = ws.build_native_reward_config(
        base_rs, heavenly_punishment=False, public_event_memory=mcfg.public_event_memory
    )

    # 1. Construct target new_n env solely to obtain exact disjoint seed streams & target mask.
    rank_base_seed = int(args.env_seed) + rank * 1000000007
    n_mid_target = int(round(new_n * float(args.mid_start_frac)))
    n_full_target = max(1, new_n - n_mid_target)
    target_env = ws._make_vec_env(
        new_n,
        ascension=int(loaded_er["ascension"]),
        base_seed=rank_base_seed,
        num_threads=args.num_threads,
        reward_config=rcfg,
        character=str(loaded_er.get("character", "ironclad")),
    )
    if args.mid_start_frac > 0:
        target_env.configure_mid_start(
            n_full_target,
            max_per_bucket=args.mid_start_pool_size,
            min_bucket_size=args.mid_start_min_bucket,
            max_uses=args.mid_start_max_uses,
            rng_seed=int(args.seed + 77773 + rank * 100003),
        )
    target_fresh = target_env.get_replay_state()

    # 2. Construct standalone burn-in env:
    # - expansion mode: n_add slots with disjoint [old_n:new_n] seeds & copy of fork pool;
    # - refresh_all mode: all new_n slots fresh under the new simulator so mid_start_pool is 100% regenerated.
    if refresh_all:
        burn_mid_rng = (int(args.seed) + 77773 + rank * 100003) & ((1 << 64) - 1)
        burn_env = ws._make_vec_env(
            new_n,
            ascension=int(loaded_er["ascension"]),
            base_seed=rank_base_seed,
            num_threads=args.num_threads,
            reward_config=rcfg,
            character=str(loaded_er.get("character", "ironclad")),
        )
        if args.mid_start_frac > 0:
            burn_env.configure_mid_start(
                n_full_target,
                max_per_bucket=args.mid_start_pool_size,
                min_bucket_size=args.mid_start_min_bucket,
                max_uses=args.mid_start_max_uses,
                rng_seed=burn_mid_rng,
            )
    else:
        old_full, old_mid = _split_mid_mask(loaded_er, old_n)
        new_full, new_mid = _split_mid_mask(target_fresh, new_n)
        add_full = len(new_full) - len(old_full)
        burn_mid_rng = (int(loaded_er.get("mid_start_rng_state", args.seed)) ^ (0x9E3779B97F4A7C15 + rank * 1009)) & ((1 << 64) - 1)
        burn_env = ws._make_vec_env(
            n_add,
            ascension=int(loaded_er["ascension"]),
            base_seed=rank_base_seed + 55555555,  # overwritten by load_replay_state(burn_init)
            num_threads=args.num_threads,
            reward_config=rcfg,
            character=str(loaded_er.get("character", "ironclad")),
        )
        if args.mid_start_frac > 0:
            burn_env.configure_mid_start(
                add_full,
                max_per_bucket=args.mid_start_pool_size,
                min_bucket_size=args.mid_start_min_bucket,
                max_uses=args.mid_start_max_uses,
                rng_seed=burn_mid_rng,
            )
        burn_fresh = burn_env.get_replay_state()
        burn_init, _, _ = build_burnin_init_replay(
            loaded_er, target_fresh, burn_fresh, burn_mid_rng_seed=burn_mid_rng
        )
        burn_env.load_replay_state(burn_init)
        if args.mid_start_frac > 0:
            burn_env.configure_mid_start(
                add_full,
                max_per_bucket=args.mid_start_pool_size,
                min_bucket_size=args.mid_start_min_bucket,
                max_uses=args.mid_start_max_uses,
                rng_seed=burn_mid_rng,
            )

    # 3. Run frozen-policy stochastic rollout (temperature=args.policy_temperature, NO PPO).
    torch.manual_seed(int(args.seed) + 99991 + rank * 7919)
    if device.type == "cuda":
        torch.cuda.manual_seed(int(args.seed) + 99991 + rank * 7919)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(args.seed) + 99991 + rank * 7919)
    pbank = ws.TeacherPrefixBank(n_add, device)
    use_bf16 = device.type == "cuda"
    total_steps = int(args.burn_steps) + int(args.stagger_steps)
    snapshots: list[dict[str, Any]] = []
    temp = float(args.policy_temperature)
    nonce_counter = [123456789 + rank * 1000003]
    t_burn0 = time.perf_counter()

    with torch.no_grad():
        for step in range(total_steps + 1):
            if step >= args.burn_steps and ((step - args.burn_steps) % args.snapshot_every == 0):
                snapshots.append(burn_env.get_replay_state())
            if step == total_steps:
                break
            phases, versions, _, _, _ = burn_env.get_phases_and_versions()
            actions = np.full(n_add, -1, dtype=np.int32)
            actions[phases == C.PHASE_EXIT_ANCHOR] = 0
            u_slots = np.nonzero(phases == C.PHASE_UPPER)[0].astype(np.int32)
            c_slots = np.nonzero(phases == C.PHASE_COMBAT)[0].astype(np.int32)

            if len(u_slots) > 0:
                uo = burn_env.encode_upper_batch(u_slots)
                u_map_max = ws._map_max_len_np(uo)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out = teacher.forward_upper(ws._to_device_dict(uo, device), map_max_len=u_map_max)
                logits = out["logits"].float() / temp
                logits = logits.masked_fill(~out["legal_mask"], -1e9)
                probs = torch.softmax(logits, dim=-1)
                idx = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1).cpu().numpy()
                actions[u_slots] = uo["legal_action_id"][np.arange(len(u_slots)), idx]

            if len(c_slots) > 0:
                pbank.sync_slots(burn_env, teacher, c_slots, versions, use_bf16, store_cpu=False)
                cres = ws.run_stage2_combat_batch(
                    burn_env, None, pbank, teacher, None, c_slots,
                    w_max=0, k_wave=4, eta=0.00015,
                    nonce_counter=nonce_counter, device=device, use_bf16=use_bf16,
                    deterministic=False, record_traces=False,
                )
                actions[c_slots] = cres["chosen_action_ids"]

            burn_env.step_all(actions, True)
            if (step + 1) % 512 == 0:
                burn_env.drain_completed()

    burn_s = time.perf_counter() - t_burn0

    # 4. Uniform random phase selection per slot & lossless merge/stagger.
    rng_np = np.random.default_rng(int(args.seed) + 31337 + rank * 1009)
    slot_snap_idx = rng_np.integers(0, len(snapshots), size=n_add)
    if refresh_all:
        merged_er = stagger_warm_env_replay(snapshots, slot_snap_idx)
        old_dsts, new_dsts = [], list(range(new_n))
        final_mid_rng = int(merged_er.get("mid_start_rng_state", burn_mid_rng))
    else:
        merged_er, old_dsts, new_dsts = merge_warm_env_replay(loaded_er, target_fresh, snapshots, slot_snap_idx)
        final_mid_rng = int(loaded_er["mid_start_rng_state"])

    # 5. Replay roundtrip verification into target_env(new_n) + distribution audit!
    target_env.load_replay_state(merged_er)
    if args.mid_start_frac > 0:
        target_env.configure_mid_start(
            n_full_target,
            max_per_bucket=args.mid_start_pool_size,
            min_bucket_size=args.mid_start_min_bucket,
            max_uses=args.mid_start_max_uses,
            rng_seed=final_mid_rng,
        )
    merged_offs = np.asarray(merged_er["action_offsets"], dtype=np.int32)
    old_infos = [target_env.slot_info(i) for i in old_dsts]
    new_infos = [target_env.slot_info(i) for i in new_dsts]
    old_alens = [int(merged_offs[i + 1] - merged_offs[i]) for i in old_dsts]
    new_alens = [int(merged_offs[i + 1] - merged_offs[i]) for i in new_dsts]
    pool_sizes = list(target_env.get_mid_start_pool_sizes()) if args.mid_start_frac > 0 else []

    # Verify old_n slots vs new slots natural seed disjointness!
    old_ep_set = {int(x["seed"]) for x in old_infos if int(x["start_act"]) == 1}
    new_ep_set = {int(x["seed"]) for x in new_infos if int(x["start_act"]) == 1}
    nat_overlap = len(old_ep_set & new_ep_set)
    assert nat_overlap == 0, f"Rank {rank}: natural seed overlap old vs new = {nat_overlap}"

    rank_audit = {
        "rank": rank,
        "refresh_all": refresh_all,
        "old_n": old_n,
        "new_n": new_n,
        "burn_steps": int(args.burn_steps),
        "stagger_steps": int(args.stagger_steps),
        "n_snapshots": len(snapshots),
        "burn_env_steps_per_rank": int(n_add * total_steps),
        "burn_wall_s": round(burn_s, 2),
        "nat_seed_overlap_old_vs_new": nat_overlap,
        "pool_sizes": pool_sizes,
        "old": summarize_slot_infos(old_infos, old_alens),
        "new": summarize_slot_infos(new_infos, new_alens),
    }

    # 6. Write warm-expanded checkpoint preserving ALL non-env_replay fields bit-exact.
    dst_rank_dir = os.path.join(args.dst_dir, f"rank{rank}")
    os.makedirs(dst_rank_dir, exist_ok=True)
    dst_path = os.path.join(dst_rank_dir, f"stage2_r{args.round}.pt")
    ck["env_replay"] = merged_er
    torch.save(ck, dst_path)
    rank_audit["dst_sha256"] = _sha256_file(dst_path)
    rank_audit["dst_bytes"] = os.path.getsize(dst_path)

    # Gather all rank audits on rank 0
    if world_size > 1:
        gathered_infos = [None for _ in range(world_size)]
        dist.all_gather_object(gathered_infos, (rank_audit, old_infos, new_infos, old_alens, new_alens))
    else:
        gathered_infos = [(rank_audit, old_infos, new_infos, old_alens, new_alens)]

    if rank == 0:
        all_old_i = [x for _, oi, _, _, _ in gathered_infos for x in oi]
        all_new_i = [x for _, _, ni, _, _ in gathered_infos for x in ni]
        all_old_a = [x for _, _, _, oa, _ in gathered_infos for x in oa]
        all_new_a = [x for _, _, _, _, na in gathered_infos for x in na]
        global_audit = {
            "src_dir": args.src_dir,
            "dst_dir": args.dst_dir,
            "round": args.round,
            "world_size": world_size,
            "old_n_per_rank": old_n,
            "new_n_per_rank": new_n,
            "total_burn_env_steps": int(world_size * n_add * total_steps),
            "total_wall_s": round(time.perf_counter() - t0, 2),
            "burn_wall_s_max": max(r["burn_wall_s"] for r, *_ in gathered_infos),
            "global_old": summarize_slot_infos(all_old_i, all_old_a),
            "global_new": summarize_slot_infos(all_new_i, all_new_a),
            "ranks": [r for r, *_ in gathered_infos],
        }
        os.makedirs(args.dst_dir, exist_ok=True)
        audit_path = os.path.join(args.dst_dir, "warm_expand_audit.json")
        with open(audit_path, "w") as f:
            json.dump(global_audit, f, indent=2)
        print("=== WARM EXPAND AUDIT (ALL RANKS COMBINED) ===", flush=True)
        print(f"Total burn-in: {global_audit['total_burn_env_steps']:,} env steps (NO PPO) in {global_audit['total_wall_s']:.1f}s (burn={global_audit['burn_wall_s_max']:.1f}s)", flush=True)
        print("OLD:", json.dumps(global_audit["global_old"]), flush=True)
        print("NEW:", json.dumps(global_audit["global_new"]), flush=True)
        print("Saved:", audit_path, flush=True)

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    run_warm_expand_cli()
