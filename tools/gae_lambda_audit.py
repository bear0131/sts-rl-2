"""Empirical GAE lambda & bootstrap-error audit (USER-f116fbe6-2740-4e36-a295-3ddb56d8de70).

Supports two cleanly separated measurements on the same held-out complete A20H trajectories
(exact gamma=1.0, unbootstrapped terminal Monte-Carlo return G_MC as common ground truth):

1. Part A (`collect`): Fixed-model bootstrap target audit.
   Collects N complete natural trajectories from a starting checkpoint under the exact on-policy
   rollout distribution (stochastic temp=1.0, zero truncation), computes G_MC, simulates
   steady-state H=256 rollout chunking with phase-aligned offsets, and compares target returns
   G_tgt against G_MC across:
     - dual-clock lambda in {0.85, 0.95, 0.985, 1.0} @ H=256
     - whole-game single-clock lambda=1.0 @ H=256 (isolates H=256 truncation bootstrap)
     - full-episode lambda=1.0 MC (zero bootstrap reference)
   Reports MAE, RMSE, signed mean error (positive = overestimate, negative = underestimate),
   val_mae (|V - G_tgt|) vs true MC MAE (|V - G_MC|), and slices near rollout truncation.

2. Part B (`eval-model`): Learned value prediction audit across equal-budget lambda arms.
   Replays the exact recorded action sequences from Part A's held-out complete trajectories
   (asserting bit-exact reward/phase/done replay) to evaluate each trained model's V_pred(s_t)
   against the common unbootstrapped G_MC, and optionally also measures each model's own
   on-policy complete-episode calibration on the same 256 seeds.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

PHASE_UPPER = 0
PHASE_COMBAT = 1
PHASE_EXIT_ANCHOR = 2


def compute_exact_mc_returns(rewards: np.ndarray) -> np.ndarray:
    """Compute exact unbootstrapped gamma=1.0 Monte-Carlo return to terminal (FP64)."""
    r = np.asarray(rewards, dtype=np.float64)
    if r.ndim != 1:
        raise ValueError(f"Expected 1D rewards, got shape {r.shape}")
    if r.size == 0:
        return np.zeros(0, dtype=np.float64)
    return np.cumsum(r[::-1], dtype=np.float64)[::-1].copy()


def apply_terminal_mix_rewards(
    raw_rewards: np.ndarray,
    *,
    heart_bonus: float,
    terminal_mix: float,
) -> np.ndarray:
    """Match sts2.v2.outcome.ramp_rewards for a single complete non-truncated episode."""
    raw = np.asarray(raw_rewards, dtype=np.float64)
    if raw.ndim != 1:
        raise ValueError(f"Expected 1D rewards, got shape {raw.shape}")
    if not (0.0 <= float(terminal_mix) <= 1.0):
        raise ValueError(f"terminal_mix must be in [0, 1], got {terminal_mix}")
    if raw.size == 0 or terminal_mix == 0.0:
        return raw.copy()
    end = np.zeros_like(raw, dtype=np.float64)
    if float(raw[-1]) >= float(heart_bonus):
        end[-1] = float(heart_bonus)
    if terminal_mix == 1.0:
        return end
    return end + (1.0 - float(terminal_mix)) * (raw - end)


def _dual_clock_chunk_targets(
    phases: np.ndarray,
    rewards: np.ndarray,
    v_pred: np.ndarray,
    multi_choice: np.ndarray,
    *,
    v_next: float,
    next_phase: int,
    terminal_at_end: bool,
    lam: float,
) -> np.ndarray:
    """Exact single-trajectory reproduction of wmt_stage2.compute_dual_clock_gae value targets."""
    H = len(rewards)
    targets = np.zeros(H, dtype=np.float64)
    micro_v_tail = float(v_next)
    macro_v_tail = float(v_next)
    next_val = float(v_next)
    next_ph = int(next_phase)

    for t in range(H - 1, -1, -1):
        ph = int(phases[t])
        rew = float(rewards[t])
        val = float(v_pred[t])
        done = terminal_at_end and (t == H - 1)
        is_combat = ph == PHASE_COMBAT
        is_exit = ph == PHASE_EXIT_ANCHOR
        is_upper = ph == PHASE_UPPER
        step_macro = is_upper and bool(multi_choice[t])
        step_micro = is_combat and bool(multi_choice[t])

        next_is_combat = next_ph == PHASE_COMBAT
        cut = (is_exit and (next_ph == PHASE_UPPER)) or (next_is_combat and (not is_combat))
        next_micro_v = 0.0 if done else (next_val if cut else micro_v_tail)
        micro_v_ret = rew + next_micro_v

        next_macro_v = 0.0 if done else macro_v_tail
        macro_v_ret = rew + next_macro_v

        targets[t] = micro_v_ret if is_combat else macro_v_ret

        if lam >= 1.0 - 1e-7:
            micro_v_tail = micro_v_ret
            macro_v_tail = macro_v_ret
        else:
            micro_v_tail = val + lam * (micro_v_ret - val) if step_micro else micro_v_ret
            macro_v_tail = val + lam * (macro_v_ret - val) if step_macro else macro_v_ret

        next_val = val
        next_ph = ph

    return targets


def _whole_game_chunk_targets(
    rewards: np.ndarray,
    v_pred: np.ndarray,
    *,
    v_next: float,
    terminal_at_end: bool,
    lam: float,
) -> np.ndarray:
    """Exact single-trajectory reproduction of wmt_stage2.compute_whole_game_gae value targets."""
    H = len(rewards)
    targets = np.zeros(H, dtype=np.float64)
    last_gae = 0.0
    for t in range(H - 1, -1, -1):
        done = terminal_at_end and (t == H - 1)
        not_done = 0.0 if done else 1.0
        nv_t = float(v_next) if t == H - 1 else float(v_pred[t + 1])
        val = float(v_pred[t])
        delta = float(rewards[t]) + not_done * nv_t - val
        last_gae = delta + lam * not_done * last_gae
        targets[t] = last_gae + val
    return targets


def compute_chunked_episode_targets(
    phases: np.ndarray,
    rewards: np.ndarray,
    v_pred: np.ndarray,
    multi_choice: np.ndarray,
    *,
    horizon: int = 256,
    offset: int = 0,
    mode: str = "dual",
    lam: float = 0.95,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunk a complete episode with steady-state phase offset and compute GAE value targets.

    Returns ``(targets, is_trunc_win, dist_to_cut)`` of length ``T``.
    ``offset`` in ``[0, horizon - 1]`` places the first rollout cut at ``horizon - offset``,
    matching in-flight training slots that begin mid-window and cross H-step cuts periodically.
    """
    T = len(rewards)
    if T == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.int32)
    if not (0 <= offset < horizon):
        raise ValueError(f"offset {offset} must be in [0, {horizon})")

    targets = np.zeros(T, dtype=np.float64)
    is_trunc_win = np.zeros(T, dtype=bool)
    dist_to_cut = np.zeros(T, dtype=np.int32)

    if mode == "fullep_mc":
        targets = compute_exact_mc_returns(rewards)
        # Still record the same H-chunk geometry for apples-to-apples slicing.
        start = 0
        first_len = horizon - offset
        while start < T:
            end = min(T, start + (first_len if start == 0 else horizon))
            trunc = end < T
            is_trunc_win[start:end] = trunc
            dist_to_cut[start:end] = np.arange(end - start - 1, -1, -1, dtype=np.int32)
            start = end
        return targets, is_trunc_win, dist_to_cut

    start = 0
    first_len = horizon - offset
    while start < T:
        end = min(T, start + (first_len if start == 0 else horizon))
        trunc = end < T
        v_next = float(v_pred[end]) if trunc else 0.0
        next_ph = int(phases[end]) if trunc else PHASE_UPPER
        ph_c = phases[start:end]
        rw_c = rewards[start:end]
        vp_c = v_pred[start:end]
        mc_c = multi_choice[start:end]
        if mode == "dual":
            tgt_c = _dual_clock_chunk_targets(
                ph_c, rw_c, vp_c, mc_c,
                v_next=v_next, next_phase=next_ph, terminal_at_end=not trunc, lam=lam,
            )
        elif mode == "whole":
            tgt_c = _whole_game_chunk_targets(
                rw_c, vp_c, v_next=v_next, terminal_at_end=not trunc, lam=lam,
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        targets[start:end] = tgt_c
        is_trunc_win[start:end] = trunc
        dist_to_cut[start:end] = np.arange(end - start - 1, -1, -1, dtype=np.int32)
        start = end

    return targets, is_trunc_win, dist_to_cut


def _err_stats(pred: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    if mask is not None:
        pred = pred[mask]
        ref = ref[mask]
    n = int(pred.size)
    if n == 0:
        return {"n": 0, "mae": None, "rmse": None, "signed_bias": None, "pred_mean": None, "ref_mean": None, "ev": None}
    diff = pred.astype(np.float64) - ref.astype(np.float64)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    bias = float(np.mean(diff))
    var_ref = float(np.var(ref.astype(np.float64)))
    var_err = float(np.var(diff))
    ev = float(1.0 - var_err / var_ref) if var_ref > 1e-12 else None
    return {
        "n": n,
        "mae": round(mae, 5),
        "rmse": round(rmse, 5),
        "signed_bias": round(bias, 5),
        "pred_mean": round(float(np.mean(pred)), 5),
        "ref_mean": round(float(np.mean(ref)), 5),
        "ev": round(ev, 5) if ev is not None else None,
    }


def summarize_errors(
    pred: np.ndarray,
    ref: np.ndarray,
    *,
    phases: np.ndarray,
    acts: np.ndarray,
    is_trunc_win: np.ndarray,
    dist_to_cut: np.ndarray,
    steps_to_end: np.ndarray,
    won: np.ndarray,
) -> dict[str, Any]:
    """Compute overall & stratified MAE, RMSE, signed mean bias (pred - ref), and EV."""
    out: dict[str, Any] = {
        "overall": _err_stats(pred, ref),
        "by_window_type": {
            "truncated_window": _err_stats(pred, ref, is_trunc_win),
            "terminal_window": _err_stats(pred, ref, ~is_trunc_win),
        },
        "by_dist_to_cut_in_trunc_win": {
            "dist_0_15": _err_stats(pred, ref, is_trunc_win & (dist_to_cut <= 15)),
            "dist_16_63": _err_stats(pred, ref, is_trunc_win & (dist_to_cut >= 16) & (dist_to_cut <= 63)),
            "dist_64_127": _err_stats(pred, ref, is_trunc_win & (dist_to_cut >= 64) & (dist_to_cut <= 127)),
            "dist_128_255": _err_stats(pred, ref, is_trunc_win & (dist_to_cut >= 128)),
        },
        "by_steps_to_terminal": {
            "rem_0_63": _err_stats(pred, ref, steps_to_end <= 63),
            "rem_64_255": _err_stats(pred, ref, (steps_to_end >= 64) & (steps_to_end <= 255)),
            "rem_256_511": _err_stats(pred, ref, (steps_to_end >= 256) & (steps_to_end <= 511)),
            "rem_512_plus": _err_stats(pred, ref, steps_to_end >= 512),
        },
        "by_phase": {
            "upper": _err_stats(pred, ref, phases == PHASE_UPPER),
            "combat": _err_stats(pred, ref, phases == PHASE_COMBAT),
            "exit": _err_stats(pred, ref, phases == PHASE_EXIT_ANCHOR),
        },
        "by_act": {
            f"act{a}": _err_stats(pred, ref, acts == a) for a in (1, 2, 3, 4)
        },
        "by_outcome": {
            "win": _err_stats(pred, ref, won),
            "loss": _err_stats(pred, ref, ~won),
        },
    }
    return out


def analyze_fixed_model_targets(
    episodes: list[dict[str, Any]],
    *,
    horizon: int = 256,
    offset_seed: int = 20261219,
) -> dict[str, Any]:
    """Part A: Fixed-model bootstrap target audit on complete held-out episodes."""
    rng = np.random.default_rng(offset_seed)
    offsets = rng.integers(0, horizon, size=len(episodes)).tolist()

    regimes = [
        ("dual_lam085_H256", "dual", 0.85),
        ("dual_lam095_H256", "dual", 0.95),
        ("dual_lam0985_H256", "dual", 0.985),
        ("dual_lam100_H256", "dual", 1.0),
        ("whole_lam100_H256", "whole", 1.0),
        ("fullep_lam100_MC", "fullep_mc", 1.0),
    ]

    all_v = np.concatenate([np.asarray(e["v_pred"], dtype=np.float64) for e in episodes])
    all_mc = np.concatenate([np.asarray(e["mc_returns"], dtype=np.float64) for e in episodes])
    all_ph = np.concatenate([np.asarray(e["phases"], dtype=np.int8) for e in episodes])
    all_act = np.concatenate([np.asarray(e["acts"], dtype=np.int8) for e in episodes])
    all_rem = np.concatenate([np.arange(len(e["rewards"]) - 1, -1, -1, dtype=np.int32) for e in episodes])
    all_won = np.concatenate([np.full(len(e["rewards"]), bool(e["won"]), dtype=bool) for e in episodes])

    # Shared chunk geometry (independent of mode/lam)
    _, trunc_list, dist_list = zip(*[
        compute_chunked_episode_targets(
            np.asarray(e["phases"], dtype=np.int8),
            np.asarray(e["rewards"], dtype=np.float64),
            np.asarray(e["v_pred"], dtype=np.float64),
            np.asarray(e["multi_choice"], dtype=bool),
            horizon=horizon, offset=offsets[i], mode="fullep_mc", lam=1.0,
        )
        for i, e in enumerate(episodes)
    ])
    all_trunc = np.concatenate(trunc_list)
    all_dist = np.concatenate(dist_list)

    report: dict[str, Any] = {
        "n_episodes": len(episodes),
        "n_steps": int(all_mc.size),
        "win_rate": round(float(np.mean([bool(e["won"]) for e in episodes])), 5),
        "avg_ep_len": round(float(np.mean([len(e["rewards"]) for e in episodes])), 2),
        "avg_return_mc_ep0": round(float(np.mean([float(e["mc_returns"][0]) for e in episodes])), 5),
        "horizon": horizon,
        "offset_seed": offset_seed,
        "fixed_model_vs_true_mc": summarize_errors(
            all_v, all_mc,
            phases=all_ph, acts=all_act, is_trunc_win=all_trunc,
            dist_to_cut=all_dist, steps_to_end=all_rem, won=all_won,
        ),
        "regimes": {},
    }

    for name, mode, lam in regimes:
        tgt_parts = []
        for i, e in enumerate(episodes):
            tgt, _, _ = compute_chunked_episode_targets(
                np.asarray(e["phases"], dtype=np.int8),
                np.asarray(e["rewards"], dtype=np.float64),
                np.asarray(e["v_pred"], dtype=np.float64),
                np.asarray(e["multi_choice"], dtype=bool),
                horizon=horizon, offset=offsets[i], mode=mode, lam=lam,
            )
            tgt_parts.append(tgt)
        all_tgt = np.concatenate(tgt_parts)
        report["regimes"][name] = {
            "mode": mode,
            "lam": lam,
            "target_vs_true_mc": summarize_errors(
                all_tgt, all_mc,
                phases=all_ph, acts=all_act, is_trunc_win=all_trunc,
                dist_to_cut=all_dist, steps_to_end=all_rem, won=all_won,
            ),
            "model_vs_own_target": summarize_errors(
                all_v, all_tgt,
                phases=all_ph, acts=all_act, is_trunc_win=all_trunc,
                dist_to_cut=all_dist, steps_to_end=all_rem, won=all_won,
            ),
        }
    return report


def _load_teacher(ckpt_path: str, head: str, device: Any):
    import torch
    from sts2.v2 import wmt_stage2 as ws

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if ck.get("critic") is not None:
        raise NotImplementedError(f"Decoupled critic checkpoint not supported by audit: {ckpt_path}")
    mcfg_dict = ck.get("mcfg") or ck.get("model_cfg") or ck["teacher_cfg"]
    mcfg = ws.ModelConfig(**mcfg_dict) if isinstance(mcfg_dict, dict) else mcfg_dict
    teacher = ws.TeacherV2(mcfg).to(device)
    if head == "ema":
        if "teacher_ema" in ck and ck["teacher_ema"] is not None:
            ema_sd = ck["teacher_ema"]
            if isinstance(ema_sd, dict) and "shadow" in ema_sd:
                ema_sd = ema_sd["shadow"]
            # Merge EMA shadow over teacher state dict (buffers stay from teacher)
            merged = dict(ck["teacher"])
            merged.update(ema_sd)
            teacher.load_state_dict(merged, strict=True)
        else:
            raise ValueError(f"Checkpoint {ckpt_path} has no teacher_ema state")
    elif head == "raw":
        teacher.load_state_dict(ck["teacher"], strict=True)
    else:
        raise ValueError(f"Unknown head: {head}")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, mcfg, ck


def _make_reward_cfg(ws: Any, mcfg: Any, reward_preset: str):
    base_rs = ws.get_reward_preset(reward_preset)
    kw: dict[str, Any] = {"heavenly_punishment": False}
    sig = inspect.signature(ws.build_native_reward_config)
    if "public_event_memory" in sig.parameters:
        kw["public_event_memory"] = bool(getattr(mcfg, "public_event_memory", False))
    return base_rs, ws.build_native_reward_config(base_rs, **kw)


def _collect_complete_episodes(
    teacher: Any,
    mcfg: Any,
    *,
    games: int,
    eval_seed: int,
    num_envs: int,
    num_threads: int,
    reward_preset: str,
    stochastic: bool,
    sample_seed: int,
    device: Any,
    terminal_mix: float = 0.0,
) -> list[dict[str, Any]]:
    import torch
    import sts_v2_native as C
    from sts2.v2 import wmt_stage2 as ws

    base_rs, rcfg = _make_reward_cfg(ws, mcfg, reward_preset)
    use_bf16 = device.type == "cuda"
    gen = torch.Generator(device=device)
    gen.manual_seed(int(sample_seed))

    episodes: list[dict[str, Any]] = []
    n_batches = math.ceil(games / num_envs)
    for b_idx in range(n_batches):
        b_size = min(num_envs, games - b_idx * num_envs)
        seeds = [eval_seed + b_idx * num_envs + i for i in range(b_size)]
        env = ws._make_vec_env(
            b_size, ascension=20, base_seed=seeds[0], num_threads=num_threads,
            reward_config=rcfg, character="ironclad",
        )
        # Ensure exact sequential seeds [seeds[0] .. seeds[b_size-1]]
        for i, s in enumerate(seeds):
            env.reset_slot(i, s)
        pbank = ws.TeacherPrefixBank(b_size, device)

        active = np.ones(b_size, dtype=bool)
        ep_actions: list[list[int]] = [[] for _ in range(b_size)]
        ep_rewards: list[list[float]] = [[] for _ in range(b_size)]
        ep_phases: list[list[int]] = [[] for _ in range(b_size)]
        ep_acts: list[list[int]] = [[] for _ in range(b_size)]
        ep_floors: list[list[int]] = [[] for _ in range(b_size)]
        ep_multi: list[list[bool]] = [[] for _ in range(b_size)]
        ep_vpred: list[list[float]] = [[] for _ in range(b_size)]
        ep_won = [False] * b_size
        ep_end_floor = [0] * b_size

        with torch.no_grad():
            while bool(active.any()):
                phases, versions, _, acts, floors = env.get_phases_and_versions()
                actions = np.full(b_size, -1, dtype=np.int32)
                v_step = np.zeros(b_size, dtype=np.float32)
                multi_step = np.zeros(b_size, dtype=bool)

                act_idx = np.nonzero(active)[0].astype(np.int32)
                u_slots = act_idx[phases[act_idx] == C.PHASE_UPPER]
                c_slots = act_idx[phases[act_idx] == C.PHASE_COMBAT]
                e_slots = act_idx[phases[act_idx] == C.PHASE_EXIT_ANCHOR]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if len(u_slots) > 0:
                        uo = env.encode_upper_batch(u_slots)
                        u_out = teacher.forward_upper(
                            ws._to_device_dict(uo, device), map_max_len=ws._map_max_len_np(uo)
                        )
                        logits = u_out["logits"].float()
                        if "legal_mask" in u_out:
                            logits = logits.masked_fill(~u_out["legal_mask"], -1e9)
                        if stochastic:
                            probs = torch.softmax(logits, dim=-1)
                            choice = torch.multinomial(probs, 1, generator=gen).squeeze(-1).cpu().numpy()
                        else:
                            choice = logits.argmax(dim=-1).cpu().numpy()
                        actions[u_slots] = uo["legal_action_id"][np.arange(len(u_slots)), choice]
                        v_step[u_slots] = u_out["value"].float().cpu().numpy()
                        multi_step[u_slots] = uo["n_legal"] >= 2

                    if len(c_slots) > 0:
                        pbank.sync_slots(env, teacher, c_slots, versions, use_bf16, store_cpu=False)
                        co = env.encode_combat_batch(c_slots)
                        c_out = teacher.forward_combat_prior(
                            pbank.gather_teacher(c_slots), ws._to_device_dict(co, device)
                        )
                        logits = c_out["prior_logits"].float()
                        c_n_leg = co["n_legal"]
                        c_mask = (
                            torch.arange(logits.shape[1], device=device).unsqueeze(0)
                            < torch.from_numpy(c_n_leg).to(device=device).unsqueeze(1)
                        )
                        logits = logits.masked_fill(~c_mask, -1e9)
                        if stochastic:
                            probs = torch.softmax(logits, dim=-1)
                            choice = torch.multinomial(probs, 1, generator=gen).squeeze(-1).cpu().numpy()
                        else:
                            choice = logits.argmax(dim=-1).cpu().numpy()
                        c_leg = co["legal_action_id"]
                        actions[c_slots] = np.where(
                            c_n_leg > 0,
                            c_leg[np.arange(len(c_slots)), np.clip(choice, 0, c_leg.shape[1] - 1)],
                            0,
                        )
                        v_step[c_slots] = c_out["value"].float().cpu().numpy()
                        multi_step[c_slots] = c_n_leg >= 2

                    if len(e_slots) > 0:
                        pbank.sync_slots(env, teacher, e_slots, versions, use_bf16, store_cpu=False)
                        eo = env.encode_exit_batch(e_slots)
                        ev_val = teacher.forward_exit(
                            pbank.gather_teacher(e_slots), ws._to_device_dict(eo, device), return_logits=False
                        )
                        v_step[e_slots] = ev_val.float().cpu().numpy()
                        actions[e_slots] = 0

                rews, dones, truncs, _, _ = env.step_all(actions, False)
                for i in act_idx.tolist():
                    ep_actions[i].append(int(actions[i]))
                    ep_rewards[i].append(float(rews[i]))
                    ep_phases[i].append(int(phases[i]))
                    ep_acts[i].append(int(acts[i]))
                    ep_floors[i].append(int(floors[i]))
                    ep_multi[i].append(bool(multi_step[i]))
                    ep_vpred[i].append(float(v_step[i]))
                    if bool(truncs[i]):
                        raise RuntimeError(f"Unexpected truncation on seed {seeds[i]} at step {len(ep_actions[i])}")
                    if bool(dones[i]):
                        active[i] = False
                        ep_won[i] = bool(float(rews[i]) >= float(base_rs.heart_bonus) * 0.5)
                        ep_end_floor[i] = int(floors[i])
        completed_recs = env.drain_completed() if hasattr(env, "drain_completed") else []
        if completed_recs:
            by_seed = {
                int(rec["seed"]): bool(rec.get("heart_win", False))
                for rec in completed_recs
                if isinstance(rec, dict) and "seed" in rec
            }
            for i, s in enumerate(seeds):
                if s in by_seed:
                    ep_won[i] = by_seed[s]

        for i in range(b_size):
            raw_rw_np = np.asarray(ep_rewards[i], dtype=np.float64)
            train_rw_np = apply_terminal_mix_rewards(
                raw_rw_np, heart_bonus=float(base_rs.heart_bonus), terminal_mix=float(terminal_mix)
            )
            episodes.append({
                "seed": int(seeds[i]),
                "actions": np.asarray(ep_actions[i], dtype=np.int32),
                "raw_rewards": raw_rw_np,
                "rewards": train_rw_np,
                "phases": np.asarray(ep_phases[i], dtype=np.int8),
                "acts": np.asarray(ep_acts[i], dtype=np.int8),
                "floors": np.asarray(ep_floors[i], dtype=np.int8),
                "multi_choice": np.asarray(ep_multi[i], dtype=bool),
                "v_pred": np.asarray(ep_vpred[i], dtype=np.float32),
                "mc_returns": compute_exact_mc_returns(train_rw_np),
                "won": bool(ep_won[i]),
                "end_floor": int(ep_end_floor[i]),
            })
    return episodes


def _replay_evaluate_episodes(
    teacher: Any,
    mcfg: Any,
    episodes: list[dict[str, Any]],
    *,
    num_envs: int,
    num_threads: int,
    reward_preset: str,
    device: Any,
) -> list[np.ndarray]:
    """Deterministically replay recorded episodes and return V_pred per episode."""
    import torch
    import sts_v2_native as C
    from sts2.v2 import wmt_stage2 as ws

    _, rcfg = _make_reward_cfg(ws, mcfg, reward_preset)
    use_bf16 = device.type == "cuda"
    out_vpreds: list[np.ndarray] = []

    n_batches = math.ceil(len(episodes) / num_envs)
    for b_idx in range(n_batches):
        batch = episodes[b_idx * num_envs : (b_idx + 1) * num_envs]
        b_size = len(batch)
        env = ws._make_vec_env(
            b_size, ascension=20, base_seed=int(batch[0]["seed"]), num_threads=num_threads,
            reward_config=rcfg, character="ironclad",
        )
        for i, ep in enumerate(batch):
            env.reset_slot(i, int(ep["seed"]))
        pbank = ws.TeacherPrefixBank(b_size, device)

        lens = [len(ep["actions"]) for ep in batch]
        v_bufs = [np.zeros(L, dtype=np.float32) for L in lens]
        step_idx = [0] * b_size
        active = np.ones(b_size, dtype=bool)

        with torch.no_grad():
            while bool(active.any()):
                phases, versions, _, _, _ = env.get_phases_and_versions()
                act_idx = np.nonzero(active)[0].astype(np.int32)
                u_slots = act_idx[phases[act_idx] == C.PHASE_UPPER]
                c_slots = act_idx[phases[act_idx] == C.PHASE_COMBAT]
                e_slots = act_idx[phases[act_idx] == C.PHASE_EXIT_ANCHOR]

                v_step = np.zeros(b_size, dtype=np.float32)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if len(u_slots) > 0:
                        uo = env.encode_upper_batch(u_slots)
                        u_out = teacher.forward_upper(
                            ws._to_device_dict(uo, device), map_max_len=ws._map_max_len_np(uo)
                        )
                        v_step[u_slots] = u_out["value"].float().cpu().numpy()
                    if len(c_slots) > 0:
                        pbank.sync_slots(env, teacher, c_slots, versions, use_bf16, store_cpu=False)
                        co = env.encode_combat_batch(c_slots)
                        c_out = teacher.forward_combat_prior(
                            pbank.gather_teacher(c_slots), ws._to_device_dict(co, device)
                        )
                        v_step[c_slots] = c_out["value"].float().cpu().numpy()
                    if len(e_slots) > 0:
                        pbank.sync_slots(env, teacher, e_slots, versions, use_bf16, store_cpu=False)
                        eo = env.encode_exit_batch(e_slots)
                        ev_val = teacher.forward_exit(
                            pbank.gather_teacher(e_slots), ws._to_device_dict(eo, device), return_logits=False
                        )
                        v_step[e_slots] = ev_val.float().cpu().numpy()

                actions = np.full(b_size, -1, dtype=np.int32)
                for i in act_idx.tolist():
                    t = step_idx[i]
                    expected_ph = int(batch[i]["phases"][t])
                    if int(phases[i]) != expected_ph:
                        raise RuntimeError(
                            f"Replay phase mismatch on seed {batch[i]['seed']} step {t}: "
                            f"got {int(phases[i])} != expected {expected_ph}"
                        )
                    v_bufs[i][t] = v_step[i]
                    actions[i] = int(batch[i]["actions"][t])

                rews, dones, truncs, _, _ = env.step_all(actions, False)
                for i in act_idx.tolist():
                    t = step_idx[i]
                    raw_arr = batch[i].get("raw_rewards", batch[i]["rewards"])
                    exp_rew = float(raw_arr[t])
                    if abs(float(rews[i]) - exp_rew) > 1e-4:
                        raise RuntimeError(
                            f"Replay reward mismatch on seed {batch[i]['seed']} step {t}: "
                            f"got {float(rews[i])} != expected {exp_rew}"
                        )
                    exp_done = (t == lens[i] - 1)
                    if bool(dones[i]) != exp_done or bool(truncs[i]):
                        raise RuntimeError(
                            f"Replay done/trunc mismatch on seed {batch[i]['seed']} step {t}: "
                            f"done={bool(dones[i])} exp={exp_done} trunc={bool(truncs[i])}"
                        )
                    step_idx[i] += 1
                    if exp_done:
                        active[i] = False

        out_vpreds.extend(v_bufs)
    return out_vpreds


def cmd_collect(args: argparse.Namespace) -> None:
    import torch

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    t0 = time.perf_counter()
    teacher, mcfg, ck = _load_teacher(args.ckpt, args.head, device)
    terminal_mix = float(ck.get("terminal_mix", 0.0)) if args.terminal_mix is None else float(args.terminal_mix)
    episodes = _collect_complete_episodes(
        teacher, mcfg,
        games=args.games, eval_seed=args.eval_seed, num_envs=args.num_envs,
        num_threads=args.num_threads, reward_preset=args.reward_preset,
        stochastic=not args.greedy, sample_seed=args.sample_seed, device=device,
        terminal_mix=terminal_mix,
    )
    t_col = time.perf_counter() - t0
    part_a = analyze_fixed_model_targets(episodes, horizon=args.horizon, offset_seed=args.offset_seed)
    part_a["ckpt"] = args.ckpt
    part_a["head"] = args.head
    part_a["eval_seed"] = args.eval_seed
    part_a["stochastic"] = not args.greedy
    part_a["terminal_mix"] = terminal_mix
    part_a["collect_s"] = round(t_col, 2)

    out_pt = Path(args.out_traj)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "ckpt": args.ckpt,
        "head": args.head,
        "eval_seed": args.eval_seed,
        "games": args.games,
        "stochastic": not args.greedy,
        "sample_seed": args.sample_seed,
        "terminal_mix": terminal_mix,
        "horizon": args.horizon,
        "offset_seed": args.offset_seed,
        "episodes": episodes,
    }, out_pt)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(part_a, indent=2) + "\n")
    print(f"COLLECTED {len(episodes)} episodes ({part_a['n_steps']:,} steps, WR={100*part_a['win_rate']:.2f}%) in {t_col:.1f}s")
    print(f"FIXED_MODEL vs MC: {part_a['fixed_model_vs_true_mc']['overall']}")
    for rname, rdata in part_a["regimes"].items():
        t_ov = rdata["target_vs_true_mc"]["overall"]
        m_ov = rdata["model_vs_own_target"]["overall"]
        t_near = rdata["target_vs_true_mc"]["by_dist_to_cut_in_trunc_win"]["dist_0_15"]
        print(
            f"  {rname:18s} | tgt_vs_MC: MAE={t_ov['mae']:.5f} bias={t_ov['signed_bias']:+.5f} "
            f"(dist0-15: MAE={t_near['mae']:.5f} bias={t_near['signed_bias']:+.5f}) | "
            f"val_mae(V_vs_tgt)={m_ov['mae']:.5f}"
        )


def cmd_eval_model(args: argparse.Namespace) -> None:
    import torch

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    blob = torch.load(args.traj, map_location="cpu", weights_only=False)
    episodes = blob["episodes"]
    horizon = int(blob["horizon"])
    offset_seed = int(blob["offset_seed"])
    rng = np.random.default_rng(offset_seed)
    offsets = rng.integers(0, horizon, size=len(episodes)).tolist()

    all_mc = np.concatenate([np.asarray(e["mc_returns"], dtype=np.float64) for e in episodes])
    all_ph = np.concatenate([np.asarray(e["phases"], dtype=np.int8) for e in episodes])
    all_act = np.concatenate([np.asarray(e["acts"], dtype=np.int8) for e in episodes])
    all_rem = np.concatenate([np.arange(len(e["rewards"]) - 1, -1, -1, dtype=np.int32) for e in episodes])
    all_won = np.concatenate([np.full(len(e["rewards"]), bool(e["won"]), dtype=bool) for e in episodes])
    _, trunc_list, dist_list = zip(*[
        compute_chunked_episode_targets(
            np.asarray(e["phases"], dtype=np.int8),
            np.asarray(e["rewards"], dtype=np.float64),
            np.asarray(e["v_pred"], dtype=np.float64),
            np.asarray(e["multi_choice"], dtype=bool),
            horizon=horizon, offset=offsets[i], mode="fullep_mc", lam=1.0,
        )
        for i, e in enumerate(episodes)
    ])
    all_trunc = np.concatenate(trunc_list)
    all_dist = np.concatenate(dist_list)

    result: dict[str, Any] = {
        "label": args.label,
        "ckpt": args.ckpt,
        "traj": args.traj,
        "heads": {},
    }
    for head in args.heads.split(","):
        head = head.strip()
        if not head:
            continue
        t0 = time.perf_counter()
        teacher, mcfg, _ = _load_teacher(args.ckpt, head, device)
        v_list = _replay_evaluate_episodes(
            teacher, mcfg, episodes,
            num_envs=args.num_envs, num_threads=args.num_threads,
            reward_preset=args.reward_preset, device=device,
        )
        all_v = np.concatenate([v.astype(np.float64) for v in v_list])
        common_stats = summarize_errors(
            all_v, all_mc,
            phases=all_ph, acts=all_act, is_trunc_win=all_trunc,
            dist_to_cut=all_dist, steps_to_end=all_rem, won=all_won,
        )
        head_out: dict[str, Any] = {
            "replay_s": round(time.perf_counter() - t0, 2),
            "common_heldout_vs_mc": common_stats,
        }
        if args.also_onpolicy:
            t1 = time.perf_counter()
            own_eps = _collect_complete_episodes(
                teacher, mcfg,
                games=len(episodes), eval_seed=int(blob["eval_seed"]), num_envs=args.num_envs,
                num_threads=args.num_threads, reward_preset=args.reward_preset,
                stochastic=bool(blob["stochastic"]), sample_seed=int(blob["sample_seed"]), device=device,
                terminal_mix=float(blob.get("terminal_mix", 0.0)),
            )
            own_part = analyze_fixed_model_targets(own_eps, horizon=horizon, offset_seed=offset_seed)
            head_out["onpolicy_s"] = round(time.perf_counter() - t1, 2)
            head_out["onpolicy_win_rate"] = own_part["win_rate"]
            head_out["onpolicy_avg_return"] = own_part["avg_return_mc_ep0"]
            head_out["onpolicy_vs_own_mc"] = own_part["fixed_model_vs_true_mc"]
        result["heads"][head] = head_out
        ov = common_stats["overall"]
        near = common_stats["by_dist_to_cut_in_trunc_win"]["dist_0_15"]
        print(
            f"[{args.label} | {head}] COMMON vs MC: MAE={ov['mae']:.5f} RMSE={ov['rmse']:.5f} "
            f"bias={ov['signed_bias']:+.5f} EV={ov['ev']:.5f} | trunc_dist0-15: MAE={near['mae']:.5f} bias={near['signed_bias']:+.5f}"
        )
        if args.also_onpolicy:
            oop = head_out["onpolicy_vs_own_mc"]["overall"]
            print(
                f"  OWN ON-POLICY (WR={100*head_out['onpolicy_win_rate']:.2f}%, ret={head_out['onpolicy_avg_return']:.4f}): "
                f"MAE={oop['mae']:.5f} bias={oop['signed_bias']:+.5f} EV={oop['ev']:.5f}"
            )

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="GAE lambda & bootstrap-error audit")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect")
    c.add_argument("--ckpt", required=True)
    c.add_argument("--head", default="raw", choices=["raw", "ema"])
    c.add_argument("--games", type=int, default=256)
    c.add_argument("--eval-seed", type=int, default=870000000001)
    c.add_argument("--sample-seed", type=int, default=2026121977)
    c.add_argument("--greedy", action="store_true")
    c.add_argument("--num-envs", type=int, default=128)
    c.add_argument("--num-threads", type=int, default=16)
    c.add_argument("--reward-preset", default="ad_ladder_v1")
    c.add_argument("--terminal-mix", type=float, default=None, help="Override checkpoint terminal_mix (default: read from ckpt)")
    c.add_argument("--horizon", type=int, default=256)
    c.add_argument("--offset-seed", type=int, default=20261219)
    c.add_argument("--device", default="cuda:0")
    c.add_argument("--out-traj", required=True)
    c.add_argument("--out-json", required=True)

    e = sub.add_parser("eval-model")
    e.add_argument("--label", required=True)
    e.add_argument("--ckpt", required=True)
    e.add_argument("--traj", required=True)
    e.add_argument("--heads", default="raw,ema")
    e.add_argument("--num-envs", type=int, default=128)
    e.add_argument("--num-threads", type=int, default=16)
    e.add_argument("--reward-preset", default="ad_ladder_v1")
    e.add_argument("--also-onpolicy", action="store_true")
    e.add_argument("--device", default="cuda:0")
    e.add_argument("--out-json", required=True)

    args = p.parse_args()
    if args.cmd == "collect":
        cmd_collect(args)
    else:
        cmd_eval_model(args)


if __name__ == "__main__":
    main()
