"""Frozen whole-game evaluation for sts2.v2 (no-search, fixed-MCTS, or learned adaptive)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn.functional as F

import sts_v2_native as C
from .config import ModelConfig, RewardSettings, SearchConfig, TrainConfig
from .model import AgentV2, load_v2_checkpoint_agent
from .probes import run_resource_value_probes
from .rollout import RoomPrefixBank, _to_device_dict, run_batched_mcts, score_upper_lookahead_batch


def _make_vec_env(
    num_envs: int,
    *,
    ascension: int,
    base_seed: int,
    num_threads: int,
    reward_config,
    character: str,
):
    try:
        return C.VecStsEnv(
            num_envs,
            ascension=ascension,
            base_seed=base_seed,
            num_threads=num_threads,
            reward_config=reward_config,
            character=character,
        )
    except TypeError:
        if character != "ironclad":
            raise RuntimeError(
                f"Loaded sts_v2_native extension does not support character={character!r}; rebuild v22 native extension."
            )
        return C.VecStsEnv(
            num_envs,
            ascension=ascension,
            base_seed=base_seed,
            num_threads=num_threads,
            reward_config=reward_config,
        )


@torch.no_grad()
def evaluate_checkpoint(
    ckpt_path: Path,
    *,
    games: int = 128,
    slots: int = 64,
    ascension: int = 20,
    seed: int = 20271201,
    mode: str = "fixed-mcts",   # "no-search" | "fixed-mcts" | "adaptive"
    normal_worlds: int = 4,
    normal_sims: int = 16,
    boss_worlds: int = 8,
    boss_sims: int = 20,
    adaptive_t1: float = 0.35,  # P(search) threshold for Tier 1 (quick)
    adaptive_t2: float = 0.43,  # Tier 2 threshold (on P(search) for legacy, P(t2) for p2_thresh)
    adaptive_rule: str = "legacy",  # "legacy" | "argmax" | "p2_thresh"
    budget_tiers_override: tuple[tuple[int, int], ...] | None = None,
    vl_batch: int | None = None,
    temperature: float = 0.0,   # 0.0 = argmax greedy
    use_teacher_exit: bool = False,
    robust_q_norm: bool = False,
    root_prior_mix: float = 0.0,
    upper_lookahead: bool = False,
    upper_lookahead_blend: float = 0.5,
    override_upper_slot_invariant: bool | None = None,
    character: str | None = None,
    num_threads: int = 16,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict:
    device = torch.device(device_str)
    agent, ckpt, mcfg, char = load_v2_checkpoint_agent(
        ckpt_path,
        device,
        character=character,
        override_upper_slot_invariant=override_upper_slot_invariant,
    )
    tiers = budget_tiers_override if budget_tiers_override is not None else mcfg.budget_tiers
    if adaptive_rule not in ("legacy", "argmax", "p2_thresh"):
        raise ValueError(f"unsupported adaptive_rule: {adaptive_rule!r}")
    if mode == "adaptive":
        if len(tiers) != len(mcfg.budget_tiers):
            raise ValueError(
                f"budget_tiers_override length ({len(tiers)}) must match checkpoint budget_tiers ({len(mcfg.budget_tiers)})"
            )
        if adaptive_rule in ("legacy", "p2_thresh"):
            if len(tiers) < 3:
                raise ValueError(
                    f"adaptive_rule={adaptive_rule!r} requires at least 3 budget tiers, got {len(tiers)}"
                )
            for name, val in (("adaptive_t1", adaptive_t1), ("adaptive_t2", adaptive_t2)):
                if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                    raise ValueError(f"{name} must be finite in [0, 1], got {val!r}")
    if int(agent.teacher.player_flt_dim) > int(C.PLAYER_FLT_DIM):
        raise RuntimeError(
            f"Checkpoint requires player_flt_dim={agent.teacher.player_flt_dim}, "
            f"but loaded sts_v2_native only provides C.PLAYER_FLT_DIM={C.PLAYER_FLT_DIM}; rebuild native extension."
        )
    scfg = SearchConfig(use_teacher_exit_value=use_teacher_exit)
    if vl_batch is not None:
        if type(vl_batch) is not int or vl_batch < 1:
            raise ValueError(f"vl_batch must be a positive integer, got {vl_batch!r}")
        scfg.vl_batch = vl_batch
    cfg = TrainConfig(model=mcfg, search=scfg, use_bf16=(device.type == "cuda"))

    rc = C.RewardConfig()
    rc.enable_act4 = True
    rc.force_last_chance_keys = True
    # Frozen evaluation always uses vanilla game rules (never copies heavenly_punishment from training ckpt).
    if hasattr(rc, "heavenly_punishment"):
        rc.heavenly_punishment = False
    r_raw = ckpt.get("config", {}).get("reward", {})
    if isinstance(r_raw, dict):
        for fld in ("floor_reward", "act1_bonus", "act2_bonus", "act3_bonus", "key_bonus", "act4_entry_bonus", "heart_bonus"):
            if fld in r_raw:
                setattr(rc, fld, float(r_raw[fld]))

    B = min(slots, games)
    env = _make_vec_env(B, ascension=ascension, base_seed=seed, num_threads=num_threads, reward_config=rc, character=char)
    scratch_env = _make_vec_env(256, ascension=ascension, base_seed=seed + 500001, num_threads=num_threads, reward_config=rc, character=char) if upper_lookahead else None
    cs_env = _make_vec_env(256, ascension=ascension, base_seed=seed + 600001, num_threads=num_threads, reward_config=rc, character=char) if upper_lookahead else None
    for i in range(B):
        env.reset_slot(i, seed + i)
    next_game_seed = seed + B

    mc = C.MctsConfig()
    mc.vl_batch = scfg.vl_batch
    mc.vl_penalty = scfg.vl_penalty
    mc.robust_q_norm = robust_q_norm
    mc.root_prior_mix = root_prior_mix
    mcts = C.BatchedMctsEngine(mc)
    prefix_bank = RoomPrefixBank(B, device)
    rng = np.random.default_rng(seed + 99991)
    action_rng = torch.Generator(device=device).manual_seed(seed)
    use_bf16 = device.type == "cuda"

    finished_slots = np.zeros(B, dtype=bool)
    completed: list[dict] = []
    tot_actions = 0
    exit_anchors = 0
    tot_combat_roots = 0
    tot_mid_evals = 0
    tot_exit_evals = 0
    upper_la_calls = 0
    upper_la_changed = 0
    tier_counts = [0] * max(3, len(mcfg.budget_tiers))
    t0 = time.perf_counter()

    while len(completed) < games:
        phases, versions, _, _, _ = env.get_phases_and_versions()
        actions = np.full(B, -1, dtype=np.int32)
        active = ~finished_slots
        # Active exit anchor slots take dummy action 0
        actions[active & (phases == C.PHASE_EXIT_ANCHOR)] = 0

        # Upper
        u_ids = np.where(active & (phases == C.PHASE_UPPER))[0].astype(np.int32)
        if len(u_ids) > 0:
            u_obs = env.encode_upper_batch(u_ids)
            u_t = _to_device_dict(u_obs, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                u_out = agent.teacher.forward_upper(u_t)
            logits = u_out["logits"].float()
            if temperature <= 1e-6:
                choice = logits.argmax(dim=-1).cpu().numpy()
            else:
                probs = F.softmax(logits / temperature, dim=-1) * u_out["legal_mask"].float()
                choice = torch.multinomial(probs, 1, generator=action_rng).squeeze(-1).cpu().numpy()
            la_k_list: list[int] = []
            la_src: list[int] = []
            la_legs: list[list[int]] = []
            la_nonces: list[int] = []
            for k, sid in enumerate(u_ids):
                nl = int(u_obs["n_legal"][k])
                la = u_obs["legal_action_id"][k, :nl].tolist()
                actions[sid] = int(la[int(choice[k])])
                if upper_lookahead and 2 <= nl <= 24:
                    la_k_list.append(k)
                    la_src.append(int(sid))
                    la_legs.append(la)
                    la_nonces.append(int(rng.integers(1, 2**62)))
            if la_k_list:
                assert scratch_env is not None and cs_env is not None
                q_list = score_upper_lookahead_batch(
                    env, scratch_env, cs_env, agent,
                    la_src, la_legs, la_nonces, device, use_bf16,
                )
                for k, la, q1 in zip(la_k_list, la_legs, q_list):
                    sid = int(u_ids[k])
                    pi_idx = int(choice[k])
                    upper_la_calls += 1
                    if upper_lookahead_blend >= 0.999:
                        best_idx = int(np.argmax(q1))
                    else:
                        nl = len(la)
                        lp = F.log_softmax(logits[k, :nl], dim=-1).cpu().numpy()
                        q_norm = (q1 - q1.mean()) / (q1.std() + 1e-6)
                        best_idx = int(np.argmax(upper_lookahead_blend * q_norm + (1.0 - upper_lookahead_blend) * lp))
                    if best_idx != pi_idx:
                        upper_la_changed += 1
                    actions[sid] = int(la[best_idx])

        # Combat
        c_ids = np.where(active & (phases == C.PHASE_COMBAT))[0].astype(np.int32)
        if len(c_ids) > 0:
            prefix_bank.sync_slots(env, agent, c_ids, versions, use_bf16)
            cb_obs = env.encode_combat_batch(c_ids)
            cb_t = _to_device_dict(cb_obs, device)
            t_pref = prefix_bank.gather_teacher(c_ids)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                prior_out = agent.teacher.forward_combat_prior(t_pref, cb_t)

            B_c = len(c_ids)
            max_leg = cb_obs["legal_action_id"].shape[1]
            multi = cb_obs["n_legal"] >= 2
            tot_combat_roots += int(multi.sum())
            sf_np = np.zeros((B_c, max_leg, C.SEARCH_FEAT_DIM), dtype=np.float32)

            if mode != "no-search" and multi.any():
                worlds = np.zeros(B_c, dtype=np.int32)
                sims = np.zeros(B_c, dtype=np.int32)
                is_boss = cb_obs["player_flt"][:, 18] > 0.5
                is_elite = cb_obs["player_flt"][:, 19] > 0.5
                if mode == "adaptive":
                    b_logits = agent.teacher.forward_budget(
                        prior_out["root_summary"], prior_out["prior_logits"], prior_out["legal_mask"],
                        prior_out["value"], prior_out["value_std"],
                        torch.from_numpy(is_boss).to(device), torch.from_numpy(is_elite).to(device),
                    )
                    b_probs = F.softmax(b_logits.float(), dim=-1).cpu().numpy()
                    p_search = 1.0 - b_probs[:, 0]
                    p_t2 = b_probs[:, 2] if adaptive_rule == "p2_thresh" else None
                    for k in range(B_c):
                        if not multi[k]:
                            continue
                        if adaptive_rule == "argmax":
                            ti = int(np.argmax(b_probs[k]))
                        elif adaptive_rule == "p2_thresh":
                            assert p_t2 is not None
                            if p_t2[k] >= adaptive_t2:
                                ti = 2
                            elif p_search[k] >= adaptive_t1:
                                ti = 1
                            else:
                                ti = 0
                        else:
                            if p_search[k] >= adaptive_t2:
                                ti = 2
                            elif p_search[k] >= adaptive_t1:
                                ti = 1
                            else:
                                ti = 0
                        tier_counts[ti] += 1
                        worlds[k], sims[k] = tiers[ti]
                else:
                    for k in range(B_c):
                        if not multi[k]:
                            continue
                        if is_boss[k]:
                            worlds[k], sims[k] = boss_worlds, boss_sims
                            tier_counts[2] += 1
                        else:
                            worlds[k], sims[k] = normal_worlds, normal_sims
                            tier_counts[1] += 1
                if ((worlds > 0) & (sims > 0)).any():
                    sf_np, _, _, _, _, cnts = run_batched_mcts(
                        env, mcts, agent, prefix_bank, c_ids, prior_out,
                        worlds, sims, int(rng.integers(1, 2**62)), cfg, device,
                    )
                    tot_mid_evals += int(cnts["mcts_mid_evals"])
                    tot_exit_evals += int(cnts["mcts_exit_evals"])

            sf_t = torch.from_numpy(sf_np).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                post_logits = agent.teacher.forward_combat_fusion(
                    prior_out["action_hidden"], prior_out["prior_logits"],
                    prior_out["root_summary"], sf_t, prior_out["legal_mask"],
                )
            if temperature <= 1e-6:
                choice = post_logits.argmax(dim=-1).cpu().numpy()
            else:
                probs = F.softmax(post_logits / temperature, dim=-1) * prior_out["legal_mask"].float()
                choice = torch.multinomial(probs, 1, generator=action_rng).squeeze(-1).cpu().numpy()
            for k, sid in enumerate(c_ids):
                actions[sid] = int(cb_obs["legal_action_id"][k, int(choice[k])])

        # Step all slots without auto-reset so finished slots stop cleanly
        _, dones, truncs, _, _ = env.step_all(actions, False)
        tot_actions += len(u_ids) + len(c_ids)
        exit_anchors += int(np.count_nonzero(active & (phases == C.PHASE_EXIT_ANCHOR)))

        ended = np.where(active & ((dones != 0) | (truncs != 0)))[0]
        if len(ended) > 0:
            recs = env.drain_completed()
            completed.extend(recs)
            for sid in ended:
                if next_game_seed < seed + games:
                    env.reset_slot(int(sid), next_game_seed)
                    next_game_seed += 1
                else:
                    finished_slots[sid] = True

    elapsed = time.perf_counter() - t0
    beh = env.drain_behavior_counters()
    probes = run_resource_value_probes(agent, device, use_bf16=use_bf16, n_seeds=32, character=char)

    completed = completed[:games]
    n_g = max(1, len(completed))
    hw = sum(e["heart_win"] for e in completed)
    a3 = sum(e["act3_clear"] for e in completed)
    a4 = sum(e["act4_entry"] for e in completed)
    a1 = sum(1 for e in completed if e["end_act"] >= 2)
    a2 = sum(1 for e in completed if e["end_act"] >= 3)
    floors = np.array([e["end_floor"] for e in completed], dtype=np.float32) if completed else np.zeros(1, dtype=np.float32)
    beh_rates = {
        "camp_smith_rate": beh["camp_both_smith"] / max(1, beh["camp_both_opp"]),
        "camp_fullhp_smith_rate": beh["camp_fullhp_smith"] / max(1, beh["camp_fullhp_opp"]),
        "gold_rate": beh["gold_taken"] / max(1, beh["gold_opp"]),
        "relic_rate": beh["relic_taken"] / max(1, beh["relic_opp"]),
        "potion_rate": beh["potion_taken"] / max(1, beh["potion_opp"]),
        "card_skip_rate": beh["card_skipped"] / max(1, beh["card_opp"]),
    }
    return {
        "checkpoint": str(ckpt_path),
        "character": char,
        "round": int(ckpt["round"]),
        "ascension": ascension,
        "mode": mode,
        "games": len(completed),
        "seed_start": seed,
        "elapsed_sec": elapsed,
        "heart_wins": hw,
        "heart_win_rate": hw / n_g,
        "act4_entries": a4,
        "act4_entry_rate": a4 / n_g,
        "act3_clears": a3,
        "act3_clear_rate": a3 / n_g,
        "act2_clears": a2,
        "act2_clear_rate": a2 / n_g,
        "act1_clears": a1,
        "act1_clear_rate": a1 / n_g,
        "avg_floor": float(floors.mean()),
        "floor_p50": float(np.percentile(floors, 50)),
        "floor_p90": float(np.percentile(floors, 90)),
        "floor_max": int(floors.max()),
        "avg_keys": sum(e["keys"] for e in completed) / n_g,
        "avg_reward": sum(e["total_reward"] for e in completed) / n_g,
        "total_actions": tot_actions,
        "exit_anchors": exit_anchors,
        "simulator_transitions": tot_actions + exit_anchors,
        "combat_roots": tot_combat_roots,
        "avg_evals_per_root": (tot_mid_evals + tot_exit_evals) / max(1, tot_combat_roots),
        "budget_tier_counts": tier_counts,
        "adaptive_rule": adaptive_rule if mode == "adaptive" else None,
        "adaptive_t1": adaptive_t1 if mode == "adaptive" else None,
        "adaptive_t2": adaptive_t2 if mode == "adaptive" else None,
        "budget_tiers": [list(t) for t in tiers] if mode == "adaptive" else None,
        "vl_batch": scfg.vl_batch,
        "upper_lookahead": upper_lookahead,
        "upper_lookahead_blend": upper_lookahead_blend if upper_lookahead else 0.0,
        "upper_lookahead_calls": upper_la_calls,
        "upper_lookahead_changed": upper_la_changed,
        "behavior_rates": beh_rates,
        "behavior": beh,
        "probes": probes,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Frozen whole-game A20+Heart evaluation (sts2.v2)")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--games", type=int, default=128)
    p.add_argument("--slots", type=int, default=64)
    p.add_argument("--ascension", type=int, default=20)
    p.add_argument("--seed", type=int, default=20271201)
    p.add_argument("--mode", choices=["no-search", "fixed-mcts", "adaptive", "all"], default="fixed-mcts")
    p.add_argument("--normal-worlds", type=int, default=4)
    p.add_argument("--normal-sims", type=int, default=16)
    p.add_argument("--boss-worlds", type=int, default=8)
    p.add_argument("--boss-sims", type=int, default=20)
    p.add_argument("--adaptive-t1", type=float, default=0.35)
    p.add_argument("--adaptive-t2", type=float, default=0.43)
    p.add_argument("--adaptive-rule", choices=["legacy", "argmax", "p2_thresh"], default="legacy")
    p.add_argument("--budget-tiers", type=str, default=None, help="Override adaptive tiers, e.g. '0x0,2x16,4x32'")
    p.add_argument("--vl-batch", type=int, default=None)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--use-teacher-exit", action="store_true")
    p.add_argument("--robust-q-norm", action="store_true")
    p.add_argument("--root-prior-mix", type=float, default=0.0)
    p.add_argument("--upper-lookahead", action="store_true")
    p.add_argument("--upper-lookahead-blend", type=float, default=0.5)
    p.add_argument("--override-upper-slot-invariant", action="store_true")
    p.add_argument("--character", choices=["ironclad", "silent", "defect", "watcher"], default=None)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()

    tiers_override = None
    if args.budget_tiers is not None:
        parsed: list[tuple[int, int]] = []
        for tok in args.budget_tiers.split(","):
            w_s, s_s = tok.strip().lower().split("x", 1)
            w_i, s_i = int(w_s), int(s_s)
            if w_i < 0 or s_i < 0:
                raise ValueError(f"invalid budget tier {tok!r}")
            parsed.append((w_i, s_i))
        tiers_override = tuple(parsed)

    modes = ["no-search", "fixed-mcts", "adaptive"] if args.mode == "all" else [args.mode]
    results = []
    for m in modes:
        res = evaluate_checkpoint(
            args.checkpoint,
            games=args.games,
            slots=args.slots,
            ascension=args.ascension,
            seed=args.seed,
            mode=m,
            normal_worlds=args.normal_worlds,
            normal_sims=args.normal_sims,
            boss_worlds=args.boss_worlds,
            boss_sims=args.boss_sims,
            adaptive_t1=args.adaptive_t1,
            adaptive_t2=args.adaptive_t2,
            adaptive_rule=args.adaptive_rule,
            budget_tiers_override=tiers_override,
            vl_batch=args.vl_batch,
            temperature=args.temperature,
            use_teacher_exit=args.use_teacher_exit,
            robust_q_norm=args.robust_q_norm,
            root_prior_mix=args.root_prior_mix,
            upper_lookahead=args.upper_lookahead,
            upper_lookahead_blend=args.upper_lookahead_blend,
            override_upper_slot_invariant=True if args.override_upper_slot_invariant else None,
            character=args.character,
            num_threads=args.num_threads,
        )
        results.append(res)
    payload = results[0] if len(results) == 1 else {"checkpoint": str(args.checkpoint), "modes": {r["mode"]: r for r in results}}
    txt = json.dumps(payload, indent=2)
    print(txt, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt)


if __name__ == "__main__":
    main()
