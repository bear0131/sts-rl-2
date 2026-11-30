"""Upper-level (overworld/macro) diagnostic & decomposition evaluation suite (Wish 3).

Provides four principled, zero-heuristic, zero-leakage evaluations for sparse long-horizon
overworld decisions (map pathing, card drafting/skipping, campfire rest/smith/recall,
shop buying/removing, treasure relic vs key, boss relics, events):

1. `cross-play`: Factorized (Upper_A x Combat_B) evaluation isolating pure upper vs combat
   gains across checkpoints (including a `random` upper baseline).
2. `audit`: Per-screen behavioral breakdown + leak-free redeterminized 1-step Critic-vs-Actor
   regret audit (`Q_1step(s, a) = r + V(s')`), separating Actor Lag from Critic Blindness.
3. `lookahead`: Whole-game comparison of standard `pi_upper` vs leak-free redeterminized
   1-step Upper Critic Lookahead (`argmax_a [r + V(s')]`, resolving 2-step `CARD_SELECT`
   follow-ups like Campfire Smith and Shop Remove).
4. `counterfactual`: Real-rollout counterfactual A/B fork probes on actual mid-run states
   (e.g. Full-HP Smith vs Rest, Act 1 Chest Relic vs Sapphire, Shop Remove vs Normal,
   Act 2 Card Skip vs Normal), comparing TRUE realized floor/act-clear deltas against
   Critic predicted `dV` and Actor probability `P(a)`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import sts_v2_native as C
from .config import ModelConfig, SearchConfig, TrainConfig
from .model import AgentV2
from .rollout import (
    SCREEN_CARD_SELECT,
    RoomPrefixBank,
    _to_device_dict,
    eval_slot_values,
    run_batched_mcts,
    score_upper_lookahead_batch,
)

# Upper action ranges matching src/v2/obs_v21.h & ScreenState in GameContext.h
UPPER_SHOP_CARD = 49
UPPER_SHOP_RELIC = 56
UPPER_SHOP_POTION = 59
UPPER_SHOP_REMOVE = 62
SCREEN_SHOP_ROOM = 8


def _load_agent(ckpt_path: Path, device: torch.device) -> tuple[AgentV2, dict[str, Any], ModelConfig]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m_raw = dict(ckpt["config"]["model"])
    if "budget_tiers" in m_raw:
        m_raw["budget_tiers"] = tuple(tuple(x) for x in m_raw["budget_tiers"])
    mcfg = ModelConfig(**m_raw)
    agent = AgentV2(mcfg).to(device)
    agent.load_state_dict(ckpt["agent"])
    agent.eval()
    return agent, ckpt, mcfg


def _make_reward_cfg(ckpt: dict[str, Any]) -> Any:
    rc = C.RewardConfig()
    rc.enable_act4 = True
    rc.force_last_chance_keys = True
    r_raw = ckpt.get("config", {}).get("reward", {})
    if isinstance(r_raw, dict):
        for fld in ("floor_reward", "act1_bonus", "act2_bonus", "act3_bonus",
                    "key_bonus", "act4_entry_bonus", "heart_bonus"):
            if fld in r_raw:
                setattr(rc, fld, float(r_raw[fld]))
    return rc


def _classify_upper_screen(uo: dict[str, np.ndarray], row: int, st: dict[str, Any]) -> str:
    nl = int(uo["n_legal"][row])
    la = uo["legal_action_id"][row, :nl].tolist()
    screen = int(uo["run_int"][row, 3])
    if any(C.UPPER_MAP <= a < C.UPPER_MAP + 7 for a in la):
        return "MAP"
    if any(C.UPPER_CAMPFIRE <= a < C.UPPER_CAMPFIRE + 6 for a in la):
        if st["hp"] >= st["max_hp"]:
            return "CAMPFIRE_FULLHP_RECALL" if (C.UPPER_CAMPFIRE + 2 in la) else "CAMPFIRE_FULLHP"
        return "CAMPFIRE_DMG"
    if C.UPPER_REWARD_SKIP in la:
        return f"CARD_REWARD_A{st['act']}"
    if C.UPPER_REWARD_KEY in la and any(C.UPPER_REWARD_RELIC <= a < C.UPPER_REWARD_RELIC + 3 for a in la):
        return f"CHEST_SAPPHIRE_A{st['act']}"
    if any(C.UPPER_BOSS_RELIC <= a < C.UPPER_BOSS_RELIC + 3 for a in la):
        return "BOSS_RELIC"
    if any(UPPER_SHOP_CARD <= a <= UPPER_SHOP_REMOVE for a in la) or (screen == SCREEN_SHOP_ROOM and C.UPPER_PROCEED in la):
        return "SHOP"
    if any(C.UPPER_CHEST <= a < C.UPPER_CHEST + 2 for a in la):
        return "CHEST_OPEN"
    if any(C.UPPER_EVENT <= a < C.UPPER_EVENT + 10 for a in la):
        return "EVENT"
    if any(C.UPPER_NEOW <= a < C.UPPER_NEOW + 4 for a in la):
        return "NEOW"
    if any(C.UPPER_GRID_PICK <= a < C.UPPER_GRID_PICK + 96 for a in la):
        return "CARD_SELECT"
    return "REWARD_OTHER"


@torch.no_grad()
def _score_upper_candidates_1step(
    env: Any,
    scratch_env: Any,
    cs_env: Any,
    agent: AgentV2,
    src_slot: int,
    legal_actions: list[int],
    rng_nonce: int,
    device: torch.device,
    use_bf16: bool,
    resolve_card_select: bool = True,
) -> np.ndarray:
    """Compute leak-free redeterminized 1-step Bellman lookahead Q_1step(s, a) = r + V(s')
    via shared batched `score_upper_lookahead_batch` (with 2-step `CARD_SELECT` value resolution!).
    """
    return score_upper_lookahead_batch(
        env, scratch_env, cs_env, agent,
        [int(src_slot)], [list(legal_actions)], [int(rng_nonce)],
        device, use_bf16,
        resolve_card_select=resolve_card_select,
    )[0]


@torch.no_grad()
def _combat_choose_actions(
    env: Any,
    combat_agent: AgentV2,
    mcfg: ModelConfig,
    mcts: Any,
    prefix_bank: RoomPrefixBank,
    c_ids: np.ndarray,
    versions: np.ndarray,
    combat_mode: str,
    normal_worlds: int,
    normal_sims: int,
    boss_worlds: int,
    boss_sims: int,
    rng: np.random.Generator,
    cfg: TrainConfig,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    prefix_bank.sync_slots(env, combat_agent, c_ids, versions, use_bf16)
    cb_obs = env.encode_combat_batch(c_ids)
    cb_t = _to_device_dict(cb_obs, device)
    t_pref = prefix_bank.gather_teacher(c_ids)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        prior_out = combat_agent.teacher.forward_combat_prior(t_pref, cb_t)

    B_c = len(c_ids)
    max_leg = cb_obs["legal_action_id"].shape[1]
    multi = cb_obs["n_legal"] >= 2
    sf_np = np.zeros((B_c, max_leg, C.SEARCH_FEAT_DIM), dtype=np.float32)

    if combat_mode != "no-search" and multi.any():
        worlds = np.zeros(B_c, dtype=np.int32)
        sims = np.zeros(B_c, dtype=np.int32)
        is_boss = cb_obs["player_flt"][:, 18] > 0.5
        for k in range(B_c):
            if not multi[k]:
                continue
            if is_boss[k]:
                worlds[k], sims[k] = boss_worlds, boss_sims
            else:
                worlds[k], sims[k] = normal_worlds, normal_sims
        if ((worlds > 0) & (sims > 0)).any():
            sf_np, _, _, _, _, _ = run_batched_mcts(
                env, mcts, combat_agent, prefix_bank, c_ids, prior_out,
                worlds, sims, int(rng.integers(1, 2**62)), cfg, device,
            )

    sf_t = torch.from_numpy(sf_np).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
        post_logits = combat_agent.teacher.forward_combat_fusion(
            prior_out["action_hidden"], prior_out["prior_logits"],
            prior_out["root_summary"], sf_t, prior_out["legal_mask"],
        )
    choice = post_logits.argmax(dim=-1).cpu().numpy()
    out = np.empty(B_c, dtype=np.int32)
    for k in range(B_c):
        out[k] = int(cb_obs["legal_action_id"][k, int(choice[k])])
    return out


def _summarize_completed(completed: list[dict[str, Any]], beh: dict[str, int]) -> dict[str, Any]:
    n = max(1, len(completed))
    floors = np.array([e["end_floor"] for e in completed], dtype=np.float32) if completed else np.zeros(1)
    return {
        "games": len(completed),
        "heart_wins": sum(e["heart_win"] for e in completed),
        "act4_entries": sum(e["act4_entry"] for e in completed),
        "act3_clears": sum(e["act3_clear"] for e in completed),
        "act2_clears": sum(1 for e in completed if e["end_act"] >= 3),
        "act1_clears": sum(1 for e in completed if e["end_act"] >= 2),
        "act1_clear_rate": sum(1 for e in completed if e["end_act"] >= 2) / n,
        "act2_clear_rate": sum(1 for e in completed if e["end_act"] >= 3) / n,
        "act3_clear_rate": sum(e["act3_clear"] for e in completed) / n,
        "heart_win_rate": sum(e["heart_win"] for e in completed) / n,
        "avg_floor": float(floors.mean()),
        "floor_p50": float(np.percentile(floors, 50)),
        "floor_p90": float(np.percentile(floors, 90)),
        "floor_max": int(floors.max()),
        "avg_keys": sum(e["keys"] for e in completed) / n,
        "avg_reward": sum(e["total_reward"] for e in completed) / n,
        "behavior_rates": {
            "camp_smith_rate": beh["camp_both_smith"] / max(1, beh["camp_both_opp"]),
            "camp_fullhp_smith_rate": beh["camp_fullhp_smith"] / max(1, beh["camp_fullhp_opp"]),
            "gold_rate": beh["gold_taken"] / max(1, beh["gold_opp"]),
            "relic_rate": beh["relic_taken"] / max(1, beh["relic_opp"]),
            "potion_rate": beh["potion_taken"] / max(1, beh["potion_opp"]),
            "card_skip_rate": beh["card_skipped"] / max(1, beh["card_opp"]),
        },
        "behavior": beh,
    }


@torch.no_grad()
def eval_cross_play(
    upper_ckpt: str | Path,   # path or "random"
    combat_ckpt: Path,
    *,
    games: int = 128,
    slots: int = 64,
    ascension: int = 20,
    seed: int = 20271201,
    combat_mode: str = "no-search",
    upper_lookahead: bool = False,
    lookahead_blend: float = 1.0,  # 1.0 = pure argmax Q_1step; <1 mixes logp + Q_1step
    num_threads: int = 16,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict[str, Any]:
    """Run (Upper x Combat) whole-game evaluation, optionally with leak-free 1-step Upper Lookahead."""
    device = torch.device(device_str)
    use_bf16 = device.type == "cuda"
    combat_agent, combat_raw, c_mcfg = _load_agent(combat_ckpt, device)
    is_random_upper = str(upper_ckpt).lower() == "random"
    if is_random_upper:
        upper_agent = None
    elif Path(upper_ckpt).resolve() == combat_ckpt.resolve():
        upper_agent = combat_agent
    else:
        upper_agent, _, _ = _load_agent(Path(upper_ckpt), device)

    scfg = SearchConfig()
    cfg = TrainConfig(model=c_mcfg, search=scfg, use_bf16=use_bf16)
    rc = _make_reward_cfg(combat_raw)

    B = min(slots, games)
    max_scratch = 24
    env = C.VecStsEnv(B, ascension=ascension, base_seed=seed, num_threads=num_threads, reward_config=rc)
    scratch_env = C.VecStsEnv(256, ascension=ascension, base_seed=seed + 500001, num_threads=num_threads, reward_config=rc) if upper_lookahead else None
    cs_env = C.VecStsEnv(256, ascension=ascension, base_seed=seed + 600001, num_threads=num_threads, reward_config=rc) if upper_lookahead else None
    for i in range(B):
        env.reset_slot(i, seed + i)
    next_seed = seed + B

    mc = C.MctsConfig()
    mc.vl_batch = scfg.vl_batch
    mc.vl_penalty = scfg.vl_penalty
    mcts = C.BatchedMctsEngine(mc)
    prefix_bank = RoomPrefixBank(B, device)
    rng = np.random.default_rng(seed + 77777)

    done_slot = np.zeros(B, dtype=bool)
    completed: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    lookahead_calls = 0
    lookahead_changed = 0

    while len(completed) < games:
        phases, versions, _, _, _ = env.get_phases_and_versions()
        actions = np.full(B, -1, dtype=np.int32)
        active = ~done_slot
        actions[active & (phases == C.PHASE_EXIT_ANCHOR)] = 0

        u_ids = np.where(active & (phases == C.PHASE_UPPER))[0].astype(np.int32)
        if len(u_ids) > 0:
            u_obs = env.encode_upper_batch(u_ids)
            if is_random_upper:
                for k, sid in enumerate(u_ids):
                    nl = int(u_obs["n_legal"][k])
                    actions[sid] = int(u_obs["legal_action_id"][k, int(rng.integers(0, nl))])
            else:
                assert upper_agent is not None
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u_out = upper_agent.teacher.forward_upper(_to_device_dict(u_obs, device))
                logits = u_out["logits"].float()
                pi_choice = logits.argmax(dim=-1).cpu().numpy()

                la_k_list: list[int] = []
                la_src: list[int] = []
                la_legs: list[list[int]] = []
                la_nonces: list[int] = []
                for k, sid in enumerate(u_ids):
                    nl = int(u_obs["n_legal"][k])
                    la = u_obs["legal_action_id"][k, :nl].tolist()
                    pi_idx = int(pi_choice[k])
                    actions[sid] = int(la[pi_idx])
                    if upper_lookahead and 2 <= nl <= max_scratch:
                        la_k_list.append(k)
                        la_src.append(int(sid))
                        la_legs.append(la)
                        la_nonces.append(int(rng.integers(1, 2**62)))

                if la_k_list:
                    assert scratch_env is not None and cs_env is not None
                    q_list = score_upper_lookahead_batch(
                        env, scratch_env, cs_env, upper_agent,
                        la_src, la_legs, la_nonces, device, use_bf16,
                    )
                    for k, la, q1 in zip(la_k_list, la_legs, q_list):
                        sid = int(u_ids[k])
                        pi_idx = int(pi_choice[k])
                        lookahead_calls += 1
                        if lookahead_blend >= 0.999:
                            best_idx = int(np.argmax(q1))
                        else:
                            nl = len(la)
                            lp = F.log_softmax(logits[k, :nl], dim=-1).cpu().numpy()
                            q_norm = (q1 - q1.mean()) / (q1.std() + 1e-6)
                            best_idx = int(np.argmax(lookahead_blend * q_norm + (1.0 - lookahead_blend) * lp))
                        if best_idx != pi_idx:
                            lookahead_changed += 1
                        actions[sid] = int(la[best_idx])

        c_ids = np.where(active & (phases == C.PHASE_COMBAT))[0].astype(np.int32)
        if len(c_ids) > 0:
            c_acts = _combat_choose_actions(
                env, combat_agent, c_mcfg, mcts, prefix_bank, c_ids, versions,
                combat_mode, 4, 16, 8, 20, rng, cfg, device, use_bf16,
            )
            for k, sid in enumerate(c_ids):
                actions[sid] = int(c_acts[k])

        _, dones, truncs, _, _ = env.step_all(actions, False)
        ended = np.where(active[:B] & ((dones[:B] != 0) | (truncs[:B] != 0)))[0]
        if len(ended) > 0:
            completed.extend(env.drain_completed())
            for sid in ended:
                if next_seed < seed + games:
                    env.reset_slot(int(sid), next_seed)
                    next_seed += 1
                else:
                    done_slot[sid] = True

    res = _summarize_completed(completed[:games], env.drain_behavior_counters())
    res.update({
        "upper_ckpt": str(upper_ckpt),
        "combat_ckpt": str(combat_ckpt),
        "combat_mode": combat_mode,
        "upper_lookahead": upper_lookahead,
        "lookahead_calls": lookahead_calls,
        "lookahead_changed": lookahead_changed,
        "lookahead_change_rate": lookahead_changed / max(1, lookahead_calls),
        "elapsed_sec": time.perf_counter() - t0,
    })
    return res


@torch.no_grad()
def eval_upper_audit(
    ckpt_path: Path,
    *,
    games: int = 64,
    slots: int = 32,
    ascension: int = 20,
    seed: int = 20271201,
    combat_mode: str = "no-search",
    sample_rate: float = 0.5,   # fraction of multi-choice upper states to run 1-step Critic regret audit on
    num_threads: int = 16,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict[str, Any]:
    """Per-screen behavioral & leak-free 1-step Critic-vs-Actor Regret audit."""
    device = torch.device(device_str)
    use_bf16 = device.type == "cuda"
    agent, raw, mcfg = _load_agent(ckpt_path, device)
    scfg = SearchConfig()
    cfg = TrainConfig(model=mcfg, search=scfg, use_bf16=use_bf16)
    rc = _make_reward_cfg(raw)

    B = min(slots, games)
    max_scratch = 24
    env = C.VecStsEnv(B, ascension=ascension, base_seed=seed, num_threads=num_threads, reward_config=rc)
    scratch_env = C.VecStsEnv(256, ascension=ascension, base_seed=seed + 510001, num_threads=num_threads, reward_config=rc)
    cs_env = C.VecStsEnv(256, ascension=ascension, base_seed=seed + 610001, num_threads=num_threads, reward_config=rc)
    for i in range(B):
        env.reset_slot(i, seed + i)
    next_seed = seed + B

    mc = C.MctsConfig()
    mc.vl_batch = scfg.vl_batch
    mc.vl_penalty = scfg.vl_penalty
    mcts = C.BatchedMctsEngine(mc)
    prefix_bank = RoomPrefixBank(B, device)
    rng = np.random.default_rng(seed + 88888)

    done_slot = np.zeros(B, dtype=bool)
    completed: list[dict[str, Any]] = []
    screen_stats: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    shop_buys = Counter()
    shop_leave_gold: list[int] = []
    card_skip_by_act: dict[int, list[int]] = defaultdict(list)
    chest_relic_by_act: dict[int, list[int]] = defaultdict(list)
    t0 = time.perf_counter()

    while len(completed) < games:
        phases, versions, _, _, _ = env.get_phases_and_versions()
        actions = np.full(B, -1, dtype=np.int32)
        active = ~done_slot
        actions[active & (phases == C.PHASE_EXIT_ANCHOR)] = 0

        u_ids = np.where(active & (phases == C.PHASE_UPPER))[0].astype(np.int32)
        if len(u_ids) > 0:
            u_obs = env.encode_upper_batch(u_ids)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                u_out = agent.teacher.forward_upper(_to_device_dict(u_obs, device))
            logits = u_out["logits"].float()
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            choice = logits.argmax(dim=-1).cpu().numpy()

            aud_meta: list[tuple[str, int]] = []
            aud_src: list[int] = []
            aud_legs: list[list[int]] = []
            aud_nonces: list[int] = []

            for k, sid in enumerate(u_ids):
                nl = int(u_obs["n_legal"][k])
                la = u_obs["legal_action_id"][k, :nl].tolist()
                pi_idx = int(choice[k])
                aid = int(la[pi_idx])
                actions[sid] = aid
                if nl < 2:
                    continue
                st = env.slot_info(int(sid))
                sname = _classify_upper_screen(u_obs, k, st)
                lp = probs[k, :nl]
                ent = float(-(lp * np.log(np.clip(lp, 1e-12, 1.0))).sum())
                screen_stats[sname]["entropy"].append(ent)
                screen_stats[sname]["top_prob"].append(float(lp.max()))

                # Behavioral details
                if sname.startswith("CARD_REWARD"):
                    card_skip_by_act[int(st["act"])].append(1 if aid in (C.UPPER_REWARD_SKIP, C.UPPER_PROCEED) else 0)
                elif sname.startswith("CHEST_SAPPHIRE"):
                    chest_relic_by_act[int(st["act"])].append(0 if aid == C.UPPER_REWARD_KEY else 1)
                elif sname == "SHOP":
                    if aid == C.UPPER_PROCEED:
                        shop_leave_gold.append(int(st["gold"]))
                    elif UPPER_SHOP_CARD <= aid < UPPER_SHOP_CARD + 7:
                        shop_buys["card"] += 1
                    elif UPPER_SHOP_RELIC <= aid < UPPER_SHOP_RELIC + 3:
                        shop_buys["relic"] += 1
                    elif UPPER_SHOP_POTION <= aid < UPPER_SHOP_POTION + 3:
                        shop_buys["potion"] += 1
                    elif aid == UPPER_SHOP_REMOVE:
                        shop_buys["remove"] += 1

                # Queue for batched leak-free 1-step Critic regret audit
                always_audit = sname.startswith(("CAMPFIRE", "CHEST_SAPPHIRE", "BOSS_RELIC", "SHOP"))
                if nl <= max_scratch and (always_audit or rng.random() < sample_rate):
                    aud_meta.append((sname, pi_idx))
                    aud_src.append(int(sid))
                    aud_legs.append(la)
                    aud_nonces.append(int(rng.integers(1, 2**62)))

            if aud_src:
                q_list = score_upper_lookahead_batch(
                    env, scratch_env, cs_env, agent,
                    aud_src, aud_legs, aud_nonces, device, use_bf16,
                )
                for (sname, pi_idx), q1 in zip(aud_meta, q_list):
                    best_q = float(q1.max())
                    pi_q = float(q1[pi_idx])
                    spread = float(best_q - q1.min())
                    regret = float(best_q - pi_q)
                    agree = 1.0 if int(np.argmax(q1)) == pi_idx else 0.0
                    screen_stats[sname]["critic_agree"].append(agree)
                    screen_stats[sname]["critic_regret"].append(regret)
                    screen_stats[sname]["critic_spread"].append(spread)

        c_ids = np.where(active & (phases == C.PHASE_COMBAT))[0].astype(np.int32)
        if len(c_ids) > 0:
            c_acts = _combat_choose_actions(
                env, agent, mcfg, mcts, prefix_bank, c_ids, versions,
                combat_mode, 4, 16, 8, 20, rng, cfg, device, use_bf16,
            )
            for k, sid in enumerate(c_ids):
                actions[sid] = int(c_acts[k])

        _, dones, truncs, _, _ = env.step_all(actions, False)
        ended = np.where(active[:B] & ((dones[:B] != 0) | (truncs[:B] != 0)))[0]
        if len(ended) > 0:
            completed.extend(env.drain_completed())
            for sid in ended:
                if next_seed < seed + games:
                    env.reset_slot(int(sid), next_seed)
                    next_seed += 1
                else:
                    done_slot[sid] = True

    per_screen: dict[str, Any] = {}
    for sname, dct in sorted(screen_stats.items()):
        rec: dict[str, Any] = {
            "count": len(dct["entropy"]),
            "mean_entropy": float(np.mean(dct["entropy"])),
            "mean_top_prob": float(np.mean(dct["top_prob"])),
        }
        if dct["critic_agree"]:
            rec["audited_n"] = len(dct["critic_agree"])
            rec["critic_agree_rate"] = float(np.mean(dct["critic_agree"]))
            rec["mean_critic_regret"] = float(np.mean(dct["critic_regret"]))
            rec["p90_critic_regret"] = float(np.percentile(dct["critic_regret"], 90))
            rec["mean_critic_spread"] = float(np.mean(dct["critic_spread"]))
        per_screen[sname] = rec

    res = _summarize_completed(completed[:games], env.drain_behavior_counters())
    res.update({
        "checkpoint": str(ckpt_path),
        "combat_mode": combat_mode,
        "elapsed_sec": time.perf_counter() - t0,
        "per_screen": per_screen,
        "card_skip_by_act": {str(a): {"n": len(v), "rate": float(np.mean(v))} for a, v in sorted(card_skip_by_act.items())},
        "chest_relic_keep_by_act": {str(a): {"n": len(v), "rate": float(np.mean(v))} for a, v in sorted(chest_relic_by_act.items())},
        "shop_buys": dict(shop_buys),
        "shop_exits": len(shop_leave_gold),
        "shop_mean_leave_gold": float(np.mean(shop_leave_gold)) if shop_leave_gold else 0.0,
    })
    return res


@torch.no_grad()
def eval_counterfactual_rollouts(
    ckpt_path: Path,
    *,
    pairs: int = 48,
    ascension: int = 20,
    seed: int = 20272001,
    combat_mode: str = "no-search",
    max_collect_steps: int = 4000,
    num_threads: int = 16,
    device_str: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> dict[str, Any]:
    """Real-rollout counterfactual A/B probes on actual mid-run decision points.

    Captures real on-policy snapshots of four high-leverage upper decisions:
      1) `fullhp_smith_vs_rest`: Full-HP campfire (can Rest & Smith) -> Smith vs Rest
      2) `act1_chest_relic_vs_key`: Act 1 Treasure Chest rewards -> Keep Relic vs Sapphire Key
      3) `shop_remove_vs_policy`: Shop with legal Card Remove -> Force Remove vs Normal Policy
      4) `act2_card_skip_vs_policy`: Act 2 Card Reward -> Force Skip vs Normal Policy

    For each captured snapshot, clones into two paired slots, applies Action A vs Action B,
    records Critic predicted `dV = Q_1step(A) - Q_1step(B)` and Actor `P(A)`, then rolls
    BOTH slots out to episode completion under the exact same policy to measure TRUE realized
    floor & Act-clear gains!
    """
    device = torch.device(device_str)
    use_bf16 = device.type == "cuda"
    agent, raw, mcfg = _load_agent(ckpt_path, device)
    scfg = SearchConfig()
    cfg = TrainConfig(model=mcfg, search=scfg, use_bf16=use_bf16)
    rc = _make_reward_cfg(raw)

    scenarios = [
        "fullhp_smith_vs_rest",
        "act1_chest_relic_vs_key",
        "shop_remove_vs_policy",
        "act2_card_skip_vs_policy",
    ]
    out: dict[str, Any] = {"checkpoint": str(ckpt_path), "combat_mode": combat_mode, "scenarios": {}}

    for sc_name in scenarios:
        # Allocate 2*pairs forked slots + 32 collector slots + 2 scratch slots
        n_col = 32
        fork_base = n_col
        env = C.VecStsEnv(n_col + pairs * 2, ascension=ascension, base_seed=seed, num_threads=num_threads, reward_config=rc)
        for i in range(n_col):
            env.reset_slot(i, seed + i)
        next_seed = seed + n_col

        mc = C.MctsConfig(); mc.vl_batch = scfg.vl_batch; mc.vl_penalty = scfg.vl_penalty
        mcts = C.BatchedMctsEngine(mc)
        pb_col = RoomPrefixBank(n_col + pairs * 2, device)
        rng = np.random.default_rng(seed + 13579)

        captured = 0
        pred_dvs: list[float] = []
        actor_pa: list[float] = []
        init_rew: list[float] = []
        init_done: list[bool] = []
        t0 = time.perf_counter()

        # Phase 1: Collect `pairs` real on-policy snapshots matching `sc_name`
        for _step in range(max_collect_steps):
            if captured >= pairs:
                break
            phases, versions, _, _, _ = env.get_phases_and_versions()
            actions = np.full(n_col + pairs * 2, -1, dtype=np.int32)
            actions[:n_col][phases[:n_col] == C.PHASE_EXIT_ANCHOR] = 0

            u_ids = np.where(phases[:n_col] == C.PHASE_UPPER)[0].astype(np.int32)
            if len(u_ids) > 0:
                u_obs = env.encode_upper_batch(u_ids)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    u_out = agent.teacher.forward_upper(_to_device_dict(u_obs, device))
                logits = u_out["logits"].float()
                probs = F.softmax(logits, dim=-1).cpu().numpy()
                ch = logits.argmax(dim=-1).cpu().numpy()
                for k, sid in enumerate(u_ids):
                    nl = int(u_obs["n_legal"][k])
                    la = u_obs["legal_action_id"][k, :nl].tolist()
                    pi_aid = int(la[int(ch[k])])
                    actions[sid] = pi_aid
                    if captured >= pairs:
                        continue
                    st = env.slot_info(int(sid))
                    act_a: int | None = None
                    act_b: int | None = None
                    if sc_name == "fullhp_smith_vs_rest":
                        if (C.UPPER_CAMPFIRE + 0 in la) and (C.UPPER_CAMPFIRE + 1 in la) and st["hp"] >= st["max_hp"]:
                            act_a, act_b = C.UPPER_CAMPFIRE + 1, C.UPPER_CAMPFIRE + 0
                    elif sc_name == "act1_chest_relic_vs_key":
                        if st["act"] == 1 and C.UPPER_REWARD_KEY in la and any(C.UPPER_REWARD_RELIC <= a < C.UPPER_REWARD_RELIC + 3 for a in la):
                            rel_aid = next(a for a in la if C.UPPER_REWARD_RELIC <= a < C.UPPER_REWARD_RELIC + 3)
                            act_a, act_b = rel_aid, C.UPPER_REWARD_KEY
                    elif sc_name == "shop_remove_vs_policy":
                        if UPPER_SHOP_REMOVE in la and pi_aid != UPPER_SHOP_REMOVE:
                            act_a, act_b = UPPER_SHOP_REMOVE, pi_aid
                    elif sc_name == "act2_card_skip_vs_policy":
                        if st["act"] == 2 and C.UPPER_REWARD_SKIP in la and pi_aid != C.UPPER_REWARD_SKIP:
                            act_a, act_b = C.UPPER_REWARD_SKIP, pi_aid

                    if act_a is not None and act_b is not None:
                        s_a = fork_base + captured * 2
                        s_b = fork_base + captured * 2 + 1
                        env.clone_slot(int(sid), s_a)
                        env.clone_slot(int(sid), s_b)
                        # Record Actor P(A)
                        actor_pa.append(float(probs[k, la.index(act_a)]))
                        # Step A and B (resolving follow-up CARD_SELECT if needed)
                        ra, da, _ta, pha = env.eval_step_slot(s_a, act_a)
                        rb, db, _tb, phb = env.eval_step_slot(s_b, act_b)
                        for s_x, is_a in ((s_a, True), (s_b, False)):
                            for _ in range(2):
                                if env.slot_info(s_x)["phase"] == C.PHASE_UPPER and env.slot_info(s_x)["screen"] == SCREEN_CARD_SELECT:
                                    ug = env.encode_upper_batch(np.array([s_x], dtype=np.int32))
                                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                                        gch = int(agent.teacher.forward_upper(_to_device_dict(ug, device))["logits"].argmax(-1).item())
                                    r2, d2, _t2, ph2 = env.eval_step_slot(s_x, int(ug["legal_action_id"][0, gch]))
                                    if is_a:
                                        ra += r2; da = d2; pha = ph2
                                    else:
                                        rb += r2; db = d2; phb = ph2
                                else:
                                    break
                        # Record Critic predicted dV = (ra + V(s_a)) - (rb + V(s_b))
                        vp = eval_slot_values(env, agent, [s_a, s_b], [pha, phb], [da, db], device, use_bf16)
                        pred_dvs.append(float((ra + vp[0]) - (rb + vp[1])))
                        init_rew.extend([float(ra), float(rb)])
                        init_done.extend([bool(da), bool(db)])
                        captured += 1

            c_ids = np.where(phases[:n_col] == C.PHASE_COMBAT)[0].astype(np.int32)
            if len(c_ids) > 0:
                c_acts = _combat_choose_actions(
                    env, agent, mcfg, mcts, pb_col, c_ids, versions,
                    "no-search", 4, 16, 8, 20, rng, cfg, device, use_bf16,
                )
                for k, sid in enumerate(c_ids):
                    actions[sid] = int(c_acts[k])

            _, dones, truncs, _, _ = env.step_all(actions, False)
            for sid in np.where((dones[:n_col] != 0) | (truncs[:n_col] != 0))[0]:
                env.reset_slot(int(sid), next_seed)
                next_seed += 1
            env.drain_completed()

        if captured == 0:
            out["scenarios"][sc_name] = {"captured": 0}
            continue

        # Phase 2: Roll out all 2*captured forked slots to natural end!
        n_fork = captured * 2
        fork_done = np.array(init_done, dtype=bool)
        end_fl = np.zeros(n_fork, dtype=np.float32)
        end_act = np.zeros(n_fork, dtype=np.int32)
        end_rew = np.array(init_rew, dtype=np.float32)
        for fi in range(n_fork):
            if fork_done[fi]:
                st = env.slot_info(fork_base + fi)
                end_fl[fi] = float(st["floor"])
                end_act[fi] = int(st["act"])
        while not fork_done.all():
            phases, versions, _, _, _ = env.get_phases_and_versions()
            actions = np.full(n_col + pairs * 2, -1, dtype=np.int32)
            active = np.zeros(n_col + pairs * 2, dtype=bool)
            active[fork_base : fork_base + n_fork] = ~fork_done
            actions[active & (phases == C.PHASE_EXIT_ANCHOR)] = 0

            u_ids = np.where(active & (phases == C.PHASE_UPPER))[0].astype(np.int32)
            if len(u_ids) > 0:
                u_obs = env.encode_upper_batch(u_ids)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    ch = agent.teacher.forward_upper(_to_device_dict(u_obs, device))["logits"].argmax(-1).cpu().numpy()
                for k, sid in enumerate(u_ids):
                    actions[sid] = int(u_obs["legal_action_id"][k, int(ch[k])])

            c_ids = np.where(active & (phases == C.PHASE_COMBAT))[0].astype(np.int32)
            if len(c_ids) > 0:
                c_acts = _combat_choose_actions(
                    env, agent, mcfg, mcts, pb_col, c_ids, versions,
                    combat_mode, 4, 16, 8, 20, rng, cfg, device, use_bf16,
                )
                for k, sid in enumerate(c_ids):
                    actions[sid] = int(c_acts[k])

            rews, dones, truncs, _, _ = env.step_all(actions, False)
            end_rew += np.where(~fork_done, rews[fork_base : fork_base + n_fork], 0.0)
            ended = np.where(active & ((dones != 0) | (truncs != 0)))[0]
            for sid in ended:
                fi = int(sid) - fork_base
                st = env.slot_info(int(sid))
                end_fl[fi] = float(st["floor"])
                end_act[fi] = int(st["act"])
                fork_done[fi] = True
            env.drain_completed()

        fl_a, fl_b = end_fl[0::2], end_fl[1::2]
        rew_a, rew_b = end_rew[0::2], end_rew[1::2]
        act_a_arr, act_b_arr = end_act[0::2], end_act[1::2]
        dfl = fl_a - fl_b
        drew = rew_a - rew_b
        dv_arr = np.array(pred_dvs, dtype=np.float32)
        mean_drew = float(drew.mean())
        mean_dv = float(dv_arr.mean())
        out["scenarios"][sc_name] = {
            "pairs": captured,
            "elapsed_sec": time.perf_counter() - t0,
            "actor_mean_prob_A": float(np.mean(actor_pa)),
            "critic_pred_dV_mean": mean_dv,
            "critic_pred_dV_pos_rate": float((dv_arr > 0).mean()),
            "realized_return_A": float(rew_a.mean()),
            "realized_return_B": float(rew_b.mean()),
            "realized_return_delta_A_minus_B": mean_drew,
            "realized_return_se": float(drew.std(ddof=1) / np.sqrt(captured)) if captured > 1 else 0.0,
            "critic_calibration_ratio": (mean_dv / mean_drew) if abs(mean_drew) > 1e-5 else None,
            "realized_floor_A": float(fl_a.mean()),
            "realized_floor_B": float(fl_b.mean()),
            "realized_floor_delta_A_minus_B": float(dfl.mean()),
            "realized_floor_se": float(dfl.std(ddof=1) / np.sqrt(captured)) if captured > 1 else 0.0,
            "realized_A_beats_B_rate": float((dfl > 0).mean()),
            "realized_B_beats_A_rate": float((dfl < 0).mean()),
            "realized_act1_clear_A": float((act_a_arr >= 2).mean()),
            "realized_act1_clear_B": float((act_b_arr >= 2).mean()),
            "realized_act2_clear_A": float((act_a_arr >= 3).mean()),
            "realized_act2_clear_B": float((act_b_arr >= 3).mean()),
            "realized_act3_clear_A": float((act_a_arr >= 4).mean()),
            "realized_act3_clear_B": float((act_b_arr >= 4).mean()),
        }

    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Upper-level diagnostic & decomposition eval suite (sts2.v2)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_cp = sub.add_parser("cross-play", help="Factorized (Upper_A x Combat_B) evaluation")
    p_cp.add_argument("--upper", type=str, required=True, help="Upper checkpoint path or 'random'")
    p_cp.add_argument("--combat", type=Path, required=True, help="Combat checkpoint path")
    p_cp.add_argument("--games", type=int, default=128)
    p_cp.add_argument("--slots", type=int, default=64)
    p_cp.add_argument("--seed", type=int, default=20271201)
    p_cp.add_argument("--combat-mode", choices=["no-search", "fixed-mcts"], default="no-search")
    p_cp.add_argument("--upper-lookahead", action="store_true")
    p_cp.add_argument("--lookahead-blend", type=float, default=1.0)
    p_cp.add_argument("--num-threads", type=int, default=16)
    p_cp.add_argument("--output", type=Path, default=None)

    p_au = sub.add_parser("audit", help="Per-screen behavioral & 1-step Critic-vs-Actor regret audit")
    p_au.add_argument("checkpoint", type=Path)
    p_au.add_argument("--games", type=int, default=64)
    p_au.add_argument("--slots", type=int, default=32)
    p_au.add_argument("--seed", type=int, default=20271201)
    p_au.add_argument("--combat-mode", choices=["no-search", "fixed-mcts"], default="no-search")
    p_au.add_argument("--sample-rate", type=float, default=0.5)
    p_au.add_argument("--num-threads", type=int, default=16)
    p_au.add_argument("--output", type=Path, default=None)

    p_cf = sub.add_parser("counterfactual", help="Real-rollout counterfactual upper A/B fork probes")
    p_cf.add_argument("checkpoint", type=Path)
    p_cf.add_argument("--pairs", type=int, default=48)
    p_cf.add_argument("--seed", type=int, default=20272001)
    p_cf.add_argument("--combat-mode", choices=["no-search", "fixed-mcts"], default="no-search")
    p_cf.add_argument("--num-threads", type=int, default=16)
    p_cf.add_argument("--output", type=Path, default=None)

    args = p.parse_args()
    if args.cmd == "cross-play":
        res = eval_cross_play(
            args.upper, args.combat,
            games=args.games, slots=args.slots, seed=args.seed,
            combat_mode=args.combat_mode,
            upper_lookahead=args.upper_lookahead,
            lookahead_blend=args.lookahead_blend,
            num_threads=args.num_threads,
        )
    elif args.cmd == "audit":
        res = eval_upper_audit(
            args.checkpoint,
            games=args.games, slots=args.slots, seed=args.seed,
            combat_mode=args.combat_mode, sample_rate=args.sample_rate,
            num_threads=args.num_threads,
        )
    else:
        res = eval_counterfactual_rollouts(
            args.checkpoint,
            pairs=args.pairs, seed=args.seed,
            combat_mode=args.combat_mode, num_threads=args.num_threads,
        )
    txt = json.dumps(res, indent=2)
    print(txt, flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt)


if __name__ == "__main__":
    main()
