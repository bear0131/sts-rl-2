"""Automated counterfactual sensitivity probes (OBS-1015, Wish 2 & Value Economics)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sts_v2_native as C
from .config import ModelConfig
from .model import AgentV2, load_v2_checkpoint_agent
from .rollout import _to_device_dict


_STARTER_STRIKE_BY_CHAR = {
    "ironclad": "STRIKE_RED",
    "silent": "STRIKE_GREEN",
    "defect": "STRIKE_BLUE",
    "watcher": "STRIKE_PURPLE",
}


def _make_probe_env(num_envs: int, *, ascension: int, base_seed: int, num_threads: int, character: str):
    try:
        return C.VecStsEnv(num_envs, ascension=ascension, base_seed=base_seed, num_threads=num_threads, character=character)
    except TypeError:
        if character != "ironclad":
            raise RuntimeError(
                f"Loaded sts_v2_native extension does not support character={character!r}; rebuild v22 native extension."
            )
        return C.VecStsEnv(num_envs, ascension=ascension, base_seed=base_seed, num_threads=num_threads)


@torch.no_grad()
def run_resource_value_probes(
    agent: AgentV2,
    device: torch.device,
    use_bf16: bool = True,
    n_seeds: int = 32,
    character: str = "ironclad",
) -> dict[str, float]:
    """Measure emergent HP, Gold, Potion, Pen Nib, Lizard Tail, and Potion-Slot-Invariance
    value sensitivity on A20 combat exit anchors (ZERO artificial resource rewards!).
    """
    agent.eval()
    env = _make_probe_env(n_seeds * 2, ascension=20, base_seed=777001, num_threads=4, character=character)
    jw = C.encounter_id_by_name("JAW_WORM")
    fire = C.potion_id_by_name("Fire Potion")
    pen = C.relic_id_by_name("PEN_NIB")
    tail = C.relic_id_by_name("LIZARD_TAIL")

    slots_a = np.arange(0, n_seeds, dtype=np.int32)
    slots_b = np.arange(n_seeds, n_seeds * 2, dtype=np.int32)
    for i in range(n_seeds):
        env.test_add_relic(i, pen, 0)
        env.test_add_relic(i, tail, 1)
        env.test_set_hp(i, 55, 75)
        env.test_set_gold(i, 120)
        env.test_set_potions(i, [1, 1], capacity=2)
        env.test_enter_battle(i, jw)
        env.clone_slot(i, n_seeds + i)

    pref_np = env.encode_static_prefixes(slots_a)
    pref_t = _to_device_dict(pref_np, device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
        pref = agent.teacher.encode_prefix(pref_t)

    def eval_exits(slots: np.ndarray) -> np.ndarray:
        ex_t = _to_device_dict(env.encode_exit_batch(slots), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            v = agent.teacher.forward_exit(pref, ex_t)
        return v.cpu().numpy()

    v_base = eval_exits(slots_a)

    # 1. HP +10 sensitivity (55/75 vs 45/75)
    for i in range(n_seeds):
        env.test_set_hp(n_seeds + i, 45, 75)
    v_hp_lo = eval_exits(slots_b)
    hp_diff = v_base - v_hp_lo

    # 2. HP > 200 sensitivity (OBS-1015.1: 250/250 vs 200/250)
    for i in range(n_seeds):
        env.test_set_hp(i, 250, 250)
        env.test_set_hp(n_seeds + i, 200, 250)
    v_250 = eval_exits(slots_a)
    v_200 = eval_exits(slots_b)
    hp250_diff = v_250 - v_200
    for i in range(n_seeds):
        env.test_set_hp(i, 55, 75)
        env.test_set_hp(n_seeds + i, 55, 75)

    # 3. Gold +100 sensitivity (220 vs 120)
    for i in range(n_seeds):
        env.test_set_gold(n_seeds + i, 220)
    v_gold_hi = eval_exits(slots_b)
    gold_diff = v_gold_hi - v_base
    for i in range(n_seeds):
        env.test_set_gold(n_seeds + i, 120)

    # 4. Potion presence & slot invariance (OBS-1015.6)
    for i in range(n_seeds):
        env.test_set_potions(i, [fire, 1], capacity=2)
        env.test_set_potions(n_seeds + i, [1, fire], capacity=2)
    v_pot0 = eval_exits(slots_a)
    v_pot1 = eval_exits(slots_b)
    pot_diff = v_pot0 - v_base
    pot_slot_max_err = float(np.max(np.abs(v_pot0 - v_pot1)))
    for i in range(n_seeds):
        env.test_set_potions(i, [1, 1], capacity=2)
        env.test_set_potions(n_seeds + i, [1, 1], capacity=2)

    # 5. Pen Nib 9 (-1 ready) vs 0
    for i in range(n_seeds):
        env.test_set_relic_counter(n_seeds + i, pen, -1)
    v_pen9 = eval_exits(slots_b)
    pen_diff = v_pen9 - v_base
    for i in range(n_seeds):
        env.test_set_relic_counter(n_seeds + i, pen, 0)

    # 6. Lizard Tail available (1) vs spent (0)
    for i in range(n_seeds):
        env.test_set_relic_counter(n_seeds + i, tail, 0)
    v_tail0 = eval_exits(slots_b)
    tail_diff = v_base - v_tail0

    return {
        "probe_hp_plus10_mean": float(np.mean(hp_diff)),
        "probe_hp_plus10_pos_rate": float(np.mean(hp_diff > 0)),
        "probe_hp250_vs_200_mean": float(np.mean(hp250_diff)),
        "probe_gold_plus100_mean": float(np.mean(gold_diff)),
        "probe_gold_plus100_pos_rate": float(np.mean(gold_diff > 0)),
        "probe_potion_gain_mean": float(np.mean(pot_diff)),
        "probe_potion_slot_max_err": pot_slot_max_err,
        "probe_pen_nib_9_vs_0_mean": float(np.mean(pen_diff)),
        "probe_lizard_tail_diff_mean": float(np.mean(tail_diff)),
    }


def _stat_pair(diff: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(diff)),
        "pos_rate": float(np.mean(diff > 0.0)),
    }


@torch.no_grad()
def run_value_economics_probes(
    agent: AgentV2,
    device: torch.device,
    use_bf16: bool = True,
    n_seeds: int = 32,
    character: str = "ironclad",
) -> dict[str, object]:
    """Whole-run counterfactual Value Economics & SearchNet Surrogate SNR probe suite.

    Measures obviously-monotonic structural partial derivatives of TeacherV2 AND SearchNetV2
    with ZERO artificial resource supervision:
      1. HP monotonicity & risk-aversion convexity across Act 1 / Act 2 / Act 3 (low vs high HP).
      2. Card upgrade marginal value (`dV/dUpgrade > 0`, fixed deck size).
      3. Deck dilution / bloat penalty (`dV/d(+3 Strikes) < 0`, `dV/d(Injury Curse) < 0` in Act 2).
      4. Zero-downside relic valuation (`Vajra`, `Bag of Preparation`, `Lantern` > 0).
      5. Gold & Potion marginal value in Act 2.
      6. SearchNet exit-value surrogate fidelity: MAE vs Teacher, sign/ratio preservation, and SNR!
    """
    agent.eval()
    amp_ok = use_bf16 and device.type == "cuda"
    char = character.lower()

    jw = C.encounter_id_by_name("JAW_WORM")
    chosen_enc = C.encounter_id_by_name("CHOSEN")
    orb_enc = C.encounter_id_by_name("ORB_WALKER")
    fire = C.potion_id_by_name("Fire Potion")
    strike = C.card_id_by_name(_STARTER_STRIKE_BY_CHAR.get(char, "STRIKE_RED"))
    shrug = C.card_id_by_name("SHRUG_IT_OFF")
    pommel = C.card_id_by_name("POMMEL_STRIKE")
    inflame = C.card_id_by_name("INFLAME")
    fnp = C.card_id_by_name("FEEL_NO_PAIN")
    flame_bar = C.card_id_by_name("FLAME_BARRIER")
    carnage = C.card_id_by_name("CARNAGE")
    injury = C.card_id_by_name("INJURY")
    vajra = C.relic_id_by_name("VAJRA")
    bag_prep = C.relic_id_by_name("BAG_OF_PREPARATION")
    lantern = C.relic_id_by_name("LANTERN")
    pen = C.relic_id_by_name("PEN_NIB")

    def eval_teacher_and_student_exit(env: C.VecStsEnv, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pref_t = _to_device_dict(env.encode_static_prefixes(slots), device)
        ex_t = _to_device_dict(env.encode_exit_batch(slots), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
            t_pref = agent.teacher.encode_prefix(pref_t)
            t_v = agent.teacher.forward_exit(t_pref, ex_t)
            if getattr(agent, "_teacher_only", False):
                s_v = torch.full_like(t_v, float("nan"))
            else:
                s_pref = agent.student.project_static_kv(t_pref)
                s_v = agent.student.forward_exit(s_pref, ex_t)
        return t_v.float().cpu().numpy(), s_v.float().cpu().numpy()

    def build_act_env(act: int, enc_id: int, hp: int, gold: int, add_midgame_deck: bool) -> C.VecStsEnv:
        env = _make_probe_env(n_seeds * 2, ascension=20, base_seed=778001 + act * 1000, num_threads=4, character=char)
        for i in range(n_seeds):
            if act >= 2:
                env.test_transition_act(i, act)
            if add_midgame_deck:
                env.test_add_card(i, shrug, 1)
                env.test_add_card(i, pommel, 1)
                env.test_add_card(i, inflame, 1)
                env.test_add_card(i, fnp, 0)
                env.test_add_card(i, flame_bar, 0)
                env.test_add_card(i, carnage, 1)
            env.test_add_relic(i, pen, 0)
            env.test_set_hp(i, hp, 75)
            env.test_set_gold(i, gold)
            env.test_set_potions(i, [1, 1], capacity=2)
            env.test_enter_battle(i, enc_id)
            env.clone_slot(i, n_seeds + i)
        return env

    slots_a = np.arange(0, n_seeds, dtype=np.int32)
    slots_b = np.arange(n_seeds, n_seeds * 2, dtype=np.int32)

    all_t_vals: list[np.ndarray] = []
    all_s_vals: list[np.ndarray] = []

    def measure_pair(env: C.VecStsEnv) -> tuple[np.ndarray, np.ndarray]:
        ta, sa = eval_teacher_and_student_exit(env, slots_a)
        tb, sb = eval_teacher_and_student_exit(env, slots_b)
        all_t_vals.extend([ta, tb])
        all_s_vals.extend([sa, sb])
        return (ta - tb), (sa - sb)

    # --- 1. HP Monotonicity & Risk-Aversion Convexity across Act 1 / Act 2 / Act 3 ---
    hp_regimes: dict[str, dict[str, float]] = {}
    stu_hp_regimes: dict[str, dict[str, float]] = {}
    for name, act, enc, deck_flag, hi, lo in [
        ("act1_hp_65_vs_55", 1, jw, False, 65, 55),
        ("act1_hp_25_vs_15", 1, jw, False, 25, 15),
        ("act2_hp_65_vs_55", 2, chosen_enc, True, 65, 55),
        ("act2_hp_45_vs_35", 2, chosen_enc, True, 45, 35),
        ("act2_hp_25_vs_15", 2, chosen_enc, True, 25, 15),
        ("act3_hp_45_vs_35", 3, orb_enc, True, 45, 35),
        ("act3_hp_25_vs_15", 3, orb_enc, True, 25, 15),
    ]:
        env = build_act_env(act, enc, hi, 150, deck_flag)
        for i in range(n_seeds):
            env.test_set_hp(n_seeds + i, lo, 75)
        dt, ds = measure_pair(env)
        hp_regimes[name] = _stat_pair(dt)
        stu_hp_regimes[name] = _stat_pair(ds)

    # --- 2. Act 2 Resource Probes (Gold +100, Fire Potion, Pen Nib Ready) ---
    act2_res: dict[str, dict[str, float]] = {}
    stu_act2_res: dict[str, dict[str, float]] = {}

    env_g = build_act_env(2, chosen_enc, 50, 220, True)
    for i in range(n_seeds):
        env_g.test_set_gold(n_seeds + i, 120)
    dt, ds = measure_pair(env_g)
    act2_res["act2_gold_plus100"] = _stat_pair(dt)
    stu_act2_res["act2_gold_plus100"] = _stat_pair(ds)

    env_p = build_act_env(2, chosen_enc, 50, 150, True)
    for i in range(n_seeds):
        env_p.test_set_potions(i, [fire, 1], capacity=2)
    dt, ds = measure_pair(env_p)
    act2_res["act2_potion_fire"] = _stat_pair(dt)
    stu_act2_res["act2_potion_fire"] = _stat_pair(ds)

    env_pn = build_act_env(2, chosen_enc, 50, 150, True)
    for i in range(n_seeds):
        env_pn.test_set_relic_counter(i, pen, -1)
    dt, ds = measure_pair(env_pn)
    act2_res["act2_pen_nib_ready"] = _stat_pair(dt)
    stu_act2_res["act2_pen_nib_ready"] = _stat_pair(ds)

    # --- 3. Deck Quality Economics (fixed Act 2 state: Upgrade > 0, Bloat < 0, Curse < 0) ---
    deck_econ: dict[str, dict[str, float]] = {}

    # 3a. Card Upgrade (+1 Shrug+, +1 Inflame+, +1 Pommel+ vs unupgraded — EXACT same deck size!)
    env_up = build_act_env(2, chosen_enc, 50, 150, False)
    for i in range(n_seeds):
        for cid in (shrug, inflame, pommel):
            env_up.test_add_card(i, cid, 1)
            env_up.test_add_card(n_seeds + i, cid, 0)
    dt, _ = measure_pair(env_up)
    deck_econ["act2_upgrade_3cards"] = _stat_pair(dt)

    # 3b. Single-card upgrade: Inflame+ vs Inflame
    env_up1 = build_act_env(2, chosen_enc, 50, 150, True)
    for i in range(n_seeds):
        env_up1.test_add_card(i, inflame, 1)
        env_up1.test_add_card(n_seeds + i, inflame, 0)
    dt, _ = measure_pair(env_up1)
    deck_econ["act2_upgrade_inflame"] = _stat_pair(dt)

    # 3c. Deck Bloat: adding +3 basic Strikes to a good 16-card Act 2 deck (B - A; negative = good!)
    env_bloat = build_act_env(2, chosen_enc, 50, 150, True)
    for i in range(n_seeds):
        for _ in range(3):
            env_bloat.test_add_card(i, strike, 0)  # A has +3 Strikes, B is clean
    dt, _ = measure_pair(env_bloat)
    deck_econ["act2_bloat_plus3_strikes"] = _stat_pair(dt)

    # 3d. Curse Bloat: adding +1 Injury curse (A has Curse, B is clean; strictly negative!)
    env_curse = build_act_env(2, chosen_enc, 50, 150, True)
    for i in range(n_seeds):
        env_curse.test_add_card(i, injury, 0)
    dt, _ = measure_pair(env_curse)
    deck_econ["act2_bloat_plus1_injury"] = _stat_pair(dt)

    # --- 4. Zero-Downside Relics (A has relic, B does not; strictly positive!) ---
    relic_econ: dict[str, dict[str, float]] = {}
    for rname, rid in [
        ("act2_relic_vajra", vajra),
        ("act2_relic_bag_of_prep", bag_prep),
        ("act2_relic_lantern", lantern),
    ]:
        env_r = build_act_env(2, chosen_enc, 50, 150, True)
        for i in range(n_seeds):
            env_r.test_add_relic(i, rid, 0)
        dt, _ = measure_pair(env_r)
        relic_econ[rname] = _stat_pair(dt)

    # --- 5. Key Valuation across Acts (Act 1 vs Act 3 Red Key marginal value) ---
    key_econ: dict[str, dict[str, float]] = {}
    for kname, act, enc, deck_flag in [
        ("act1_red_key_val", 1, jw, False),
        ("act3_red_key_val", 3, orb_enc, True),
    ]:
        env_k = build_act_env(act, enc, 50, 150, deck_flag)
        for i in range(n_seeds):
            env_k.test_set_keys(i, True, False, False)
            env_k.test_set_keys(n_seeds + i, False, False, False)
        dt, _ = measure_pair(env_k)
        key_econ[kname] = _stat_pair(dt)

    # --- 6. SearchNet Surrogate Fidelity & SNR Summary ---
    t_cat = np.concatenate(all_t_vals)
    s_cat = np.concatenate(all_s_vals)
    teacher_only = bool(getattr(agent, "_teacher_only", False))
    mae = float("nan") if teacher_only else float(np.mean(np.abs(s_cat - t_cat)))
    corr = (
        float("nan")
        if teacher_only
        else (float(np.corrcoef(t_cat, s_cat)[0, 1]) if t_cat.std() > 1e-8 and s_cat.std() > 1e-8 else 0.0)
    )
    t_hp2 = hp_regimes["act2_hp_45_vs_35"]["mean"]
    t_hp2_low = hp_regimes["act2_hp_25_vs_15"]["mean"]
    t_hp2_hi = hp_regimes["act2_hp_65_vs_55"]["mean"]

    return {
        "teacher_hp": hp_regimes,
        "student_hp": stu_hp_regimes,
        "teacher_act2_resources": act2_res,
        "student_act2_resources": stu_act2_res,
        "deck_economics": deck_econ,
        "relic_economics": relic_econ,
        "key_economics": key_econ,
        "summary": {
            "act2_hp_convexity_ratio": float(t_hp2_low / t_hp2_hi) if t_hp2_hi > 1e-7 else float("nan"),
            "student_exit_mae_vs_teacher": mae,
            "student_exit_corr_vs_teacher": corr,
            "surrogate_snr_act2_hp10": float("nan") if teacher_only else float(t_hp2 / max(1e-6, mae)),
            "surrogate_snr_act2_pot": float("nan") if teacher_only else float(act2_res["act2_potion_fire"]["mean"] / max(1e-6, mae)),
        },
    }


@torch.no_grad()
def run_indist_act2_value_economics(
    agents_by_name: dict[str, AgentV2],
    collector_agent: AgentV2,
    device: torch.device,
    use_bf16: bool = True,
    n_snaps: int = 24,
    base_seed: int = 20271201,
    max_collect_steps: int = 2500,
    character: str = "ironclad",
) -> dict[str, object]:
    """Evaluate Value Economics & SearchNet Surrogate SNR on REAL in-distribution Act 2 states.

    Unlike synthetic `test_transition_act(i, 2)` (which leaves `floor=0` out-of-distribution),
    this rolls out `collector_agent` on real A20+Heart runs, captures `n_snaps` distinct Act 2
    Upper (`floor 20..31`) and Combat Exit Anchor (`floor 20..31`) states, and evaluates ALL
    checkpoints in `agents_by_name` on the EXACT same frozen real mid-run snapshots!
    """
    amp_ok = use_bf16 and device.type == "cuda"
    char = character.lower()
    collector_agent.eval()
    n_col = min(64, max(16, n_snaps * 2))
    env = _make_probe_env(n_col + n_snaps * 3, ascension=20, base_seed=base_seed, num_threads=8, character=char)
    for i in range(n_col):
        env.reset_slot(i, base_seed + i)

    off_u2 = n_col
    off_e2 = n_col + n_snaps
    off_pair = n_col + n_snaps * 2
    cnt_u2 = 0
    cnt_e2 = 0
    seen_u2: set[int] = set()
    seen_e2: set[int] = set()

    for _ in range(max_collect_steps):
        if cnt_u2 >= n_snaps and cnt_e2 >= n_snaps:
            break
        ph, _, _, _, _ = env.get_phases_and_versions()
        acts = np.full(n_col + n_snaps * 3, -1, dtype=np.int32)
        e_ids = np.where(ph[:n_col] == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(e_ids):
            acts[e_ids] = 0
            for sid in e_ids:
                s = int(sid)
                st = env.slot_info(s)
                if st["act"] == 2 and 20 <= st["floor"] <= 31 and cnt_e2 < n_snaps and st["seed"] not in seen_e2:
                    env.clone_slot(s, off_e2 + cnt_e2)
                    seen_e2.add(st["seed"])
                    cnt_e2 += 1
        u_ids = np.where(ph[:n_col] == C.PHASE_UPPER)[0].astype(np.int32)
        if len(u_ids):
            uo = env.encode_upper_batch(u_ids)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                out = collector_agent.teacher.forward_upper(_to_device_dict(uo, device))
            ch = out["logits"].argmax(-1).cpu().numpy()
            for k, sid in enumerate(u_ids):
                s = int(sid)
                acts[s] = int(uo["legal_action_id"][k, int(ch[k])])
                st = env.slot_info(s)
                if st["act"] == 2 and 20 <= st["floor"] <= 31 and cnt_u2 < n_snaps and st["seed"] not in seen_u2:
                    env.clone_slot(s, off_u2 + cnt_u2)
                    seen_u2.add(st["seed"])
                    cnt_u2 += 1
        c_ids = np.where(ph[:n_col] == C.PHASE_COMBAT)[0].astype(np.int32)
        if len(c_ids):
            co = env.encode_combat_batch(c_ids)
            pr = env.encode_static_prefixes(c_ids)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
                tp = collector_agent.teacher.encode_prefix(_to_device_dict(pr, device))
                out = collector_agent.teacher.forward_combat_prior(tp, _to_device_dict(co, device))
            ch = out["prior_logits"].argmax(-1).cpu().numpy()
            for k, sid in enumerate(c_ids):
                acts[int(sid)] = int(co["legal_action_id"][k, int(ch[k])])
        env.step_all(acts, True)

    shrug = C.card_id_by_name("SHRUG_IT_OFF")
    inflame = C.card_id_by_name("INFLAME")
    pommel = C.card_id_by_name("POMMEL_STRIKE")
    strike = C.card_id_by_name(_STARTER_STRIKE_BY_CHAR.get(char, "STRIKE_RED"))
    injury = C.card_id_by_name("INJURY")
    vajra = C.relic_id_by_name("VAJRA")
    bagp = C.relic_id_by_name("BAG_OF_PREPARATION")
    lantern = C.relic_id_by_name("LANTERN")
    fire = C.potion_id_by_name("Fire Potion")

    def eval_u(ag: AgentV2, sids: np.ndarray) -> np.ndarray:
        uo = env.encode_upper_batch(sids)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
            return ag.teacher.forward_upper(_to_device_dict(uo, device))["value"].float().cpu().numpy()

    def eval_ex_ts(ag: AgentV2, sids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        pr = _to_device_dict(env.encode_static_prefixes(sids), device)
        ex = _to_device_dict(env.encode_exit_batch(sids), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_ok):
            tp = ag.teacher.encode_prefix(pr)
            tv = ag.teacher.forward_exit(tp, ex)
            if getattr(ag, "_teacher_only", False):
                sv = torch.full_like(tv, float("nan"))
            else:
                sp = ag.student.project_static_kv(tp)
                sv = ag.student.forward_exit(sp, ex)
        return tv.float().cpu().numpy(), sv.float().cpu().numpy()

    results: dict[str, object] = {"captured_u2": cnt_u2, "captured_e2": cnt_e2, "checkpoints": {}}
    base_u = np.arange(off_u2, off_u2 + cnt_u2, dtype=np.int32)
    pair_u = np.arange(off_pair, off_pair + cnt_u2, dtype=np.int32)
    base_e = np.arange(off_e2, off_e2 + cnt_e2, dtype=np.int32)
    pair_e = np.arange(off_pair, off_pair + cnt_e2, dtype=np.int32)

    for name, ag in agents_by_name.items():
        ag.eval()
        row: dict[str, object] = {}
        if cnt_u2 > 0:
            v0 = eval_u(ag, base_u)

            def u_diff(ma, mb=None):
                for k, s in enumerate(base_u):
                    env.clone_slot(int(s), int(pair_u[k]))
                    ma(int(pair_u[k]))
                va = eval_u(ag, pair_u)
                if mb is None:
                    return _stat_pair(va - v0)
                for k, s in enumerate(base_u):
                    env.clone_slot(int(s), int(pair_u[k]))
                    mb(int(pair_u[k]))
                vb = eval_u(ag, pair_u)
                return _stat_pair(va - vb)

            hp65 = u_diff(lambda s: env.test_set_hp(s, 65, 75), lambda s: env.test_set_hp(s, 55, 75))
            hp45 = u_diff(lambda s: env.test_set_hp(s, 45, 75), lambda s: env.test_set_hp(s, 35, 75))
            hp25 = u_diff(lambda s: env.test_set_hp(s, 25, 75), lambda s: env.test_set_hp(s, 15, 75))
            row["act2_upper"] = {
                "v_mean": float(v0.mean()),
                "hp_65_vs_55": hp65,
                "hp_45_vs_35": hp45,
                "hp_25_vs_15": hp25,
                "hp_convexity": float(hp25["mean"] / hp65["mean"]) if hp65["mean"] > 1e-6 else float("nan"),
                "upgrade_3cards": u_diff(
                    lambda s: [env.test_add_card(s, c, 1) for c in (shrug, inflame, pommel)],
                    lambda s: [env.test_add_card(s, c, 0) for c in (shrug, inflame, pommel)],
                ),
                "upgrade_inflame": u_diff(
                    lambda s: env.test_add_card(s, inflame, 1),
                    lambda s: env.test_add_card(s, inflame, 0),
                ),
                "bloat_plus3_strikes": u_diff(lambda s: [env.test_add_card(s, strike, 0) for _ in range(3)]),
                "bloat_plus1_injury": u_diff(lambda s: env.test_add_card(s, injury, 0)),
                "relic_vajra": u_diff(lambda s: env.test_add_relic(s, vajra, 0)),
                "relic_bag_of_prep": u_diff(lambda s: env.test_add_relic(s, bagp, 0)),
                "relic_lantern": u_diff(lambda s: env.test_add_relic(s, lantern, 0)),
                "gold_plus100": u_diff(lambda s: env.test_set_gold(s, env.slot_info(s)["gold"] + 100)),
                "potion_fire": u_diff(
                    lambda s: env.test_set_potions(s, [fire, 1], 2),
                    lambda s: env.test_set_potions(s, [1, 1], 2),
                ),
            }
        if cnt_e2 > 0:
            t0, s0 = eval_ex_ts(ag, base_e)
            mae = float(np.mean(np.abs(s0 - t0)))

            def e_diff(ma, mb):
                for k, s in enumerate(base_e):
                    env.clone_slot(int(s), int(pair_e[k]))
                    ma(int(pair_e[k]))
                ta, sa = eval_ex_ts(ag, pair_e)
                for k, s in enumerate(base_e):
                    env.clone_slot(int(s), int(pair_e[k]))
                    mb(int(pair_e[k]))
                tb, sb = eval_ex_ts(ag, pair_e)
                return float((ta - tb).mean()), float((sa - sb).mean())

            th45, sh45 = e_diff(lambda s: env.test_set_hp(s, 45, 75), lambda s: env.test_set_hp(s, 35, 75))
            th25, sh25 = e_diff(lambda s: env.test_set_hp(s, 25, 75), lambda s: env.test_set_hp(s, 15, 75))
            tpt, spt = e_diff(
                lambda s: env.test_set_potions(s, [fire, 1], 2),
                lambda s: env.test_set_potions(s, [1, 1], 2),
            )
            tgl, sgl = e_diff(
                lambda s: env.test_set_gold(s, env.slot_info(s)["gold"] + 100),
                lambda s: None,
            )
            row["act2_exit_snr"] = {
                "teacher_v_mean": float(t0.mean()),
                "student_mae": float("nan") if getattr(ag, "_teacher_only", False) else mae,
                "snr_hp10": float("nan") if getattr(ag, "_teacher_only", False) else float(th45 / max(1e-6, mae)),
                "t_hp45": th45, "s_hp45": sh45,
                "t_hp25": th25, "s_hp25": sh25,
                "t_pot": tpt, "s_pot": spt,
                "t_gold": tgl, "s_gold": sgl,
            }
        results["checkpoints"][name] = row
    return results


def _load_agent_for_probes(
    ckpt_path: Path,
    device: torch.device,
    *,
    character: str | None = None,
) -> tuple[AgentV2, str]:
    agent, ckpt, _, char = load_v2_checkpoint_agent(ckpt_path, device, character=character, allow_teacher_only=True)
    agent._teacher_only = bool(ckpt.get("_teacher_only", False))
    return agent, char


def main() -> None:
    p = argparse.ArgumentParser(description="Value Economics & SearchNet SNR counterfactual probes")
    p.add_argument("checkpoints", nargs="+", type=Path)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--in-dist", action="store_true", help="Evaluate on real on-policy Act 2 snapshots")
    p.add_argument("--snaps", type=int, default=24)
    p.add_argument("--character", type=str, default=None, help="Override character (default: infer from checkpoint config)")
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loaded = {str(cp): _load_agent_for_probes(cp, device, character=args.character) for cp in args.checkpoints}
    agents = {k: v[0] for k, v in loaded.items()}
    chars = {k: v[1] for k, v in loaded.items()}
    if args.in_dist:
        uniq_chars = set(chars.values())
        if len(uniq_chars) > 1 and args.character is None:
            raise ValueError(f"--in-dist requires checkpoints of the same character, got {chars}")
        char_shared = next(iter(uniq_chars))
        collector = agents[str(args.checkpoints[-1])]
        out: dict[str, object] = {
            "indist_act2": run_indist_act2_value_economics(agents, collector, device, n_snaps=args.snaps, character=char_shared),
            "legacy_7": {k: run_resource_value_probes(ag, device, n_seeds=args.seeds, character=chars[k]) for k, ag in agents.items()},
        }
    else:
        out = {
            k: {
                "character": chars[k],
                "legacy_7": run_resource_value_probes(ag, device, n_seeds=args.seeds, character=chars[k]),
                "economics": run_value_economics_probes(ag, device, n_seeds=args.seeds, character=chars[k]),
            }
            for k, ag in agents.items()
        }
    txt = json.dumps(out, indent=2)
    print(txt)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(txt)


if __name__ == "__main__":
    main()
