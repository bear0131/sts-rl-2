"""Automated counterfactual sensitivity probes (OBS-1015 & Wish 2 resource-value emergence)."""

from __future__ import annotations

import numpy as np
import torch

import sts_v2_native as C
from .model import AgentV2
from .rollout import _to_device_dict


@torch.no_grad()
def run_resource_value_probes(
    agent: AgentV2,
    device: torch.device,
    use_bf16: bool = True,
    n_seeds: int = 32,
) -> dict[str, float]:
    """Measure emergent HP, Gold, Potion, Pen Nib, Lizard Tail, and Potion-Slot-Invariance
    value sensitivity on A20 combat exit anchors (ZERO artificial resource rewards!).
    """
    agent.eval()
    env = C.VecStsEnv(n_seeds * 2, ascension=20, base_seed=777001, num_threads=4)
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
            _, v, _ = agent.teacher.forward_exit(pref, ex_t)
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
