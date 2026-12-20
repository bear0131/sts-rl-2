"""Unit tests for M3 full-coverage distributional combat transition module."""

from __future__ import annotations

import numpy as np
import torch

from sts2.v2.dist_transition import (
    DistTransitionHead,
    build_onpolicy_combat_targets,
)


def _mock_combat_obs(
    p_hp: list[int],
    p_blk: list[int],
    verbs: list[int],
    tgts: list[int],
    enemy_alive: list[list[bool]],
    enemy_hp: list[list[int]],
    enemy_blk: list[list[int]],
    n_legal: list[int] | None = None,
) -> dict[str, np.ndarray]:
    n = len(p_hp)
    e_cap = 5
    k_cap = 4
    ef = np.zeros((n, e_cap, 63), dtype=np.float32)
    ne = np.zeros(n, dtype=np.int32)
    for i in range(n):
        ne[i] = len(enemy_alive[i])
        for j, al in enumerate(enemy_alive[i]):
            ef[i, j, 0] = 1.0 if al else 0.0
            ef[i, j, 2] = float(enemy_hp[i][j]) / 200.0
            ef[i, j, 7] = float(enemy_blk[i][j]) / 50.0

    pf = np.zeros((n, 228), dtype=np.float32)
    pf[:, 0] = np.asarray(p_blk, dtype=np.float32) / 50.0
    hp_f = np.zeros((n, 3), dtype=np.float32)
    hp_f[:, 0] = np.asarray(p_hp, dtype=np.float32) / 100.0

    lv = np.zeros((n, k_cap), dtype=np.int8)
    lt = np.full((n, k_cap), -1, dtype=np.int8)
    lv[:, 0] = np.asarray(verbs, dtype=np.int8)
    lt[:, 0] = np.asarray(tgts, dtype=np.int8)
    nl = np.full(n, 2, dtype=np.int32) if n_legal is None else np.asarray(n_legal, dtype=np.int32)
    return {
        "n_legal": nl,
        "legal_verb": lv,
        "legal_tgt": lt,
        "hp_cur_flt": hp_f,
        "player_flt": pf,
        "enemy_flt": ef,
        "n_enemies": ne,
    }


def test_onpolicy_targets_cover_kills_deaths_and_mask_escapes_and_minions() -> None:
    # 6 combat steps across 6 slots at t=0, plus 1 follow-up combat step at t=1 on slot 0:
    # slot 0 (t=0->1): SAME_COMBAT targeted attack deals 9 dmg to enemy 0 (20->11 HP, blk 4->0), player blk 5->5
    # slot 1 (t=0): EXIT_VICTORY single alive enemy -> tgt_hp_next=0, t_valid=True, p_hp_valid=False, term_y=1
    # slot 2 (t=0): EXIT_VICTORY multi-alive enemies (boss + minion) -> t_valid=False (no minion/side-kill mislabel!), term_y=1
    # slot 3 (t=0): EXIT_ESCAPE -> ALL masks False!
    # slot 4 (t=0): PLAYER_DEATH (term=True, trunc=False) -> p_hp_delta=-12, p_hp_valid=True, t_valid=False, term_y=2
    # slot 5 (t=0): TRUNCATED -> ALL masks False!
    flat_t = np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.int64)
    flat_s = np.array([0, 0, 1, 2, 3, 4, 5], dtype=np.int64)
    flat_act = np.zeros(7, dtype=np.int32)
    obs = _mock_combat_obs(
        p_hp=[60, 60, 50, 50, 40, 12, 30],
        p_blk=[5, 5, 10, 0, 0, 0, 0],
        verbs=[2, 0, 2, 2, 3, 0, 2],
        tgts=[0, -1, 0, 0, -1, -1, 0],
        enemy_alive=[[True], [True], [True], [True, True], [True], [True], [True]],
        enemy_hp=[[20], [11], [9], [15, 20], [30], [25], [10]],
        enemy_blk=[[4], [0], [0], [0, 0], [0], [0], [0]],
    )
    term_buf = np.zeros((3, 6), dtype=np.bool_)
    trunc_buf = np.zeros((3, 6), dtype=np.bool_)
    term_buf[0, 4] = True
    trunc_buf[0, 5] = True

    res_exit = np.zeros((3, 9), dtype=np.float32)
    res_exit[0, 5] = 1.0  # slot 1 victory
    res_exit[1, 5] = 1.0  # slot 2 victory
    res_exit[2, 6] = 1.0  # slot 3 escape
    exit_records = [{"t": 1, "slots": np.array([1, 2, 3], dtype=np.int32), "obs": {"res_flt": res_exit}}]

    t, counts = build_onpolicy_combat_targets(flat_t, flat_s, obs, flat_act, exit_records, term_buf, trunc_buf)

    # Row 0 (slot 0, t=0->1 SAME_COMBAT)
    assert t["p_hp_valid"][0] and t["p_hp_delta"][0] == 0
    assert t["p_blk_valid"][0] and t["p_blk_next"][0] == 5
    assert t["t_valid"][0] and t["t_hp_delta"][0] == -9 and t["t_hp_next"][0] == 11 and t["t_blk_delta"][0] == -4
    assert t["term_valid"][0] and t["term_y"][0] == 0

    # Row 2 (slot 1 EXIT_VICTORY single alive enemy)
    assert not t["p_hp_valid"][2] and not t["p_blk_valid"][2]
    assert t["t_valid"][2] and t["t_hp_delta"][2] == -9 and t["t_hp_next"][2] == 0
    assert t["term_valid"][2] and t["term_y"][2] == 1

    # Row 3 (slot 2 EXIT_VICTORY multi-enemy: term_y=1, t_valid=False!)
    assert not t["p_hp_valid"][3] and not t["t_valid"][3]
    assert t["term_valid"][3] and t["term_y"][3] == 1

    # Row 4 (slot 3 EXIT_ESCAPE: all masked!)
    assert not t["p_hp_valid"][4] and not t["p_blk_valid"][4] and not t["t_valid"][4] and not t["term_valid"][4]

    # Row 5 (slot 4 PLAYER_DEATH)
    assert t["p_hp_valid"][5] and t["p_hp_delta"][5] == -12
    assert not t["p_blk_valid"][5] and not t["t_valid"][5]
    assert t["term_valid"][5] and t["term_y"][5] == 2

    # Row 6 (slot 5 TRUNCATED: all masked!)
    assert not t["p_hp_valid"][6] and not t["t_valid"][6] and not t["term_valid"][6]

    assert counts["n_same_combat"] == 1
    assert counts["n_exit_victory"] == 2
    assert counts["n_exit_victory_tgt1"] == 1
    assert counts["n_exit_escape"] == 1
    assert counts["n_player_death"] == 1


def test_dist_transition_head_private_rng_and_empty_mask_safe() -> None:
    torch.manual_seed(123)
    ref_a = torch.randn(4)
    torch.manual_seed(123)
    head = DistTransitionHead(d_model=32, hidden=16)
    ref_b = torch.randn(4)
    # Creating DistTransitionHead must NEVER consume the global PyTorch RNG stream!
    assert torch.equal(ref_a, ref_b)

    h4 = torch.randn(8, 32, requires_grad=True)
    h8 = torch.randn(8, 32, requires_grad=True)
    empty_t = {
        "p_hp_delta": torch.zeros(8, dtype=torch.int16),
        "p_hp_valid": torch.zeros(8, dtype=torch.bool),
        "p_blk_delta": torch.zeros(8, dtype=torch.int16),
        "p_blk_next": torch.zeros(8, dtype=torch.int16),
        "p_blk_valid": torch.zeros(8, dtype=torch.bool),
        "t_hp_delta": torch.zeros(8, dtype=torch.int16),
        "t_hp_next": torch.zeros(8, dtype=torch.int16),
        "t_blk_delta": torch.zeros(8, dtype=torch.int16),
        "t_valid": torch.zeros(8, dtype=torch.bool),
        "term_y": torch.zeros(8, dtype=torch.int8),
        "term_valid": torch.zeros(8, dtype=torch.bool),
    }
    loss = head.compute_loss(h4, h8, empty_t)
    assert torch.isfinite(loss) and loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(h4.grad).all() and torch.isfinite(h8.grad).all()


def test_dist_combat_branches_zero_main_trajectory_perturbation() -> None:
    """Enabling DistCombatBranches(rate=0.5) must produce 100% bit-identical main trajectories,
    rewards, phases, and terminal masks as running with branches disabled!
    """
    import sts_v2_native as C
    from sts2.v2.dist_transition import DistCombatBranches

    def run_rollout(enable_branches: bool):
        rc = C.RewardConfig()
        rc.enable_act4 = True
        rc.force_last_chance_keys = True
        env = C.VecStsEnv(8, 20, 777001, 2, rc, "ironclad")
        b_env = C.VecStsEnv(8, 20, 777001, 2, rc, "ironclad") if enable_branches else None
        br = DistCombatBranches(horizon=64, num_envs=8, rate=0.5, seed=99, rank=0, round_idx=1) if enable_branches else None
        rng = np.random.default_rng(12345)
        all_acts, all_rews, all_terms, all_phases = [], [], [], []
        for t in range(64):
            ph, _ = env.get_phases_and_versions()[:2]
            all_phases.append(ph.copy())
            acts = np.zeros(8, dtype=np.int32)
            us = np.nonzero(ph == C.PHASE_UPPER)[0].astype(np.int32)
            cs = np.nonzero(ph == C.PHASE_COMBAT)[0].astype(np.int32)
            if len(us):
                u = env.encode_upper_batch(us)
                for i, s in enumerate(us):
                    nl = int(u["n_legal"][i])
                    ch = int(rng.integers(0, nl)) if nl > 0 else 0
                    acts[s] = int(u["legal_action_id"][i, ch]) if nl > 0 else 0
            if len(cs):
                c = env.encode_combat_batch(cs)
                choices = np.zeros(len(cs), dtype=np.int32)
                for i, s in enumerate(cs):
                    nl = int(c["n_legal"][i])
                    ch = int(rng.integers(0, nl)) if nl > 0 else 0
                    choices[i] = ch
                    acts[s] = int(c["legal_action_id"][i, ch]) if nl > 0 else 0
                if br is not None:
                    br.collect_step(t, env, b_env, cs, c, choices)
            rews, terms, truncs, _, _ = env.step_all(acts, True)
            all_acts.append(acts.copy())
            all_rews.append(rews.copy())
            all_terms.append(terms.copy())
        return (
            np.stack(all_acts),
            np.stack(all_rews),
            np.stack(all_terms),
            np.stack(all_phases),
            br.stats if br is not None else None,
        )

    a0, r0, t0, p0, _ = run_rollout(False)
    a1, r1, t1, p1, stats = run_rollout(True)
    assert np.array_equal(a0, a1), "Main actions diverged when DistCombatBranches was enabled!"
    assert np.array_equal(r0, r1), "Main rewards diverged when DistCombatBranches was enabled!"
    assert np.array_equal(t0, t1), "Main terminals diverged when DistCombatBranches was enabled!"
    assert np.array_equal(p0, p1), "Main phases diverged when DistCombatBranches was enabled!"
    assert stats is not None and stats["drawn"] > 0 and stats["same_combat"] > 0
