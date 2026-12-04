"""Paired algebraic counterexample tests for V2-MRI-STUPOT, V2-MRI-STUPILEDROP, and V2-MRI-STURELICDROP."""

from __future__ import annotations

import copy
import unittest

import torch

import sts_v2_native as C
from sts2.v2.config import ModelConfig
from sts2.v2.model import AgentV2, StudentPrefixCache


def _make_dummy_student_prefix(agent: AgentV2, B: int, S: int = 4) -> StudentPrefixCache:
    ds = agent.cfg.student_d
    nh = agent.cfg.student_heads
    hd = ds // nh
    k_layers = [torch.zeros((B, nh, S, hd), dtype=torch.float32) for _ in range(agent.cfg.student_layers)]
    v_layers = [torch.zeros((B, nh, S, hd), dtype=torch.float32) for _ in range(agent.cfg.student_layers)]
    s_valid = torch.ones((B, S), dtype=torch.bool)
    return StudentPrefixCache(k_layers=k_layers, v_layers=v_layers, s_valid=s_valid)


def _make_base_combat_obs(B: int = 2, pf_dim: int = C.PLAYER_FLT_DIM) -> dict[str, torch.Tensor]:
    # Minimal valid dynamic combat observation matching SearchNetV2.forward & forward_exit schemas.
    return {
        "player_flt": torch.zeros((B, pf_dim), dtype=torch.float32),
        "select_task": torch.zeros((B,), dtype=torch.int64),
        "select_zone": torch.zeros((B,), dtype=torch.int64),
        "pile_totals": torch.tensor([[3.0, 3.0, 0.0]] * B, dtype=torch.float32),
        "hp_cur_flt": torch.tensor([[0.6, 0.5, 0.0]] * B, dtype=torch.float32),
        "hp_max_flt": torch.tensor([[0.8, 0.8, 0.0]] * B, dtype=torch.float32),
        "res_flt": torch.zeros((B, C.RES_FLT_DIM), dtype=torch.float32),
        "rcounter_id": torch.zeros((B, 4), dtype=torch.int64),
        "rcounter_flt": torch.zeros((B, 4, C.RCOUNTER_FLT_DIM), dtype=torch.float32),
        "n_rcounters": torch.zeros((B,), dtype=torch.int64),
        "potion_set_id": torch.zeros((B, 3), dtype=torch.int64),
        "n_potions": torch.zeros((B,), dtype=torch.int64),
        "pile_card_id": torch.zeros((B, 6), dtype=torch.int64),
        "pile_zone": torch.zeros((B, 6), dtype=torch.int64),
        "pile_flt": torch.zeros((B, 6, C.PILE_FLT_DIM), dtype=torch.float32),
        "n_pile_entries": torch.zeros((B,), dtype=torch.int64),
        "hand_id": torch.tensor([[1, 2, 0]] * B, dtype=torch.int64),
        "hand_flt": torch.zeros((B, 3, C.HAND_FLT_DIM), dtype=torch.float32),
        "n_hand": torch.tensor([2] * B, dtype=torch.int64),
        "enemy_int": torch.zeros((B, 2, 5), dtype=torch.int64),
        "enemy_flt": torch.zeros((B, 2, C.ENEMY_FLT_DIM), dtype=torch.float32),
        "n_enemies": torch.tensor([1] * B, dtype=torch.int64),
        "known_top_id": torch.zeros((B, 2), dtype=torch.int64),
        "known_top_flt": torch.zeros((B, 2, C.KNOWN_TOP_FLT_DIM), dtype=torch.float32),
        "n_known_top": torch.zeros((B,), dtype=torch.int64),
        "stasis_id": torch.zeros((B, 1), dtype=torch.int64),
        "stasis_flt": torch.zeros((B, 1, C.STASIS_FLT_DIM), dtype=torch.float32),
        "n_stasis": torch.zeros((B,), dtype=torch.int64),
        "select_id": torch.zeros((B, 1), dtype=torch.int64),
        "select_flt": torch.zeros((B, 1, C.SELECT_FLT_DIM), dtype=torch.float32),
        "n_select": torch.zeros((B,), dtype=torch.int64),
        "pot_phys_id": torch.tensor([[5, 11, 0]] * B, dtype=torch.int64),
        # 4 legal actions: end_turn (verb=0), play card 0 (verb=1), untargeted pot slot 0 (verb=3, src=0), slot 1 (verb=3, src=1)
        "legal_verb": torch.tensor([[0, 1, 3, 3]] * B, dtype=torch.int64),
        "legal_src": torch.tensor([[0, 0, 0, 1]] * B, dtype=torch.int64),
        "legal_tgt": torch.tensor([[0, 0, 0, 0]] * B, dtype=torch.int64),
        "n_legal": torch.tensor([4] * B, dtype=torch.int64),
    }


class StudentAlgebraicInvariantsTest(unittest.TestCase):
    def _build_agent(self, *, nonlinear: bool) -> AgentV2:
        torch.manual_seed(12345)
        cfg = ModelConfig(
            d_model=64,
            n_layers=2,
            n_heads=4,
            ffn_dim=128,
            student_d=64,
            student_layers=2,
            student_heads=4,
            student_ffn=128,
            clean_arch_init=True,
            student_nonlinear_entity_heads=nonlinear,
        )
        agent = AgentV2(cfg)
        agent.eval()
        return agent

    def test_backward_compat_state_dict_unchanged_when_disabled(self) -> None:
        agent = self._build_agent(nonlinear=False)
        keys = set(agent.state_dict().keys())
        for forbidden in ("student.rcounter_act", "student.pile_entry_act", "student.pot_act_mlp"):
            self.assertFalse(any(k.startswith(forbidden) for k in keys), f"unexpected key prefix {forbidden}")

    @torch.no_grad()
    def test_v2_mri_stupot_untargeted_potion_relative_logit_becomes_state_dependent(self) -> None:
        # Two distinct combat states (different HP, player_flt, enemy_flt) with identical two untargeted potions.
        obs = _make_base_combat_obs(B=2)
        obs["hp_cur_flt"][0] = torch.tensor([0.95, 0.90, 0.0])
        obs["hp_cur_flt"][1] = torch.tensor([0.10, 0.08, 0.0])
        obs["player_flt"][0, 0] = 0.2
        obs["player_flt"][1, 0] = 2.5
        obs["enemy_flt"][0, 0, 0] = 0.1
        obs["enemy_flt"][1, 0, 0] = 3.0

        # Legacy linear head: logit(pot0, s) - logit(pot1, s) cancels p_out identically across states.
        legacy = self._build_agent(nonlinear=False)
        pref_l = _make_dummy_student_prefix(legacy, B=2)
        out_l = legacy.student.forward(pref_l, obs, has_sel=False)["logits"]
        rel_l = out_l[:, 2] - out_l[:, 3]
        self.assertLess(float((rel_l[0] - rel_l[1]).abs()), 1e-5)

        # Fixed nonlinear head: relative preference between two untargeted potions varies with combat state.
        fixed = self._build_agent(nonlinear=True)
        pref_f = _make_dummy_student_prefix(fixed, B=2)
        out_f = fixed.student.forward(pref_f, obs, has_sel=False)["logits"]
        rel_f = out_f[:, 2] - out_f[:, 3]
        self.assertGreater(float((rel_f[0] - rel_f[1]).abs()), 1e-3)

        # Swapping physical potion slots must swap the two potion logits exactly.
        obs_swap = copy.deepcopy(obs)
        obs_swap["pot_phys_id"][:, 0] = obs["pot_phys_id"][:, 1]
        obs_swap["pot_phys_id"][:, 1] = obs["pot_phys_id"][:, 0]
        out_swap = fixed.student.forward(pref_f, obs_swap, has_sel=False)["logits"]
        self.assertTrue(torch.allclose(out_swap[:, 2], out_f[:, 3], atol=1e-5))
        self.assertTrue(torch.allclose(out_swap[:, 3], out_f[:, 2], atol=1e-5))

    @torch.no_grad()
    def test_v2_mri_stupiledrop_card_count_zone_swap_distinguishable_and_perm_invariant(self) -> None:
        # Row 0: draw=(2 Strike, 1 Defend), discard=(1 Strike, 2 Defend)
        # Row 1: draw=(1 Strike, 2 Defend), discard=(2 Strike, 1 Defend)
        # Row 2: identical multiset to Row 0, with entries permuted in order.
        obs = _make_base_combat_obs(B=3)
        obs["n_pile_entries"][:] = 4
        # Card IDs: 10 (Strike), 20 (Defend)
        obs["pile_card_id"][0] = torch.tensor([10, 20, 10, 20, 0, 0])
        obs["pile_zone"][0] = torch.tensor([0, 0, 1, 1, 0, 0])
        obs["pile_flt"][0, 0, 0] = 0.20  # 2 Strike in draw
        obs["pile_flt"][0, 1, 0] = 0.10  # 1 Defend in draw
        obs["pile_flt"][0, 2, 0] = 0.10  # 1 Strike in discard
        obs["pile_flt"][0, 3, 0] = 0.20  # 2 Defend in discard
        obs["pile_flt"][0, 0, 1] = 1.0   # Strike upgraded in draw

        # Row 1 swaps multiplicities & upgrade between Strike and Defend in each zone!
        obs["pile_card_id"][1] = torch.tensor([10, 20, 10, 20, 0, 0])
        obs["pile_zone"][1] = torch.tensor([0, 0, 1, 1, 0, 0])
        obs["pile_flt"][1, 0, 0] = 0.10
        obs["pile_flt"][1, 1, 0] = 0.20
        obs["pile_flt"][1, 2, 0] = 0.20
        obs["pile_flt"][1, 3, 0] = 0.10
        obs["pile_flt"][1, 1, 1] = 1.0   # Defend upgraded in draw instead of Strike

        # Row 2 is a pure permutation of Row 0's 4 pile entries.
        perm = [3, 1, 2, 0]
        obs["pile_card_id"][2, :4] = obs["pile_card_id"][0, perm]
        obs["pile_zone"][2, :4] = obs["pile_zone"][0, perm]
        obs["pile_flt"][2, :4] = obs["pile_flt"][0, perm]

        legacy = self._build_agent(nonlinear=False)
        out_l = legacy.student.forward(_make_dummy_student_prefix(legacy, B=3), obs, has_sel=False)
        self.assertLess(float((out_l["logits"][0] - out_l["logits"][1]).abs().max()), 1e-5)

        fixed = self._build_agent(nonlinear=True)
        out_f = fixed.student.forward(_make_dummy_student_prefix(fixed, B=3), obs, has_sel=False)
        diff_swap = float((out_f["logits"][0] - out_f["logits"][1]).abs().max())
        diff_perm = float((out_f["logits"][0] - out_f["logits"][2]).abs().max())
        self.assertGreater(diff_swap, 1e-3, "Swapping card multiplicities/upgrades across zones must be distinguishable")
        self.assertLess(diff_perm, 1e-5, "Within-zone pile entry order must remain permutation-invariant")

    @torch.no_grad()
    def test_v2_mri_sturelicdrop_relic_counter_swap_distinguishable_in_mid_and_exit(self) -> None:
        # Row 0: Pen Nib (id=12)=6, Nunchaku (id=34)=8
        # Row 1: Pen Nib (id=12)=8, Nunchaku (id=34)=6
        # Row 2: Row 0 with the two relic rows swapped in order (must be permutation-invariant).
        obs = _make_base_combat_obs(B=3)
        obs["n_rcounters"][:] = 2
        obs["rcounter_id"][0, :2] = torch.tensor([12, 34])
        obs["rcounter_flt"][0, 0, 0] = 0.6
        obs["rcounter_flt"][0, 1, 0] = 0.8

        obs["rcounter_id"][1, :2] = torch.tensor([12, 34])
        obs["rcounter_flt"][1, 0, 0] = 0.8
        obs["rcounter_flt"][1, 1, 0] = 0.6

        obs["rcounter_id"][2, :2] = torch.tensor([34, 12])
        obs["rcounter_flt"][2, 0] = obs["rcounter_flt"][0, 1]
        obs["rcounter_flt"][2, 1] = obs["rcounter_flt"][0, 0]

        legacy = self._build_agent(nonlinear=False)
        pref_l = _make_dummy_student_prefix(legacy, B=3)
        mid_l = legacy.student.forward(pref_l, obs, has_sel=False)["logits"]
        _, exit_l = legacy.student.forward_exit(pref_l, obs)
        self.assertLess(float((mid_l[0] - mid_l[1]).abs().max()), 1e-5)
        self.assertLess(float((exit_l[0] - exit_l[1]).abs()), 1e-5)

        fixed = self._build_agent(nonlinear=True)
        pref_f = _make_dummy_student_prefix(fixed, B=3)
        mid_f = fixed.student.forward(pref_f, obs, has_sel=False)["logits"]
        exit_logits_f, _ = fixed.student.forward_exit(pref_f, obs)
        self.assertGreater(float((mid_f[0] - mid_f[1]).abs().max()), 1e-3)
        self.assertGreater(float((exit_logits_f[0] - exit_logits_f[1]).abs().max()), 1e-3)
        # Permutation invariance when relic IDs move together with their counters
        self.assertLess(float((mid_f[0] - mid_f[2]).abs().max()), 1e-5)
        self.assertLess(float((exit_logits_f[0] - exit_logits_f[2]).abs().max()), 1e-5)

    @torch.no_grad()
    def test_padding_isolation_and_non_clean_init_and_no_decay_groups(self) -> None:
        from sts2.v2.config import TrainConfig
        from sts2.v2.ppo import build_optimizers

        # 1. Non-zero garbage in padded (invalid) relic/pile slots must have ZERO effect on outputs.
        fixed = self._build_agent(nonlinear=True)
        pref = _make_dummy_student_prefix(fixed, B=2)
        obs = _make_base_combat_obs(B=2)
        obs["n_rcounters"][:] = 1
        obs["rcounter_id"][:, 0] = 12
        obs["rcounter_flt"][:, 0, 0] = 0.5
        obs["n_pile_entries"][:] = 1
        obs["pile_card_id"][:, 0] = 10
        obs["pile_zone"][:, 0] = 0
        obs["pile_flt"][:, 0, 0] = 0.3

        obs_pad_dirty = copy.deepcopy(obs)
        # Corrupt inactive slots (indices >= n_rcounters / n_pile_entries) with large finite values.
        obs_pad_dirty["rcounter_id"][:, 1:] = 25
        obs_pad_dirty["rcounter_flt"][:, 1:, :] = 9.5
        obs_pad_dirty["pile_card_id"][:, 1:] = 30
        obs_pad_dirty["pile_zone"][:, 1:] = 2
        obs_pad_dirty["pile_flt"][:, 1:, :] = 7.5

        mid_clean = fixed.student.forward(pref, obs, has_sel=False)["logits"]
        mid_dirty = fixed.student.forward(pref, obs_pad_dirty, has_sel=False)["logits"]
        exit_clean, _ = fixed.student.forward_exit(pref, obs)
        exit_dirty, _ = fixed.student.forward_exit(pref, obs_pad_dirty)
        self.assertTrue(torch.allclose(mid_clean, mid_dirty, atol=1e-6))
        self.assertTrue(torch.allclose(exit_clean, exit_dirty, atol=1e-6))

        # 2. Works with clean_arch_init=False as well.
        torch.manual_seed(99)
        cfg_plain = ModelConfig(
            d_model=64, n_layers=2, n_heads=4, ffn_dim=128,
            student_d=64, student_layers=2, student_heads=4, student_ffn=128,
            clean_arch_init=False, student_nonlinear_entity_heads=True,
        )
        ag_plain = AgentV2(cfg_plain).eval()
        out_plain = ag_plain.student.forward(_make_dummy_student_prefix(ag_plain, B=2), obs, has_sel=False)
        self.assertTrue(torch.isfinite(out_plain["logits"]).all())

        # 3. Under clean_arch_init=True, new FastRMSNorm weights & Linear biases land in weight_decay=0 group.
        adam, _muon = build_optimizers(fixed, TrainConfig(model=fixed.cfg))
        zero_wd_ids = {id(p) for g in adam.param_groups if g["weight_decay"] == 0.0 for p in g["params"]}
        pos_wd_ids = {id(p) for g in adam.param_groups if g["weight_decay"] > 0.0 for p in g["params"]}
        for head in (fixed.student.rcounter_act, fixed.student.pile_entry_act, fixed.student.pot_act_mlp):
            self.assertIn(id(head[0].weight), zero_wd_ids)  # FastRMSNorm weight
            self.assertIn(id(head[2].bias), zero_wd_ids)    # Linear bias
            self.assertIn(id(head[2].weight), pos_wd_ids)   # Linear 2D matrix


if __name__ == "__main__":
    unittest.main()
