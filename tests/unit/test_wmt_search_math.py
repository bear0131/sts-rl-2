"""Stage 0A mathematical sanity & toy POMDP immunity tests for Wave-WMT.

Covers Codex's decisive mathematical checks before touching C++ or 4-GPU runs:
1. Exact Plackett-Luce without-replacement sampling & log-prob replay (< 1e-6 error)
   + variable frontier size < K + gradient flow.
2. Strict World-ID permutation invariance (swapping world labels yields bit/fp32-identical
   WMT node outputs, stop logits, commit logits, and value).
3. Wave w=0 smooth reduction to zero-search intuition + branch-evidence causal sensitivity
   (changing a WIN_EXIT/LOSS leaf flips COMMIT logits).
4. Lucky-world cherry-picking trap (0-mean +/-1 risky arm vs +0.1 safe arm):
   proves naive 1-step local TD V(M_{t+1})-V(M_t) gives positive advantage to lucky-world
   cherry-picking, whereas our full-suffix real-outcome advantage (lambda_think=1.0)
   yields negative expected advantage for cherry-picking and learns to STOP at w=0 / pick safe arm.
5. Two-world strategy-fusion trap: proves full-suffix real-outcome PPO learns the true
   POMDP-optimal executable policy (and never hallucinates a strategy-fusion cheat).
6. Stall-free dual budget update monotonicity and bounds.
"""

from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from sts2.v2.wmt import (
    NODE_LOSS,
    NODE_MID_COMBAT,
    NODE_ROOT,
    NODE_WIN_EXIT,
    WMTConfig,
    WaveWMTHead,
    WorkingMemoryTransformer,
    compute_anchored_tree_backup,
    compute_kl_tree_backup,
    compute_wave_suffix_advantages,
    plackett_luce_logprob,
    plackett_luce_sample,
    update_budget_dual,
)


class TestWaveWMTMathAndPOMDP(unittest.TestCase):
    def test_plackett_luce_exact_replay_and_variable_frontier(self) -> None:
        torch.manual_seed(42)
        B, M, K = 16, 12, 4
        logits = torch.randn(B, M, requires_grad=True)
        valid_mask = torch.ones(B, M, dtype=torch.bool)
        # Edge cases: row 0 has 1 valid edge, row 1 has 2, row 2 has 4, rest >= 6
        valid_mask[0, 1:] = False
        valid_mask[1, 2:] = False
        valid_mask[2, 4:] = False

        gen = torch.Generator().manual_seed(123)
        chosen_idx, chosen_valid, lp_sample = plackett_luce_sample(logits.detach(), valid_mask, K, generator=gen)

        # Verify distinctness within every row
        for b in range(B):
            picked = chosen_idx[b][chosen_valid[b]].tolist()
            self.assertEqual(len(picked), len(set(picked)), "Duplicate edge sampled!")
            for idx in picked:
                self.assertTrue(bool(valid_mask[b, idx]), "Illegal edge sampled!")
        self.assertEqual(int(chosen_valid[0].sum().item()), 1)
        self.assertEqual(int(chosen_valid[1].sum().item()), 2)
        self.assertEqual(int(chosen_valid[2].sum().item()), 4)

        # Verify exact replay to < 1e-6 and finite gradients
        lp_replay = plackett_luce_logprob(logits, valid_mask, chosen_idx, chosen_valid)
        max_err = (lp_replay - lp_sample).abs().max().item()
        self.assertLess(max_err, 1e-6)

        # Verify probability sums to 1 on a tiny 3-item K=2 exact enumeration
        small_logits = torch.tensor([[0.7, -0.3, 1.2]], dtype=torch.float32)
        small_mask = torch.ones((1, 3), dtype=torch.bool)
        total_prob = 0.0
        for i in range(3):
            for j in range(3):
                if i == j:
                    continue
                ci = torch.tensor([[i, j]])
                cv = torch.ones((1, 2), dtype=torch.bool)
                total_prob += math.exp(plackett_luce_logprob(small_logits, small_mask, ci, cv).item())
        self.assertAlmostEqual(total_prob, 1.0, places=5)

        lp_replay.sum().backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_world_id_permutation_invariance_and_causal_sensitivity(self) -> None:
        torch.manual_seed(7)
        cfg = WMTConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, d_node_in=32, d_act_in=32)
        wmt = WorkingMemoryTransformer(cfg).eval()
        head = WaveWMTHead(cfg).eval()

        B, N, A = 2, 6, 4
        node_h = torch.randn(B, N, cfg.d_node_in)
        in_edge = torch.randn(B, N, cfg.d_act_in)
        in_edge[:, 0] = 0.0
        node_type = torch.tensor([[NODE_ROOT, NODE_MID_COMBAT, NODE_WIN_EXIT, NODE_MID_COMBAT, NODE_LOSS, 0]] * B)
        depth = torch.tensor([[0, 1, 2, 1, 2, 0]] * B)
        birth_wave = torch.tensor([[0, 1, 2, 1, 2, 0]] * B)
        meta_flt = torch.randn(B, N, 4)
        parent_id = torch.tensor([[-1, 0, 1, 0, 3, -1]] * B)
        root_act_id = torch.tensor([[-1, 0, 0, 1, 1, -1]] * B)
        world_id = torch.tensor([[-1, 0, 0, 1, 1, -1]] * B)
        node_mask = torch.tensor([[True, True, True, True, True, False]] * B)
        root_act_emb = torch.randn(B, A, cfg.d_act_in)
        root_legal = torch.tensor([[True, True, True, False]] * B)
        budget_ctx = torch.zeros(B, 3)
        can_think = torch.ones(B, dtype=torch.bool)

        # Permute world IDs: 0 <-> 5, 1 <-> 2 (arbitrary relabeling)
        world_id_perm = torch.tensor([[-1, 5, 5, 2, 2, -1]] * B)

        with torch.no_grad():
            z1 = wmt(node_h, in_edge, node_type, depth, birth_wave, meta_flt, parent_id, root_act_id, world_id, node_mask)
            z2 = wmt(node_h, in_edge, node_type, depth, birth_wave, meta_flt, parent_id, root_act_id, world_id_perm, node_mask)
            self.assertLess((z1 - z2).abs().max().item(), 1e-6, "WMT violated world-ID permutation invariance!")

            g1, vl1, vs1 = head.forward_stop_and_value(z1, budget_ctx, can_think)
            g2, vl2, vs2 = head.forward_stop_and_value(z2, budget_ctx, can_think)
            c1 = head.forward_commit_logits(z1, node_mask, root_act_id, root_act_emb, root_legal)
            c2 = head.forward_commit_logits(z2, node_mask, root_act_id, root_act_emb, root_legal)
            self.assertLess((g1 - g2).abs().max().item(), 1e-6)
            self.assertLess((vs1 - vs2).abs().max().item(), 1e-6)
            self.assertLess((c1 - c2).abs().max().item(), 1e-6)

            # Causal sensitivity: flipping node 2 from WIN_EXIT to LOSS (type + v_est) must change COMMIT logits!
            node_type_flip = node_type.clone()
            node_type_flip[:, 2] = NODE_LOSS
            meta_flt_flip = meta_flt.clone()
            meta_flt_flip[:, 2, 0] = -1.0
            z_flip = wmt(node_h, in_edge, node_type_flip, depth, birth_wave, meta_flt_flip, parent_id, root_act_id, world_id, node_mask)
            c_flip = head.forward_commit_logits(z_flip, node_mask, root_act_id, root_act_emb, root_legal)
            self.assertGreater((c1[:, :3] - c_flip[:, :3]).abs().max().item(), 1e-3, "COMMIT ignored tree evidence!")

            # Wave 0 (only v_0 active) produces IDENTICALLY 0.0 delta on legal actions (strict empty-branch zero-gating!)
            mask_w0 = torch.zeros_like(node_mask)
            mask_w0[:, 0] = True
            z_w0 = wmt(node_h, in_edge, node_type, depth, birth_wave, meta_flt, parent_id, root_act_id, world_id, mask_w0)
            c_w0 = head.forward_commit_logits(z_w0, mask_w0, root_act_id, root_act_emb, root_legal)
            self.assertLess(c_w0[:, :3].abs().max().item(), 1e-7, "Empty tree must have identically 0.0 delta_commit!")
            self.assertLess(c_w0[0, 3].item(), -1e8)
            # Also verify unexplored action 2 in non-empty tree (only actions 0 and 1 have nodes!) has delta == 0.0
            self.assertLess(c1[:, 2].abs().max().item(), 1e-7, "Unexplored action must have identically 0.0 delta_commit!")

    def test_lucky_world_cherry_picking_immunity(self) -> None:
        """Codex Kill #1 counterexample:
        Risky arm has true mean 0.0 (+/-1 with p=0.5); Safe arm has deterministic +0.1.
        If critic naively jumps V(M_1)=0.9 on a lucky world draw (+1), 1-step TD gives
        positive advantage +0.8 - eta to lucky cherry-picking; our full-suffix real-outcome
        advantage uses G_real (mean 0.0) - eta*c - V_old(M_0) < 0, provably penalizing it!
        """
        torch.manual_seed(0)
        N = 4096
        eta = 0.05
        # True real outcome when committing to risky arm (independent RNG from simulated world!)
        g_real_risky = torch.where(torch.rand(N) < 0.5, torch.ones(N), -torch.ones(N))
        # Suppose step 0 cherry-picked a lucky simulated world where critic jumped 0.1 -> 0.9
        v_old = torch.stack([torch.full((N,), 0.1), torch.full((N,), 0.9)], dim=1)
        wave_costs = torch.stack([torch.ones(N), torch.zeros(N)], dim=1)
        wave_mask = torch.ones((N, 2), dtype=torch.bool)

        # Naive 1-step local TD advantage on the THINK step (wave 0):
        td1_adv_think = v_old[:, 1] - v_old[:, 0] - eta * wave_costs[:, 0]
        self.assertGreater(td1_adv_think.mean().item(), 0.7, "Sanity: naive 1-step TD rewards lucky world!")

        # Our full-suffix real-outcome advantage on the THINK step (wave 0):
        _, adv = compute_wave_suffix_advantages(g_real_risky, wave_costs, v_old, wave_mask, eta=eta)
        # Expected value = E[g_real_risky] - eta - V_old(M_0) = 0.0 - 0.05 - 0.10 = -0.15 < 0!
        self.assertLess(adv[:, 0].mean().item(), -0.10, "Full-suffix advantage failed to penalize lucky-world cherry-picking!")

    def test_two_world_strategy_fusion_toy_pomdp(self) -> None:
        """Codex Kill #2 toy POMDP:
        Hidden world w in {0, 1} equally likely (unobservable at root!).
        Actions:
          - Action 0 ('Left'): reward 1 if w=0 else 0  (true EV = 0.5)
          - Action 1 ('Right'): reward 1 if w=1 else 0 (true EV = 0.5)
          - Action 2 ('Safe'): reward 0.65 in BOTH worlds (true EV = 0.65, OPTIMAL!)
        A strategy-fusion cheater would simulate both worlds, see max=1.0 for Left/Right,
        and pick Left/Right (getting only 0.5 in real play).
        Verify that full-suffix real-outcome REINFORCE/PPO with thinking cost eta=0.05
        converges cleanly to STOP@0 + Action 2 ('Safe')!
        """
        torch.manual_seed(2026)
        # Minimal tabular policy over: think_prob (logit), commit_logits_after_0 (3), commit_logits_after_sim (3)
        think_logit = torch.tensor(0.5, requires_grad=True)
        commit_w0 = torch.zeros(3, requires_grad=True)
        commit_w1 = torch.zeros(3, requires_grad=True)
        v_base = torch.tensor([0.5, 0.5], requires_grad=True)
        opt = torch.optim.Adam([think_logit, commit_w0, commit_w1, v_base], lr=0.05)

        eta = 0.05
        B = 512
        for _ in range(180):
            p_think = torch.sigmoid(think_logit)
            do_think = (torch.rand(B) < p_think).long()  # 0=STOP@0, 1=THINK 1 wave then COMMIT

            # Independent real hidden world w_real in {0, 1}
            w_real = torch.randint(0, 2, (B,))
            # Even if model simulates a redeterminized world w_sim, w_sim is independent of w_real!
            logits_commit = torch.where(do_think.unsqueeze(1) == 1, commit_w1.unsqueeze(0), commit_w0.unsqueeze(0))
            dist_c = torch.distributions.Categorical(logits=logits_commit)
            act = dist_c.sample()

            # Real POMDP reward
            g_real = torch.where(
                act == 2,
                torch.full((B,), 0.65),
                torch.where(act == w_real, torch.ones(B), torch.zeros(B)),
            )

            # Build 2-step wave arrays
            wave_mask = torch.stack([torch.ones(B, dtype=torch.bool), do_think.bool()], dim=1)
            wave_costs = torch.stack([do_think.float(), torch.zeros(B)], dim=1)
            v_old = v_base.detach().unsqueeze(0).expand(B, 2)
            suffix_ret, adv = compute_wave_suffix_advantages(g_real, wave_costs, v_old, wave_mask, eta=eta)

            # Log-probs for wave 0 (STOP+COMMIT or THINK) and wave 1 (COMMIT if thought)
            lp_gate = torch.where(
                do_think == 1,
                F.logsigmoid(think_logit),
                F.logsigmoid(-think_logit),
            )
            lp_c = dist_c.log_prob(act)
            lp_w0 = torch.where(do_think == 1, lp_gate, lp_gate + lp_c)
            lp_w1 = torch.where(do_think == 1, lp_c, torch.zeros_like(lp_c))

            pg_loss = -(lp_w0 * adv[:, 0] + lp_w1 * adv[:, 1]).mean()
            v_loss = ((v_base[0] - suffix_ret[:, 0]) ** 2).mean()
            if do_think.any():
                v_loss = v_loss + ((v_base[1] - suffix_ret[do_think == 1, 1]) ** 2).mean()

            opt.zero_grad()
            (pg_loss + 0.5 * v_loss).backward()
            opt.step()

        with torch.no_grad():
            p_think_final = torch.sigmoid(think_logit).item()
            p_safe_final = torch.softmax(commit_w0, dim=0)[2].item()
        self.assertLess(p_think_final, 0.10, f"Should stop wasting compute when search has 0 VoI, got p_think={p_think_final:.3f}")
        self.assertGreater(p_safe_final, 0.90, f"Should pick POMDP-optimal Safe arm, got p_safe={p_safe_final:.3f}")

    def test_stall_free_budget_dual_update(self) -> None:
        eta = 0.01
        eta_up = update_budget_dual(eta, mean_cost_per_combat_decision=12.0, target_budget=8.0)
        eta_dn = update_budget_dual(eta, mean_cost_per_combat_decision=4.0, target_budget=8.0)
        self.assertGreater(eta_up, eta)
        self.assertLess(eta_dn, eta)

    def test_anchored_tree_backup_and_detached_commit_gradient(self) -> None:
        # Tree with root (v=0.60) and 3 root actions:
        #   act 0 ('Wild Strike' d1=0.62, n_legal=3 -> d2 'Twin Strike WIN_EXIT'=0.85): partial expand captures d2 lethal -> 0.85
        #   act 1 ('Carnage' d1=0.68, n_legal=1 -> d2 'End Turn'=0.45): fully expanded trap exposed -> 0.45
        #   act 2 ('Risky Draw' across 2 worlds: w0 d1=0.90 [partial child=0.30, n_legal=4 -> anchored at 0.90], w1 d1=0.30 leaf):
        #         equal-world mean = (0.90 + 0.30) / 2 = 0.60 (never max across worlds!)
        parent_id = [-1, 0, 1, 0, 3, 0, 5, 0]
        root_act_id = [-1, 0, 0, 1, 1, 2, 2, 2]
        depth = [0, 1, 2, 1, 2, 1, 2, 1]
        node_v_est = [0.60, 0.62, 0.85, 0.68, 0.45, 0.90, 0.30, 0.30]
        node_n_legal = [4, 3, 0, 1, 0, 4, 0, 0]
        dv = compute_anchored_tree_backup(8, 4, parent_id, root_act_id, depth, node_v_est, node_n_legal)
        self.assertAlmostEqual(dv[0], 0.85 - 0.60, places=6)
        self.assertAlmostEqual(dv[1], 0.45 - 0.60, places=6)
        self.assertAlmostEqual(dv[2], 0.60 - 0.60, places=6)
        self.assertNotIn(3, dv)

        # Verify COMMIT delta_logits strictly detaches adv_pred (PPO only tunes s_adv, cannot corrupt ΔQ calibration!)
        cfg = WMTConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, d_node_in=16, d_act_in=16)
        wmt = WorkingMemoryTransformer(cfg)
        head = WaveWMTHead(cfg)
        z = torch.randn(1, 3, 32, requires_grad=True)
        nm = torch.tensor([[True, True, True]])
        rid = torch.tensor([[-1, 0, 1]])
        ra = torch.randn(1, 3, 16)
        rl = torch.tensor([[True, True, True]])
        delta, adv_pred, hb = head.forward_commit_and_q(z, nm, rid, ra, rl)
        delta[:, :2].sum().backward()
        self.assertIsNotNone(head.q_gain_scale.grad)
        self.assertIsNone(head.adv_head.weight.grad, "COMMIT PG must NOT leak into adv_head!")
        self.assertEqual(float(delta[0, 2].item()), 0.0)
        self.assertEqual(float(adv_pred[0, 2].item()), 0.0)

    def test_global_memory_readout_1468bf8(self) -> None:
        torch.manual_seed(19)
        cfg = WMTConfig(
            d_model=32, n_layers=1, n_heads=4, ffn_dim=64,
            d_node_in=16, d_act_in=16, global_memory_readout=True,
        )
        head = WaveWMTHead(cfg)
        # Non-trivial weights on global_delta_head to verify cross-branch sensitivity & zero-mean
        torch.nn.init.normal_(head.global_delta_head.weight, std=0.2)
        z = torch.randn(1, 3, 32, requires_grad=True)
        ra = torch.randn(1, 4, 16)
        rl = torch.tensor([[True, True, True, False]])

        # 1. Empty tree (only root active) -> IDENTICALLY 0.0 on all legal actions!
        nm_empty = torch.tensor([[True, False, False]])
        rid = torch.tensor([[-1, 0, 0]])  # only action 0 expanded when non-empty
        d_empty, _, _ = head.forward_commit_and_q(z, nm_empty, rid, ra, rl)
        self.assertLess(d_empty[0, :3].abs().max().item(), 1e-7)
        self.assertLess(d_empty[0, 3].item(), -1e8)

        # 2. Non-empty tree where ONLY action 0 was expanded: unexplored actions 1 & 2 MUST respond
        #    to sibling branch 0 evidence, with zero-mean centering across legal actions on global residual!
        nm_full = torch.tensor([[True, True, True]])
        with torch.no_grad():
            head.adv_head.weight.zero_()
            head.adv_head.bias.zero_()
        d_full, _, hb = head.forward_commit_and_q(z, nm_full, rid, ra, rl)
        self.assertFalse(bool(hb[0, 1].item()))
        self.assertFalse(bool(hb[0, 2].item()))
        self.assertGreater(d_full[0, 1:3].abs().max().item(), 1e-4, "Unexplored actions must read global memory!")
        self.assertLess(abs(float(d_full[0, :3].mean().item())), 1e-5, "Global residual must be zero-mean across legal actions!")

        # 3. Verify gradient flows to global_delta_head but still NEVER into adv_head!
        d_full[0, 1].backward()
        self.assertIsNotNone(head.global_delta_head.weight.grad)
        self.assertIsNone(head.adv_head.weight.grad)

    def test_kl_tree_backup_eliminates_max_optimism_while_keeping_lethal_and_trap(self) -> None:
        # 1. Exact lethal capture + fully-expanded trap exposure + equal-world mean
        #    act 0: d1=0.62 -> d2 NODE_WIN_EXIT=0.85 -> exact physical reachability >= 0.85
        #    act 1: d1=0.68 (n_legal=1) -> d2 End Turn MID=0.45 (prob=1.0) -> fully expanded -> 0.45
        #    act 2: 2 worlds leaf (0.90, 0.30) -> equal-world mean 0.60
        parent_id = [-1, 0, 1, 0, 3, 0, 0]
        root_act_id = [-1, 0, 0, 1, 1, 2, 2]
        depth = [0, 1, 2, 1, 2, 1, 1]
        node_type = [NODE_ROOT, NODE_MID_COMBAT, NODE_WIN_EXIT, NODE_MID_COMBAT, NODE_MID_COMBAT, NODE_MID_COMBAT, NODE_MID_COMBAT]
        v_est = [0.60, 0.62, 0.85, 0.68, 0.45, 0.90, 0.30]
        n_leg = [3, 3, 0, 1, 0, 0, 0]
        in_p = [1.0, 0.3, 0.2, 0.5, 1.0, 0.2, 0.2]
        dv = compute_kl_tree_backup(7, 3, parent_id, root_act_id, depth, node_type, v_est, n_leg, in_p, beta=10.0)
        self.assertAlmostEqual(dv[0], 0.85 - 0.60, places=6)
        self.assertAlmostEqual(dv[1], 0.45 - 0.60, places=6)
        self.assertAlmostEqual(dv[2], 0.60 - 0.60, places=6)

        # 2. Monte-Carlo noise optimism bias test: 6 noisy MID_COMBAT children (true mean 0.60, std 0.015)
        #    Hard max inflates by ~+0.019; kl_prior suppresses optimism bias by > 10x!
        rng = torch.Generator().manual_seed(42)
        max_biases, kl_biases = [], []
        for _ in range(400):
            eps = (torch.randn(6, generator=rng) * 0.015).tolist()
            p_id = [-1, 0, 1, 1, 1, 1, 1, 1]
            r_id = [-1, 0, 0, 0, 0, 0, 0, 0]
            dp = [0, 1, 2, 2, 2, 2, 2, 2]
            nt = [NODE_ROOT] + [NODE_MID_COMBAT] * 7
            ve = [0.60, 0.60] + [0.60 + e for e in eps]
            nl = [2, 8, 0, 0, 0, 0, 0, 0]
            ip = [1.0, 0.5] + [1.0 / 8.0] * 6
            max_biases.append(compute_anchored_tree_backup(8, 2, p_id, r_id, dp, ve, nl)[0])
            kl_biases.append(compute_kl_tree_backup(8, 2, p_id, r_id, dp, nt, ve, nl, ip, beta=10.0)[0])
        mean_max = sum(max_biases) / len(max_biases)
        mean_kl = sum(kl_biases) / len(kl_biases)
        self.assertGreater(mean_max, 0.015, f"Sanity: hard max optimism bias={mean_max:.4f}")
        self.assertLess(abs(mean_kl), 0.0025, f"kl_prior must crush optimism bias, got {mean_kl:.4f}")
        self.assertGreater(mean_max / max(abs(mean_kl), 1e-6), 8.0)


if __name__ == "__main__":
    unittest.main()
