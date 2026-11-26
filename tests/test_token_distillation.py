from dataclasses import replace
import base64
import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from gymnasium import spaces

from sts2.decision.token_distillation import TokenPlayoutStudent, WholeGameTokenPolicy
from sts2.decision.upper_tokens import EXIT
from sts2.game import action_space as A, deck_context, encode, native_actions as C, vocab


class TokenDistillation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(2211)
        space = encode.obs_space(global_map_view=True, upper_public_context=True,
                                 neow_observation=True, event_option_observation=True)
        deck_context.extend_space(space)
        space.spaces["combat_legal"] = spaces.MultiBinary(C.AUTOREGRESSIVE_SIZE)
        space.spaces["reward_stage"] = spaces.Box(0., 1., (7,))
        space.spaces["combat_exit_anchor"] = spaces.Box(0., 1., (2,))
        cls.space = space
        cls.teacher = WholeGameTokenPolicy(space).eval()
        cls.student = TokenPlayoutStudent().eval()

    def obs(self):
        o = {k: torch.zeros(3, *s.shape) for k, s in self.space.spaces.items()}
        o["phase"].fill_(EXIT)
        o["hand_ids"][:, :2] = torch.tensor([4, 5])
        o["deck_ids"][:, 0] = torch.tensor([3, 2, 1])
        o["player_scalars"][:, :2] = torch.tensor([.18, .4])
        o["potions"][:, 2] = 2
        o["monster_id"][:, :2] = torch.tensor([2, 4])
        o["select_native_indices"][:, 12] = 80
        o["draw_counts"][:, 4] = 2
        o["pile_upgraded_counts"][:, 0, 4] = 1
        o["pile_upgrade_sums"][:, 0, 4] = .2
        ids = [C.AUTOREGRESSIVE_END, C.AUTOREGRESSIVE_PLAY, C.AUTOREGRESSIVE_PLAY + 1,
               C.AUTOREGRESSIVE_PLAY + 11, C.AUTOREGRESSIVE_POTION + 17,
               C.AUTOREGRESSIVE_PICK + 12, C.AUTOREGRESSIVE_MULTI + 1, C.AUTOREGRESSIVE_STOP]
        o["combat_legal"][:, ids] = 1
        return o

    def test_value_token_reads_state_only_and_agrees_with_search_prefix(self):
        from sts2.learning.token_ppo import TokenAgent

        signature = dict(entity_student_depth=2, split_targets=True, shared_hand_slot=True,
                         policy_hidden=64, value_token=True)
        agent = TokenAgent(self.space, **signature).eval()
        net = agent.teacher
        torch.nn.init.normal_(net.value_head[-1].weight, std=.03)
        obs = self.obs()
        root = net.combat_root(obs)
        self.assertIsNone(root.prefix.total)
        legal = obs["combat_legal"].bool()
        changed = {**obs, "search_seen": legal, "search_mean": torch.randn_like(legal.float())}
        with torch.no_grad():
            logits, value = net(changed)
            torch.testing.assert_close(value, root.value)
            self.assertFalse(torch.allclose(logits[legal], root.logits[legal]))
            torch.testing.assert_close(net.value(obs), root.value)
            owners = torch.tensor([2, 0, 2, 1])
            exits = {k: v[owners].clone() for k, v in obs.items()}
            exits["combat_exit_anchor"][:, 0] = 1
            exits["player_scalars"][0, 0] += .01
            exits["deck_ids"][1, 0] = 8
            dense = net.value(exits, EXIT)
            torch.testing.assert_close(net.value_from_prefix(root.prefix, exits, owners), dense, atol=2e-6, rtol=1e-5)
            self.assertNotEqual(dense[0].item(), dense[2].item())
            restored = TokenAgent.from_checkpoint(self.space, dict(signature=signature, agent=agent.state_dict())).eval()
            torch.testing.assert_close(restored.teacher.value(obs), root.value)
            net.value_token.add_(torch.linspace(-.1, .1, 256))
            new_logits, new_value = net(obs)
            torch.testing.assert_close(new_logits, root.logits)
            self.assertFalse(torch.allclose(new_value, root.value))

    def test_mixed_optimizer_restores_both_momenta(self):
        from copy import deepcopy
        from sts2.learning.token_ppo import TokenAgent, TokenConfig, token_optimizers
        from sts2.token_train import restore_optimizer

        if not hasattr(torch.optim, "Muon"):
            self.skipTest("requires native Muon")
        model = TokenAgent(self.space)
        cfg = TokenConfig(lr=3.75e-5)
        adam, muon = token_optimizers(model, cfg, 7.5e-5)
        matrices = set(muon.param_groups[0]["params"])
        rest = set(adam.param_groups[0]["params"])
        self.assertEqual(len(matrices), 16)
        self.assertFalse(matrices & rest)
        self.assertEqual(matrices | rest, set(model.parameters()))

        def advance(agent, optimizers):
            checked = (agent.teacher.layers[0].mix.weight, agent.teacher.value_head[-1].weight)
            for p in checked:
                p.grad = torch.ones_like(p)
            for optimizer in optimizers:
                optimizer.step()
            return [p.detach().clone() for p in checked]

        advance(model, (adam, muon))
        saved = deepcopy(dict(adam=adam.state_dict(), muon=muon.state_dict(), signature={}))
        fresh = deepcopy(model)
        a2, m2 = token_optimizers(fresh, cfg, 7.5e-5)
        restore_optimizer(fresh, a2, saved, m2)
        for original, recovered in zip(advance(model, (adam, muon)), advance(fresh, (a2, m2)), strict=True):
            torch.testing.assert_close(original, recovered, atol=0, rtol=0)

    def test_fp32_muon_resumes_native_momentum_and_keeps_sub_bf16_differences(self):
        if not hasattr(torch.optim, "Muon"):
            self.skipTest("requires native Muon")
        from copy import deepcopy
        from sts2.learning.muon import Float32Muon

        for shape in [(5, 3), (3, 5)]:
            with self.subTest(shape=shape):
                p = torch.nn.Parameter(torch.zeros(shape))
                native = torch.optim.Muon([p], lr=.01, weight_decay=0., adjust_lr_fn="match_rms_adamw")
                p.grad = torch.randn_like(p)
                native.step()
                opt = Float32Muon([p])
                opt.load_state_dict(deepcopy(native.state_dict()))
                group = opt.param_groups[0]
                grad = torch.randn_like(p)
                beta = group["momentum"]
                momentum = native.state[p]["momentum_buffer"].lerp(grad, 1 - beta)
                x = grad.lerp(momentum, beta).double()
                if shape[0] > shape[1]:
                    x = x.T
                x = x / x.norm().clamp_min(group["eps"])
                a, b, c = group["ns_coefficients"]
                for _ in range(group["ns_steps"]):
                    gram = x @ x.T
                    x = a*x + (b*gram + c*(gram @ gram)) @ x
                if shape[0] > shape[1]:
                    x = x.T
                expected = p.detach().double() - x * (.01 * .2 * max(shape)**.5)
                p.grad = grad
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    opt.step()
                torch.testing.assert_close(p, expected.float(), atol=2e-8, rtol=2e-5)
                torch.testing.assert_close(opt.state[p]["momentum_buffer"], momentum, atol=0, rtol=0)

    def test_ppo_and_student_update_use_fp32_even_under_autocast(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                self.check_fp32_update(device)

    def test_separate_student_passes_cover_every_root_without_extra_teacher_steps(self):
        from copy import deepcopy
        from types import SimpleNamespace
        from sts2.learning.token_ppo import TokenAgent, TokenConfig, token_optimizers, update_tokens, student_batch_slices
        from sts2.token_train import can_resume
        from dataclasses import asdict

        counts = [0, 1, 8, 2]
        slices = [list(student_batch_slices(counts, rank, 4)) for rank in range(4)]
        for rank, batches in enumerate(slices):
            self.assertEqual([i for cut, _ in batches for i in range(cut.start, cut.stop)], list(range(counts[rank])))
        for pieces, expected in zip(zip(*slices), [4, 4, 3], strict=True):
            self.assertEqual(sum(cut.stop - cut.start for cut, _ in pieces), expected)
            self.assertTrue(all(n == expected for _, n in pieces))
        model = TokenAgent(self.space, entity_student_depth=2, value_token=True)
        reference = deepcopy(model)
        obs = self.obs()
        obs["combat_legal"][2].zero_()
        obs["combat_legal"][2, 0] = 1
        with torch.no_grad():
            lp = model.teacher(obs)[0].log_softmax(1)
        actions = lp.argmax(1)
        buf = SimpleNamespace(obs={k: v.numpy()[None] for k, v in obs.items()}, behavior=lp.numpy()[None],
                              logp=lp.gather(1, actions[:, None]).numpy().T, actions=actions.numpy()[None],
                              returns=np.zeros((1, 3), np.float32), advantages=np.array([[1., 0., -1.]], np.float32))
        cfg = TokenConfig(batch=3, epochs=1)
        schedule = dict(batch=1, epochs=2, from_round=505)
        old = dict(config=asdict(cfg))
        new = dict(old, student_update=schedule)
        self.assertTrue(can_resume(old, new, 504))
        self.assertFalse(can_resume(old, new, 503))
        self.assertTrue(can_resume(new, new, 505))
        self.assertFalse(can_resume(new, old, 505))
        for net, setting in ((reference, None), (model, schedule)):
            adam, muon = token_optimizers(net, cfg)
            stats, steps, _ = update_tokens(net, adam, buf, cfg, None, np.random.default_rng(11),
                                            muon=muon, student_update=setting)
            self.assertEqual(steps, 1)
        self.assertEqual(stats["student_optimizer_steps"], 4)
        for p in (1, 2):
            self.assertEqual(stats[f"student_pass{p}_rows"], 2)
        self.assertEqual(adam.state[model.student.keys[0].weight]["step"].item(), 4)
        self.assertEqual(adam.state[model.teacher.layers[0].qkv.weight]["step"].item(), 1)
        for a, b in zip(reference.teacher.parameters(), model.teacher.parameters(), strict=True):
            torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-5)

    def check_fp32_update(self, device):
        from types import SimpleNamespace
        from torch.utils._python_dispatch import TorchDispatchMode
        from torch.utils._pytree import tree_leaves
        from sts2.learning.token_ppo import TokenAgent, TokenConfig, token_optimizers, update_tokens

        class RejectBF16(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                result = func(*args, **(kwargs or {}))
                for x in tree_leaves((args, kwargs, result)):
                    if isinstance(x, torch.Tensor) and x.dtype == torch.bfloat16:
                        raise AssertionError(f"{func} used BF16 during a parameter update")
                return result

        model = TokenAgent(self.space, entity_student_depth=2, value_token=True).to(device)
        obs = {k: v.to(device) for k, v in self.obs().items()}
        with torch.no_grad():
            lp = model.teacher(obs)[0].log_softmax(1)
        actions = lp.argmax(1)
        buf = SimpleNamespace(obs={k: v.cpu().numpy()[None] for k, v in obs.items()}, behavior=lp.cpu().numpy()[None],
                              logp=lp.gather(1, actions[:, None]).cpu().numpy().T, actions=actions.cpu().numpy()[None],
                              returns=np.zeros((1, 3), np.float32), advantages=np.array([[1., 0., -1.]], np.float32))
        cfg = TokenConfig(batch=3, epochs=1)
        adam, muon = token_optimizers(model, cfg, 7.5e-5 if hasattr(torch.optim, "Muon") else None)
        layers = (model.teacher.layers[0].qkv, model.teacher.value_head[-1], model.student.keys[0])
        observed = {layer: set() for layer in layers}
        def record(layer, inputs, output):
            observed[layer].add(output.dtype)
        hooks = [layer.register_forward_hook(record) for layer in layers]
        try:
            with torch.autocast(device, dtype=torch.bfloat16), RejectBF16():
                stats, steps, _ = update_tokens(model, adam, buf, cfg, None, np.random.default_rng(11), muon=muon)
                self.assertTrue(torch.is_autocast_enabled(device))
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(steps, 1)
        self.assertAlmostEqual(stats["kl_sum"], 0., places=5)
        for layer in layers:
            self.assertEqual(observed[layer], {torch.float32})
            self.assertEqual(layer.weight.grad.dtype, torch.float32)

    def test_split_target_state_conditions_enemy_only_action_tokens(self):
        from sts2.learning.token_ppo import TokenAgent

        agent = TokenAgent(self.space, entity_student_depth=2, split_targets=True, policy_hidden=64).eval()
        obs = self.obs()
        obs = {k: v[:1].expand(3, *v.shape[1:]).clone() for k, v in obs.items()}
        obs["combat_legal"].zero_()
        obs["select_native_indices"].zero_()
        obs["combat_legal"][0, [0, 6, 12]] = 1
        obs["combat_legal"][1:, 1:3] = 1
        obs["pending_card_slot"][1:, 0] = torch.tensor([1, 2])
        obs["arg_step"][1:] = vocab.ARG_STEP_VOCAB_INDEX["pick_target"]
        root = agent.teacher.combat_root(obs)
        board = root.decision.board
        self.assertEqual(board.present.sum(1).tolist(), [int(board.present[0].sum()) + i for i in [0, 1, 1]])
        torch.testing.assert_close(root.decision.actions.vectors[1], root.decision.actions.vectors[2])
        self.assertFalse(torch.equal(board.vectors[1], board.vectors[2]))
        self.assertFalse(torch.equal(root.logits[1, 1:3], root.logits[2, 1:3]))
        logits = agent.student(obs, agent.student.prepare_prefix(root.prefix).memory)
        self.assertTrue(torch.equal(logits.isfinite(), obs["combat_legal"].bool()))
        self.assertFalse(torch.equal(logits[1, 1:3], logits[2, 1:3]))
        self.assertEqual([p.out_features for p in agent.teacher.policy_head if isinstance(p, torch.nn.Linear)], [64, 1])
        fresh = TokenAgent.from_checkpoint(self.space, dict(signature=dict(entity_student_depth=2,
            split_targets=True, policy_hidden=64), agent=agent.state_dict())).eval()
        torch.testing.assert_close(fresh.teacher(obs)[0], root.logits)

    def test_shared_hand_slot_follows_the_card_and_trains_only_the_first_vector(self):
        from sts2.learning.token_ppo import TokenAgent

        signature = dict(entity_student_depth=2, split_targets=True, policy_hidden=64)
        original = TokenAgent(self.space, **signature)
        saved = dict(signature=signature, agent=original.state_dict())
        old = TokenAgent.from_checkpoint(self.space, saved).teacher
        self.assertFalse(old.shared_hand_slot)
        shared = TokenAgent.from_checkpoint(self.space, dict(saved, signature=dict(signature, shared_hand_slot=True))).teacher.eval()
        torch.testing.assert_close(shared.hand_positions, old.hand_slot.weight[0].expand_as(old.hand_slot.weight))

        obs = {k: v[:1].repeat(2, *([1] * (v.ndim - 1))) for k, v in self.obs().items()}
        obs['combat_legal'].zero_()
        obs['combat_legal'][:, [0, 6, 12]] = 1
        obs['hand_costs'][0, :2] = torch.tensor([.25, .75])
        for key in ('hand_ids', 'hand_upgrades', 'hand_costs', 'hand_damage', 'hand_block', 'select_hand_mask'):
            obs[key][1, :2] = obs[key][0, :2].flip(0)
        logits, values = shared(obs)
        torch.testing.assert_close(logits[0, [0, 6, 12]], logits[1, [0, 12, 6]])
        torch.testing.assert_close(values[0], values[1])
        shared.combat_decision(obs).board.vectors[:, 1:3].sum().backward()
        grad = shared.hand_slot.weight.grad
        torch.testing.assert_close(grad[0], torch.full_like(grad[0], 4.))
        self.assertEqual(grad[1:].count_nonzero().item(), 0)

        obs['pending_card_slot'][:, 0] = torch.tensor([1, 2])
        obs['arg_step'].fill_(vocab.ARG_STEP_VOCAB_INDEX['pick_target'])
        obs['combat_legal'].zero_()
        obs['combat_legal'][:, 1:3] = 1
        target_logits, _ = shared(obs)
        torch.testing.assert_close(target_logits[0, 1:3], target_logits[1, 1:3])

    @torch.no_grad()
    def test_search_scores_enter_each_teacher_block_on_action_tokens(self):
        from contextlib import ExitStack

        obs = self.obs()
        obs = {k: v[:1].expand(2, *v.shape[1:]).clone() for k, v in obs.items()}
        legal = obs["combat_legal"].bool()
        actions = legal[0].nonzero().flatten()
        obs["search_seen"] = legal
        obs["search_mean"] = torch.zeros_like(obs["combat_legal"])
        obs["search_mean"][0, actions] = torch.linspace(0, 1, len(actions))
        obs["search_mean"][1, actions] = obs["search_mean"][0, actions].flip([0])
        inputs = []
        with ExitStack() as hooks:
            for layer in self.teacher.layers:
                hooks.enter_context(layer.norm1.register_forward_pre_hook(lambda _, args: inputs.append(args[0])))
            logits, values = self.teacher(obs)
        self.assertEqual(len(inputs), 4)
        for tokens in inputs:
            torch.testing.assert_close(tokens[0, :-len(actions)], tokens[1, :-len(actions)])
            self.assertGreater((tokens[0, -len(actions):] - tokens[1, -len(actions):]).abs().max().item(), 1e-4)
        torch.testing.assert_close(values[0], values[1])
        self.assertFalse(torch.allclose(logits[0, actions], logits[1, actions]))

    def test_student_can_pool_cards_by_zone_without_changing_actions_or_root(self):
        obs = self.obs()
        obs["draw_counts"][1, 5] = 3
        obs["exhaust_counts"][1, 8] = 1
        obs["draw_counts"][2].zero_()
        obs["pile_upgraded_counts"][2].zero_()
        obs["pile_upgrade_sums"][2].zero_()
        with torch.no_grad():
            vectors, present = self.teacher.pooled_piles(obs)
            torch.testing.assert_close(present, torch.tensor([[1,0,0], [1,0,1], [0,0,0]]).bool())
            original, original_present = self.teacher._piles(obs)
            torch.testing.assert_close(vectors[0, 0], original[0, original_present[0]][0])
            ids = torch.tensor([4,5])
            expected = (self.teacher.entities.cards(ids, torch.zeros_like(ids)) * torch.tensor([[.4],[.6]])).sum(0)
            expected = expected + self.teacher.pile_zone.weight[0] + self.teacher.pile_counts(torch.tensor([5., 1., .2]))
            torch.testing.assert_close(vectors[1, 0], expected)
            root = self.teacher.combat_root(obs)
            pooled = self.teacher.combat_decision(obs, pool_piles=True)
            torch.testing.assert_close(pooled.actions.vectors, root.decision.actions.vectors)
            self.assertTrue(torch.equal(pooled.ids, root.decision.ids))
            self.assertEqual(root.decision.board.present.sum() - pooled.board.present.sum(), 1)
            memory = self.student.prepare_prefix(root.prefix).memory
            scores = self.student(pooled, memory, action_queries_only=True)
            self.assertTrue(torch.equal(scores.isfinite(), pooled.legal))
            self.assertGreater((scores.softmax(1) - self.student(pooled, None).softmax(1)).abs().max(), 1e-6)

    def test_pooled_distillation_uses_the_search_inputs_and_keeps_teacher_labels(self):
        from sts2.learning.token_ppo import POOLED_PILE_LAYOUT, TokenAgent, evaluate_screen

        obs = self.obs()
        obs["draw_counts"][1, 8:18] = 1
        obs["search_mean"] = obs["combat_legal"] * .6
        obs["search_seen"] = obs["combat_legal"].bool()
        agent = TokenAgent(self.space, pool_student_piles=True).eval()
        with torch.no_grad():
            logits, values, root = evaluate_screen(agent.teacher, obs, EXIT, capture=True, distill_pooled=True)
            original, original_value, _ = evaluate_screen(agent.teacher, obs, EXIT, capture=True)
            torch.testing.assert_close(logits, original)
            torch.testing.assert_close(values, original_value)
            cache = agent.student.prepare_prefix(root.prefix)
            expected = agent.student.branch_logits(agent.teacher, cache, obs, torch.arange(3))
            torch.testing.assert_close(agent.student(root.decision, cache.memory), expected)
        labels = logits.float().log_softmax(1)
        loss = agent.student.distillation_rows(root, labels)[0].sum()
        loss.backward()
        self.assertGreater(agent.student.layers[0].qkv.weight.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in agent.teacher.parameters()))
        state = dict(signature={"student_pile_layout": POOLED_PILE_LAYOUT}, agent=agent.state_dict())
        self.assertTrue(TokenAgent.from_checkpoint(self.space, state).student.pool_piles)
        self.assertFalse(TokenAgent.from_checkpoint(self.space, dict(state, signature={})).student.pool_piles)

    def test_native_entity_student_reads_each_prefix_layer_and_distils_with_the_native_head(self):
        from sts2.learning.token_ppo import TokenAgent
        from tools.benchmark_combat_branches import native_layout

        obs = self.obs()
        for depth in (2, 3):
            with self.subTest(depth=depth):
                agent = TokenAgent(self.space, entity_student_depth=depth).eval()
                root = agent.teacher.combat_root(obs)
                prefix = agent.student.prepare_prefix(root.prefix)
                with torch.no_grad():
                    actual = agent.student(obs, prefix.memory)
                    self.assertTrue(torch.equal(actual.isfinite(), obs["combat_legal"].bool()))
                    self.assertGreater(float((actual.softmax(1) - agent.student(obs, None).softmax(1)).abs().max()), 1e-5)
                    owned = agent.student.branch_logits(agent.teacher, prefix, obs, torch.arange(3))
                    torch.testing.assert_close(owned, actual)
                    modified = dict(obs, outer_deck_misc=obs["outer_deck_misc"].clone())
                    modified["outer_deck_misc"][0, 0] += .2
                    changed = agent.student.branch_logits(agent.teacher, prefix, modified, torch.arange(3))
                    fresh = agent.student.prepare_prefix(agent.teacher.prepare_prefix(modified, EXIT))
                    torch.testing.assert_close(changed, agent.student(modified, fresh.memory))
                    part = dict(obs, _combat_context=actual.new_zeros(3, 64))
                    _, present, _, _ = agent.student.combat.token_inputs(part)
                    kept, queried = native_layout(present, obs)
                    self.assertTrue((kept.sum(1) < 16).all())
                    self.assertTrue((queried.sum(1) <= kept.sum(1)).all())
                agent.student.distillation_rows(root, root.logits)[0].sum().backward()
                for layer in (*agent.student.keys, *agent.student.values):
                    self.assertGreater(float(layer.weight.grad.abs().sum()), 0.)
                self.assertTrue(all(p.grad is None for p in agent.teacher.parameters()))
                copy = TokenAgent.from_checkpoint(self.space, dict(signature={"entity_student_depth": depth},
                                                                    agent=agent.state_dict())).eval()
                self.assertEqual(len(copy.student.combat.blocks), depth)

    def test_replay_ffn_ablation_changes_only_the_selected_hidden_channels(self):
        from tools.profile_token_search import student_at_ffn_width

        wide = TokenPlayoutStudent(ffn_multiplier=8, pool_piles=True).eval()
        state = torch.get_rng_state()
        narrow = student_at_ffn_width(wide, 128)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue(narrow.pool_piles)
        self.assertEqual(narrow.teacher_layers, wide.teacher_layers)
        self.assertIs(student_at_ffn_width(wide, 512), wide)
        with self.assertRaises(ValueError):
            student_at_ffn_width(wide, 1024)
        with torch.no_grad():
            for block in wide.layers:
                block.ff2.weight[:, 128:].zero_()
            root = self.teacher.combat_decision(self.obs(), pool_piles=True)
            prefix = self.teacher.prepare_prefix(self.obs(), EXIT)
            outputs = [s(root, s.prepare_prefix(prefix).memory) for s in (wide, narrow)]
        torch.testing.assert_close(*outputs)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_pooled_pile_student_uses_current_inputs_and_the_correct_root_in_a_captured_frame(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        obs = {k: v.cuda() for k, v in self.obs().items()}
        obs["draw_counts"][1, 3:12] = 2
        teacher = WholeGameTokenPolicy(self.space).cuda().eval()
        student = TokenPlayoutStudent(ffn_multiplier=8).cuda().eval()
        owners = torch.tensor([1, 2, 0], device="cuda")
        roots = {k: v[owners.argsort()] for k, v in obs.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            cache = student.prepare_prefix(teacher.prepare_prefix(roots, EXIT))
            tokenizer = FrozenCombatTokenizer(teacher, pool_piles=True)
            frame = tokenizer.bind_student(student, cache, obs, owners)
            try:
                for change in (False, True):
                    if change:
                        obs["draw_counts"].zero_()
                        obs["exhaust_counts"][2, 7:16] = 1
                        obs["outer_deck_misc"][1, 0] = .4
                    live = frame(obs, owners).float()
                    decision = teacher.combat_decision(obs, pool_piles=True)
                    dense = student(decision, student.prepare_prefix(teacher.prepare_prefix(obs, EXIT)).memory)
                    self.assertTrue(torch.equal(live.isfinite(), decision.legal))
                    torch.testing.assert_close(live.softmax(1), dense.float().softmax(1), atol=.01, rtol=.02)
            finally:
                frame.close()

    def test_one_teacher_forward_exports_the_actual_prefix_and_action_labels(self):
        obs = self.obs()
        with patch.object(self.teacher.layers[0].qkv, "forward",
                          wraps=self.teacher.layers[0].qkv.forward) as project:
            root = self.teacher.combat_root(obs)
            self.assertEqual(project.call_count, 1)
        ref = self.teacher.prepare_prefix(obs, EXIT)
        self.assertTrue(torch.equal(root.prefix.present, ref.present))
        for actual, expected in zip(root.prefix.layers, ref.layers, strict=True):
            for a, b in zip(actual, expected, strict=True):
                torch.testing.assert_close(a, b)
        inputs = root.decision
        self.assertTrue(torch.equal(root.logits.isfinite(), inputs.legal))
        different_buttons = self.obs()
        different_buttons["combat_legal"] = torch.zeros_like(obs["combat_legal"])
        different_buttons["combat_legal"][:, [0, C.AUTOREGRESSIVE_PICK + 50]] = 1
        torch.testing.assert_close(root.value, self.teacher.value(different_buttons), atol=1e-5, rtol=1e-5)
        obs["combat_exit_anchor"][1, 0] = 1
        obs["phase"][2] = vocab.PHASE_VOCAB_INDEX["combat_reward"]
        obs["offer_card_ids"][2, 0] = 2
        obs["combat_legal"][1:].zero_()
        obs["combat_legal"][1, 0] = 1
        obs["combat_legal"][2, [A._RCARD, A._RSKIP]] = 1
        with torch.no_grad():
            scores, value = self.teacher.actor_critic(obs)
            torch.testing.assert_close(self.teacher.value(obs), value)
            torch.testing.assert_close(value[0], root.value[0])
            self.assertTrue(torch.equal(scores.isfinite(), obs["combat_legal"].bool()))
        self.teacher.zero_grad(set_to_none=True)
        scores, value = self.teacher(obs)
        (-scores.log_softmax(1)[[0, 2], [C.AUTOREGRESSIVE_PLAY, A._RCARD]].mean() + value.mean()).backward()
        for weight in (self.teacher.layers[0].qkv.weight, self.teacher.policy_head.weight,
                       self.teacher.value_head[0].weight, self.teacher.combat_verb.weight, self.teacher.verb.weight):
            self.assertGreater(weight.grad.abs().sum().item(), 0.)
        self.teacher.zero_grad(set_to_none=True)

    def test_student_uses_individual_tokens_and_only_student_receives_kl_gradients(self):
        root = self.teacher.combat_root(self.obs())
        self.student.zero_grad(set_to_none=True)
        self.teacher.zero_grad(set_to_none=True)
        # Poison the cached value sum. Every student output must stay identical.
        changed = replace(root, prefix=replace(root.prefix, total=torch.full_like(root.prefix.total, torch.nan)))
        cache = self.student.prepare_prefix(changed.prefix)
        self.assertEqual(cache.memory.present.shape, root.prefix.present.shape)
        self.assertEqual(cache.memory.layers[0][0].shape, (3, 4, root.prefix.present.shape[1], 16))
        actual = self.student(changed.decision, cache.memory)
        torch.testing.assert_close(actual, self.student(root.decision, self.student.prepare_prefix(root.prefix).memory))
        loss = self.student.distillation_loss(changed)
        self.assertTrue(loss.isfinite())
        loss.backward()
        self.assertTrue(all(p.grad is None for p in self.teacher.parameters()))
        for tensor in (self.student.keys[0].weight, self.student.values[1].weight,
                       self.student.layers[0].qkv.weight, self.student.head.weight):
            self.assertGreater(tensor.grad.abs().sum().item(), 0.)
        obs = self.obs()
        obs["combat_legal"].zero_()
        obs["combat_legal"][:, 0] = 1
        self.assertEqual(self.student.distillation_loss(self.teacher.combat_root(obs)).item(), 0.)

    def test_last_layer_can_read_only_action_queries(self):
        obs = self.obs()
        obs["combat_legal"][0, 1:] = 0
        root = self.teacher.combat_root(obs)
        memory = self.student.prepare_prefix(root.prefix).memory
        with torch.no_grad():
            for prefix in (None, memory):
                expected = self.student(root.decision, prefix)
                actual = self.student(root.decision, prefix, action_queries_only=True)
                torch.testing.assert_close(expected, actual, rtol=2e-5, atol=2e-5)

    def test_larger_students_project_the_selected_teacher_layers_and_train(self):
        root = self.teacher.combat_root(self.obs())
        for depth, width, expansion, sources in ((2, 96, 4, (1, 3)), (3, 64, 2, (1, 2, 3)),
                                                (4, 128, 2, (0, 1, 2, 3))):
            with self.subTest(depth=depth, width=width, expansion=expansion):
                student = TokenPlayoutStudent(depth=depth, width=width, ffn_multiplier=expansion).eval()
                self.assertEqual(student.teacher_layers, sources)
                self.assertEqual(student.layers[0].ff1.out_features, width * expansion)
                prefix = student.prepare_prefix(root.prefix).memory
                for i, source in enumerate(sources):
                    torch.testing.assert_close(prefix.layers[i][0], student.keys[i](root.prefix.layers[source][0]))
                    self.assertEqual(prefix.layers[i][1].shape[-1], width // 4)
                scores = student(root.decision, prefix)
                torch.testing.assert_close(student(root.decision, prefix, action_queries_only=True), scores)
                student.distillation_loss(root).backward()
                for layer in student.layers:
                    self.assertGreater(layer.qkv.weight.grad.abs().sum().item(), 0.)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_packed_students_cover_wider_heads_and_deeper_networks(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from tools.benchmark_upper_tokens import compare_policy_scores

        teacher = WholeGameTokenPolicy(self.space).cuda().eval()
        roots = {k: v.cuda() for k, v in self.obs().items()}
        owners = torch.tensor([1, 0, 2, 2, 1, 0, 2], device="cuda")
        obs = {k: v[owners] for k, v in roots.items()}
        obs["combat_legal"][0, 1:] = 0
        obs["exhaust_counts"][2, 1:30] = 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = teacher.combat_root(roots).prefix
            tokenizer = FrozenCombatTokenizer(teacher)
            for depth, width, expansion in ((3, 64, 2), (2, 80, 2), (3, 96, 4), (4, 128, 2)):
                with self.subTest(depth=depth, width=width, expansion=expansion):
                    student = TokenPlayoutStudent(depth=depth, width=width, ffn_multiplier=expansion).cuda().eval()
                    cache = student.prepare_prefix(prefix)
                    packed = tokenizer.bind_student(student, cache, obs, owners, head_tile=32)
                    try:
                        ordinary = student.branch_logits(teacher, cache, obs, owners, action_queries_only=True)
                        compare_policy_scores(ordinary, packed(obs, owners), obs["combat_legal"].bool())
                    finally:
                        packed.close()

    def test_length_grouped_profile_preserves_every_row_and_legal_action(self):
        from tools.profile_student_stages import buckets, select_decision

        obs = self.obs()
        obs["combat_legal"][0, 1:] = 0
        obs["exhaust_counts"][1, 3:8] = 1
        obs["potions"][2, 2] = 0
        owners = torch.tensor([1, 2, 1, 0, 1, 0, 2])
        with torch.no_grad():
            root = self.teacher.combat_root(obs)
            memory = self.student.prepare_prefix(root.prefix).memory
            decision = self.teacher.combat_decision({k: v[owners] for k, v in obs.items()})
            scores = self.student(decision, memory.rows(owners), action_queries_only=True)
            indices, sizes, restore = buckets(decision)
            pieces = [self.student(select_decision(decision, ix, w), memory.rows(owners[ix]), action_queries_only=True)
                      for ix, w in zip(indices, sizes, strict=True)]
            actual = torch.cat(pieces)[restore]
            self.assertTrue(torch.equal(actual.isfinite(), decision.legal))
            torch.testing.assert_close(scores, actual, rtol=2e-5, atol=2e-5)

    def test_branch_updates_reuse_only_static_tokens_and_reject_obsolete_weights(self):
        obs = self.obs()
        root = self.teacher.combat_root(obs)
        cache = self.student.prepare_prefix(root.prefix)
        owners = torch.tensor([2, 0, 2, 1])
        branch = {k: v[owners] for k, v in obs.items()}
        branch["hand_ids"][:, 0] = 7
        branch["player_scalars"][:, 0] = .06
        branch["monster_scalars"][:, 0, 1] = .3
        with patch.object(self.teacher.layers[0].qkv, "forward",
                          wraps=self.teacher.layers[0].qkv.forward) as project:
            scores = self.student.branch_logits(self.teacher, cache, branch, owners)
            self.assertEqual(project.call_count, 0)
            branch["outer_deck_misc"][2, 0] = .22
            revised = self.student.branch_logits(self.teacher, cache, branch, owners)
            self.assertEqual(project.call_count, 1)
        reference = self.teacher.combat_root(branch)
        torch.testing.assert_close(revised, self.student(reference.decision, self.student.prepare_prefix(reference.prefix).memory))
        torch.testing.assert_close(scores[:2], revised[:2])
        self.assertFalse(torch.equal(scores[0], self.student(root.decision, cache.memory)[2]))
        with torch.no_grad():
            self.student.head.bias.add_(.01)
        with self.assertRaisesRegex(ValueError, "frozen"):
            self.student.branch_logits(self.teacher, cache, branch, owners)

    def test_throughput_with_more_lanes_than_checkpoint_roots(self):
        from tools.benchmark_upper_tokens import branch_throughput

        obs = {k: v.numpy() for k, v in self.obs().items()}
        data = {"observation_space": self.space, "_last_obs": obs}
        serialized = {k: {":serialized:": base64.b64encode(pickle.dumps(v)).decode()}
                      for k, v in data.items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.zip"
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("data", json.dumps(serialized))
            result = branch_throughput(path, torch.device("cpu"), [5], 1, False, prefix_cost=True)
        self.assertEqual(result["roots"], 3)
        self.assertEqual(result["checkpoint_input"], ["observation_space", "_last_obs"])
        self.assertGreater(result["milliseconds"][5]["from_observation"], 0.)
        self.assertGreater(result["milliseconds"][5]["from_ready_tokens"], 0.)
        profile = result["prefix_cost"][5]
        bytes_per_token = 2 * 2 * 64 * profile["kv_element_bytes"]
        self.assertEqual(profile["root_kv_bytes"], 3 * profile["static_padded"] * bytes_per_token)
        self.assertEqual(profile["expanded_kv_bytes"], 5 * profile["static_padded"] * bytes_per_token)
        self.assertLess(profile["masked_empty_max_logit_error"], 2e-5)
        self.assertGreater(result["milliseconds"][5]["observation_prefix_0"], 0.)

    def test_matched_native_inputs_keep_query_only_slots(self):
        from tools.benchmark_combat_branches import native_layout

        obs = self.obs()
        obs["select_hand_mask"][:, 7] = 1
        present = torch.zeros(3, 40, dtype=torch.bool)
        present[:, 21:25] = True
        kept, query = native_layout(present, obs)
        # The chosen actions include hand 0/1, potion 2, targets 0/1 and pick 12.
        self.assertEqual(query[0].nonzero().flatten().tolist(), [0, 1, 2, 8, 11, 12, 18, 37])
        self.assertTrue(torch.equal(kept, present | query))
        with self.assertRaisesRegex(ValueError, "outside"):
            native_layout(present[:, :32], obs)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_fused_relu_matches_the_dense_policy_on_long_and_short_rows(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from tools.benchmark_upper_tokens import compare_policy_scores

        teacher = WholeGameTokenPolicy(self.space).cuda().eval()
        student = TokenPlayoutStudent().cuda().eval()
        roots = {k: v.cuda() for k, v in self.obs().items()}
        who = torch.arange(1024, device="cuda") % 3
        rows = {k: v[who] for k, v in roots.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            tok = FrozenCombatTokenizer(teacher)
            cache = student.prepare_prefix(teacher.prepare_prefix(roots, EXIT))
            rows["exhaust_counts"][:, 1:80] = 1
            frame = tok.bind_student(student, cache, rows, who, reserve_variable_shapes=True)
            self.addCleanup(frame.close)
            for long in (True, False, False, True):
                rows["exhaust_counts"][:, 1:80] = int(long)
                score = frame(rows, who)
                sample = torch.tensor([0, 1, 5, 79, 454, 1023], device="cuda")
                selected = {k: v[sample] for k, v in rows.items()}
                dense = student.branch_logits(teacher, cache, selected, who[sample],
                                              tokenizer=tok, action_queries_only=True)
                compare_policy_scores(dense, score[sample], selected["combat_legal"].bool())
            from tools.profile_student_stages import compare_fused_packed_ffn
            comparison = compare_fused_packed_ffn(frame, 3)
            self.assertLess(comparison["parity"]["max_probability_error"], .005)
            # A surviving score graph also has to leave subsequently allocated leaf data intact.
            second = tok.bind_student(student, cache, rows, who, reserve_variable_shapes=True)
            second(rows, who)
            frame.close()
            try:
                torch.cuda.empty_cache()
                leaf_rows = torch.full((32768, 64), .375, device="cuda")
                for _ in range(3):
                    second(rows, who)
                self.assertTrue((leaf_rows == .375).all().item())
            finally:
                second.close()

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_packed_student_scores_live_rows_and_checks_root_owners(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from tools.benchmark_upper_tokens import compare_policy_scores

        teacher = WholeGameTokenPolicy(self.space).cuda().eval()
        student = TokenPlayoutStudent().cuda().eval()
        root_obs = {k: v.cuda() for k, v in self.obs().items()}
        owners = torch.tensor([0, 2, 1, 0, 2, 0, 1], device="cuda")
        obs = {k: v[owners] for k, v in root_obs.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            cache = student.prepare_prefix(teacher.combat_root(root_obs).prefix)
            tokenizer = FrozenCombatTokenizer(teacher)
            packed = tokenizer.bind_student(student, cache, obs, owners)
            self.addCleanup(packed.close)

            def check(inputs):
                dense = student.branch_logits(teacher, cache, inputs, owners, tokenizer=tokenizer,
                                               action_queries_only=True)
                return compare_policy_scores(dense, packed(inputs, owners), inputs["combat_legal"].bool())

            check(obs)
            padded_prefix = replace(cache.memory, present=torch.nn.functional.pad(cache.memory.present, (0, 512)),
                                    layers=[tuple(torch.nn.functional.pad(x, (0, 0, 0, 512)) for x in kv)
                                            for kv in cache.memory.layers])
            long_rows = tokenizer.bind_student(student, replace(cache, memory=padded_prefix), obs, owners)
            try:
                self.assertIsNone(long_rows.score_graph)
                compare_policy_scores(packed(obs, owners), long_rows(obs, owners), obs["combat_legal"].bool())
            finally:
                long_rows.close()
            owners.copy_(owners.roll(2))
            for key in cache.fields:
                obs[key].copy_(root_obs[key][owners])
            obs["hand_ids"][0, 7] = 15
            obs["player_scalars"][1, 0] = .01
            obs["exhaust_counts"][1, 1:45] = 1
            obs["combat_legal"][2, 1:] = 0
            obs["combat_legal"][3, C.AUTOREGRESSIVE_PICK + 61] = 1
            check(obs)
            obs["exhaust_counts"].zero_()
            obs["combat_legal"][:, 1:] = 0
            check(obs)
            obs["combat_legal"].copy_(root_obs["combat_legal"][owners])
            obs["outer_deck_misc"][0, 0] = .75
            with patch.object(teacher, "prepare_prefix", wraps=teacher.prepare_prefix) as refresh:
                packed(obs, owners)
                self.assertEqual(refresh.call_count, 1)
            check(obs)
            check(dict(obs, gold=obs["gold"].clone() + .1))
            repeated = torch.arange(259, device="cuda") % len(owners)
            rows = {k: v[repeated] for k, v in obs.items()}
            dense = student.branch_logits(teacher, cache, obs, owners, tokenizer=tokenizer,
                                          action_queries_only=True)
            with patch.object(student, "branch_logits", wraps=student.branch_logits) as chunks:
                result = packed.ordinary(rows, owners[repeated])
            self.assertEqual([len(call.args[3]) for call in chunks.call_args_list], [128, 128, 3])
            compare_policy_scores(dense[repeated], result, rows["combat_legal"].bool())
            owners[0] = len(root_obs["phase"])
            with self.assertRaisesRegex(ValueError, "owner"):
                packed(obs, owners)
            owners[0] = 0
            obs["combat_exit_anchor"][1, 0] = 1
            with self.assertRaisesRegex(ValueError, "live combat"):
                packed(obs, owners)
            student.head.bias.add_(.03)
            with self.assertRaisesRegex(ValueError, "frozen"):
                packed(obs, owners)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_frozen_gpu_tokenizer_broadcasts_the_first_hand_slot(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from tools.benchmark_upper_tokens import compare_tokenizers

        teacher = WholeGameTokenPolicy(self.space, shared_hand_slot=True).cuda().eval()
        student = TokenPlayoutStudent().cuda().eval()
        obs = {k: v.cuda() for k, v in self.obs().items()}
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            teacher.hand_slot.weight[1:].add_(4.)
            tokenizer = FrozenCombatTokenizer(teacher)
            memory = student.prepare_prefix(teacher.combat_root(obs).prefix).memory
            compare_tokenizers(teacher.combat_decision(obs), tokenizer(obs), student, memory)

    @unittest.skipUnless(torch.cuda.is_available() and importlib.util.find_spec("triton"), "CUDA Triton required")
    def test_frozen_gpu_tokenizer_tracks_live_rows_and_action_only_sources(self):
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from tools.benchmark_upper_tokens import compare_tokenizers

        teacher = WholeGameTokenPolicy(self.space).cuda().eval()
        student = TokenPlayoutStudent().cuda().eval()
        obs = {k: v.cuda() for k, v in self.obs().items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            fast = FrozenCombatTokenizer(teacher)
            cache = student.prepare_prefix(teacher.combat_root(obs).prefix)
            owners = torch.arange(3, device="cuda")
            graph = fast.bind(obs)
            self.addCleanup(graph.close)
            for changed in (False, True):
                if changed:
                    obs["hand_ids"][0, 8] = 3
                    obs["hand_upgrades"][:, 0] = torch.tensor([0.25, 2., 7.], device="cuda")
                    obs["pending_card_slot"][0] = 9
                    obs["relics"][:, 5] = 7
                    obs["relic_counters"][:, 5] = torch.tensor([0., -.25, 2.], device="cuda")
                    obs["discard_counts"][1, 13] = 2
                    obs["exhaust_counts"][2, 16] = 3
                    obs["combat_legal"][0, C.AUTOREGRESSIVE_PICK + 90] = 1
                    obs["select_native_indices"][1, 95] = 12
                    obs["select_card_ids"][1, 95] = 2
                    obs["select_card_upgrades"][1, 95] = .5
                    obs["outer_deck_misc"][1, 0] = 1
                compare_tokenizers(teacher.combat_decision(obs), fast(obs), student, cache.memory)
                compare_tokenizers(teacher.combat_decision(obs), graph(obs), student, cache.memory)
                a = student.branch_logits(teacher, cache, obs, owners)
                b = student.branch_logits(teacher, cache, obs, owners, tokenizer=fast)
                torch.testing.assert_close(a, b, rtol=.01, atol=.01)
            obs["select_native_indices"].zero_()
            obs["select_card_ids"].zero_()
            obs["combat_legal"][:, C.AUTOREGRESSIVE_PICK:C.AUTOREGRESSIVE_MULTI] = 0
            compare_tokenizers(teacher.combat_decision(obs), graph(obs), student, cache.memory)
            other = dict(obs, gold=obs["gold"].clone() + 1)
            compare_tokenizers(teacher.combat_decision(other), graph(other), student, cache.memory)
            obs["combat_exit_anchor"][0, 0] = 1
            with self.assertRaisesRegex(ValueError, "live combat"):
                graph(obs)
            teacher.hand_slot.weight.add_(1.)
            with self.assertRaisesRegex(ValueError, "rebuild"):
                graph(obs)


if __name__ == "__main__":
    unittest.main()
