import importlib.util
import os
import unittest
from unittest.mock import patch

import numpy as np

from sts2.game import native_actions as C


class Codec(unittest.TestCase):
    def test_sources_targets_potion_and_ordinary_actions(self):
        pairs = [
            (0, 4 << 29),
            (1, 0),
            (2, 1 << 16),
            (12, 1),
            (68, (1 << 29) | (1 << 16) | 1),
        ]
        original = dict(pairs)
        self.assertEqual(
            dict(C.split_policy_actions(pairs, None)),
            {
                0: original[0],
                6: C.SELECT_SOURCE_BITS,
                12: original[12],
                72: C.SELECT_SOURCE_BITS | 11,
            },
        )
        self.assertEqual(
            dict(C.split_policy_actions(pairs, ("play", 0))),
            {1: original[1], 2: original[2]},
        )
        self.assertEqual(
            dict(C.split_policy_actions(pairs, ("potion", 1))), {2: original[68]}
        )
        self.assertEqual(
            C.split_policy_actions([(197, 6 << 29)], None), [(197, 6 << 29)]
        )


@unittest.skipUnless(os.environ.get("STS_SPLIT_GPU_TEST"), "requires CUDA and Triton")
class StudentGPU(unittest.TestCase):
    def test_branch_and_frame_vectors_gather_in_packed_token_order(self):
        import torch
        from sts2.search.combo_kernels import input_tokens

        # Interleave persistent members with packed choice rows, including a partial last tile.
        tokens = 121
        member = torch.arange(26 * 64, dtype=torch.float32, device="cuda").view(26, 64)
        frame = -1 - torch.arange(tokens * 128, dtype=torch.float32, device="cuda").view(tokens, 128)
        rows = torch.arange(tokens, device="cuda")
        common = rows % 5 < 2
        slots = (rows * 11) % 26
        offsets = torch.where(common, slots * 64, -1)
        out = torch.full((tokens + 2, 64), -9., device="cuda")
        counts = rows.new_tensor([tokens])
        input_tokens[(4,)](member, offsets, offsets, frame, frame, frame, frame, out, counts, True, True, True)
        expected = torch.where(common[:, None], member[slots], frame[:, :64])
        self.assertTrue(torch.equal(out[:tokens], expected))
        self.assertTrue(torch.all(out[tokens:] == -9.).item())

    def test_branch_inputs_survive_frame_growth(self):
        from collections import Counter
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        from sts2.search.frame_pipeline import FramePipeline

        frame = FramePipeline.__new__(FramePipeline)
        tables = SimpleNamespace(version=((1, 0),))
        frame.pool = SimpleNamespace(arena=torch.empty(4, device="cuda"), n=4,
                                     root_generation=torch.zeros(2, device="cuda"),
                                     flat=SimpleNamespace(input_tables=tables))
        frame.modules = SimpleNamespace(branch_bytes=64)
        frame.counts = Counter()
        frame.model = Mock()
        frame.F = 2
        frame.graph = frame.root_graph = None
        frame.branch_storage = frame.branch_storage_key = None
        rows = frame.branch_rows()
        rows[2, 3] = 17.25
        frame.buffers = {"branch_inputs": rows}
        frame.release()
        self.assertIs(frame.branch_rows(), rows)
        self.assertEqual(frame.branch_rows()[2, 3].item(), 17.25)
        tables.version = ((1, 1),)
        fresh = frame.branch_rows()
        self.assertIsNot(fresh, rows)
        self.assertEqual(fresh.count_nonzero().item(), 0)
        frame.pool.root_generation = frame.pool.root_generation.clone()
        self.assertIsNot(frame.branch_rows(), fresh)
        self.assertEqual(frame.counts["branch_storage_allocations"], 3)

    def test_policy_only_readout_matches_all_action_families(self):
        import torch
        from sts2.search.combo_kernels import final_head, deck_global, deck_subset, deck_actions

        gen = torch.Generator(device="cuda").manual_seed(49)

        def rand(*shape):
            return torch.randn(shape, generator=gen, device="cuda")

        def ints(data):
            return torch.as_tensor(data, dtype=torch.int32, device="cuda")

        # End turn, card/potion sources, enemy targets, choice list, multi-pick and stop.
        actions = [[0, 6, 31, 66], [1, 3], [91, 92], [187, 190, 191, 197]]
        states, length = len(actions), 30
        keys = ints([[a] + [0] * 9 for row in actions for a in row])
        owners = ints([i for i, row in enumerate(actions) for _ in row])
        legal = ints([[int(k in row) for k in range(198)] for row in actions])
        counts = ints([0, states * length, 0, 0, states, len(keys)])
        starts = ints([[0, i * length, 0, 0] for i in range(states)])
        meta = ints([[len(row), length, 0, 1] for row in actions])
        mapping = ints([[i % length for i in range(161)]] * states)
        x, nw, nb = rand(states * length, 64), rand(64), rand(64)
        weight, bias, sw, sb = rand(288, 64), rand(288), rand(225, 64), rand(225)
        selected, remaining = rand(states, 10), ints([0, 0, 0, 2])
        subset = [rand(32, 32), rand(32, 32), rand(32), rand(1),
                  rand(11, 11).abs() + 1, rand(64), rand(1)]
        live = ints([2, 0, 3, 1])
        words = ints([[0]*14 for _ in actions])[:, 4:11]
        for row, ids in enumerate(actions):
            mask = [sum(1 << (i % 32) for i in ids if i // 32 == w) for w in range(7)]
            words[live[row]] = torch.tensor(mask, device="cuda").int()
        def logits(policy_only, branch=False, split=True):
            def output(*shape):
                return torch.full(shape, float("nan"), device="cuda")
            tokens, z, aux = output(states * length, 288), output(states, 225), output(states, 24)
            out = output(len(keys))
            final_head[(1, 3 if policy_only else 5)](
                x, nw, nb, weight, tokens, counts, 1e-5, 288, bias, policy_only)
            deck_global[(1, 2 if policy_only else 4)](
                tokens, starts, mapping, meta, sw, sb, z, counts, policy_only)
            membership = words if branch else legal
            view = (live, words.stride(0)) if branch else ()
            deck_subset[(states,)](tokens, starts, mapping, meta, z, membership, selected, remaining,
                                   *subset, aux, counts, policy_only, *view)
            deck_actions[(1,)](keys, owners, meta, mapping, starts, z, aux, tokens, membership, out,
                               counts, split, policy_only, *view)
            scalar = output(len(keys))
            deck_actions[(1,)](keys[:, 0].contiguous(), owners, meta, mapping, starts, z, aux, tokens,
                               membership, scalar, counts, split, policy_only, *view, BUTTON_STRIDE=1)
            self.assertTrue(torch.equal(out.view(torch.int32), scalar.view(torch.int32)))
            return out
        full = logits(False)
        self.assertTrue(torch.isfinite(full).all())
        torch.testing.assert_close(logits(True), full, atol=0, rtol=0)
        for split, policy_only in ((True, True), (True, False), (False, False)):
            torch.testing.assert_close(logits(policy_only, True, split), logits(policy_only, False, split),
                                       atol=0, rtol=0)


@unittest.skipUnless(
    importlib.util.find_spec("slaythespire"), "requires the native training game"
)
class LiveCombat(unittest.TestCase):
    def test_pending_restore_fork_and_native_transition(self):
        from sts2.checkpoint import observation_digest
        from sts2.game import vocab
        from sts2.session import Session

        old, new, restore = (
            Session(None),
            Session(None, split_targets=True),
            Session(None, split_targets=True),
        )
        self.addCleanup(old.close)
        self.addCleanup(new.close)
        self.addCleanup(restore.close)
        oldobs, obs = old.reset(43), new.reset(43)
        for _ in range(60):
            legal = np.flatnonzero(obs["combat_legal"])
            if new.env.thick.bc is not None and new.env._phase() == "combat":
                break
            oldobs = old.step(legal[0])[0]
            obs = new.step(legal[0])[0]
        original = dict(old.env._joint_policy_actions())
        pairs = [
            (aid, bits)
            for aid, bits in original.items()
            if 1 <= aid <= 60 and (aid - 1) % 6 < 5
        ]
        self.assertTrue(pairs)
        aid, bits = pairs[0]
        slot, target = divmod(aid - 1, 6)
        elapsed = new.steps
        previous = obs
        previous_hash = observation_digest(previous)
        restore.restore(new.snapshot(previous))
        full = restore.step(6 * (slot + 1))[0]
        obs, reward, term, trunc, info = new.step(6 * (slot + 1), previous_observation=previous)
        self.assertEqual(observation_digest(obs), observation_digest(full))
        self.assertEqual(observation_digest(previous), previous_hash)
        self.assertFalse(any(np.shares_memory(obs[k], previous[k]) for k in obs))
        self.assertEqual(new.steps, elapsed)
        self.assertEqual(
            (reward, term, trunc, info["simulator_transition"]),
            (0.0, False, False, False),
        )
        for k in ("hand_ids", "player_scalars", "monster_scalars"):
            np.testing.assert_array_equal(obs[k], oldobs[k])
        self.assertEqual(
            (int(obs["pending_card_slot"][0]), int(obs["arg_step"][0])),
            (slot + 1, vocab.ARG_STEP_VOCAB_INDEX["pick_target"]),
        )
        np.testing.assert_array_equal(
            np.flatnonzero(obs["combat_legal"]),
            sorted((a - 1) % 6 + 1 for a, _ in pairs if (a - 1) // 6 == slot),
        )
        with self.assertRaises(ValueError):
            new.step(0)
        snapshot = new.snapshot(obs)
        self.assertEqual(
            observation_digest(restore.restore(snapshot)), observation_digest(obs)
        )
        with self.assertRaisesRegex(ValueError, "targeting contract"):
            old.restore(snapshot)
        fork = new.env.fork_run()
        self.addCleanup(fork.close)
        expected = old.step(aid)[0]
        obs, _, _, _, info = new.step(1 + target)
        self.assertEqual(new.steps, old.steps)
        self.assertTrue(info["simulator_transition"])
        self.assertEqual(info["native_action"], bits)
        for k in ("hand_ids", "player_scalars", "monster_scalars", "gold"):
            np.testing.assert_array_equal(obs[k], expected[k])
        self.assertEqual(
            observation_digest(fork.step(1 + target)[0]), observation_digest(obs)
        )
        self.assertEqual(
            observation_digest(restore.step(1 + target)[0]), observation_digest(obs)
        )

    @unittest.skipUnless(
        os.environ.get("STS_SPLIT_GPU_TEST"),
        "requires the compiled split-target kernels",
    )
    def test_full_budget_and_pending_cutoff(self):
        import torch
        from dataclasses import replace
        from sts2.learning.token_ppo import TokenAgent, TokenConfig, device_obs
        from sts2.learning.token_rollout import stacked
        from sts2.search.decision import root_request
        from sts2.search.token_search import TokenSearch
        from sts2.session import Session

        torch.manual_seed(31)
        torch.set_num_threads(1)
        g = Session(None, split_targets=True)
        self.addCleanup(g.close)
        for seed in range(43, 110):
            obs = g.reset(seed)
            for _ in range(20):
                if g.env.thick.bc is not None:
                    break
                obs = g.step(np.flatnonzero(obs["combat_legal"])[0])[0]
            if g.env.thick.bc is None:
                continue
            raw = g.env.thick.bc.autoregressive_policy_actions(0)
            ids = [i for i, _ in raw]
            sources = [
                6 * (h + 1)
                for h in range(10)
                if sum(1 + 6 * h <= i <= 5 + 6 * h for i in ids) > 1
            ]
            if sources:
                break
        self.assertTrue(sources)
        agent = (
            TokenAgent(
                g.env.observation_space,
                entity_student_depth=2,
                split_targets=True,
                policy_hidden=64,
            )
            .cuda()
            .eval()
        )
        # A fresh critic is zero everywhere. Use a nonconstant readout to expose a lost source or target mask.
        with torch.no_grad():
            torch.nn.init.normal_(agent.teacher.value_head[-1].weight, std=0.01)
        search = TokenSearch(
            agent, replace(TokenConfig(), slots=2), np.random.default_rng(7201)
        )
        self.addCleanup(search.close)
        g2 = Session(None, split_targets=True)
        self.addCleanup(g2.close)
        g2.restore(g.snapshot(obs))
        pending = g2.step(sources[0])[0]
        batch = stacked([obs, pending])
        from sts2.search.paired_roots import order_request
        buttons = np.flatnonzero(batch["combat_legal"][0])
        permutation = np.arange(len(buttons))[::-1]
        budget = len(buttons) * 2 + 1
        old = root_request(g.env, obs, 32, budget)
        shuffled = order_request(old, buttons, permutation, 32, budget)
        exact = root_request(g.env, obs, 32, budget, button_order=shuffled.tolist())
        self.assertEqual(exact["budget"], budget)
        with patch("gpu_search_bridge.inventory", side_effect=AssertionError("unused entity inventory")):
            entity = root_request(g.env, obs, 32, budget, button_order=shuffled.tolist(),
                                  include_inventory=False)
        for field in ("action_bits", "semantic", "worlds"):
            np.testing.assert_array_equal(old[field], exact[field])
            np.testing.assert_array_equal(exact[field], entity[field])
        with self.assertRaisesRegex(ValueError, "legality"):
            root_request(g.env, obs, 32, budget, button_order=shuffled[:-1].tolist())
        with torch.no_grad(), search.teacher_precision():
            expected = float(
                agent.teacher.value(device_obs(stacked([pending]), "cuda")).item()
            )

            def short(*args, **kwargs):
                return root_request(*args, **kwargs, depth=1)

            with patch("sts2.search.decision.root_request", short):
                q, visits, counts = search([g, g2], batch)
            self.assertAlmostEqual(float(q[0, sources[0]]), expected, delta=0.002)
            # The reference takes a separate graph step at every forced target.
            search.pool.step_status[30].zero_()
            random_state = search.random.bit_generator.state
            q, visits, counts = search([g, g2], batch)
        np.testing.assert_array_equal(visits > 0, batch["combat_legal"])
        np.testing.assert_array_equal(visits.sum(1), [256, 256])
        self.assertTrue(np.isfinite(q).all())
        self.assertEqual(counts["search_leaves"], 512)
        self.assertGreater(counts["search_game_actions"], counts["search_transitions"])
        search.close()
        from sts2.search.run_device import _stack_limit, optimizer_stack
        native_limit = _stack_limit()
        with optimizer_stack("cuda"):
            self.assertLessEqual(_stack_limit(), native_limit)
            self.assertEqual(float(torch.ones(1, device="cuda").sum()), 1.)
        self.assertEqual(_stack_limit(), native_limit)
        grouped = TokenSearch(agent, replace(TokenConfig(), slots=2), np.random.default_rng(),
                              batch_completed_roots=True, step_batch=8)
        self.addCleanup(grouped.close)
        grouped.random.bit_generator.state = random_state
        with torch.no_grad():
            q2, visits2, counts2 = grouped([g, g2], batch)
        np.testing.assert_array_equal(visits2, visits)
        np.testing.assert_allclose(q2, q, rtol=1e-5, atol=2e-6)
        for key in ("search_roots", "search_leaves", "search_decisions", "search_transitions", "search_game_actions"):
            self.assertEqual(counts2[key], counts[key])
        self.assertGreater(grouped.pool.step_counts["fused_targets"], 0)
        self.assertGreater(grouped.pool.step_counts["fused_end_turns"], 0)
        if grouped.pool.action_workers:
            steps = grouped.pool.step_counts
            self.assertEqual(steps["turns_after_player_action"] + steps["consecutive_end_turns"], steps["fused_end_turns"])
            self.assertLessEqual(steps["turns_after_player_action"], steps["turn_worker_rows"] + steps.get("forced_ends_in_cold", 0))
            self.assertLessEqual(steps["general_worker_rows"] - steps.get("player_to_general", 0), steps["turn_worker_rows"])
