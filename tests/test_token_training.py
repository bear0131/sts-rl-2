import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from sts2.learning.token_ppo import evaluate_screen, EXIT
from sts2.learning.token_rollout import TokenRollout
from tests import test_token_distillation as fixtures
from tools.token_monitor import combine, completed_rows, dashboard_html, initialise
from sts2.token_train import recovery_round


class TokenPoolInputs(unittest.TestCase):
    def test_smooth_hot_gate_conditional_sampling_and_ppo_ratio(self):
        from sts2.learning.token_rollout import sample_buttons
        from sts2.learning.upper_exploration import conditional_logp, select_upper_temperature, trigger_probability

        np.testing.assert_allclose(trigger_probability(np.array([.8, .99, .9925, .995, .999, 1.])),
                                   [0., 0., .0078125, .025, .0486, .05], atol=1e-14)
        logits = torch.tensor([[0., -24., -torch.inf]]).repeat(20000, 1)
        base = logits.log_softmax(1).numpy()
        draws = (np.arange(len(base)) + .5) / len(base)
        eligible = np.ones(len(base), bool)
        behavior, local, hot, trigger = select_upper_temperature(base, draws, eligible)
        actions, _ = sample_buttons(behavior, local)
        self.assertEqual(hot.sum(), 1000)
        self.assertEqual(actions.max(), 1)
        self.assertAlmostEqual((actions[hot] == 1).mean(), 1 / (1 + np.exp(.8)), delta=.001)
        self.assertFalse(actions[~hot].any())
        torch.testing.assert_close(conditional_logp(logits, torch.as_tensor(hot)).gather(1,torch.as_tensor(actions[:,None])),
                                   torch.from_numpy(behavior[np.arange(len(base)), actions])[:,None])
        cols = [777, 1001, 3, 830]
        sub = select_upper_temperature(base[cols], draws[cols], eligible[cols])
        for actual, whole in zip(sub, (behavior, local, hot, trigger)):
            np.testing.assert_array_equal(actual, whole[cols])
        cold = select_upper_temperature(base, draws, ~eligible)
        self.assertIs(cold[0], base)
        self.assertIs(cold[1], draws)
        self.assertFalse(cold[2].any() or cold[3].any())
        scores = torch.tensor([[0., -3.], [0., -3.]], requires_grad=True)
        conditional_logp(scores, torch.tensor([True, False]))[:, 1].sum().backward()
        np.testing.assert_allclose(scores.grad[:, 1].numpy(), [torch.sigmoid(torch.tensor(.1)).item()/30,
                                                               torch.sigmoid(torch.tensor(3.)).item()], rtol=1e-6)

    def test_collection_uses_temperature_only_for_upper_choices(self):
        from collections import deque
        from types import SimpleNamespace
        from sts2.game import action_space as A, game_actions as ga, vocab
        from sts2.learning.token_ppo import TokenConfig
        from sts2.learning.token_rollout import collect_tokens

        rest, smith = (A._CAMP + ga.CAMPFIRE_OPTIONS[k] for k in ("rest", "smith"))

        class Teacher(torch.nn.Module):
            def __init__(self):
                super().__init__()
                bias = torch.zeros(A.N_ACTIONS)
                bias[smith] = -30.
                self.bias = torch.nn.Parameter(bias)

            def value(self, obs):
                return torch.zeros(len(obs["phase"]), 1)

            def forward(self, obs):
                return self.bias.expand(len(obs["phase"]), -1).masked_fill(~obs["combat_legal"], -torch.inf), self.value(obs)

        model = torch.nn.Module()
        model.teacher = Teacher()
        observations, games = [], []
        for screen, forced, anchor in (("rest", False, False), ("rest", False, False), ("map", False, False),
                                       ("rest", True, False), ("combat", False, False), ("combat", True, True)):
            legal = np.zeros(A.N_ACTIONS, bool)
            legal[rest], legal[smith] = True, not forced
            obs = dict(phase=np.array([vocab.PHASE_VOCAB_INDEX[screen]]), combat_legal=legal,
                       combat_exit_anchor=np.array([anchor]), run_hp=np.ones(3))
            observations.append(obs)
            games.append(SimpleNamespace(step=lambda _, before=obs: (before, 0., False, False, {})))
        cfg = TokenConfig(horizon=1, slots=len(games), combat_return="dual-gae", room_lambda=.95,
                          outer_lambda=1., upper_smooth_hot=True)
        rng = [SimpleNamespace(random=lambda u=u: u) for u in (.049, .9, .049, .049, .049, .049)]
        with patch("sts2.learning.token_rollout.anchor_sensitivity", return_value={}):
            buf, stats, _ = collect_tokens(model, games, observations, np.zeros(cfg.slots, bool),
                                           np.zeros(cfg.slots), deque(), cfg, 1, rng, lambda _: None)
        np.testing.assert_array_equal(buf.upper_hot[0], [True, False, True, False, False, False])
        np.testing.assert_array_equal(buf.actions[0], [smith, rest, smith, rest, rest, rest])
        np.testing.assert_array_equal(buf.logp[0], buf.behavior[0, np.arange(cfg.slots), buf.actions[0]])
        self.assertEqual((stats["upper_multi"], stats["upper_hot"], stats["upper_hot_other"]), (3, 2, 2))
        self.assertEqual((stats["camp_full_both"], stats["camp_full_smith_chosen"]), (2, 1))
        self.assertLess(stats["camp_full_smith_base"], 1.e-11)
        self.assertAlmostEqual(stats["camp_full_smith_behavior"], 1/(1+np.e), places=6)

    def test_campfire_policy_uses_mask_and_keeps_tiny_probabilities(self):
        from collections import Counter
        from sts2.game import action_space as A, game_actions as ga
        from sts2.learning.token_rollout import record_campfire

        rest, smith, recall = (A._CAMP + ga.CAMPFIRE_OPTIONS[k] for k in ("rest", "smith", "recall"))
        legal = np.zeros(max(A._PROCEED, A._CAMP + max(ga.CAMPFIRE_OPTIONS.values())) + 1, bool)
        weights = np.zeros_like(legal, dtype=np.float64)
        stats = Counter()
        for options, values, chosen in (
            ([rest], [1.], rest), ([smith], [1.], smith),
            ([rest, smith, recall], [1., 1.e-20, 1.], recall),
        ):
            legal[:] = False
            weights[:] = 0.
            legal[options], weights[options] = True, values
            record_campfire(stats, legal, weights, chosen)
        self.assertEqual(stats["camp_rest_n"], 2)
        self.assertEqual(stats["camp_smith_chosen"], 1)
        self.assertEqual(stats["camp_rest_smith_n"], 1)
        self.assertEqual(stats["camp_rest_smith_chosen"], 0)
        self.assertEqual(stats["camp_rest_smith_sum"], 5.e-21)

    def test_early_choices_use_the_slot_draw_and_original_masked_distribution(self):
        from sts2.learning.token_rollout import sample_buttons

        scores = torch.tensor([[0., -torch.inf, -1., 3.], [-torch.inf, 0., -torch.inf, -torch.inf],
                               [2., 2., -torch.inf, -2.], [0., -20., -20., 0.]])
        draws = np.array([0., 0.9999999, 0.7, 0.5])
        logp = scores.log_softmax(1).numpy()
        p = np.exp(logp.astype(np.float64))
        expected = (p.cumsum(1) <= (draws * p.cumsum(1)[:, -1])[:, None]).sum(1)
        subset = np.array([3, 0, 1])
        actions, probabilities = sample_buttons(scores[subset].log_softmax(1).numpy(), draws[subset])
        np.testing.assert_array_equal(actions, expected[subset])
        np.testing.assert_array_equal(probabilities, p[subset])

    def test_entity_prefix_growth_preserves_attention_operands(self):
        from types import SimpleNamespace
        from sts2.decision.upper_tokens import TokenMemory
        from sts2.search.entity_prefix import EntityPrefixBank

        bank = EntityPrefixBank(SimpleNamespace(cfg=SimpleNamespace(slots=2)))
        def memory(rows, length):
            x = torch.arange(rows * 4 * length * 16).reshape(rows, 4, length, 16).float() / 277
            return TokenMemory([(x, -x)], torch.ones(rows, length, dtype=torch.bool))
        short, long = memory(2, 9), memory(1, 37)
        bank.store(short, 0)
        bank.store(long, 2)
        self.assertEqual(bank.lengths[:3].tolist(), [9, 9, 37])
        for dest, a, b in zip(bank.layers[0], short.layers[0], long.layers[0], strict=True):
            torch.testing.assert_close(dest[:2, :, :9], a.half(), rtol=0, atol=0)
            torch.testing.assert_close(dest[2:3, :, :37], b.half(), rtol=0, atol=0)

    def test_grouped_rollout_returns_mixed_screens_to_their_environment(self):
        from sts2.game.vocab import PHASE_VOCAB_INDEX

        fixtures.TokenDistillation.setUpClass()
        model = fixtures.TokenDistillation.teacher
        obs = fixtures.TokenDistillation().obs()
        obs["phase"][0, 0] = PHASE_VOCAB_INDEX["map"]
        obs["combat_exit_anchor"][1, 0] = 1
        obs["combat_legal"][:2].zero_()
        obs["combat_legal"][:2, 0] = 1
        masks = torch.where(obs["combat_exit_anchor"].any(1), -1, obs["phase"][:, 0].long())
        order = masks.argsort(stable=True)
        sorted_obs = {k: v[order] for k, v in obs.items()}
        screens, counts = masks.unique(return_counts=True)
        with torch.no_grad():
            reference = model(obs)
            result = model.rollout_forward(sorted_obs, zip(screens.tolist(), counts.tolist()), order.argsort())
        for actual, expect in zip(result, reference, strict=True):
            torch.testing.assert_close(actual, expect, rtol=0., atol=0.)
        # Pretend that the upper and forced-exit groups have already finished
        # during search. The combat head still sees the newly published scores.
        with torch.no_grad():
            ready, start = {}, 0
            for screen, count in zip(screens.tolist(), counts.tolist(), strict=True):
                if screen != EXIT:
                    ready[screen] = model._screen_output(
                        {k: v[start:start + count] for k, v in sorted_obs.items()}, screen, False)
                start += count
            combat_rows = (masks[order] == EXIT).nonzero().flatten()
            self.assertGreater(len(combat_rows), 0)
            prepared = model.prepare_rollout_combat({k: v[combat_rows] for k, v in sorted_obs.items()})
            obs["search_seen"] = obs["combat_legal"].bool()
            obs["search_mean"] = torch.arange(obs["combat_legal"].numel()).reshape_as(obs["combat_legal"]).float() * .001
            sorted_obs.update({k: obs[k][order] for k in ("search_seen", "search_mean")})
            with patch.object(model, "_screen_output", wraps=model._screen_output) as forward:
                result = model.rollout_forward(sorted_obs, zip(screens.tolist(), counts.tolist()), order.argsort(), ready)
            self.assertEqual(forward.call_count, 1)
            for actual, expect in zip(result, model(obs), strict=True):
                torch.testing.assert_close(actual, expect, rtol=0., atol=0.)

            ready[EXIT] = prepared
            with patch.object(model, "_decisions", side_effect=AssertionError("prepared inputs rebuilt")):
                result = model.rollout_forward(sorted_obs, zip(screens.tolist(), counts.tolist()), order.argsort(), ready)
            for actual, expect in zip(result, model(obs), strict=True):
                torch.testing.assert_close(actual, expect, rtol=0., atol=0.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for pinned transfers")
    def test_rollout_buffers_keep_each_field_and_selected_row(self):
        from sts2.search.inference import ObservationBuffers

        obs = dict(card=np.arange(24, dtype=np.int32).reshape(6, 4),
                   legal=np.eye(6, dtype=bool), values=np.arange(6, dtype=np.float32))
        with torch.inference_mode():
            buffers = ObservationBuffers(obs, 6, "cuda")
        for slots in (None, [4, 1], [5], [2, 0, 3]):
            obs["values"] += 1
            values = buffers.upload(obs, slots)
            for key, tensor in values.items():
                expect = obs[key] if slots is None else obs[key][slots]
                np.testing.assert_array_equal(tensor.cpu().numpy(), expect)
                self.assertTrue(tensor.is_contiguous())
        before = {k: v.cpu().clone() for k, v in values.items()}
        order = np.array([3, 2, 5])
        changed = obs["values"] + 10
        buffers.update_fields({"values": changed}, order)
        np.testing.assert_array_equal(values["values"].cpu().numpy(), changed[order])
        for key in ("card", "legal"):
            torch.testing.assert_close(values[key].cpu(), before[key])

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA Triton required")
    def test_depth_cutoff_writes_queue_value_and_root_relative_value(self):
        from collections import Counter
        from types import SimpleNamespace
        from unittest.mock import Mock
        from sts2.search.token_pool import TokenPolicyFrame

        frame = object.__new__(TokenPolicyFrame)
        frame.raw = [torch.zeros(2, 1) for _ in range(6)]
        frame.F = 2
        frame.owners = torch.tensor([1, 0])
        frame.observe = Mock()
        pool = frame.pool = SimpleNamespace(
            budget_cap=2, bank={1: {"budget": 2, "leaf_offset": 0}}, dynamic_context_roots=set(),
            upload=lambda x, dtype: torch.from_numpy(x),
            job_roots=torch.tensor([0, 0, 1, 1]), outcomes=torch.tensor([2, 2, 2, 0]),
            selection_prefix=torch.zeros(4), values=torch.full((4,), torch.nan, dtype=torch.float64))
        frame.search = SimpleNamespace(
            counts=Counter(), values=torch.full((2,), torch.nan), roots={},
            decoder=SimpleNamespace(decode=Mock(return_value={})),
            teacher=SimpleNamespace(_combat=Mock(return_value=(None, torch.tensor([[.75]])))))
        frame.complete_values([SimpleNamespace(slot=1)])
        self.assertEqual(pool.values[3].item(), .75)
        self.assertEqual(frame.search.values.tolist(), [0., .75])
        self.assertEqual(frame.search.counts["search_cutoff"], 1)

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA Triton required")
    def test_shared_logits_require_the_same_root_and_all_new_model_inputs(self):
        from sts2.search.shared_policy import token_representatives

        rows = torch.arange(7, device="cuda")
        owners = torch.tensor([0, 0, 1, 0, 0, 0, 0], device="cuda")
        selection = torch.tensor([0, 0, 0, 1, 0, 0, 0], device="cuda", dtype=torch.int32)
        scalar = torch.zeros((7, 128), device="cuda")
        categories = torch.zeros((7, 40), device="cuda", dtype=torch.int32)
        piles = torch.zeros((7, 6, 37), device="cuda")
        misc = torch.zeros((7, 96), device="cuda", dtype=torch.int64)
        bits = torch.full((7, 198), -1, device="cuda", dtype=torch.int32)
        bits[:, :3] = 2
        bits[1, 0] = -2147483648  # different simulator word for the same legal public button
        piles[4, 5, 36] = 1
        misc[5, 95] = 1  # a permanent card modification changes the teacher prefix
        bits[6, 4] = 0
        status = torch.zeros(7, device="cuda", dtype=torch.int32)
        reps = token_representatives(rows, owners, selection, (scalar,categories,piles,misc,bits,status))
        self.assertEqual(reps.tolist(), [0, 0, 2, 3, 4, 5, 6])


@unittest.skipUnless(find_spec("slaythespire"), "requires the native simulator")
class NativeSearchObservation(unittest.TestCase):
    def test_upgraded_pile_rows_preserve_slots_order_and_upgrade_counts(self):
        from sts2.learning.live_combat_rows import LiveCombatRows
        from sts2.session import Session

        game = Session(None)
        self.addCleanup(game.close)
        obs = game.reset(8217)
        rng = np.random.default_rng(19)
        for _ in range(100):
            if obs["phase"][0] == EXIT and game.env.thick.bc is not None:
                break
            obs, _, term, trunc, _ = game.step(rng.choice(np.flatnonzero(obs["combat_legal"])))
            self.assertFalse(term or trunc)
        self.assertIsNotNone(game.env.thick.bc)
        battle = game.env.thick.bc.clone()
        state = battle.card_state()
        template = next(card for pile in ("hand", "draw", "discard") for card in state[pile])
        state.update(hand=[], draw=[], discard=[], exhaust=[], stasis=[None, None], next_uid=5)
        for uid, (pile, name, upgrades) in enumerate([
            ("draw", "STRIKE_RED", 1), ("draw", "STRIKE_RED", 0),
            ("draw", "STRIKE_RED", 1), ("discard", "SEARING_BLOW", 7),
            ("exhaust", "DEFEND_RED", 1),
        ]):
            state[pile].append(dict(template, id=name, uid=uid, upgrades=upgrades,
                                    special_data=upgrades if name == "SEARING_BLOW" else 0,
                                    cached_base_damage=None))
        battle.set_card_state(state)
        empty = battle.clone()
        empty.set_card_state(dict(state, draw=[], discard=[], exhaust=[]))
        read = LiveCombatRows().upgraded_pile_rows
        expected = [(0, "STRIKE_RED", 1), (0, "STRIKE_RED", 1),
                    (1, "SEARING_BLOW", 7), (2, "DEFEND_RED", 1)]
        self.assertEqual(list(read([empty, battle, empty])), [[], expected, []])
        self.assertEqual(list(read([])), [])

    def test_batched_successors_match_full_game_rows_and_time_limit(self):
        from sts2.learning.live_combat_rows import LiveCombatRows
        from sts2.session import Session

        games = [Session(None, split_targets=True) for _ in range(3)]
        for game in games:
            self.addCleanup(game.close)
        rows = [game.reset(8217 + i) for i, game in enumerate(games)]
        rng, codec = np.random.default_rng(445), LiveCombatRows()
        published = prefixes = 0
        for _ in range(120):
            deferred = []
            for i, game in enumerate(games):
                previous = rows[i]
                action = rng.choice(np.flatnonzero(previous["combat_legal"]))
                obs, _, term, trunc, info = game.step(action, previous_observation=previous, batch_combat=True)
                if obs is None:
                    self.assertFalse(term or trunc)
                    deferred.append(i)
                elif term or trunc:
                    rows[i] = game.reset(917 + i)
                else:
                    rows[i] = obs
                    if info.get("target_prefix"):
                        prefixes += 1
                        self.assertFalse(previous["pending_card_slot"].any() or previous["pending_potion_slot"].any())
            if deferred:
                codec.publish(deferred, games, rows)
                published += len(deferred)
                for i in deferred:
                    full = games[i].env._obs()
                    self.assertEqual(rows[i].keys(), full.keys())
                    for key, array in rows[i].items():
                        self.assertEqual(array.dtype, full[key].dtype, key)
                        self.assertEqual(array.shape, full[key].shape, key)
                        self.assertEqual(array.tobytes(), full[key].tobytes(), key)
        self.assertGreater(published, 10)
        self.assertGreater(prefixes, 0)
        game = games[0]
        game.max_steps = game.steps + 1
        for _ in range(3):
            action = np.flatnonzero(rows[0]["combat_legal"])[0]
            rows[0], _, term, trunc, _ = game.step(action, previous_observation=rows[0], batch_combat=True)
            self.assertIsNotNone(rows[0])
            if term or trunc:
                break
        self.assertTrue(term or trunc)
        self.assertTrue(game.env._emit_nosl_value_observations)

    @unittest.skipUnless(torch.cuda.is_available() and find_spec("triton"), "CUDA Triton required")
    def test_captured_frame_reuses_the_live_native_observation_and_root(self):
        from sts2.game import encode
        from sts2.learning.token_ppo import TokenAgent, device_obs
        from sts2.learning.token_rollout import stacked
        from sts2.search.combat_tokens import FrozenCombatTokenizer
        from sts2.search.token_branch_frame import TokenBranchFrame
        from sts2.search.token_leaf import TokenLeafDecoder
        from sts2.session import Session

        game = Session(None)
        self.addCleanup(game.close)
        obs, rng = game.reset(8217), np.random.default_rng(11)
        states, features, categories, picks = [], [], [], []
        for _ in range(600):
            if obs["phase"][0] == EXIT and not obs["combat_exit_anchor"].any() and obs["combat_legal"].sum() > 1:
                raw = game.env.thick.bc.compact_leaf_arrays()
                states.append({k: v.copy() for k, v in obs.items()})
                features.append(np.copy(raw["scalars"]))
                categories.append(np.copy(raw["categorical"]))
                picks.append(sum(1 << j for j in (game.env._multi or ())))
                if len(states) == 8:
                    break
            action = rng.choice(np.flatnonzero(obs["combat_legal"]))
            obs, _, term, trunc, _ = game.step(action)
            if term or trunc:
                obs = game.reset(None)
        self.assertEqual(len(states), 8)
        roots = device_obs(stacked(states), "cuda")
        buckets = torch.cat((roots["pile_upgraded_counts"], roots["pile_upgrade_sums"] * encode.UPGRADE_SCALE), 1)
        raw = (torch.as_tensor(np.stack(features), device="cuda"), torch.as_tensor(np.stack(categories), device="cuda"),
               buckets, torch.full_like(roots["outer_deck_misc"], -1, dtype=torch.long),
               torch.where(roots["combat_legal"].bool(), 0, -1).int(), torch.zeros(8, device="cuda", dtype=torch.int))
        choices = torch.tensor(picks, device="cuda", dtype=torch.int)
        agent = TokenAgent(game.env.observation_space, pool_student_piles=True).cuda().eval()
        decoder = TokenLeafDecoder("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            tok = FrozenCombatTokenizer(agent.teacher, pool_piles=True)
            cache = agent.student.prepare_prefix(agent.teacher.prepare_prefix(roots, EXIT))
            keys = tuple(dict.fromkeys((*tok.fields, *cache.fields)))
            frame = TokenBranchFrame(16, raw, decoder, roots, keys)
            self.addCleanup(frame.close)
            for ids in ([3, 0, 6, 2], [1, 7, 4]):
                ix = torch.tensor(ids, device="cuda")
                frame.load(raw, ix, ix, choices[ix])
                decoded = frame.prepare(tok, agent.student, cache)
                for key in keys:
                    torch.testing.assert_close(decoded[key][:len(ids)].float(), roots[key][ix].float(), msg=key)
                reference = agent.student.branch_logits(agent.teacher, cache, {k:v[ix] for k,v in roots.items()}, ix)
                scores = frame.scores(len(ids))
                self.assertTrue(torch.equal(scores.isfinite(), roots["combat_legal"][ix].bool()))
                torch.testing.assert_close(scores.float().softmax(1), reference.float().softmax(1), atol=.01, rtol=.02)

    def test_live_and_exit_decode_agree_with_the_public_game(self):
        from sts2.game import encode
        from sts2.learning.token_ppo import TokenAgent, device_obs
        from sts2.learning.token_rollout import stacked
        from sts2.search.token_leaf import ExitValues, TokenLeafDecoder
        from sts2.search.token_search import TokenSearch
        from sts2.session import Session

        game = Session(None)
        self.addCleanup(game.close)
        obs = game.reset(8217)
        rng = np.random.default_rng(11)
        decoder = TokenLeafDecoder("cpu")
        teacher = TokenAgent(game.env.observation_space).eval().teacher
        visited = 0
        for _ in range(600):
            if obs["phase"][0] == EXIT and not obs["combat_exit_anchor"].any():
                raw = game.env.thick.bc.compact_leaf_arrays()
                root = device_obs(stacked([obs]), "cpu")
                scalars, cat = (
                    torch.as_tensor(raw[k])[None] for k in ("scalars", "categorical")
                )
                piles = torch.cat(
                    (
                        root["pile_upgraded_counts"],
                        root["pile_upgrade_sums"] * encode.UPGRADE_SCALE,
                    ),
                    1,
                )
                prefix = torch.tensor([sum(1 << j for j in (game.env._multi or ()))])
                owners = torch.tensor([0])
                misc = torch.full_like(root["outer_deck_misc"], -1)
                decoded = decoder.decode(
                    root,
                    owners,
                    scalars,
                    cat,
                    piles,
                    misc,
                    root["combat_legal"].bool(),
                    prefix,
                    torch.tensor([0]),
                    root.keys(),
                )
                for key, value in decoded.items():
                    torch.testing.assert_close(
                        value.float(), root[key].float(), msg=key
                    )
                static = teacher._prefix_fields(root, EXIT)
                exit_obs = decoder.exit_observation(
                    root, owners, scalars, cat, misc, torch.tensor([1]), static
                )
                expected = dict(root, combat_exit_anchor=torch.tensor([[1.0, 0.0]]))
                with torch.no_grad():
                    torch.testing.assert_close(
                        teacher.value(exit_obs, EXIT), teacher.value(expected, EXIT)
                    )
                    if visited == 0:
                        cache = teacher.prepare_prefix(root, EXIT)
                        batch = {
                            k: v.repeat_interleave(4, dim=0)
                            for k, v in exit_obs.items()
                        }
                        batch["gold"][1] += 0.01
                        batch["outer_deck_misc"][2, 0] += 0.01
                        owners = torch.zeros(4, dtype=torch.long)
                        exits = ExitValues(teacher, cache, root)
                        exits.add(torch.arange(4), owners, batch)
                        scores = torch.empty(4)
                        self.assertEqual(exits.finish(scores), 3)
                        reference = teacher.value_from_prefix(
                            cache, batch, owners
                        ).flatten()
                        torch.testing.assert_close(scores, reference)
                        student = TokenAgent(game.env.observation_space).eval().student
                        workspace = object.__new__(TokenSearch)
                        workspace.bound_prefix = None
                        workspace.native_frames, workspace.frame_roots = {}, {}
                        first = student.prepare_prefix(cache)
                        bound = workspace.refresh_prefix(first, 2)
                        changed = dict(root, floor=root["floor"] + 0.1)
                        fresh = student.prepare_prefix(
                            teacher.prepare_prefix(changed, EXIT)
                        )
                        self.assertIs(workspace.refresh_prefix(fresh, 2), bound)
                        width = fresh.memory.present.shape[1]
                        torch.testing.assert_close(bound.source[:1], fresh.source)
                        for old, current in zip(
                            bound.memory.layers, fresh.memory.layers
                        ):
                            for target, source in zip(old, current):
                                torch.testing.assert_close(
                                    target[:1, :, :width], source
                                )
                        self.assertFalse(bound.memory.present[1:].any())
                visited += 1
                if visited == 32:
                    break
            action = rng.choice(np.flatnonzero(obs["combat_legal"]))
            obs, _, term, trunc, _ = game.step(action)
            if term or trunc:
                obs = game.reset(None)
        self.assertEqual(visited, 32)


class RoundRecovery(unittest.TestCase):
    def test_ascension_changes_only_on_an_explicit_fork(self):
        from dataclasses import asdict
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import can_resume

        old = dict(schema=1, run_id="old", world=4, config=asdict(TokenConfig()))
        new = dict(old, run_id="a20", ascension=20, fork_from=dict(run_id="old", round=1047))
        self.assertTrue(can_resume(old, new, 1047))
        self.assertTrue(can_resume(new, new, 1048))
        self.assertFalse(can_resume(old, dict(old, ascension=20), 1047))
        self.assertFalse(can_resume(new, dict(new, ascension=0), 1048))
        self.assertFalse(can_resume(old, new, 1046))

    @unittest.skipUnless(find_spec("slaythespire"), "requires the native simulator")
    def test_ascension_fork_starts_new_episodes_and_resumes_them(self):
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import run
        from sts2.session import Session
        from tools.token_trajectories import replay_slot

        cfg = TokenConfig(slots=2, horizon=4, batch=8, microbatch=8, epochs=1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            def checkpoint(name, n):
                return root / name / "rank0" / f"checkpoint-{n}.pt"
            run(root, "old", cfg, device="cpu", rounds=1)
            state = torch.load(checkpoint("old", 1), weights_only=False)
            state["completed"] = 70
            state["recent"] = [(1, 51, 1.2, 0)]
            torch.save(state, checkpoint("old", 1))
            kwargs = dict(device="cpu", rounds=1, ascension=20, fork_from=dict(run_id="old", round=1))
            run(root, "a20", cfg, **kwargs)
            first = torch.load(checkpoint("a20", 2), weights_only=False)
            self.assertEqual(first["completed"], 0)
            self.assertEqual(first["recent"], [])
            self.assertEqual(first["signature"]["ascension"], 20)
            with patch.object(Session, "reset", side_effect=AssertionError("unexpected episode reset")):
                run(root, "a20", cfg, **kwargs)
            second = torch.load(checkpoint("a20", 3), weights_only=False)
            game = Session(None, ascension=20)
            self.addCleanup(game.close)
            for slot, (before, after) in enumerate(zip(first["games"], second["games"], strict=True)):
                self.assertEqual(before["base"]["backend_seed"], after["base"]["backend_seed"])
                self.assertEqual(game.restore(after)["ascension"].item(), 1.)
                live, = replay_slot((0, slot, dict(base=after["base"], visible=after["visible_observation_sha256"],
                                                  ascension=20, last=None)))
                self.assertEqual(live["seed"], str(after["base"]["backend_seed"]))

    def test_value_clip_uses_rollout_value_and_only_limits_improving_predictions(self):
        from sts2.learning.token_ppo import TokenConfig, value_errors

        prediction = torch.tensor([.02, .10, -.10, -.10], requires_grad=True)
        target = torch.tensor([1., 1., 1., -1.])
        old = torch.zeros_like(target)
        raw, objective, active, outside = value_errors(prediction, target, old, .05)
        torch.testing.assert_close(raw, (prediction-target).square())
        torch.testing.assert_close(objective, torch.tensor([.98**2, .95**2, 1.1**2, .95**2]))
        self.assertEqual((active.item(), outside.item()), (2, 3))
        objective.sum().backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([-1.96, 0., -2.20, 0.]))
        _, ordinary, active, outside = value_errors(prediction, target, None, None)
        torch.testing.assert_close(ordinary, raw)
        self.assertEqual((active.item(), outside.item()), (0, 0))
        for bad in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                TokenConfig(value_clip=bad)

    def test_oom_replays_only_the_unsynchronized_group(self):
        from sts2.learning.token_ppo import _backward_with_retry

        net = torch.nn.Linear(1, 1, bias=False)
        rows = torch.tensor([[1.], [2.], [8.], [16.]])
        order = torch.tensor([3, 0, 2, 1])
        sizes = []
        def accumulate(group, size, audit):
            sizes.append(size)
            self.assertIsNone(audit)
            for chunk in group.split(size):
                net(rows[chunk]).sum().backward()
                if size > 2:
                    raise torch.OutOfMemoryError("synthetic partial backward")
            return {"optimizer_rows": len(group)}

        totals, _, size, retries = _backward_with_retry(net, accumulate, order, 4, False)
        self.assertEqual((sizes, totals, size, retries), ([4, 2], {"optimizer_rows": 4}, 2, 1))
        torch.testing.assert_close(net.weight.grad, torch.tensor([[27.]]), rtol=0, atol=0)

        def always_fails(*args):
            raise torch.OutOfMemoryError("one row does not fit")
        with self.assertRaisesRegex(torch.OutOfMemoryError, "one row"):
            _backward_with_retry(net, always_fails, order, 1, False)

    def test_transient_peer_probe_timeout_uses_the_remaining_startup_window(self):
        import subprocess
        from sts2.learning.cluster import wait_for_listener

        command = ["ssh", "peer", "test -f marker"]
        slow_probe = subprocess.TimeoutExpired(command, 12)
        ok = subprocess.CompletedProcess(command, 0)
        with patch("sts2.learning.cluster.time.monotonic", side_effect=[0, 0, 12]), \
             patch("sts2.learning.cluster.subprocess.run", side_effect=[slow_probe, ok]) as run:
            wait_for_listener(command, timeout=20)
        self.assertEqual([call.kwargs["timeout"] for call in run.call_args_list], [12, 8])

        with patch("sts2.learning.cluster.time.monotonic", side_effect=[0, 0, 12]), \
             patch("sts2.learning.cluster.subprocess.run", side_effect=slow_probe):
            with self.assertRaisesRegex(TimeoutError, "next rank"):
                wait_for_listener(command, timeout=12)

    def test_monitor_reuses_only_the_committed_parent_prefix(self):
        from tools.token_monitor import initialise

        def row(n, name):
            return dict(rollout_round=n, training_source=name,
                        **{"game/round_completed_wins": 1, "game/round_completed_games": 4})

        parent = [row(n, "parent") for n in range(1, 5)]
        child = row(3, "child")
        state = dict(comparisons=[dict(run_id="parent", rows=parent)], rows=[child])
        cfg = dict(token_parent=dict(run_id="parent", round=2), iteration_steps=100, ports=[1])
        for _ in range(2):
            initialise(state, cfg)
            self.assertEqual(state["rows"], [*parent[:2], child])
            self.assertEqual(state["history_step"], 200)

    def test_monitor_records_first_round_at_new_difficulty_without_parent_games(self):
        parent = {"rollout_round": 1047}
        child = {"rollout_round": 1048, "game/round_completed_wins": 1, "game/round_completed_games": 10}
        state = dict(run_id="a20", comparisons=[dict(run_id="a0", rows=[parent])], rows=[parent])
        cfg = dict(token_parent=dict(run_id="a0", round=1047), ascension=20, iteration_steps=100, ports=[1])
        initialise(state, cfg)
        self.assertEqual(state["rows"], [])
        ranks = [dict(rank=0, token_reports=[dict(rank=0, round=1048, run_id="a20")])]
        with patch("tools.token_monitor.combine", return_value=child):
            state["rows"].extend(completed_rows(state, ranks))
        initialise(state, cfg)
        self.assertEqual(state["rows"], [child])
        self.assertEqual(state["comparisons"][0]["rows"], [parent])

    def test_archived_mainline_keeps_its_curve_scope_alongside_the_active_run(self):
        from tools.token_monitor import initialise

        archived = dict(run_id="muon", rows=[dict(rollout_round=1, training_win_scope="legacy_last_400")])
        historical = dict(run_id="older", rows=[])
        state = dict(comparisons=[historical, archived], rows=[])
        cfg = dict(ports=[1], comparisons=[dict(run_id="muon", original_mainline=True), dict(run_id="older")])
        initialise(state, cfg)
        self.assertTrue(state["original_mainline"] and state["mainline"])
        self.assertTrue(archived["original_mainline"] and archived["mainline"])
        self.assertNotIn("mainline", historical)
        self.assertNotIn("original_mainline", historical)
        self.assertEqual(archived["rows"][0]["training_win_scope"], "legacy_last_400")
        self.assertEqual(state["rows"], [])

    def test_named_fork_changes_only_combat_returns_and_retries_from_its_parent(self):
        from dataclasses import asdict, replace
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import can_resume, fork_source

        cfg = TokenConfig(anchor_round=128, room_lambda=.97)
        whole = replace(cfg, combat_return="room-gae")
        parent = dict(run_id="baseline", world=4, config=asdict(cfg))
        del parent["config"]["combat_return"]  # Historical production checkpoint.
        fork = dict(parent, run_id="new", config=asdict(whole), fork_from=fork_source("baseline:127"))
        self.assertTrue(can_resume(parent, fork, 127))
        old_config = dict(parent['config'])
        old_config.pop('value_clip')
        old = dict(parent, config=old_config)
        clipped = dict(fork, config=asdict(replace(whole, entropy=0., value_clip=.05)))
        for k in ("outer_lambda", "upper_smooth_hot"):
            old_config.pop(k)
        hot = dict(fork, config=asdict(replace(whole, combat_return="dual-gae", outer_lambda=1., upper_smooth_hot=True)))
        self.assertTrue(can_resume(dict(parent, config=old_config), hot, 127))
        self.assertTrue(can_resume(hot, hot, 128))
        self.assertFalse(can_resume(hot, fork, 128))
        self.assertTrue(can_resume(old, clipped, 127))
        self.assertFalse(can_resume(old, dict(old, config=clipped['config']), 127))
        self.assertFalse(can_resume(clipped, fork, 128))
        self.assertFalse(can_resume(parent, fork, 128))
        self.assertFalse(can_resume(dict(parent, run_id="other"), fork, 127))
        self.assertFalse(can_resume(parent, dict(fork, config=asdict(replace(whole, epochs=3))), 127))
        larger_lr = dict(fork, config=asdict(replace(whole, lr=1e-4)))
        self.assertFalse(can_resume(parent, larger_lr, 127))
        self.assertTrue(can_resume(parent, larger_lr, 127, resume_from_lr=cfg.lr))
        self.assertTrue(can_resume(parent, dict(larger_lr, shared_hand_slot=True), 127, resume_from_lr=cfg.lr))
        self.assertTrue(can_resume(fork, fork, 128))
        self.assertFalse(can_resume(fork, dict(fork, config=asdict(cfg)), 128))
        quarter = dict(fork, config=asdict(replace(whole, normal_budget=64, boss_budget=256)))
        self.assertTrue(can_resume(parent, quarter, 127))
        self.assertTrue(can_resume(quarter, quarter, 128))
        self.assertFalse(can_resume(fork, quarter, 128))
        larger_batch = dict(fork, config=asdict(replace(whole, batch=32768)))
        self.assertTrue(can_resume(parent, larger_batch, 127))
        self.assertTrue(can_resume(larger_batch, larger_batch, 128))
        self.assertFalse(can_resume(fork, larger_batch, 128))
        self.assertFalse(can_resume(parent, dict(quarter, config=dict(quarter["config"], slots=64)), 127))

        for normal, boss in ((0, 256), (257, 256), (64, 100001)):
            with self.assertRaisesRegex(ValueError, "budget"):
                replace(whole, normal_budget=normal, boss_budget=boss)
        self.assertTrue(cfg.uses_exit_return(128))
        self.assertFalse(whole.uses_exit_return(128))
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "checkpoint-128.pt").touch()
            self.assertEqual(recovery_round(out, None, 127), 127)
            (out / "round-128.json").touch()
            self.assertEqual(recovery_round(out, None, 127), 128)

    def test_microbatch_can_change_at_a_checkpoint_with_the_same_optimizer_group(self):
        from dataclasses import asdict, replace
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import can_resume

        cfg = TokenConfig(batch=16384, microbatch=192)
        old = dict(run_id="main", world=4, config=asdict(cfg))
        new = dict(old, config=asdict(replace(cfg, microbatch=1536)))
        self.assertTrue(can_resume(old, new, 227))
        self.assertTrue(can_resume(new, old, 228))
        self.assertEqual(old["config"]["microbatch"], 192)
        self.assertFalse(can_resume(old, dict(new, config=dict(new["config"], batch=8192)), 227))
        with self.assertRaisesRegex(ValueError, "microbatch"):
            replace(cfg, microbatch=0)

    def test_explicit_lr_handoff_accepts_only_the_named_old_lr_and_preserves_the_signature(self):
        from dataclasses import asdict, replace
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import can_resume

        cfg = TokenConfig(lr=5e-5, epochs=1)
        old = dict(run_id="line", shared_hand_slot=True, config=asdict(cfg))
        new = dict(old, config=asdict(replace(cfg, lr=1e-4)))
        self.assertFalse(can_resume(old, new, 234))
        self.assertFalse(can_resume(old, new, 234, resume_from_lr=2.5e-5))
        self.assertTrue(can_resume(old, new, 234, resume_from_lr=5e-5))
        self.assertTrue(can_resume(new, new, 235, resume_from_lr=5e-5))
        self.assertFalse(can_resume(old, dict(new, config=dict(new["config"], epochs=2)), 234, resume_from_lr=5e-5))
        self.assertEqual(old["config"]["lr"], 5e-5)

    def test_shared_hand_resume_preserves_active_adam_moments_and_freezes_retired_rows(self):
        from dataclasses import asdict
        from types import SimpleNamespace
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import can_resume, restore_optimizer

        old_sig = dict(run_id='same', config=asdict(TokenConfig()))
        new_sig = dict(old_sig, shared_hand_slot=True)
        self.assertTrue(can_resume(old_sig, new_sig, 127))
        self.assertTrue(can_resume(new_sig, new_sig, 128))
        self.assertFalse(can_resume(new_sig, old_sig, 128))
        self.assertFalse(can_resume(old_sig, dict(new_sig, run_id='different'), 127))

        slots = torch.nn.Embedding(3, 4)
        active = torch.nn.Parameter(torch.ones(4))
        params = [slots.weight, active]
        old = torch.optim.Adam(params)
        (slots.weight.sum() + active.sum()).backward()
        old.step()
        slot_moments = {k: v.clone() for k, v in old.state[slots.weight].items()}
        active_moments = {k: v.clone() for k, v in old.state[active].items()}
        original = slots.weight.detach().clone()
        adam = torch.optim.Adam(params)
        agent = SimpleNamespace(teacher=SimpleNamespace(shared_hand_slot=True, hand_slot=slots))
        restore_optimizer(agent, adam, dict(adam=old.state_dict(), signature=old_sig))
        for k in ('exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(adam.state[slots.weight][k][0], slot_moments[k][0])
            self.assertEqual(adam.state[slots.weight][k][1:].count_nonzero().item(), 0)
        torch.testing.assert_close(adam.state[slots.weight]['step'], slot_moments['step'])
        for k, moment in active_moments.items():
            torch.testing.assert_close(adam.state[active][k], moment)
        adam.zero_grad()
        slots.weight[0].sum().backward()
        adam.step()
        torch.testing.assert_close(slots.weight[1:], original[1:])
        self.assertFalse(torch.equal(slots.weight[0], original[0]))

    def test_old_checkpoints_match_only_their_historical_optimizer_and_returns(self):
        from dataclasses import asdict, replace
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import checkpoint_signature

        cfg = TokenConfig()
        full = dict(world=4, ascension=0, config=asdict(cfg))
        legacy = {"world": 4, "config": {k: v for k, v in full["config"].items()
                                         if k not in ("adam_eps", "room_lambda", "initial_lr", "initial_lr_end_round", "combat_return")}}
        self.assertEqual(checkpoint_signature(legacy), full)
        for changes in (dict(room_lambda=.97), dict(adam_eps=5e-6), dict(initial_lr=3e-5),
                        dict(lr=5e-5), dict(epochs=1)):
            changed = {**full, "config": asdict(replace(cfg, **changes))}
            self.assertNotEqual(checkpoint_signature(legacy), changed)
            self.assertEqual(checkpoint_signature(changed), changed)
        for changes in (dict(room_lambda=1.2), dict(room_lambda=float("nan")),
                        dict(adam_eps=0.), dict(adam_eps=float("inf")), dict(initial_lr=-1),
                        dict(epochs=0), dict(lr=0.), dict(lr=float("nan"))):
            with self.assertRaises(ValueError):
                replace(cfg, **changes)

    def test_learning_rate_uses_absolute_round_across_resume_and_search_switch(self):
        from sts2.learning.token_ppo import TokenConfig

        cfg = TokenConfig(initial_lr=3e-5)
        self.assertEqual([cfg.learning_rate(n) for n in (1, 32)], [3e-5] * 2)
        self.assertAlmostEqual(cfg.learning_rate(48), 2.75e-5)
        self.assertEqual([cfg.learning_rate(n) for n in (64, 65, 200)], [2.5e-5] * 3)
        self.assertEqual(TokenConfig().learning_rate(1), 2.5e-5)
        single = TokenConfig(epochs=1, lr=5e-5, initial_lr=5e-5, anchor_round=128)
        self.assertEqual({single.learning_rate(n) for n in (1, 32, 48, 64, 127, 128, 200)}, {5e-5})
        self.assertEqual(TokenConfig(initial_lr=3e-5, initial_lr_end_round=1).learning_rate(1), 2.5e-5)

    def test_future_search_switch_can_be_deferred_without_changing_learning_rate_or_past_rounds(self):
        from dataclasses import asdict, replace
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import can_resume

        cfg = TokenConfig(initial_lr=3e-5, room_lambda=.97, adam_eps=5e-6)
        later = replace(cfg, anchor_round=128)
        old = dict(run_id="fresh", config=asdict(cfg))
        del old["config"]["initial_lr_end_round"]
        new = dict(run_id="fresh", config=asdict(later))
        self.assertTrue(can_resume(old, new, 64))
        self.assertFalse(can_resume(old, new, 65))
        self.assertFalse(can_resume(old, dict(new, run_id="other"), 1))
        self.assertFalse(can_resume(old, dict(new, config=asdict(replace(later, adam_eps=1e-5))), 1))
        self.assertFalse(can_resume(old, dict(new, config=asdict(replace(later, initial_lr_end_round=127))), 1))
        self.assertEqual(old["config"]["anchor_round"], 65)
        self.assertEqual([cfg.learning_rate(n) for n in range(1, 130)],
                         [later.learning_rate(n) for n in range(1, 130)])

    def test_search_budget_can_change_only_before_the_first_searched_round(self):
        from dataclasses import asdict, replace
        from sts2.learning.token_ppo import TokenConfig
        from sts2.token_train import can_resume

        cfg = TokenConfig(anchor_round=128, normal_budget=64, boss_budget=256, combat_return="dual-gae")
        saved = dict(run_id="same", config=asdict(cfg), value_token=True, muon_lr=7.5e-5)
        requested = dict(saved, config=asdict(replace(cfg, normal_budget=256, boss_budget=1024)))
        self.assertTrue(can_resume(saved, requested, 127))
        self.assertFalse(can_resume(saved, requested, 128))
        self.assertFalse(can_resume(saved, dict(requested, muon_lr=1e-4), 1))
        self.assertEqual(saved["config"]["normal_budget"], 64)

    def test_checkpoint_requires_report_and_common_generation(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "checkpoint-1.pt").touch()
            self.assertEqual(recovery_round(out, None), 0)
            (out / "round-1.json").touch()
            (out / "checkpoint-2.pt").touch()
            self.assertEqual(recovery_round(out, None), 1)
            (out / "round-2.json").touch()
            self.assertEqual(recovery_round(out, None), 2)
            ranks = [{"committed": [2], "latest": 2}, {"committed": [], "latest": 1}]
            with (
                patch("sts2.token_train.gather", return_value=ranks),
                self.assertRaises(RuntimeError),
            ):
                recovery_round(out, object())


class FixedGameActions(unittest.TestCase):
    def test_waiting_root_owns_only_its_observation_row(self):
        import pickle
        from sts2.search.paired_roots import ObservationRow

        batch = {"x": np.arange(128 * 128, dtype=np.int64).reshape(128, 128)}
        row = ObservationRow(batch, 33)
        encoded = pickle.dumps(row, protocol=5)
        self.assertLess(len(encoded), batch["x"].nbytes // 8)
        saved = pickle.loads(encoded)
        np.testing.assert_array_equal(saved["x"], row["x"])
        batch["x"][33, 0] = -1
        self.assertNotEqual(saved["x"][0], row["x"][0])

    def test_compressed_action_order_keeps_semantics_and_partial_paired_world(self):
        from sts2.search.finite_plan import paired_worlds
        from tools.compressed_search_replay import order_request

        buttons = np.array([3, 24, 82])
        native = np.array([11, 42, 75], np.uint32)
        semantic = np.array([124, 435, 724], np.uint64)
        order = np.array([2, 0, 1])
        plan = dict(action_bits=native, semantic=semantic, order=np.arange(3), budget=6)
        actual = order_request(plan, buttons, order, 324, 8)
        np.testing.assert_array_equal(np.resize(actual, 8), [82, 3, 24, 82, 3, 24, 82, 3])
        np.testing.assert_array_equal(plan["action_bits"], native[order])
        np.testing.assert_array_equal(plan["semantic"], semantic[order])
        np.testing.assert_array_equal(plan["worlds"], paired_worlds(324, 3, 8))
        self.assertEqual(plan["budget"], 8)
        with self.assertRaisesRegex(ValueError, "mapping"):
            order_request(plan, buttons, np.array([2, 0, 2]), 324, 8)

    def test_replay_changes_only_real_actions_and_cannot_train(self):
        from collections import deque
        from dataclasses import replace
        from sts2.learning.token_ppo import TokenConfig, update_tokens
        from sts2.learning.token_rollout import collect_tokens

        class Teacher(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scores = torch.nn.Parameter(torch.tensor([0., -80.]))

            def forward(self, batch):
                return self.scores.expand(len(batch["phase"]), -1), self.value(batch)

            def value(self, batch):
                return torch.zeros(len(batch["phase"]), 1)

        class Game:
            def __init__(self, obs):
                self.obs = obs
                self.played = []

            def step(self, action):
                self.played.append(int(action))
                return self.obs, 0., False, False, {}

        cfg = replace(TokenConfig(), slots=2, horizon=2)
        obs = dict(phase=np.array([0]), act=np.array([0.1]), floor=np.array([0.1]),
                   combat_exit_anchor=np.zeros(2), combat_legal=np.ones(2, bool))
        agent = torch.nn.Module()
        agent.teacher = Teacher()
        tape = np.array([[1, 0], [0, 1]])
        games = [Game(obs), Game(obs)]
        calls = []

        def search(g, batch):
            calls.append(len(g))
            return np.full((2, 2), 0.75), np.ones((2, 2), int), {}

        def run(actions):
            return collect_tokens(agent, games, [obs, obs], np.zeros(2, bool), np.zeros(2),
                                  deque(), cfg, 1, [np.random.default_rng(i) for i in range(2)],
                                  lambda _: None, search, replay_actions=actions)

        buf, stats, _ = run(tape)
        np.testing.assert_array_equal(buf.actions, tape)
        np.testing.assert_array_equal([g.played for g in games], tape.T)
        self.assertEqual(calls, [2, 2])
        self.assertTrue(np.all(buf.obs["search_mean"] == .75))
        self.assertEqual(stats["proposal_agreement"], 2)
        with self.assertRaisesRegex(ValueError, "PPO"):
            update_tokens(agent, None, buf, cfg, None, None)
        ordinary, _, _ = run(None)
        self.assertTrue(ordinary.on_policy)
        self.assertFalse(ordinary.actions.any())
        with self.assertRaisesRegex(ValueError, "game action"):
            run(-np.ones_like(tape))

    def test_budget_is_checked_for_each_recorded_root(self):
        from sts2.learning.token_ppo import TokenConfig
        from tools.benchmark_token_replay import check_visits

        cfg = TokenConfig()
        batch = dict(combat_is_boss=np.array([[False], [True]]), combat_legal=np.ones((2, 2), bool))
        visits = np.array([[128, 128], [512, 512]])
        check_visits(visits, np.zeros((2, 2)), np.ones(2, bool), batch, cfg)
        with self.assertRaisesRegex(ValueError, "per-root budgets"):
            check_visits(visits[::-1], np.zeros((2, 2)), np.ones(2, bool), batch, cfg)


class SearchConditionedPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.TokenDistillation.setUpClass()

    def test_compact_timing_reorders_entities_without_losing_action_queries(self):
        from sts2.decision.deck_latent import DeckLatentCore
        from tools.benchmark_combat_branches import native_layout
        from tools.benchmark_student_layout import Layout

        fixture = fixtures.TokenDistillation()
        lower = DeckLatentCore(fixture.space, width=64, layers=1,
                               combat_encoder="transformer64x2").eval().combat
        obs = fixture.obs()
        obs["_combat_context"] = torch.zeros(3, 64)
        owners = torch.arange(3)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            compact = Layout(obs, owners, fixture.teacher, fixture.student, lower, True)
            x, present, _, _ = lower.token_inputs(obs)
            kept, query = native_layout(present, obs)
            self.assertEqual(len(compact.x), int(kept.sum()))
            self.assertEqual(compact.query_count, int(query.sum()))
            torch.testing.assert_close(compact.x[compact.residual_ids[:, 0]], x[query].bfloat16(),
                                       atol=0, rtol=0)
            expanded = Layout(obs, owners, fixture.teacher, fixture.student, lower, False)
            self.assertEqual(expanded.query_count, int(obs["combat_legal"].sum()))
            torch.testing.assert_close(expanded.legal, compact.legal)
            self.assertTrue((expanded.legal[expanded.rows, expanded.buttons]).all())

    def test_compressed_exit_cache_preserves_dense_values_and_slot_identity(self):
        from sts2.search.upper import ExactInputCache
        from tools.compressed_search_replay import CachedTokenExits, ExitScopes, exit_inputs

        class Cache:
            def __init__(self):
                self.exact = ExactInputCache(1024 ** 2)

            def forward_arrays(self, data, score):
                def predict(missing):
                    values = score(missing)
                    return np.empty((len(values), 0), np.float32), values
                return self.exact.forward(data, predict)[1]

        test = fixtures.TokenDistillation()
        teacher, roots = test.teacher, test.obs()
        scopes, cache = ExitScopes(), Cache()
        with torch.no_grad():
            def run(slots, batch, hp, misc):
                prefix = teacher.prepare_prefix(batch, EXIT)
                ids = scopes.select(slots, prefix.source.numpy(), batch["run_keys"].numpy())
                exits = CachedTokenExits(teacher, prefix, batch, cache, ids)
                packed = torch.cat((hp, batch["potions"], batch["gold"],
                                    torch.tensor([[1., 0.], [0., 1.]]), batch["relic_counters"]), 1)
                fields = exit_inputs(packed, batch["relics"], misc)
                exits.add(torch.arange(2), torch.arange(2), fields)
                values = torch.full((3,), float("nan"))
                self.assertEqual(exits.finish(values), 2)
                dense = teacher.value(dict(batch, **fields), EXIT).flatten()
                torch.testing.assert_close(values[:2], dense, atol=2e-5, rtol=2e-5)
                self.assertTrue(values[2].isnan())
                return ids

            batch = {key: value[:2].clone() for key, value in roots.items()}
            hp = torch.tensor([[.33, .42], [.31, .44]])
            misc = batch["outer_deck_misc"].clone()
            initial = run([9, 3], batch, hp, misc)
            run([9, 3], batch, hp, misc)
            self.assertEqual(cache.exact.stats["hits"], 2)
            reverse = {key: value.flip((0,)) for key, value in batch.items()}
            rev_prefix = teacher.prepare_prefix(reverse, EXIT)
            rev = scopes.select([3, 9], rev_prefix.source.numpy(), reverse["run_keys"].numpy())
            np.testing.assert_array_equal(rev, initial[::-1])
            misc[0, 0] += .2
            run([9, 3], batch, hp, misc)
            self.assertEqual(cache.exact.stats["misses"], 3)
            batch["run_keys"][0, 0] += 1
            batch["deck_upgrades"][1, 0] += 1
            changed = run([9, 3], batch, hp, misc)
            self.assertTrue((changed != initial).all())
            self.assertEqual(cache.exact.stats["misses"], 5)

    def test_static_token_ablation_preserves_teacher_and_audits_pending_exits(self):
        from types import SimpleNamespace
        from sts2.search.token_leaf import ExitValues
        from tools.profile_token_search import audit_pending_exits, disable_student_static_tokens

        f = fixtures.TokenDistillation()
        obs = f.obs()
        teacher, student = f.teacher, f.student
        with torch.no_grad():
            prefix = teacher.prepare_prefix(obs, EXIT)
            with disable_student_static_tokens(student):
                empty = student.prepare_prefix(prefix)
                self.assertTrue(all(k.shape[2] == v.shape[2] == 0 for k, v in empty.memory.layers))
                self.assertEqual(empty.memory.present.shape[1], 0)
                decision = teacher.combat_decision(obs)
                torch.testing.assert_close(student(decision, empty.memory), student(decision, None))
            self.assertTrue(student.prepare_prefix(prefix).memory.present.any())
            obs["combat_exit_anchor"][:, 0] = 1
            exits = ExitValues(teacher, prefix, obs)
            ids = torch.arange(len(obs["phase"]))
            with audit_pending_exits(SimpleNamespace(steps=1), {}):
                exits.add(ids, ids, obs)
                exits.features[0][0, 4] = 0
                with self.assertRaisesRegex(ValueError, "overwrote live exit"):
                    exits.finish(torch.zeros(len(ids)))

    def test_behavior_features_only_enter_the_actor_and_never_the_student_input(self):
        f = fixtures.TokenDistillation()
        o, teacher, student = f.obs(), f.teacher, f.student
        o["search_mean"] = torch.randn_like(o["combat_legal"])
        o["search_seen"] = torch.zeros_like(o["combat_legal"], dtype=torch.bool)
        plain = teacher.combat_root(o)
        o["search_seen"] = o["combat_legal"].bool()
        searched = teacher.combat_root(o)
        legal = o["search_seen"]
        self.assertGreater(
            float((plain.logits[legal] - searched.logits[legal]).abs().max()), 1e-4
        )
        torch.testing.assert_close(plain.value, searched.value, atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(
            plain.decision.actions.vectors, searched.decision.actions.vectors
        )
        replay, _, root = evaluate_screen(teacher, o, EXIT, capture=True)
        torch.testing.assert_close(replay, searched.logits)
        lp = searched.logits.log_softmax(1)
        kl, _ = student.distillation_rows(root, lp)
        student.zero_grad(set_to_none=True)
        teacher.zero_grad(set_to_none=True)
        kl.sum().backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertTrue(any(p.grad is not None for p in student.parameters()))

    def test_missing_search_and_visited_zero_are_distinguishable(self):
        f = fixtures.TokenDistillation()
        o, teacher = f.obs(), f.teacher
        d = teacher.combat_decision(o)
        q = torch.full_like(o["combat_legal"], float("nan"))
        absent = {
            "search_mean": q,
            "search_seen": torch.zeros_like(q, dtype=torch.bool),
        }
        a = teacher.condition_actions(d, absent)
        torch.testing.assert_close(d.actions.vectors, a.actions.vectors)
        observed = {
            "search_mean": torch.zeros_like(q),
            "search_seen": o["combat_legal"].bool(),
        }
        b = teacher.condition_actions(d, observed)
        self.assertFalse(torch.equal(a.actions.vectors, b.actions.vectors))

    def test_full_game_targets_switch_only_for_live_combat(self):
        from types import SimpleNamespace
        from sts2.game import encode
        from sts2.learning.token_ppo import TokenConfig

        sample = dict(
            phase=np.array([EXIT]),
            act=np.array([1 / encode.ACT_SCALE]),
            floor=np.array([1 / encode.FLOOR_SCALE]),
            combat_legal=np.ones(2, bool),
            combat_exit_anchor=np.zeros(2),
        )
        b = TokenRollout(sample, SimpleNamespace(horizon=3, slots=1))
        for key, v in sample.items():
            b.obs[key][:] = v
        b.obs["combat_exit_anchor"][1, 0, 0] = 1
        b.obs["phase"][2] = 2
        b.values[:] = 0
        b.values[1] = 0.4
        b.rewards[:] = 0
        b.rewards[2] = 1
        b.starts[:] = False
        last = {k: np.expand_dims(v, 0) for k, v in sample.items()}
        b.finish(last, np.ones(1, bool), np.zeros(1), False)
        np.testing.assert_allclose(b.returns[:, 0], [1, 1, 1])
        b.finish(last, np.ones(1, bool), np.zeros(1), True)
        np.testing.assert_allclose(b.returns[:, 0], [0.4, 1, 1])
        # Only the transition from the exit to the next room has lambda < 1.
        b.obs["floor"][2] = 2 / encode.FLOOR_SCALE
        b.values[2] = .2
        cfg = TokenConfig(anchor_round=128, combat_return="room-gae", room_lambda=.97)
        b.finish(last, np.ones(1, bool), np.zeros(1), cfg.uses_exit_return(128), room_lambda=cfg.room_lambda)
        np.testing.assert_allclose(b.returns[:, 0], [.976, .976, 1])
        b.finish(last, np.ones(1, bool), np.zeros(1), True, room_lambda=.97)
        np.testing.assert_allclose(b.returns[:, 0], [.4, .976, 1])

    def test_anchor_chart_legends_keep_game_scope_indices_on_fresh_and_existing_pages(self):
        win = "['win',['display/game_win_rate'],['scope'],true],"
        floor = "['floor',['display/game_floor_mean'],['scope'],false]"
        start = "const specs=[\n"
        page = start + win + "\n" + floor + "\n];\nlet state=null;\n"
        page += "const palette=visible.length===1&&keys[0].endsWith('/explained_variance');"
        old = '["old probe", ["anchor/hp_mean_delta"], ["old label"], false],\n'
        for source in (page, page.replace(start, start + old)):
            result = dashboard_html(source)
            self.assertIn(start + win + "\n" + floor, result)
            self.assertEqual(result.count("anchor/hp_mean_delta"), 1)
            self.assertIn("specs.splice(2,0,", result)
            self.assertIn("清零首个非零跨战斗遗物计数", result)
            self.assertEqual(result.count('"能休息时的敲牌概率"'), 1)
            self.assertEqual(result.count('"价值裁剪比例"'), 1)
            self.assertIn('["实际触发价值裁剪", "估值变化超过阈值"]', result)
            self.assertEqual(result.count('"PPO 总 loss"'), 1)
            self.assertIn('["pure_rl/total_loss", "token/joint_total_loss"]', result)
            self.assertIn("keys[0].startsWith('anchor/')", result)
            self.assertEqual(dashboard_html(result), result)
            old_series = '["搜索链学生蒸馏", ["token/student_kl"], ["实战大策略到学生的 KL · 多选战斗根"], false]'
            line = next(s.rstrip(",") for s in result.splitlines() if s.startswith('["搜索链学生蒸馏"'))
            self.assertIn("token/student_pass2_kl", line)
            self.assertEqual(dashboard_html(result.replace(line, old_series)), result)

    def test_history_picker_scopes_defaults_and_plots_raw_metrics_for_selected_runs(self):
        page = """const specs=[];
let state=null;
const item={curveKey:JSON.stringify([root,origin.run_id])};
function onlyCurrent(){if(state){selection.clear();saveSelection();renderCurves()}}
let catalogRows=null;
function renderRawMetric(sets){
 if(catalogRows!==state.rows){
  for(const row of state.rows)for(const [key,value] of Object.entries(row)){}
  catalogRows=state.rows;
 }
 if(key)plot('raw',sets.filter(run=>run.mainline),[key]);
}
function renderCurves(runs){renderRawMetric(sets);}
"""
        updated = dashboard_html(page)
        self.assertIn("[root,origin.run_id,state.run_id]:[root,origin.run_id]", updated)
        self.assertIn("selection.set(run.curveKey,run.active)", updated)
        self.assertIn("for(const run of selected)for(const row of run.rows)", updated)
        self.assertIn("catalogSelection=signature", updated)
        self.assertIn("plot('raw',sets,[key])", updated)
        self.assertIn("renderRawMetric(sets,runs);", updated)
        self.assertEqual(dashboard_html(updated), updated)

    def test_recent_rounds_share_the_active_axis_window_even_if_only_history_is_selected(self):
        import shutil
        import subprocess

        page = """const specs=[];
let state=null;
const finite=Number.isFinite, mode={axis:{value:'absolute'},range:{value:'60'}};
const $=id=>mode[id], isSelected=run=>run.selected, displayRow=r=>r, roundAt=(run,step)=>step;
function datasets(runs=displayRuns()){
 const relative=$('axis').value==='relative', n=Number($('range').value);
 return runs.filter(isSelected).map(run=>{let rows=(run.rows||[]).map(r=>displayRow(r,run));if(relative)rows=rows.filter(r=>r.global_timesteps>=run.branch_step);if(n)rows=rows.slice(-n);return {rows,color:run.color,x:r=>(finite(r.rollout_round)?r.rollout_round:roundAt(run,r.global_timesteps))-(relative?(run.branch_round||0):0),branch:0}});
}
function domain(sets,xs){const xmin=Math.min(...xs),xmax=Math.max(...xs),x=v=>v;return [xmin,xmax]}
"""
        updated = dashboard_html(page)
        self.assertNotIn('rows.slice(-n)', updated)
        self.assertEqual(dashboard_html(updated), updated)
        if not shutil.which('node'):
            self.skipTest('Node.js is required to evaluate the chart window')
        checks = """
const assert=require('node:assert/strict');
const series=(end,branch)=>({selected:true,branch_step:branch,branch_round:branch,
 rows:Array.from({length:end},(_,i)=>({rollout_round:i+1,global_timesteps:i+1}))});
state=series(933,800);
const old=series(1155,1000), runs=[old,state];
function extent(set){return [set.x(set.rows[0]),set.x(set.rows.at(-1)),set.rows.length]}
assert.deepEqual(datasets(runs).map(extent),[[874,933,60],[874,933,60]]);
mode.range.value='30';
assert.deepEqual(datasets(runs).map(extent),[[904,933,30],[904,933,30]]);
state.selected=false;
old.rows=old.rows.filter(r=>r.rollout_round!==933 && r.rollout_round!==915);
assert.deepEqual(datasets(runs).map(extent),[[904,932,28]]);
assert.deepEqual(domain(datasets(runs),[904,932]),[904,933]);
mode.range.value='0';
assert.deepEqual(datasets(runs).map(extent),[[1,1155,1153]]);
assert.deepEqual(domain(datasets(runs),[1,1155]),[1,1155]);
mode.range.value='60';mode.axis.value='relative';state.selected=true;
assert.deepEqual(datasets(runs).map(extent),[[74,133,60],[74,133,60]]);
delete state.rows.at(-1).rollout_round;
assert.deepEqual(datasets(runs)[1].roundWindow,[74,133]);
state.rows=[];
assert.deepEqual(datasets(runs).map(s=>s.rows.length),[0,0]);
"""
        completed = subprocess.run(['node', '-'], input=updated + checks, text=True,
                                   encoding='utf-8', capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_campfire_plot_shows_the_latest_counts_and_preserves_small_probabilities(self):
        page = """const specs=[];
let state=null;
function plot(i,sets,spec=specs[i]){
 const nativeOnly=sets.length>0;
 if(run.mainline&&measured.at(-1).rollout_round<run.rows.at(-1).rollout_round){}
 const tooltip=`${fmt(row?.[k],pct)}${rewardDetail(k,row)}`;
 add('text',{},fmt(v,pct));
}
"""
        updated = dashboard_html(page)
        self.assertIn('campfireCounts(key,row)', updated)
        self.assertIn('valueClipCounts(key,row)', updated)
        self.assertIn("row['token/value_clip_rows']", updated)
        self.assertIn("row['upper/multi_decisions']", updated)
        self.assertIn("row['upper/full_hp_smith_chosen']", updated)
        self.assertIn('valueClip?valueClipCounts(k,row):campfireCounts(k,row)', updated)
        self.assertIn('row.rollout_round+\' 轮 \'+campfirePercent(row[key])', updated)
        self.assertIn('v.toExponential(2)', updated)
        self.assertIn("if (!finite(p)) return '—'", updated)
        self.assertIn("if (v === 0) return '0%'", updated)
        self.assertIn("},showValue(v,pct))", updated)
        self.assertIn("showValue(row?.[k],pct)", updated)
        self.assertEqual(dashboard_html(updated), updated)

    def test_ppo_history_matches_the_source_and_its_recorded_training_rows(self):
        import gzip
        import json

        original = dict(rollout_round=1, training_source="parent", **{
            "pure_rl/policy_loss": -.1, "pure_rl/value_loss": .4,
            "game/round_completed_wins": 0, "game/round_completed_games": 2,
        })
        fields = dict(optimizer_rows=10, policy_sum=-1., mse_sum=4., entropy_upper=3.5,
                      entropy_lower=2., entropy_anchor=0., distill_sum=2.5, joint=True)
        source = {"weights": {"value": .75, "entropy": .03}, "rounds": {"1": fields}}
        with TemporaryDirectory() as folder:
            history = Path(folder) / "loss.json.gz"
            history.write_bytes(gzip.compress(json.dumps({"sources": {"parent": source}}).encode()))
            cfg = dict(run_id="current", ports=[1], iteration_steps=10,
                       token_parent=dict(run_id="parent", round=1), token_loss_history=str(history))
            other = dict(original, training_source="other")
            parent = dict(original)
            state = dict(rows=[], comparisons=[dict(run_id="parent", rows=[parent]),
                                               dict(run_id="other", rows=[other])])
            initialise(state, cfg)
            self.assertAlmostEqual(state["rows"][0]["pure_rl/total_loss"], (-1 + .75*4 - .03*5.5)/10)
            self.assertAlmostEqual(parent["token/joint_total_loss"], parent["pure_rl/total_loss"]+.25)
            self.assertNotIn("pure_rl/total_loss", other)
            parent["pure_rl/value_loss"] = .6
            with self.assertRaisesRegex(ValueError, "PPO history differs"):
                initialise(state, cfg)

    def test_metrics_merge_by_real_denominators(self):
        def rank(i):
            return dict(
                rank=i,
                round=1,
                world=2,
                run_id="fresh",
                weight_sha256="same",
                rows=100,
                adam_steps=2,
                stats=dict(
                    reward_gold_taken=i + 1,
                    reward_gold_resolved=2 * i + 1,
                    transitions=95,
                ),
                train=dict(optimizer_rows=200),
                moments={"all": [2, 1, 1, 0, 0]},
                recent=[(i, 4 + i, 0.01, 1, 0)],
                latest_slots=[],
                endings=dict(
                    count=i + 1, wins=i, reward=0.1 * (i + 1), floor=4 * (i + 1)
                ),
                completed=i + 1,
                cosine=None,
                update_l2=0.3,
                rollout_sec=2.0,
                update_sec=1.0,
                sync_sec=0.1,
                checkpoint_sec=0.1,
                iteration_wall_sec=3.1,
            )

        row = combine([rank(0), rank(1)])
        self.assertNotIn("upper/hot_trigger_rate", row)
        exploration = [dict(rank(i), upper_smooth_hot=True) for i in range(2)]
        for i, report in enumerate(exploration, 1):
            report['stats'].update(upper_multi=10*i, upper_hot_possible=8*i, upper_hot_expected=.3*i, upper_hot=i-1,
                                   upper_hot_other=0, camp_full_both=i, camp_full_smith_base=.001*i,
                                   camp_full_smith_behavior=.02*i, camp_full_smith_chosen=i-1)
        explored = combine(exploration)
        self.assertAlmostEqual(explored['upper/hot_trigger_rate'], 1/30)
        self.assertAlmostEqual(explored['upper/hot_expected_rate'], .03)
        self.assertAlmostEqual(explored['upper/full_hp_smith_choice_rate'], 1/3)
        self.assertAlmostEqual(explored['upper/full_hp_smith_base_probability'], .001)
        self.assertAlmostEqual(explored['upper/full_hp_smith_behavior_probability'], .02)
        for i, report in enumerate(exploration, 1):
            report['full_hp_smith_trace'] = dict(rows=i, before_sum=.01*i, after_sum=.02*i, log_change_sum=1.5*i,
                                                 increased=i, events=[dict(slot=7, hot=True)] if i==2 else [])
        traced = combine(exploration)
        self.assertAlmostEqual(traced["upper/full_hp_smith_paired_before"], .01)
        self.assertAlmostEqual(traced["upper/full_hp_smith_paired_after"], .02)
        self.assertEqual(traced["upper/full_hp_smith_samples"], [dict(rank=1, slot=7, hot=True)])
        self.assertNotIn("upper/full_hp_smith_samples", explored)
        exploration[0]['full_hp_smith_trace']['rows'] += 1
        with self.assertRaisesRegex(ValueError, "trace differs"):
            combine(exploration)
        self.assertNotIn("search_allocation_by_rank", row)
        mixed = [rank(1), rank(0)]
        mixed[1]["stats"]["search_allocation"] = "paired-precision-v1"
        self.assertEqual(combine(mixed)["search_allocation_by_rank"], ["paired-precision-v1", None])
        mixed[0]["stats"]["search_allocation"] = "uniform"
        self.assertEqual(combine(mixed)["search_allocation_by_rank"], ["paired-precision-v1", "uniform"])
        self.assertEqual(mixed[1]["stats"]["search_allocation"], "paired-precision-v1")
        prefix = "upper/campfire_smith_when_"
        joint = [rank(0), rank(1)]
        joint[0]["stats"].update(camp_rest_n=9, camp_rest_smith_n=2,
                                 camp_rest_smith_sum=.5, camp_rest_smith_chosen=1)
        self.assertNotIn(prefix + "rest_policy_probability", combine(joint))
        joint[1]["stats"].update(camp_rest_n=1, camp_rest_smith_n=0,
                                 camp_rest_smith_sum=0., camp_rest_smith_chosen=0)
        camp = combine(joint)
        for condition, count in (("rest", 10), ("both", 2)):
            key = prefix + condition + "_"
            self.assertEqual(camp[key + "decisions"], count)
            self.assertEqual(camp[key + "chosen"], 1)
            self.assertEqual(camp[key + "policy_probability"], .5 / count)
            self.assertEqual(camp[key + "choice_rate"], 1 / count)
        joint[0]["stats"] = dict(joint[1]["stats"])
        camp = combine(joint)
        self.assertEqual(camp[prefix + "rest_policy_probability"], 0.)
        self.assertIsNone(camp[prefix + "both_policy_probability"])
        self.assertNotIn("pure_rl/total_loss", row)
        reports = [rank(0), rank(1)]
        weights = {"value": .25, "entropy": .12}
        for i, report in enumerate(reports, 1):
            report["ppo_loss_weights"] = weights
            report["train"].update(policy_sum=-i, mse_sum=10*i, distill_sum=4*i,
                                   entropy_lower=2*i, entropy_upper=3*i, entropy_anchor=0,
                                   choices_lower=i, choices_upper=10*i)
        totals = combine(reports)
        expected = (-3 + .25*30 - .12*15) / 400
        self.assertAlmostEqual(totals["pure_rl/total_loss"], expected)
        self.assertAlmostEqual(totals["token/joint_total_loss"], expected + 12/400)
        clipped = [dict(r, value_clip=.05, ppo_loss_weights={"value": .25, "entropy": 0.},
                        train=dict(r['train'], value_loss_sum=20*i, value_clip_active=i, value_clip_outside=3*i))
                   for i,r in enumerate(reports,1)]
        measured = combine(clipped)
        self.assertEqual(measured['token/value_clip_active_fraction'], 3/400)
        self.assertEqual(measured['token/value_clip_outside_fraction'], 9/400)
        self.assertEqual(measured['token/value_clip_rows'], 400)
        self.assertEqual(measured['token/value_clip_threshold'], .05)
        self.assertAlmostEqual(measured['pure_rl/total_loss'], (-3+.25*60)/400)
        self.assertAlmostEqual(measured['token/value_unclipped_mse'], 30/400)
        self.assertNotIn('token/value_clip_active_fraction', totals)
        with self.assertRaisesRegex(ValueError, "inconsistent PPO loss weights"):
            combine([reports[0], dict(reports[1], ppo_loss_weights={"value": .5, "entropy": .12})])
        incomplete = dict(reports[0]["train"])
        del incomplete["entropy_upper"]
        with self.assertRaisesRegex(ValueError, "incomplete PPO objective"):
            combine([dict(reports[0], train=incomplete), reports[1]])

        # Restart with a saved row and one rank already reporting the following round.
        # The historical runner had no coefficients in the report itself.
        for report in reports:
            del report["ppo_loss_weights"]
        state = dict(run_id="fresh", rows=[dict(row)], ranks=[dict(rank=i, cursor={"round": 1+i}) for i in range(2)],
                     mainline_pending={"2": {"1": dict(reports[1], round=2)}})
        initialise(state, dict(run_id="fresh", iteration_steps=200, ports=[1, 2], token_loss_weights=weights))
        self.assertEqual([s["cursor"]["round"] for s in state["ranks"]], [0, 0])
        self.assertEqual(completed_rows(state, [dict(rank=1, token_reports=[reports[1]])]), [])
        new = completed_rows(state, [dict(rank=0, token_reports=[reports[0], dict(reports[0], round=2)])])
        self.assertAlmostEqual(state["rows"][0]["pure_rl/total_loss"], expected)
        self.assertEqual([r["rollout_round"] for r in new], [2])
        self.assertAlmostEqual(new[0]["token/joint_total_loss"], expected + 12/400)
        self.assertNotIn("token_loss_replay_from", state)
        self.assertEqual(state["mainline_pending"], {})
        separate = [rank(0), rank(1)]
        for i, report in enumerate(separate):
            report["student_update"] = dict(batch=3, epochs=2, from_round=1)
            report["train"].update(choices_lower=2*(i+1), student_optimizer_steps=2,
                                   student_pass1_rows=i+1, student_pass2_rows=i+1,
                                   distill_sum=.5*(i+1), student_pass1_kl_sum=.5*(i+1),
                                   student_pass2_kl_sum=.25*(i+1))
        measured = combine(separate)
        self.assertEqual(measured["token/student_kl"], .5)
        self.assertEqual(measured["token/student_pass2_kl"], .25)
        self.assertEqual(measured["token/student_optimizer_steps"], 2)
        for report in separate:
            report["train"].update(policy_sum=1, mse_sum=2, entropy_lower=1)
        separate_totals = combine(separate, weights)
        self.assertAlmostEqual(separate_totals["pure_rl/total_loss"], (2 + .25*4 - .12*2) / 400)
        self.assertNotIn("token/joint_total_loss", separate_totals)
        separate[0]["train"]["student_pass2_rows"] = 0
        with self.assertRaisesRegex(ValueError, "cover local"):
            combine(separate)
        self.assertEqual(row["training_win_rate"], 0.5)
        self.assertAlmostEqual(row["game/round_win_rate"], 1 / 3)
        self.assertAlmostEqual(row["game/episode_return_mean"], 0.1)
        self.assertEqual(row["upper/reward_gold_pickup_rate"], 0.75)
        self.assertIsNone(row["upper/reward_potion_pickup_rate"])
        self.assertEqual(row["pure_rl/value_pre/all/explained_variance"], 1.0)
        self.assertEqual(row["token/real_transitions"], 190)
        self.assertNotIn("token/search_student_reuse_rate", row)
        self.assertNotIn("token/combat_return", row)
        self.assertNotIn("token/normal_budget", row)
        self.assertNotIn("token/muon_learning_rate", row)
        dual = [dict(rank(i), combat_return="dual-gae", muon_learning_rate=7.5e-5) for i in range(2)]
        for report, advantage in zip(dual, (1., 5.)):
            report["moments"]["combat"] = [1, 0, 0, advantage, advantage**2]
        combined = combine(dual)
        self.assertEqual(combined["token/advantage_std_combat"], 2.)
        self.assertEqual(combined["token/muon_learning_rate"], 7.5e-5)
        with self.assertRaisesRegex(ValueError, "inconsistent Muon"):
            combine([dual[0], dict(dual[1], muon_learning_rate=None)])
        with self.assertRaisesRegex(ValueError, "inconsistent search budgets"):
            combine([rank(0), dict(rank(1), normal_budget=64, boss_budget=256)])
        with self.assertRaisesRegex(ValueError, "inconsistent combat returns"):
            combine([rank(0), dict(rank(1), combat_return="room-gae")])
        reports = [rank(0), rank(1)]
        for report in reports:
            report["combat_return"] = "room-gae"
            report.update(normal_budget=64, boss_budget=256)
        for data, computed, shared in zip(reports, (8, 10), (2, 10)):
            data["stats"].update(search_decisions=computed + shared,
                                 search_computed_student_rows=computed, search_shared_student_rows=shared)
        row = combine(reports)
        self.assertEqual(row["token/combat_return"], "room-gae")
        self.assertEqual((row["token/normal_budget"], row["token/boss_budget"]), (64, 256))
        self.assertEqual(row["token/search_computed_student_rows"], 18)
        self.assertEqual(row["token/search_shared_student_rows"], 12)
        self.assertAlmostEqual(row["token/search_student_reuse_rate"], 0.4)
        self.assertNotIn("token/profile_student", row)
        for report, milliseconds in zip(reports, (20, 80)):
            report["stats"].update(profile_batches=1, profile_ms=100,
                                   profile_ms_student_score=milliseconds, profile_large_ms=milliseconds,
                                   profile_student_forward_graph=milliseconds-4, profile_student_layout_graph=3,
                                   profile_large_live_tokens=15, profile_large_allocated_tokens=20,
                                   profile_large_live_actions=2, profile_large_allocated_actions=4)
        row = combine(reports)
        self.assertEqual(row["token/profile_sampled_batches"], 2)
        self.assertEqual(row["token/profile_student"], .5)
        self.assertEqual(row["token/profile_student_forward"], .92)
        self.assertEqual(row["token/profile_student_layout"], .06)
        self.assertEqual(row["token/profile_student_other"], .02)
        self.assertEqual(row["token/profile_batch_large"], 1.)
        self.assertEqual(row["token/profile_token_utilization"], .75)
        self.assertEqual(row["token/profile_action_utilization"], .5)
        for report in reports:
            for key in list(report["stats"]):
                if key.startswith("profile_") and key not in ("profile_batches", "profile_ms"):
                    del report["stats"][key]
            report["stats"].update(profile_ms_native_observe_student_apply_compact=60,
                                   profile_ms_teacher_exit_values=25, profile_ms_queue_gathers_and_other_dispatch=15,
                                   profile_native_attention=.2, profile_native_observe=.1, profile_native_pack=.1)
        reports[0]["stats"].update(profile_frame_tail_samples=2, profile_frame_tail_embedding_ms=0.3,
                                   profile_frame_tail_observation_ms=0.1)
        reports[1]["stats"].update(profile_frame_tail_samples=1, profile_frame_tail_embedding_ms=0.2,
                                   profile_frame_tail_observation_ms=0.3)
        entity = combine(reports)
        self.assertAlmostEqual(entity["token/native_tail_input_ms"], 0.3)
        self.assertNotIn("token/native_middle_input_ms", entity)
        self.assertEqual(entity["token/profile_native_step"], .6)
        self.assertEqual(entity["token/native_frame_attention"], .5)
        self.assertNotIn("token/profile_student", entity)
