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
from tools.token_monitor import combine
from sts2.token_train import recovery_round


@unittest.skipUnless(find_spec("slaythespire"), "requires the native simulator")
class NativeSearchObservation(unittest.TestCase):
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
                        workspace.packed_frames, workspace.bound_prefix = {}, None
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
        self.assertEqual(row["training_win_rate"], 0.5)
        self.assertAlmostEqual(row["game/round_win_rate"], 1 / 3)
        self.assertAlmostEqual(row["game/episode_return_mean"], 0.1)
        self.assertEqual(row["upper/reward_gold_pickup_rate"], 0.75)
        self.assertIsNone(row["upper/reward_potion_pickup_rate"])
        self.assertEqual(row["pure_rl/value_pre/all/explained_variance"], 1.0)
        self.assertEqual(row["token/real_transitions"], 190)
