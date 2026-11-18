import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sts2.decision.deck_latent import RunContextEncoder
from sts2.game.vocab import PHASE_VOCAB_INDEX
from sts2.learning.collect import collect
from sts2.search.randoms import GameRandomStreams


class Game:
    def __init__(self, slot, end, truncate=False, combat=False):
        self.end = end
        self.truncate = truncate
        self.actions = []
        self.obs = {"phase": np.array([PHASE_VOCAB_INDEX["combat" if combat else "map"]])}
        self.env = SimpleNamespace(
            action_masks=lambda: np.array([True, True]), action_space=SimpleNamespace(n=2),
            _episode_backend_seed=20+slot, _phase=lambda: "combat" if combat else "map",
            thick=SimpleNamespace(gc=SimpleNamespace(relic_state=lambda: []), bc=object()),
        )
        self.steps = 0
        if combat:
            for key in (*RunContextEncoder.keys, "run_keys", "ascension", "combat_exit_anchor", "combat_is_boss"):
                self.obs[key] = np.array([0])

    def _position(self):
        return dict(act=1, floor=2, outcome="PLAYER_LOSS")

    def step(self, action):
        if self.steps == self.end:
            raise AssertionError("stepped a finished slot")
        self.actions.append(action)
        self.steps += 1
        done = self.steps == self.end
        return self.obs, 0., done and not self.truncate, done and self.truncate, {
            "run_stats": self._position(), "simulator_transition": False,
        }


class Service:
    def __init__(self):
        self.prob = np.array([.4, .6])
        self.roots = {}
        self.arena = Mock()
        self.arena.versions = {0: (1, 0)}

    def begin_call(self, kind, payload):
        self.count = len(payload[1])
        return 1

    def take_reply(self, request):
        probs = np.tile(self.prob, (self.count, 1))
        return True, dict(probabilities=probs, logprobs=np.log(probs), values=np.zeros(self.count))

    def submit(self, roots):
        self.roots = roots

    def receive(self, timeout):
        reply = {i: dict(root_logits=np.array([0., 0.]), values=np.array([0., 1.]),
                         visits=np.ones(2), root_value=0.) for i in self.roots}
        self.roots = {}
        return reply


class FirstGames(unittest.TestCase):
    def collect(self, games, rng, service, length, active):
        return collect(service, games, [g.obs for g in games], np.ones(len(games), bool), rng, length,
                       config=dict(fraction=1., normal_budget=256, boss_budget=1024, action_value_tolerance=.005),
                       report=lambda e: None, deadline=float("inf"), bootstrap=None, first_game_slots=active)

    def test_slot_identity_horizon_and_truncation_across_chunks(self):
        games = [Game(0, 1), Game(1, 4, truncate=True), Game(2, 10)]
        service = Service()
        rng = GameRandomStreams(31, 20, 3)
        reference = GameRandomStreams(31, 20, 3)
        counts, finished = self.collect(games, rng, service, 2, [True, True, False])
        self.assertEqual(counts.actions.tolist(), [1, 2, 0])
        self.assertEqual([e["slot"] for e in finished], [0])
        counts, finished = self.collect(games, rng, service, 4, [False, True, False])
        self.assertEqual(counts.actions.tolist(), [0, 2, 0])
        self.assertEqual(counts.search_roots.tolist(), [0, 0, 0])
        self.assertEqual((finished[0]["slot"], finished[0]["steps"], finished[0]["seed"], finished[0]["truncated"]),
                         (1, 4, 21, True))
        for i, game in enumerate(games):
            self.assertEqual(game.actions, [reference.action(i, service.prob) for _ in range(game.steps)])
        np.testing.assert_equal(rng.state_dict(), reference.state_dict())

    def test_terminal_search_releases_the_mirror_and_skips_learner_targets(self):
        game = Game(0, 1, combat=True)
        service = Service()
        with patch("sts2.learning.collect.root_request", return_value=dict(eligible=True, snapshot={})), \
                patch("sts2.learning.collect.teacher_logits", side_effect=AssertionError):
            counts, finished = self.collect([game], GameRandomStreams(31, 20, 1), service, 5, [True])
        self.assertEqual((counts.actions.tolist(), counts.search_roots.tolist()), ([1], [1]))
        self.assertEqual((game.actions, finished[0]["truncated"]), ([1], False))
        service.arena.drop.assert_called_once_with([0])
