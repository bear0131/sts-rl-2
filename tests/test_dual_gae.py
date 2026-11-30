import unittest

import numpy as np

from sts2.game import vocab
from sts2.learning.returns import dual_gae
from sts2.learning.token_ppo import EXIT, normalize_advantages


class DualGAE(unittest.TestCase):
    def targets(self, screens, rewards, values, *, starts=None, tail=0., done=True):
        def column(data):
            return np.asarray(data)[:, None]

        phase = column(screens)
        starts = [True] + [False] * (len(values) - 1) if starts is None else starts
        adv, target = dual_gae(column(rewards), column(values), column(starts), np.where(phase < 0, EXIT, phase),
                               phase < 0, last_values=[tail], last_dones=[done], last_phases=[EXIT],
                               last_anchors=[False], lam=.5)
        np.testing.assert_allclose((target - adv)[:, 0], values)
        return target[:, 0]

    def test_fight_loot_and_map_have_two_credit_clocks(self):
        pick, route = (vocab.PHASE_VOCAB_INDEX[k] for k in ("combat_reward", "map"))
        targets = self.targets([pick, EXIT, EXIT, -1, pick, route, EXIT],
                               [0, 0, 2, .25, 4, 1, 8], [1, 2, 3, 91, 4, 10, .7])
        np.testing.assert_allclose(targets, [11, 7.125, 11.25, 9, 13.5, 9, 8])
        for steps in (1, 17):
            target = self.targets([pick] + [EXIT]*steps, [1] + [0]*(steps-1) + [2], [0]*(steps+1),
                                  tail=5, done=False)
            self.assertEqual(target[0], 8)

    def test_next_fight_bootstrap_and_natural_terminal(self):
        pick = vocab.PHASE_VOCAB_INDEX["combat_reward"]
        target = self.targets([EXIT, -1, pick, EXIT], [0, .5, 2, 100], [2, 80, 1, 4])
        self.assertEqual(target[0], 4.)
        target = self.targets([pick, EXIT, pick], [1, 3, 40], [0, 2, 100],
                              starts=[True, False, True], tail=400, done=True)
        np.testing.assert_allclose(target, [4, 3, 40])

    def test_rollout_applies_outer_lambda_one_only_to_outer_clock(self):
        from sts2.learning.token_ppo import TokenConfig
        from sts2.learning.token_rollout import TokenRollout

        pick, route = (vocab.PHASE_VOCAB_INDEX[k] for k in ("combat_reward", "map"))
        sample = dict(phase=np.array([pick]), combat_exit_anchor=np.array([False]), combat_legal=np.ones(2, bool))
        cfg = TokenConfig(slots=1, horizon=7, combat_return="dual-gae", room_lambda=.5, outer_lambda=1.)
        buf = TokenRollout(sample, cfg)
        buf.obs["phase"][:, 0, 0] = [pick, EXIT, EXIT, EXIT, pick, route, EXIT]
        buf.obs["combat_exit_anchor"][:] = False
        buf.obs["combat_exit_anchor"][3, 0, 0] = True
        buf.starts[:] = False
        buf.starts[0] = True
        buf.rewards[:, 0] = [0, 0, 2, .25, 4, 1, 8]
        buf.values[:, 0] = [1, 2, 3, 91, 4, 10, .7]
        tail = {k: v[None, :] for k, v in sample.items()}
        buf.finish(tail, np.ones(1, bool), np.zeros(1), False, room_lambda=cfg.room_lambda,
                   outer_lambda=cfg.outer_lambda, separate_advantages=True)
        np.testing.assert_allclose(buf.returns[:, 0], [15.25, 7.125, 11.25, 13.25, 13, 9, 8])

    def test_distributed_standardization_weights_observations_and_excludes_anchors(self):
        class Exchange:
            def scalars(self, local):
                peer = {"n0": 2, "sum0": 12, "sq0": 74, "n1": 0, "sum1": 0, "sq1": 0}
                return {k: (v + peer[k]) / 2 for k, v in local.items()}

        raw = [1, 10, 20, 1000]
        result = normalize_advantages(raw, [EXIT, 2, 2, -1], separate=True, exchange=Exchange())
        np.testing.assert_allclose(result, [(1 - np.mean([1,5,7])) / np.std([1,5,7]), -1, 1, 0], rtol=1e-6)
        np.testing.assert_array_equal(normalize_advantages([1, 90], [EXIT, -1], separate=True), [0, 0])
