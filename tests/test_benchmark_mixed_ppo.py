from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from tools.benchmark_mixed_ppo import distance, mixed_chunks, value_on_slots

try:
    import torch
except ImportError:
    torch = None


class FrozenPPOBenchmark(unittest.TestCase):
    def test_report_weights_phases_by_actions_and_pairs_the_same_slots(self):
        path = Path(__file__).resolve().parents[1] / 'worklog' / 'mixed-ppo-2048-20261120.json'
        spec = json.loads(path.read_bytes())
        measured = spec['holdout_result']
        groups = measured['phases']
        overall = groups['all']
        phases = [groups[name] for name in ('combat', 'anchor', 'upper')]
        slots = measured['slot_values']
        for rank in slots:
            self.assertEqual(len({slot for slot, _, _ in rank}), spec['heldout']['slots_per_rank'])
        self.assertEqual(sum(p['actions'] for p in phases), overall['actions'])
        self.assertEqual(overall['actions'], sum(map(len, slots)) * spec['steps_per_environment'])
        for col, key in ((1, 'before'), (2, 'after')):
            self.assertAlmostEqual(np.average([p[key] for p in phases], weights=[p['actions'] for p in phases]), overall[key])
            self.assertAlmostEqual(np.mean([row[col] for rank in slots for row in rank]), overall[key])

    def test_mixed_chunk_keeps_all_rows_and_the_frozen_advantage_scale(self):
        model = SimpleNamespace(normalize_advantage=True, ppo_advantage_normalization='rollout')
        batch = SimpleNamespace(advantages=np.array([9., -3., 2.]))
        ppo = SimpleNamespace(model_normalized_advantages=lambda _, values: (values - 1) / 2)
        with patch.dict(sys.modules, {'rl.algorithms.ppo': ppo}):
            (actual, advantages, weight, _), = mixed_chunks(model, batch, {})
            self.assertIs(actual, batch)
            self.assertEqual(weight, 1)
            np.testing.assert_array_equal(advantages, [4, -2, .5])
            model.ppo_advantage_normalization = 'group256'
            with self.assertRaises(ValueError):
                list(mixed_chunks(model, batch, {}))

    @unittest.skipIf(torch is None, 'requires torch')
    def test_same_holdout_rows_score_stored_and_recomputed_values_by_slot(self):
        target = np.array([[2., 7.], [4., 8.], [5., 9.]])
        pred = np.array([[2., 7.], [5., 8.], [8., 9.]])
        obs = {'phase': np.zeros((3, 2, 1), int), 'combat_exit_anchor': np.zeros((3, 2, 1), bool)}
        obs['phase'][1,0,0] = 4
        obs['combat_exit_anchor'][2,0,0] = True
        def batch(idx):
            return SimpleNamespace(observations={'v': torch.as_tensor(pred[idx % 3, idx // 3])})
        buf = SimpleNamespace(buffer_size=3, observations=obs, returns=target, values=target+1, _get_samples=batch)
        core = SimpleNamespace(eager_actor_critic=lambda data: (None, data['v']))
        model = SimpleNamespace(rollout_buffer=buf, policy=SimpleNamespace(core=core), autocast_context=nullcontext)
        vocab = SimpleNamespace(PHASE_VOCAB_INDEX={'combat': 0})
        with patch.dict(sys.modules, {'env.core': SimpleNamespace(vocab=vocab)}):
            result = value_on_slots(model, np.array([0,1,2]))
        self.assertEqual(result['all']['stored_sse'], 3)
        self.assertEqual(result['all']['sse'], 10)
        self.assertEqual(result['combat']['sse'], 0)
        self.assertEqual(result['upper']['sse'], 1)
        self.assertEqual(result['anchor']['sse'], 9)
        self.assertEqual(result['slot_mse'], {'0': 10/3})
        diff = distance(torch.tensor([0., 2.]), torch.tensor([0., 3.]))
        self.assertEqual((diff['cosine'], diff['relative_l2']), (1, .5))
