from contextlib import nullcontext
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

from tools.benchmark_mixed_ppo import anchor_tracking, distance, mixed_chunks, observed_combat_exits, value_on_slots

try:
    import torch
except ImportError:
    torch = None


class FrozenPPOBenchmark(unittest.TestCase):
    def test_paired_report_scores_both_checkpoints_on_identical_exits(self):
        root = Path(__file__).resolve().parents[1] / 'worklog'
        report = json.loads((root / 'paired-combat-holdout-20261121.json').read_bytes())
        descriptor = report['slot_records']
        raw = (root / descriptor['path']).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), descriptor['sha256'])
        for name, ranks in json.loads(gzip.decompress(raw)).items():
            result = report['experiments'][name]['result']
            self.assertEqual([r['rank'] for r in ranks], [0, 1])
            for batch, arm in result['arms'].items():
                fits = [r['fits'][batch] for r in ranks]
                self.assertEqual(sum(f['fit_rows'] for f in fits), int(batch) * arm['steps'])
                cells = [f['holdout_after']['anchor_tracking'] for f in fits]
                columns = cells[0]['columns']
                totals = np.sum([row for c in cells for row in c['by_slot'].values()], axis=0)
                n = totals[columns.index('n')]
                self.assertEqual(n, result['exit_counts']['actions'])
                spent = arm['tracking']
                for key, col in [('new_value_old_target', 'current_value_reference_anchor'),
                                 ('new_value_new_target', 'current_value_current_anchor')]:
                    self.assertAlmostEqual(spent[key], totals[columns.index(col)] / n)
            # The retrospective comparison scores the earlier policy as the alternative.
            historical = [r['holdout_previous']['anchor_tracking'] for r in ranks]
            totals = np.sum([row for c in historical for row in c['by_slot'].values()], axis=0)
            idx = historical[0]['columns'].index('reference_value_current_anchor')
            self.assertAlmostEqual(result['actual_previous_to_parent']['new_value_old_target'], totals[idx] / totals[0])

    def test_combat_tracking_uses_the_same_reached_exit_and_observed_rewards(self):
        phase = np.array([0, 0, 0, 3, 0, 0, 0, 0])[:, None, None]
        anchor = np.array([0, 0, 1, 0, 0, 0, 1, 0], dtype=bool)[:, None, None]
        starts = np.array([1, 0, 0, 0, 0, 1, 0, 0])[:, None]
        rewards = np.array([.1, 0, 0, .2, .4, .2, 0, 0])[:, None]
        values = np.array([0, 0, .3, 0, 0, 0, .5, 0])[:, None]
        targets = np.array([.4, .3, .6, .6, .4, .7, .9, 0])[:, None]
        buffer = SimpleNamespace(buffer_size=8, returns=targets, rewards=rewards, values=values,
            episode_starts=starts, observations={'phase': phase, 'combat_exit_anchor': anchor})
        order = np.array([7, 6, 2, 1, 3, 4, 5, 0])
        exits = observed_combat_exits(buffer, order, 0)
        np.testing.assert_equal(order[exits['reached']], [1, 5, 0])
        np.testing.assert_equal(order[exits['exit_rows']], [2, 6, 2])
        np.testing.assert_allclose(exits['strategic'], [.6, 1.1, .7])
        np.testing.assert_allclose(exits['realized'][exits['reached']], [.6, np.nan, .7], equal_nan=True)
        old = values[order, 0].copy()
        new = old.copy()
        new[exits['reached']] = targets[order[exits['reached']], 0]
        new[np.unique(exits['exit_rows'])] += .2
        result = anchor_tracking(new, old, targets[order, 0], exits, np.zeros(8, dtype=int))
        row = dict(zip(result['columns'], result['by_slot']['0']))
        self.assertEqual(result['unique_exits'], 2)
        self.assertEqual(row['n'], 3)
        self.assertAlmostEqual(row['current_value_reference_anchor'], 0.)
        self.assertAlmostEqual(row['current_value_current_anchor'], 3*.2**2)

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
