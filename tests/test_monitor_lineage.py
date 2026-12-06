import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
import zipfile

from tools.keep_outcomes import checkpoint
from tools.monitor_lineage import (ORIGINAL_EPISODE_PREFIX_READER, add_original_card_limits, add_original_directions,
    add_original_episode_returns, add_original_rank_times, completed_rows, initialise, native_row,
    chart_snapshot, original_continuation, original_metric_row, original_saved_round, read_controls, rolling_win_windows)


def report(number, *, games=12, wins=4):
    return dict(round=number, global_step=100 + 16*(number-1), rows=16, adam_steps=2, episodes=games+1,
                losses=[.25,.5], search_rows=9, search_leaves=35, simulator_transitions=110, round_seconds=10,
                collection_seconds=7, update_seconds=2, save_seconds=1, natural_games=games,
                natural_wins=wins, truncated_games=1)


class MonitorLineage(unittest.TestCase):
    def test_activity_comes_from_scheduler_or_all_training_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'peer.json'
            ref = dict(run_id='peer', state_file=str(path), monitor_kind='v2', format='stage2_pure_ppo',
                       branch_round=0, branch_step=0)
            state = dict(rows=[], ranks=[], live_comparisons=[ref])
            peer = dict(run_id='peer', monitor_kind='v2', label='peer', iteration_steps=16, rollout_mode='fixed_steps',
                        updated_at=20, rows=[], ascension=20, training_curve_scopes={}, poll_error=None)
            def read(flags):
                path.write_text(json.dumps(dict(peer, ranks=[dict(alive=flag) for flag in flags])))
                return chart_snapshot(state, Path(__file__), {})['comparisons'][0]['training_activity']
            for flags, expected in (([True, True], 'running'), ([False, False], 'stopped'),
                                    ([True, False], 'unknown'), ([], 'unknown')):
                self.assertEqual(read(flags), dict(state=expected, source='ranks', checked_at=20))
            peer['poll_error'] = 'offline'
            self.assertEqual(read([True, True])['state'], 'unknown')
            ref['format'] = 'kaifeng_stage2'
            peer['training_activity'] = dict(state='running', source='slurm', checked_at=40, job_id='42')
            self.assertEqual(read([None, None]), peer['training_activity'])
            ref['archived'] = True
            self.assertEqual(read([True, True]), dict(state='stopped', source='archive'))

    def test_launch_chronology_uses_launch_records_and_explicit_dates(self):
        older = dict(run_id='stage2_ddp2_v2aligned_pure_ppo_gmac', rows=[], updated_at='2027-01-01')
        unknown = dict(run_id='archive-20261231', rows=[])
        explicit = dict(run_id='a20heart-v2-r1', training_start_bjt='2026-12-01T01', rows=[])
        state = dict(run_id='stage2_ddp2_v2aligned_pure_ppo_gmac128', rows=[], ranks=[],
                     comparisons=[older, unknown, explicit])
        data = chart_snapshot(state, Path(__file__), {})
        self.assertEqual((data['training_short_name'], data['training_start_bjt']), ('开封 128', '2026-12-06T02:30'))
        historical, undated, precise = data['comparisons']
        self.assertLess(historical['training_start_bjt'], data['training_start_bjt'])
        self.assertNotIn('training_start_bjt', undated)
        self.assertEqual(precise['training_start_bjt'], explicit['training_start_bjt'])

    def test_learning_rate_screen_reuses_the_small_batch_fork(self):
        root = Path(__file__).resolve().parents[1] / 'worklog'
        initial = json.loads((root / 'paired512-501.json').read_bytes())
        trial = json.loads((root / 'paired512-lr-20261120.json').read_bytes())
        for field in ('parent_step', 'parent_policy_member_sha256', 'parent_adam', 'source_rank_manifests',
                      'epochs', 'iteration_steps', 'physical_batch_per_rank', 'search_budget', 'sampling_runtime'):
            self.assertEqual(trial[field], initial[field])
        self.assertEqual(sorted(arm['learning_rate'] for arm in trial['arms'].values()), [2.5e-6, 6.25e-6])
        for name, arm in trial['arms'].items():
            self.assertEqual((arm['global_batch'], arm['optimizer_steps_per_round']), (2048, 192))
            state = dict(rows=[])
            initialise(state, dict(format='original_ppo', run_id=name, iteration_steps=393216,
                                   ports=[1,2], sts2_lineage=root / 'paired512-lr-20261120.json'))
            self.assertEqual((state['rows'][-1]['rollout_round'], state['history_step']), (501, 394002432))

    def test_outcome_observer_reads_round_from_manifest_when_rank_count_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            dest = folder / 'observed-episodes'
            dest.mkdir()
            info = base64.b64encode(pickle.dumps([{'l': 45, 'r': 1.402}])).decode()
            for number, step in ((501, 394002432), (502, 394395648)):
                generation = folder / f'step-{step:012d}'
                generation.mkdir()
                (generation / 'manifest.json').write_text(json.dumps(dict(rollout_round=number, rank=1, global_step=step)))
                data = dict(ppo_rollouts_completed=number, pure_rl_game_totals={'natural': number},
                            ep_info_buffer={':serialized:': info}, deck_search_last_stats={'chains': 3},
                            _independent_rollout_diagnostic={'real_rows': 8, 'simulator_transitions': 9,
                                                             'selection_prefix_decisions': 1},
                            _small_playout_stats={tier+'/'+key: 1 for tier in ('common', 'elite', 'boss')
                                                  for key in ('decisions', 'simulations', 'tree_transitions', 'playout_transitions')})
                with zipfile.ZipFile(generation / 'model.zip', 'w') as archive:
                    archive.writestr('data', json.dumps(data))
                _, observed = checkpoint(generation, dest, include_work=number != 501)
                self.assertEqual(observed, number)
                record = json.loads((dest / f'round-{number}-checkpoint.json').read_bytes())
                self.assertEqual((record['step'], record['rank'], record['lengths']), (step, 1, [45]))
                self.assertEqual(record['rewards'], [1.402])
            self.assertFalse((dest / 'round-501-work.json').exists())
            work = json.loads((dest / 'round-502-work.json').read_bytes())
            self.assertEqual((work['real_actions'], work['game_transitions'], work['search']['chains']), (8, 9, 3))

    def test_direction_observer_can_arrive_before_the_matching_training_row(self):
        workers = {}
        exec(compile(ORIGINAL_EPISODE_PREFIX_READER, '<worker>', 'exec'), workers)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'directions-7.json'
            states = [dict(round=n, step=n*8) for n in (5, 6, 7)]
            sample = dict(run_id='pair', through=7, states=states, groups={'all': dict(cosine=-.2, second_l2=.03)})
            path.write_text(json.dumps(sample))
            read = workers['read_original_directions']
            items, seen = read(tmp, 'pair', [])
            self.assertEqual(read(tmp, 'pair', seen), ([], [7]))
            state = dict(rows=[])
            add_original_directions(state, [dict(original_directions=items)])
            row = dict(global_timesteps=56, training_source='wrong', rollout_round=7)
            state['rows'].append(row)
            with self.assertRaisesRegex(ValueError, 'provenance'):
                add_original_directions(state, [])
            row['training_source'] = 'pair'
            add_original_directions(state, [])
            self.assertEqual(row['ppo/update_cosine/all'], -.2)
            with self.assertRaisesRegex(ValueError, 'different run'):
                read(tmp, 'wrong', [])

    def test_paired_forks_keep_historical_actions_and_measure_both_ranks(self):
        path = Path(__file__).resolve().parents[1] / 'worklog/paired512-501.json'
        plan = json.loads(path.read_bytes())
        for name, arm in plan['arms'].items():
            with self.subTest(name=name):
                size = plan['iteration_steps']
                batch = plan['world_size'] * plan['physical_batch_per_rank'] * arm['gradient_accumulation']
                self.assertEqual((batch, size // batch), (arm['global_batch'], arm['optimizer_steps_per_round']))
                config = dict(format='original_ppo', run_id=name, iteration_steps=size, sts2_lineage=path, ports=[1, 2])
                s = dict(rows=[])
                initialise(s, config)
                start = s['rows'][-1]['global_timesteps']
                self.assertEqual((len(s['rows']), start), (501, 394002432))
                self.assertEqual(s['rows'][-1]['small_playout/turn_card_limit_decisions_global'], 0)
                records = [dict(rollout_round=502, global_timesteps=start + size,
                                **{'game/episodes_window': 400, 'game/win_rate': .42})]
                s['rows'].extend(original_continuation(s, records, config))
                row = s['rows'][-1]
                self.assertEqual((original_saved_round(s, 0, size), original_saved_round(s, start + size, size)),
                                 (501, 502))
                self.assertEqual((row['training_wins'], row['training_games']), (168, 400))
                for rank, seconds in enumerate((3, 5)):
                    timing = dict(global_timesteps=start + size, rollout_sec=seconds,
                                  update_sec=seconds, checkpoint_sec=seconds, iteration_wall_sec=seconds * 3)
                    add_original_rank_times(s, [dict(rank=rank, original_times=[timing])])
                    add_original_card_limits(s, [dict(rank=rank, original_card_limits=[dict(step=start+size,count=rank+1)])])
                self.assertEqual(row['monitor/slowest/iteration_wall_sec'], 15)
                self.assertEqual(row['monitor/second_slowest/rollout_sec'], 3)
                self.assertEqual(row['small_playout/turn_card_limit_decisions_global'], 3)
                with self.assertRaisesRegex(ValueError, 'different step axis'):
                    original_continuation(s, [dict(records[0], rollout_round=503, global_timesteps=503 * size)], config)

    def test_live_comparison_projects_only_its_own_tail_and_refreshes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'peer.json'
            page = Path(tmp) / 'page.html'
            page.write_text("'upper/reward_gold_pickup_rate'")
            peer = dict(run_id='other', label='peer', iteration_steps=16, rollout_mode='fixed_steps',
                        updated_at=10, rows=[dict(rollout_round=1, training_source='parent')])
            target = dict(run_id='other', state_file=str(path), branch_round=1, branch_step=32)
            state = dict(rows=[], ranks=[], live_comparisons=[target])
            cache = {}
            self.assertFalse(chart_snapshot(state, page, cache)['comparisons'])
            for n in (2, 3):
                peer['rows'].append(dict(rollout_round=n, training_source='other', **{'upper/reward_gold_pickup_rate': .75}))
                path.write_text(json.dumps(peer))
                os.utime(path, (n, n))
                curve, = chart_snapshot(state, page, cache)['comparisons']
                self.assertEqual([r['rollout_round'] for r in curve['rows']], list(range(2, n + 1)))
                self.assertEqual(curve['rows'][-1]['upper/reward_gold_pickup_rate'], .75)
                self.assertTrue(curve['default_visible'])

    def test_archived_token_curves_retain_all_raw_metrics_and_real_denominators(self):
        row = {'rollout_round': 1, 'token/game_actions': 393216, 'token/update_l2': .12,
               'game/episode_return_sum': 3.4, 'anchor/hp_count': 90,
               'upper/reward_gold_taken': 11, 'upper/reward_gold_resolved': 14}
        legacy = {'rollout_round': 1, 'unplotted_payload': [10, 20]}
        state = dict(rows=[], ranks=[], comparisons=[
            dict(run_id='previous', rows=[row], default_visible=True),
            dict(run_id='legacy', rows=[legacy])])
        with tempfile.TemporaryDirectory() as tmp:
            page = Path(tmp) / 'training.html'
            page.write_text("const metrics=['rollout_round'];")
            cache = {}
            for _ in range(2):
                previous, other = chart_snapshot(state, page, cache)['comparisons']
                self.assertEqual(previous['rows'], [row])
                self.assertTrue(previous['default_visible'])
                self.assertEqual(other['rows'], [{'rollout_round': 1}])

    def test_scaled_update_batches_use_the_original_501_fork(self):
        worklog = Path(__file__).resolve().parents[1] / 'worklog'
        baseline = json.loads((worklog / 'continuous-half-rate-501.json').read_bytes())
        base_batch = baseline['ppo']['global_actions_per_round'] // baseline['adam_updates_per_round']
        base_lr = baseline['learning_rate_schedule'][0]['learning_rate']
        for filename, factor in (('continuous-batch4-501.json', 4), ('continuous-half-batch-501.json', 0.5)):
            with self.subTest(filename=filename):
                path = worklog / filename
                trial = json.loads(path.read_bytes())
                for field in ('history_sha256', 'parent_manifest_sha256', 'parent_model', 'parent_adam',
                              'environments_per_rank', 'rollout_steps', 'iteration_steps', 'search_budget'):
                    self.assertEqual(trial[field], baseline[field], field)
                ppo = trial['ppo']
                self.assertEqual(ppo['physical_batch'], baseline['ppo']['physical_batch'])
                self.assertEqual(ppo['epochs'], baseline['ppo']['epochs'])
                actual_batch = ppo['world_size'] * ppo['physical_batch'] * ppo['gradient_accumulation']
                self.assertEqual(actual_batch, factor * base_batch)
                self.assertEqual(actual_batch, ppo['global_samples_per_optimizer_step'])
                self.assertEqual(actual_batch * trial['adam_updates_per_round'], trial['iteration_steps'])
                self.assertAlmostEqual(trial['learning_rate'] / base_lr, factor ** 0.5, places=14)
                config = dict(format='original_ppo', run_id=trial['run_id'], iteration_steps=trial['iteration_steps'],
                              sts2_lineage=str(path))
                state = dict(rows=[])
                initialise(state, config)
                self.assertEqual([r['rollout_round'] for r in state['rows']], list(range(1, 502)))
                self.assertEqual(trial['first_new_round'], 502)

    def test_terminal_evidence_must_join_same_round_before_using_all_games(self):
        workers = {}
        exec(compile(ORIGINAL_EPISODE_PREFIX_READER, '<remote worker>', 'exec'), workers)
        read = workers['read_original_episode_prefixes']
        row = original_metric_row({'rollout_round': 2, 'global_timesteps': 40, 'completed_full_games_global': 32,
                                   'game/episodes_window': 8, 'game/win_rate': .5, 'game/floor_mean': 29,
                                   'game/act_1_won_mean': .5, 'game/act_2_won_mean': .5}, 'original', 20)
        self.assertNotIn('game/episode_return_mean', row)
        self.assertAlmostEqual(row['game/episode_return_window_mean'], .708)
        state = dict(rows=[dict(rollout_round=1, global_timesteps=20, completed_full_games_global=20), row])
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            def save(suffix, **values):
                (root / suffix).write_text(json.dumps(values))
            for rank in range(4):
                save('round-1-checkpoint.json', rank=rank, round=1, step=20,
                     totals=dict(natural=5, censored=0, start_step=0), lengths=[6,7])
                save('round-2-checkpoint.json', rank=rank, round=2, step=40,
                     totals=dict(natural=8, censored=0, start_step=0), lengths=[9,10])
                def prefix(floor, overlap):
                    save('round-2-prefix.json', rank=rank, round=2, lengths=[3,overlap],
                         floors=[floor,7], wins=[0,0])
                prefix(17,9)
                self.assertEqual(read(root,rank,[]), ([], []))
                prefix(35,99)
                self.assertEqual(read(root,rank,[]), ([], []))
                prefix(35,9)
                parts, seen = read(root,rank,[])
                self.assertEqual(parts[0]['start_natural'], 5)
                self.assertEqual(read(root,rank,seen), ([], [2]))
                add_original_episode_returns(state, [dict(rank=rank,original_episode_prefixes=parts)])
                if rank < 3:
                    self.assertNotIn('game/episode_return_mean', row)
        self.assertEqual(row['game/episode_return_games'], 12)
        self.assertAlmostEqual(row['game/episode_return_sum'], 8*.708 + 4*.37)
        self.assertAlmostEqual(row['game/episode_return_mean'], (8*.708 + 4*.37)/12)

    def test_native_episode_rewards_use_completed_games_across_ranks(self):
        items = [dict(rank=i, report=report(1,games=n,wins=0)) for i,n in enumerate((0,1,2,3))]
        for item, v in zip(items, (0., 1., .4, .1)):
            item['report']['natural_episode_return_sum'] = v
        row = native_row(items, 'main')
        self.assertEqual((row['game/episode_return_games'],row['game/episode_return_mean']), (6,.25))
        del items[0]['report']['natural_episode_return_sum']
        self.assertNotIn('game/episode_return_mean', native_row(items,'main'))
        empty = [dict(rank=i, report=dict(report(1,games=0,wins=0),natural_episode_return_sum=0.)) for i in range(4)]
        self.assertIsNone(native_row(empty, 'main')['game/episode_return_mean'])

    def test_checkpoint_reward_tail_can_be_shorter_than_win_window_and_cross_rounds(self):
        workers = {}
        exec(compile(ORIGINAL_EPISODE_PREFIX_READER, '<worker>', 'exec'), workers)
        read = workers['read_original_episode_prefixes']
        rows = [dict(rollout_round=n, global_timesteps=n*10, completed_full_games_global=count)
                for n, count in enumerate((0, 3, 4, 4), 1)]
        rows[1].update({'game/episode_return_window_games': 3, 'game/episode_return_window_sum': 1.8})
        state = dict(original_rank_count=1, rows=rows)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            for n, count, lengths, rewards in ((1,0,[],[]), (2,3,[7,8],[.3,1.4]),
                                                (3,4,[8,5],[1.4,.4]), (4,4,[8,5],[1.4,.4])):
                saved = dict(rank=0, round=n, step=n*10, lengths=lengths, rewards=rewards,
                             totals=dict(natural=count, censored=0, start_step=0))
                (dest / f'round-{n}-checkpoint.json').write_text(json.dumps(saved))
            trace = dict(rank=0, round=2, lengths=[3,7], floors=[5,50], wins=[0,0])
            (dest / 'round-2-prefix.json').write_text(json.dumps(trace))
            reports, seen = read(dest, 0, [])
            self.assertEqual(seen, [2,3,4])
            add_original_episode_returns(state, [dict(rank=0, original_episode_prefixes=reports)])
        self.assertAlmostEqual(rows[1]['game/episode_return_sum'], .01+.3+1.4)
        self.assertEqual(rows[1]['game/episode_return_games'], 3)
        self.assertEqual(rows[1]['game/round_completed_wins'], 1)
        self.assertEqual(rows[1]['game/round_win_rate'], 1/3)
        self.assertEqual(rows[2]['game/episode_return_mean'], .4)
        self.assertEqual(rows[2]['game/round_win_rate'], 0)
        self.assertEqual(rows[3]['game/episode_return_games'], 0)
        self.assertIsNone(rows[3]['game/episode_return_mean'])
        self.assertIsNone(rows[3]['game/round_win_rate'])

    def test_rolling_trend_keeps_windows_on_their_own_fork(self):
        def point(n, source, wins):
            return dict(rollout_round=n,training_win_scope='legacy_last_400',training_source=source,
                        training_games=400,training_wins=wins)
        rows = [point(501,'old',10),point(502,'new',120),point(503,'new',160)]
        self.assertEqual(rolling_win_windows(rows), [dict(first=502,last=503,rate=.35)])
        rows += [point(504,'new',80),point(505,'new',160)]
        self.assertEqual(rolling_win_windows(rows,2), [dict(first=502,last=503,rate=.35),
                                                      dict(first=504,last=505,rate=.3)])
        self.assertEqual(rolling_win_windows(rows+[point(507,'new',200)]), [])

    def test_complete_game_trend_counts_all_games_and_keeps_rolling_history_separate(self):
        from tools.monitor_lineage import cohort_win_windows

        def point(n, won, played):
            return dict(rollout_round=n, training_source='games', training_win_scope='legacy_last_400',
                        training_wins=180, training_games=400, games_per_rollout_global=played,
                        **{'episode_rollout/wins_global': won, 'episode_rollout/completed_games_global': played})

        history = dict(rollout_round=501, training_source='old', training_win_scope='legacy_last_400',
                       training_wins=160, training_games=400)
        rows = [history, point(502, 197, 512), point(503, 120, 256)]
        state = dict(rows=rows, ranks=[], original_mainline=True, rollout_mode='complete_games')
        snapshot = chart_snapshot(state, Path(__file__), {})
        self.assertEqual(snapshot['training_win_window_scope'], 'complete_cohort')
        self.assertEqual(snapshot['training_win_windows'], [dict(first=502, last=503, wins=317, games=768, rate=317/768)])
        self.assertEqual(snapshot['rows'][0], history)
        self.assertEqual(cohort_win_windows(rows + [point(505, 100, 512)]), [])
        self.assertEqual(cohort_win_windows(rows + [dict(point(504, 11, 512), games_per_rollout_global=513)]), [])
        state['rollout_mode'] = 'fixed_steps'
        snapshot = chart_snapshot(state, Path(__file__), {})
        self.assertEqual(snapshot['training_win_window_scope'], 'legacy_last_400')
        self.assertEqual(snapshot['training_win_windows'][0]['rate'], .45)

    def test_fork_reward_denominator_uses_the_ranks_restored_from_parent(self):
        row = {'rollout_round': 502, 'global_timesteps': 30, 'completed_full_games_global': 107,
               'game/episode_return_window_games': 4, 'game/episode_return_window_sum': 2}
        prior = dict(rollout_round=501, global_timesteps=20, completed_full_games_global=200)
        state = dict(rows=[prior, row], history_through=501, original_rank_count=2)
        reports = [
            dict(rank=i, original_episode_prefixes=[dict(step=30, round=502, start_natural=50,
                 games=3+i, window=2, before_units=250)])
            for i in range(2)
        ]
        add_original_episode_returns(state, reports)
        self.assertEqual(row['game/episode_return_games'], 7)
        self.assertAlmostEqual(row['game/episode_return_mean'], 3/7)
        self.assertEqual(prior['completed_full_games_global'], 200)

    def test_card_limit_uses_four_complete_checkpoint_counts(self):
        state = dict(rows=[dict(global_timesteps=123)])
        def machine(rank, count):
            return dict(rank=rank, original_card_limits=[dict(step=123, count=count)])
        field = 'small_playout/turn_card_limit_decisions_global'
        add_original_card_limits(state, [machine(0,0),machine(1,2),machine(1,2)])
        self.assertNotIn(field, state['rows'][0])
        add_original_card_limits(state, [machine(2,0),machine(3,3)])
        self.assertEqual(state['rows'][0][field], 5)

    def test_four_rank_stage_uses_the_second_slowest_independently_for_each_timer(self):
        def rank(i, collect, save):
            return dict(rank=i, original_times=[dict(global_timesteps=394788864, rollout_sec=collect,
                        update_sec=1, checkpoint_sec=save, iteration_wall_sec=collect+save+1)])
        row = dict(global_timesteps=394788864)
        state = dict(rows=[row])
        add_original_rank_times(state, [rank(0,5,15),rank(3,25,8)])
        self.assertNotIn('monitor/second_slowest/rollout_sec',row)
        add_original_rank_times(state, [rank(1,14,12),rank(2,40,2)])
        self.assertEqual(row['monitor/second_slowest/rollout_sec'],25)
        self.assertEqual(row['monitor/second_slowest/checkpoint_sec'],12)
        self.assertEqual(row['monitor/second_slowest/iteration_wall_sec'],34)

    def test_original_fork_keeps_measured_fields_and_400_game_window(self):
        state = dict(rows=[dict(rollout_round=501)], history_through=501, target_round=563)
        config = dict(run_id='original-full', iteration_steps=786432)
        raw = dict(rollout_round=502, global_timesteps=394788864)
        raw.update({'game/win_rate': .415, 'game/episodes_window': 400,
                    'game/floor_mean': 42.785, 'upper/reward_gold_pickup_rate': .7456,
                    'pure_rl/value_pre/upper/explained_variance': -.15})
        point, = original_continuation(state, [raw], config)
        self.assertEqual({k:point[k] for k in raw}, raw)
        self.assertEqual((point['training_wins'],point['training_games']),(166,400))
        with self.assertRaises(ValueError):
            original_continuation(state, [dict(raw, training_source='retired')], config)
        with self.assertRaises(ValueError):
            original_continuation(state, [dict(raw, rollout_round=504, global_timesteps=504*786432)], config)
        state.update(rows=[dict(rollout_round=563)], target_round=None)
        later, = original_continuation(state, [dict(raw, rollout_round=564, global_timesteps=564*786432,
            **{'game/episode_return_games': 1200, 'game/episode_return_sum': 720.})], config)
        self.assertEqual(later['game/episode_return_mean'], .6)
        self.assertEqual(later['training_games'], 400)

    def test_four_rank_work_and_weighted_wins_are_not_duplicated(self):
        data=[dict(rank=i,report=report(2,games=8+i,wins=i)) for i in range(4)]
        row=native_row(data,'kept')
        self.assertEqual((row['training_wins'],row['training_games'],row['training_win_rate']),(6,38,6/38))
        self.assertEqual((row['transitions_global'],row['optimizer_steps'],row['sts2/search_roots'],
                          row['sts2/search_leaves'],row['sts2/simulator_transitions']),(16,2,36,140,440))
        del data[0]['report']['simulator_transitions']
        self.assertNotIn('sts2/simulator_transitions',native_row(data,'kept'))
        data[0]['report']['natural_wins']=100
        with self.assertRaises(ValueError):native_row(data,'kept')

    def test_original_fork_reads_its_parent_curve_before_new_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def archive(name, number, **fields):
                row = dict(rollout_round=number, global_timesteps=number * 16,
                           **{'game/win_rate': .45, 'game/episodes_window': 400}, **fields)
                data = gzip.compress(json.dumps({'rows': [row]}).encode())
                (root / name).write_bytes(data)
                return dict(history=name, history_sha256=hashlib.sha256(data).hexdigest())
            parent = archive('parent.gz', 2, training_source='half', **{'upper/reward_gold_pickup_rate': .82})
            spec = dict(archive('base.gz', 1), legacy_history='original', history_through=2,
                        history_continuations=[dict(parent, run_id='half')], run_id='fork',
                        iteration_steps=16, scopes={}, target_round=None,
                        checkpoint_card_limits=[dict(round=2, source='half', by_rank=[0]*4)])
            path = root / 'spec.json'
            config = dict(format='original_ppo', run_id='fork', iteration_steps=16, sts2_lineage=str(path))
            state = dict(rows=[dict(rollout_round=3, global_timesteps=48, training_source='fork')])
            path.write_text(json.dumps(spec))
            initialise(state, config)
            self.assertEqual([r['training_source'] for r in state['rows']], ['original', 'half', 'fork'])
            self.assertEqual(state['rows'][1]['training_wins'], 180)
            self.assertEqual(state['rows'][1]['upper/reward_gold_pickup_rate'], .82)
            spec['history_continuations'][0]['run_id'] = 'retired'
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, 'different training branch'):
                initialise(dict(rows=[]), config)

    def test_out_of_order_and_replayed_reports_make_one_contiguous_curve(self):
        state={'rows':[dict(rollout_round=1,global_timesteps=100)]}
        def ranks(spec):
            return [dict(rank=i,mainline_reports=[dict(source='a' if n==2 else 'b',report=report(n)) for n in ns]) for i,ns in enumerate(spec)]
        self.assertEqual(completed_rows(state,ranks([[2,3],[2,3],[2,3],[3]])),[])
        new=completed_rows(state,ranks([[2],[],[],[2]]))
        self.assertEqual([r['rollout_round'] for r in new],[2,3]);state['rows']+=new
        self.assertEqual(completed_rows(state,ranks([[2,3],[3],[2],[3]])),[])

    def test_partial_logs_survive_restart_and_follow_only_matching_parents(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);first_hash='first';segments=[]
            def write_run(name,start,parent):
                ctl=root/('control-'+name);ctl.mkdir();out=root/name;out.mkdir();n=start+1
                seg=dict(run_id=name,from_round=start,to_round=n,from_step=100+16*(start-1),iteration_steps=16,parent_manifest=parent)
                (ctl/'plan.json').write_text(json.dumps(dict(run_id=name,from_round=start,rounds=1,start_step=seg['from_step'],parent=parent)))
                (ctl/'started.json').write_text(json.dumps(dict(pid=987654,output=str(out))))
                (ctl/'training.log').write_bytes((json.dumps(dict(event='start',source_sha256=parent))+'\n').encode())
                d=out/('round-'+str(n));d.mkdir();b=name.encode();(d/'manifest.json').write_bytes(b)
                segments.append(seg);return ctl,hashlib.sha256(b).hexdigest()
            ctl,sha=write_run('first',1,first_hash);log=ctl/'training.log';raw=json.dumps(report(2)).encode()
            with log.open('ab') as f:f.write(raw[:11])
            a=read_controls(root,segments,0,{});self.assertEqual(a['mainline_reports'],[])
            with log.open('ab') as f:f.write(raw[11:]+b'\n')
            ctl2,_=write_run('second',2,sha)
            with (ctl2/'training.log').open('ab') as f:f.write((json.dumps(report(3))+'\n').encode())
            b=read_controls(root,segments,0,a['cursor']);self.assertEqual([v['report']['round'] for v in b['mainline_reports']],[2,3])
            self.assertEqual(read_controls(root,segments,0,b['cursor'])['mainline_reports'],[])
            segments[1]['parent_manifest']='other'
            with self.assertRaises(ValueError):read_controls(root,segments,0,b['cursor'])

    def test_historical_hole_is_preserved_and_cache_restarts_at_the_tail(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);rows=[dict(rollout_round=1,global_timesteps=84,training_win_rate=None),dict(rollout_round=2,global_timesteps=100,training_win_rate=.3)]
            raw=gzip.compress(json.dumps(dict(rows=rows)).encode());(root/'rows.gz').write_bytes(raw)
            p=root/'lineage.json';p.write_text(json.dumps(dict(history='rows.gz',history_sha256=hashlib.sha256(raw).hexdigest(),history_through=2,legacy_history='old',scopes={})))
            state=dict(rows=[dict(rollout_round=3,global_timesteps=116)],comparisons=[dict(run_id='old',rows=[dict(global_timesteps=84,optimizer_steps=2)])])
            initialise(state,{'sts2_lineage':p});self.assertEqual([r['rollout_round'] for r in state['rows']],[1,2,3]);self.assertIsNone(state['rows'][0]['training_win_rate']);self.assertEqual(state['rows'][0]['optimizer_steps'],2)
            state['rows'].append(dict(rollout_round=5,global_timesteps=148))
            with self.assertRaises(ValueError):initialise(state,{'sts2_lineage':p})
