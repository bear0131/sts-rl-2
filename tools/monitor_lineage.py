"""Shared data contract for the 8773 whole-game training curve."""
from __future__ import annotations

import gzip
import hashlib
import inspect
import json
from pathlib import Path
import re
import shlex
from statistics import mean
from collections import Counter
from math import isfinite


def merge_telemetry(reports):
    """Sum the four numerators and denominators before calculating any rate."""
    data = [r.get('telemetry') for r in reports]
    if not all(v and v.get('schema') == 1 for v in data):
        return {}
    counts = Counter()
    updates = Counter()
    for r, v in zip(reports, data, strict=True):
        if v['natural_games'] != r['natural_games'] or v['update']['rows'] * 4 != r['rows']:
            raise ValueError('telemetry and training report have different sample counts')
        counts.update(v['counts'])
        updates.update(v['update'])
    row = dict(counts)

    def ratio(key, numerator, denominator):
        if denominator:
            row[key] = numerator / denominator

    for kind in ('gold', 'potion', 'relic'):
        p = 'upper/reward_' + kind + '_'
        ratio(p + 'pickup_rate', counts[p + 'taken'], counts[p + 'resolved'])
        ratio(p + 'policy_probability', counts[p + 'policy_probability_sum'], counts[p + 'policy_decisions'])
    for name in ('rest', 'smith', 'recall', 'lift', 'toke', 'dig', 'skip'):
        p = 'upper/campfire_' + name + '_'
        ratio(p + 'choice_rate', counts[p + 'selected'], counts[p + 'available'])
        ratio(p + 'policy_probability', counts[p + 'probability_sum'], counts[p + 'available'])
    for name, num, den in (
        ('pure_rl/policy_loss','policy_sum','rows'), ('pure_rl/value_loss','value_sum','rows'),
        ('pure_rl/approx_kl','kl_sum','actor_rows'), ('pure_rl/clip_fraction','clip_count','actor_rows'),
        ('pure_rl/entropy_upper','upper_entropy_sum','upper_rows'),
        ('pure_rl/entropy_lower','lower_entropy_sum','lower_rows'),
        ('sts2/search_teacher_kl','teacher_kl_sum','teacher_rows'),
    ):
        ratio(name, updates[num], updates[den])
    for name, num, den in (
        ('action_override_rate','action_override_count_global','action_override_roots_global'),
        ('teacher_top1','teacher_top1_matches_global','teacher_top1_samples_global'),
    ):
        ratio('deck_search/' + name, counts['deck_search/' + num], counts['deck_search/' + den])
    for group in ('all', 'combat', 'upper'):
        raw = Counter()
        for v in data:
            raw.update(v['pre_update'][group])
        prefix = 'pure_rl/value_pre/' + group + '/'
        n = raw['count']
        if n:
            row[prefix + 'mse'] = raw['error_sq_sum'] / n
            target = raw['target_sq_sum'] - raw['target_sum'] ** 2 / n
            error = max(0., raw['error_sq_sum'] - raw['error_sum'] ** 2 / n)
            if target > 0:
                row[prefix + 'explained_variance'] = 1 - error / target
    games = sum(v['natural_games'] for v in data)
    for key, numerator in (('game/floor_mean','floor_sum'), ('sts2/reached_act2','act2'), ('sts2/reached_act3','act3')):
        ratio(key, sum(v[numerator] for v in data), games)
    row.update(data[0]['times'])
    return row


def native_row(records, source):
    """Aggregate one real PPO round across four rank reports."""
    if len(records) != 4 or any(r.get('rank') != i for i, r in enumerate(records)):
        raise ValueError('four ordered ranks are required')
    data = [r['report'] for r in records]
    first = data[0]
    if any(len({r[k] for r in data}) != 1 for k in ('global_step', 'round', 'rows', 'adam_steps')):
        raise ValueError('rank disagreement on round, step, rollout size or Adam updates')
    row = dict(global_timesteps=first['global_step'], rollout_round=first['round'],
               transitions_global=first['rows'], optimizer_steps=first['adam_steps'],
               iteration_wall_sec=first['round_seconds'], rollout_sec=first['collection_seconds'],
               checkpoint_sec=first['save_seconds'], training_source=source)
    for k in ('collection_seconds', 'update_seconds', 'save_seconds', 'round_seconds'):
        row['sts2/' + k] = sorted(r[k] for r in data)[-2]
    row['sts2/episodes'] = sum(r['episodes'] for r in data)
    row['sts2/search_roots'] = sum(r['search_rows'] for r in data)
    row['sts2/total_loss'] = mean(x for r in data for x in r['losses'])
    for key in ('search_leaves', 'simulator_transitions'):
        if all(key in r for r in data):
            row['sts2/' + key] = sum(r[key] for r in data)
    for key in ('learning_rate', 'upper_temperature'):
        if all(key in r for r in data):
            vals = {r[key] for r in data}
            if len(vals) != 1:
                raise ValueError('rank disagreement on ' + key)
            row['pure_rl/learning_rate' if key == 'learning_rate' else 'sts2/upper_temperature'] = vals.pop()
    for key in ('peak_torch_allocated_bytes', 'peak_torch_reserved_bytes'):
        if all(key in r for r in data):
            row['sts2/' + key.removesuffix('_bytes') + '_gib'] = max(r[key] for r in data) / (1 << 30)
    row.update(merge_telemetry(data))
    if all('natural_games' in r for r in data):
        if any(r['natural_games'] + r['truncated_games'] != r['episodes'] or not 0 <= r['natural_wins'] <= r['natural_games'] for r in data):
            raise ValueError('invalid natural game counts')
        games = sum(r['natural_games'] for r in data)
        wins = sum(r['natural_wins'] for r in data)
        row.update(training_win_rate=wins / games if games else None, training_wins=wins,
                   training_games=games, training_win_scope='round_natural_games')
        if all('natural_episode_return_sum' in r for r in data):
            total = sum(r['natural_episode_return_sum'] for r in data)
            if not isfinite(total) or (not games and total != 0):
                raise ValueError('invalid sum of completed game rewards')
            row.update({'game/episode_return_sum': total, 'game/episode_return_games': games,
                        'game/episode_return_mean': total / games if games else None,
                        'game/episode_return_source': 'episode_rewards'})
        row['sts2/truncated_games'] = sum(r['truncated_games'] for r in data)
    return row


def initialise(state, config):
    settings = json.loads(Path(config['sts2_lineage']).read_bytes())
    if 'arms' in settings:
        settings.update(settings['arms'][config['run_id']])
        settings['run_id'] = config['run_id']
    original = config.get('format') == 'original_ppo'
    prefix = []
    for archive in (settings, *settings.get('history_continuations', ())):
        blob = Path(config['sts2_lineage']).with_name(archive['history']).read_bytes()
        if hashlib.sha256(blob).hexdigest() != archive['history_sha256']:
            raise ValueError('main curve history checksum mismatch')
        rows = json.loads(gzip.decompress(blob))['rows']
        if original:
            source = settings['legacy_history'] if archive is settings else archive['run_id']
            if any(row.get('training_source', source) != source for row in rows):
                raise ValueError('historical report belongs to a different training branch')
            size = archive.get('history_iteration_steps', config['iteration_steps'])
            offset = prefix[-1]['global_timesteps'] - prefix[-1]['rollout_round'] * size if prefix else 0
            rows = [original_metric_row(row, source, size, offset) for row in rows]
        prefix.extend(rows)
    if [r['rollout_round'] for r in prefix] != list(range(1, settings['history_through'] + 1)):
        raise ValueError('incomplete main curve history')
    if original:
        if settings['run_id'] != config['run_id'] or settings['iteration_steps'] != config['iteration_steps']:
            raise ValueError('original training source differs from monitor configuration')
        if 'world_size' in settings and 'ports' in config and len(config['ports']) != settings['world_size']:
            raise ValueError('monitor rank count differs from training configuration')
        boundary = settings['history_through']
        fork_step = prefix[-1]['global_timesteps']
        if settings.get('parent_step', fork_step) != fork_step:
            raise ValueError('original checkpoint is on a different step axis')
        state.update(mainline=True, original_mainline=True, training_curve_scopes=settings['scopes'],
                     history_through=boundary, history_step=fork_step, target_round=settings['target_round'],
                     original_rank_count=len(config.get('ports', ())) or settings.get('world_size', 4))
        state['live_comparisons'] = config.get('live_comparisons', [])
        tail = [r for r in state['rows'] if r['rollout_round'] > boundary]
        state['rows'] = prefix
        state['rows'].extend(original_continuation(state, tail, config))
        for sample in settings.get('checkpoint_card_limits', []):
            number = sample['round']
            historical = 1 <= number <= boundary
            source = prefix[number - 1]['training_source'] if historical else config['run_id']
            values = sample['by_rank']
            count = settings.get('history_world_size', 4) if historical else state['original_rank_count']
            if sample['source'] != source or len(values) != count:
                raise ValueError('card limit checkpoint belongs to a different training run')
            if any(type(v) is not int or v < 0 for v in values):
                raise ValueError('invalid per-rank card limit count')
            if historical:
                prefix[number - 1]['small_playout/turn_card_limit_decisions_global'] = sum(values)
            else:
                step = fork_step + (number - boundary) * config['iteration_steps']
                state.setdefault('original_pending_card_limits', {})[str(step)] = {str(i): v for i, v in enumerate(values)}
        add_original_card_limits(state, [])
        return
    legacy = next((x for x in state.get('comparisons', []) if x['run_id'] == settings['legacy_history']), None)
    if legacy:
        old = {r['global_timesteps']: r for r in legacy['rows']}
        prefix = [dict(old.get(r['global_timesteps'], {}), **r) for r in prefix]
    tail = [r for r in state['rows'] if r['rollout_round'] > settings['history_through']]
    if [r['rollout_round'] for r in tail] != list(range(settings['history_through'] + 1, settings['history_through'] + len(tail) + 1)):
        raise ValueError('non-contiguous saved main curve')
    if tail and state.get('mainline_metrics_version') != 2:
        for machine in state.get('ranks', []):
            machine.pop('cursor', None)
        state['mainline_replay_from'] = settings['history_through'] + 1
    state.update(rows=prefix + tail, mainline=True, mainline_metrics_version=2, training_curve_scopes=settings['scopes'])
    checkpoint_file = settings.get('checkpoint_floors')
    if checkpoint_file:
        points = json.loads(Path(config['sts2_lineage']).with_name(checkpoint_file).read_bytes())
        for sample in points.values():
            n = sample['rollout_round']
            if n > len(state['rows']):
                continue
            row = state['rows'][n - 1]
            if (row['training_source'],row['global_timesteps']) != (sample['source'],sample['global_timesteps']):
                raise ValueError('checkpoint floor belongs to a different lineage')
            if not 0 < sample['games'] <= 512:
                raise ValueError('invalid checkpoint floor denominator')
            row.update({'sts2/slot_floor_mean':sample['floors'] / sample['games'],
                        'sts2/slot_win_rate':sample['wins'] / sample['games'],
                        'sts2/slot_games':sample['games'], 'training_floor_scope':'latest_natural_per_slot'})


def original_metric_row(row, source, iteration_steps, step_offset=0, *, expected_step=None):
    number = row['rollout_round']
    step = step_offset + number * iteration_steps if expected_step is None else expected_step
    if step != row['global_timesteps']:
        raise ValueError('original PPO report is on a different step axis')
    result = dict(row, training_source=source, training_win_scope='legacy_last_400',
                  training_win_rate=row.get('game/win_rate'))
    n, rate = row.get('game/episodes_window'), result['training_win_rate']
    if n and rate is not None:
        wins = round(n * rate)
        if abs(n * rate - wins) < 1e-6:
            result.update(training_games=int(n), training_wins=wins)
    completed = row.get('game/episode_return_games')
    total = row.get('game/episode_return_sum')
    if completed is not None and total is not None and 'game/episode_return_mean' not in result:
        if not isfinite(completed) or completed < 0 or completed != int(completed) or not isfinite(total):
            raise ValueError('invalid completed episode reward fields')
        result['game/episode_return_mean'] = total / completed if completed else None
        result['game/episode_return_source'] = 'episode_rewards'
    # A0 strategic reward is additive over the terminal floor, two act clears and victory.
    # These four historical means have the same episode denominator.
    keys = ('game/floor_mean', 'game/act_1_won_mean', 'game/act_2_won_mean', 'game/win_rate')
    if n and all(isinstance(row.get(k), (int, float)) for k in keys):
        counts = [row[k] * n for k in keys]
        if all(abs(x - round(x)) < 1e-5 for x in counts):
            floor, act1, act2, victories = map(round, counts)
            units = floor + 50 * act1 + 100 * act2 + 500 * victories
            result['game/episode_return_window_games'] = int(n)
            result['game/episode_return_window_sum'] = units / 500
            result['game/episode_return_window_mean'] = units / (500 * n)
    return result


def read_original_episode_prefixes(directory, rank, seen):
    """Join the terminal trace to the checkpoint's recent episodes on the training host."""
    import json
    from math import isfinite
    from pathlib import Path

    directory = Path(directory)
    seen = set(seen)
    result = []
    for path in sorted(directory.glob('round-*-checkpoint.json')):
        number = int(path.name.split('-')[1])
        if number in seen:
            continue
        prior = directory / f'round-{number - 1}-checkpoint.json'
        prefix = directory / f'round-{number}-prefix.json'
        if not prior.is_file():
            continue
        start, end = [json.loads(p.read_bytes()) for p in (prior, path)]
        if (start['rank'], end['rank']) != (rank, rank):
            raise ValueError('episode evidence belongs to a different rank')
        if (start['round'], end['round']) != (number-1, number):
            raise ValueError('episode evidence belongs to a different round')
        if any(start['totals'][k] != end['totals'][k] for k in ('start_step', 'censored')):
            continue
        games = end['totals']['natural'] - start['totals']['natural']
        if games < 0:
            raise ValueError('natural game counter moved backwards')
        window = min(games, len(end['lengths']))
        before = games - window
        record = dict(step=end['step'], round=number, start_natural=start['totals']['natural'],
                      games=games, window=window, before_units=0)
        tail_wins = None
        if 'rewards' in end:
            if len(end['rewards']) != len(end['lengths']) or not all(isfinite(v) for v in end['rewards']):
                raise ValueError('invalid checkpoint episode rewards')
            tail = end['rewards'][-window:] if window else []
            record['window_reward_sum'] = sum(tail)
            # A0 gives 1 for victory. All other strategic rewards combined are at most .402.
            if all(-1e-5 <= v <= .40201 or .99999 <= v <= 1.40201 for v in tail):
                tail_wins = [int(v > .5) for v in tail]
            if before == 0:
                if tail_wins is not None:
                    record['natural_wins'] = sum(tail_wins)
                result.append(record)
                seen.add(number)
                continue
        elif games < len(end['lengths']):
            continue
        if not prefix.is_file():
            continue
        trace = json.loads(prefix.read_bytes())
        if (trace['rank'], trace['round']) != (rank, number):
            raise ValueError('terminal trace belongs to a different rank or round')
        lengths, floors, wins = (trace[k] for k in ('lengths', 'floors', 'wins'))
        if not (len(lengths) == len(floors) == len(wins) and 0 <= before < len(lengths) <= games):
            continue
        if lengths[before:] != end['lengths'][:len(lengths)-before]:
            continue
        units = 0
        for floor, win in zip(floors[:before], wins[:before]):
            # The two inter-act treasure floors alone do not identify the act.
            if type(floor) is not int or not 0 <= floor <= 51 or floor in (17, 34) or win not in (0, 1):
                break
            units += floor + 50 * (floor > 17) + 100 * (floor > 34) + 500 * win
        else:
            record['before_units'] = units
            if tail_wins is not None and wins[before:] == tail_wins[:len(wins)-before]:
                record['natural_wins'] = sum(wins[:before]) + sum(tail_wins)
            elif len(wins) == games and all(w in (0, 1) for w in wins):
                record['natural_wins'] = sum(wins)
            result.append(record)
            seen.add(number)
    return result, sorted(seen)


def read_original_directions(directory, run_id, seen):
    """Read completed three-checkpoint measurements from the CPU observer on one rank."""
    import json
    from pathlib import Path
    from math import isfinite

    seen = set(seen)
    reports = []
    for path in sorted(Path(directory).glob('directions-*.json')):
        n = int(path.stem.split('-')[-1])
        if n in seen:
            continue
        data = json.loads(path.read_bytes())
        states = data['states']
        if (data['run_id'] != run_id or data['through'] != n
                or [r['round'] for r in states] != [n-2, n-1, n]):
            raise ValueError('update directions belong to a different run or interval')
        fields = {}
        for name, group in data['groups'].items():
            cosine = group['cosine']
            if cosine is not None and (not isfinite(cosine) or abs(cosine) > 1 + 1e-12):
                raise ValueError('invalid update direction cosine')
            fields['ppo/update_cosine/' + name] = cosine
        fields['ppo/update_l2'] = data['groups']['all']['second_l2']
        reports.append(dict(step=states[-1]['step'], round=n, run_id=run_id, fields=fields))
        seen.add(n)
    return reports, sorted(seen)


# Keep the worker code paired with the loaded provider during a live source update.
ORIGINAL_EPISODE_PREFIX_READER = (inspect.getsource(read_original_episode_prefixes)
                                  + '\n' + inspect.getsource(read_original_directions))


def add_original_directions(state, ranks):
    pending = state.setdefault('original_pending_directions', {})
    for rank in ranks:
        for record in rank.pop('original_directions', []):
            key = str(record['step'])
            if key in pending and pending[key] != record:
                raise ValueError('conflicting direction measurements for one checkpoint')
            pending[key] = record
    if pending:
        for row in state['rows']:
            key = str(row['global_timesteps'])
            record = pending.get(key)
            if record is not None:
                if (row['training_source'], row['rollout_round']) != (record['run_id'], record['round']):
                    raise ValueError('directions and training row have different provenance')
                row.update(record['fields'])
                del pending[key]


def add_original_episode_returns(state, ranks):
    waiting = state.setdefault('original_pending_returns', {})
    for machine in ranks:
        for part in machine.pop('original_episode_prefixes', []):
            waiting.setdefault(str(part['step']), {})[str(machine['rank'])] = part
    if not waiting:
        return
    rows = {str(r['global_timesteps']): r for r in state['rows']}
    by_round = {r['rollout_round']: r for r in state['rows']}
    for step, parts in list(waiting.items()):
        row = rows.get(step)
        if row is None or set(parts) != expected_original_ranks(state):
            continue
        games = sum(p['games'] for p in parts.values())
        n = row['rollout_round']
        if any(p['round'] != n for p in parts.values()):
            raise ValueError('reward evidence belongs to a different round')
        window_games = sum(p['window'] for p in parts.values())
        if all('window_reward_sum' in p for p in parts.values()):
            window_sum = sum(p['window_reward_sum'] for p in parts.values())
        elif window_games == row.get('game/episode_return_window_games') and 'game/episode_return_window_sum' in row:
            window_sum = row['game/episode_return_window_sum']
        else:
            # Older observer records contain lengths only and need a matching logger window.
            continue
        previous = by_round.get(n - 1, {})
        old_count, new_count = (item.get('completed_full_games_global') for item in (previous, row))
        if n - 1 == state.get('history_through') and all('start_natural' in p for p in parts.values()):
            # A fork can retain fewer ranks than the history drawn before it.
            old_count = sum(p['start_natural'] for p in parts.values())
        if old_count is not None and new_count is not None and games != new_count - old_count:
            raise ValueError('reward denominator differs from the complete-game counter')
        total = window_sum + sum(p['before_units'] for p in parts.values()) / 500
        if row.get('game/episode_return_source') == 'episode_rewards':
            if row['game/episode_return_games'] != games or abs(row['game/episode_return_sum'] - total) > 1e-5 * games:
                raise ValueError('logged episode rewards disagree with terminal trajectories')
        else:
            row.update({'game/episode_return_mean': total / games if games else None, 'game/episode_return_sum': total,
                        'game/episode_return_games': games, 'game/episode_return_source': 'terminal_trajectories'})
        if all('natural_wins' in p for p in parts.values()):
            wins = sum(p['natural_wins'] for p in parts.values())
            if not 0 <= wins <= games:
                raise ValueError('round wins exceed the natural episode count')
            row.update({'game/round_completed_wins': wins, 'game/round_completed_games': games,
                        'game/round_win_rate': wins / games if games else None})
        del waiting[step]


def original_continuation(state, rows, config):
    """Preserve every measured metric and attach only the fork loaded by this trainer."""
    last = state['rows'][-1]['rollout_round']
    result = []
    whole_games = config.get('rollout_mode') == 'complete_games'
    steps = {r['rollout_round']: r['global_timesteps'] for r in state['rows']} if whole_games else {}
    for row in rows:
        n = row['rollout_round']
        if row.get('training_source', config['run_id']) != config['run_id']:
            raise ValueError('report belongs to a different training branch')
        if n <= state['history_through'] or (state['target_round'] is not None and n > state['target_round']):
            raise ValueError('original training report outside the registered fork')
        size = config['iteration_steps']
        offset = state.get('history_step', state['history_through'] * size) - state['history_through'] * size
        expected = None
        if whole_games:
            actions = row['transitions_global']
            groups = row['ppo_game_update']['global_batch_sizes']
            if (n-1 not in steps or actions <= 0 or sum(groups) != actions or len(groups) != row['optimizer_steps']
                    or row['games_per_rollout_global'] != row['episode_rollout/completed_games_global']
                    or row['episode_rollout/censored_games_global'] or row['ppo_game_collection_rank']['rollout_tail_bootstraps']):
                raise ValueError('incomplete whole-game PPO collection or update')
            expected = steps[n-1] + actions
            if n in steps and steps[n] != expected:
                raise ValueError('replayed whole-game round changed step')
            steps[n] = expected
        item = original_metric_row(row, config['run_id'], size, offset, expected_step=expected)
        if n <= last:
            continue
        if n != last + 1:
            raise ValueError('gap in the original training reports')
        result.append(item)
        last = n
    if whole_games:
        state['original_complete_game_steps'] = {str(steps[n]): n for n in steps if n >= state['history_through']}
    return result


def expected_original_ranks(state):
    return {str(i) for i in range(state.get('original_rank_count', 4))}


def original_saved_round(state, step, iteration_steps):
    boundary = state['history_through']
    if state.get('rollout_mode') == 'complete_games':
        known = state.get('original_complete_game_steps', {})
        return max((n for s,n in known.items() if int(s) <= step), default=boundary)
    parent_step = state.get('history_step', boundary * iteration_steps)
    return boundary + max(0, step - parent_step) // iteration_steps


def add_original_rank_times(state, ranks):
    """Publish timers once every rank in the active run has reported."""
    waiting = state.setdefault('original_pending_times', {})
    for machine in ranks:
        for sample in machine.pop('original_times', []):
            key = str(sample['global_timesteps'])
            waiting.setdefault(key, {})[str(machine['rank'])] = sample
    if not waiting:
        return
    rows = {str(r['global_timesteps']): r for r in state['rows']}
    for key in list(waiting):
        timers = waiting[key]
        if set(timers) != expected_original_ranks(state) or key not in rows:
            continue
        for field in ('rollout_sec','update_sec','checkpoint_sec','iteration_wall_sec'):
            times = sorted(v[field] for v in timers.values())
            rows[key]['monitor/second_slowest/' + field] = times[max(0, len(times) - 2)]
            rows[key]['monitor/slowest/' + field] = times[-1]
        del waiting[key]


def add_original_card_limits(state, ranks):
    """Sum the card-limit counters once every rank has reported."""
    waiting = state.setdefault('original_pending_card_limits', {})
    for machine in ranks:
        for sample in machine.pop('original_card_limits', []):
            waiting.setdefault(str(sample['step']), {})[str(machine['rank'])] = sample['count']
    if not waiting:
        return
    rows = {str(row['global_timesteps']): row for row in state['rows']}
    for step, counts in list(waiting.items()):
        if set(counts) == expected_original_ranks(state) and step in rows:
            if any(type(v) is not int or v < 0 for v in counts.values()):
                raise ValueError('invalid per-rank card limit count')
            rows[step]['small_playout/turn_card_limit_decisions_global'] = sum(counts.values())
            del waiting[step]


def read_controls(root, segments, rank, cursor):
    """Read registered training controllers on one machine. Executed using the remote standard library."""
    import hashlib
    import json
    import os
    from pathlib import Path
    import time

    root = Path(root)
    previous = cursor.get('runs', {})
    positions, reports, current = {}, [], None
    predecessor = None
    for s in segments:
        name = s['run_id']
        if Path(name).name != name:
            raise ValueError('invalid controller name')
        ctl = root / ('control-' + name)
        started = ctl / 'started.json'
        if not started.is_file():
            break
        cfg = json.loads((ctl / 'plan.json').read_bytes())
        start = json.loads(started.read_bytes())
        expected = s.get('parent_manifest')
        if predecessor is not None:
            if not predecessor.is_file():
                raise ValueError('previous endpoint unavailable')
            actual = hashlib.sha256(predecessor.read_bytes()).hexdigest()
            if expected and expected != actual:
                raise ValueError('successor parent differs from previous endpoint')
            expected = actual
        if (name, s['from_round'], s.get('planned_to_round', s['to_round']), expected, s['from_step']) != (
                cfg['run_id'], cfg['from_round'], cfg['from_round'] + cfg['rounds'], cfg['parent'], cfg['start_step']):
            raise ValueError('training controller does not match the registered ancestry')
        log = ctl / 'training.log'
        prior = previous.get(name, {})
        with log.open('rb') as f:
            st = os.fstat(f.fileno())
            if st.st_ino != prior.get('inode') or prior.get('offset', 0) > st.st_size:
                prior = {}
            offset = prior.get('offset', 0)
            f.seek(offset)
            raw = f.read(8 << 20)
        end = raw.rfind(b'\n') + 1
        saved = prior.get('saved_round', s['from_round'])
        progress = prior.get('progress')
        for line in raw[:end].splitlines():
            if not line.startswith(b'{'):
                continue
            row = json.loads(line)
            if row.get('event') == 'start' and row['source_sha256'] != expected:
                raise ValueError('trainer loaded a different source')
            if row.get('event') == 'sampling':
                progress = dict(vector_steps=row['rows'], target_steps=row['target'])
            if 'round_seconds' in row:
                if not s['from_round'] < row['round'] <= s['to_round'] or row['global_step'] != s['from_step'] + (row['round'] - s['from_round']) * row['rows']:
                    raise ValueError('round outside declared run')
                if 'rate' in cfg:
                    row.setdefault('learning_rate', cfg['rate'])
                if 'temperature' in cfg:
                    row.setdefault('upper_temperature', cfg['temperature'])
                reports.append(dict(source=name, report=row))
                saved = row['round']
                progress = None
        positions[name] = dict(inode=st.st_ino, offset=offset + end, saved_round=saved, progress=progress)
        exit_path = ctl / 'exit.json'
        code = json.loads(exit_path.read_bytes())['code'] if exit_path.is_file() else None
        pid = start['pid']
        try:
            args = Path('/proc', str(pid), 'cmdline').read_bytes().split(b'\0')
        except (FileNotFoundError, ProcessLookupError):
            args = []
        alive = code is None and name.encode() in args and b'sts2.train' in args
        current = dict(rank=rank, pid=pid, alive=alive, saved_round=saved,
                       step=s['from_step'] + (saved - s['from_round']) * s['iteration_steps'],
                       progress=progress, exit_code=code, log_mtime=st.st_mtime, checked_at=time.time(),
                       errors=[f'trainer exited with {code}'] if code else [], training_run=name)
        predecessor = Path(start['output']) / ('round-' + str(s['to_round'])) / 'manifest.json'
    if current is None:
        raise ValueError('no registered training controller has started')
    return dict(current, cursor={'runs': positions}, mainline_reports=reports)


def rank_command(config, rank, cursor):
    spec = json.loads(Path(config['sts2_lineage']).read_bytes())
    end = spec['history_through']
    for segment in spec['segments']:
        if segment['from_round'] != end or segment['to_round'] <= end:
            raise ValueError('non-contiguous mainline registration')
        end = segment['to_round']
    call = f"read_controls({config['root']!r}, {spec['segments']!r}, {rank!r}, {cursor!r})"
    return f"{shlex.quote(config['monitor_python'])} - <<'PY_LINEAGE'\n{inspect.getsource(read_controls)}\nimport json\nprint(json.dumps({call}))\nPY_LINEAGE\n"


def completed_rows(state, ranks):
    pending = state.setdefault('mainline_pending', {})
    last = state['rows'][-1]
    for machine in ranks:
        for item in machine.pop('mainline_reports', []):
            n = item['report']['round']
            if n < state.get('mainline_replay_from', last['rollout_round'] + 1):
                continue
            group = pending.setdefault(str(n), {})
            key = str(machine['rank'])
            if key in group and group[key] != item:
                raise ValueError('conflicting replay of a recorded rank')
            group[key] = item
    result = []
    while True:
        n = state.get('mainline_replay_from', last['rollout_round'] + 1)
        group = pending.get(str(n), {})
        if set(group) != {'0', '1', '2', '3'}:
            break
        sources = {v['source'] for v in group.values()}
        if len(sources) != 1:
            raise ValueError('ranks belong to different training runs')
        row = native_row([dict(rank=i, report=group[str(i)]['report']) for i in range(4)], sources.pop())
        if n <= last['rollout_round']:
            old = state['rows'][n - 1]
            if any(old[k] != row[k] for k in ('rollout_round', 'global_timesteps', 'training_source')):
                raise ValueError('replayed metrics do not belong to the existing round')
            old.update(row)
            del pending[str(n)]
            if n == last['rollout_round']:
                del state['mainline_replay_from']
            else:
                state['mainline_replay_from'] = n + 1
            continue
        if row['global_timesteps'] - last['global_timesteps'] != row['transitions_global']:
            raise ValueError('non-contiguous training action count')
        result.append(row)
        del pending[str(n)]
        last = row
    return result


def win_windows(rows, width=12):
    """Use only adjacent rounds with the same per-round natural-game denominator."""
    streak = []
    for row in reversed(rows):
        if row.get('training_win_scope') != 'round_natural_games' or row.get('training_games') is None:
            break
        streak.append(row)
        if len(streak) == 3 * width:
            break
    windows = []
    for end in range(0, len(streak) - width + 1, width):
        group = streak[end:end + width]
        games = sum(r['training_games'] for r in group)
        wins = sum(r['training_wins'] for r in group)
        windows.append(dict(first=group[-1]['rollout_round'], last=group[0]['rollout_round'],
                            games=games, wins=wins, rate=wins / games if games else None))
    return windows[::-1]


def rolling_win_windows(rows, width=12):
    """Average the displayed last-400 rates within the active original training fork."""
    streak = []
    for row in reversed(rows):
        if (row.get('training_win_scope') != 'legacy_last_400' or row.get('training_games') != 400
                or row.get('training_wins') is None or row.get('training_source') != rows[-1].get('training_source')
                or (streak and row['rollout_round'] != streak[-1]['rollout_round'] - 1)):
            break
        streak.append(row)
        if len(streak) == 3 * width:
            break
    windows = []
    for start in range(0, len(streak), width):
        part = streak[start:start+width]
        if len(part) < width and (windows or len(part) < 2):
            break
        windows.append(dict(first=part[-1]['rollout_round'],last=part[0]['rollout_round'],
                            rate=sum(r['training_wins'] for r in part) / (400 * len(part))))
    return windows[::-1]


def cohort_win_windows(rows, width=12):
    """Aggregate all recorded natural outcomes, stopping at the last gap or fork."""
    recent = []
    for row in reversed(rows):
        games = row.get('episode_rollout/completed_games_global')
        wins = row.get('episode_rollout/wins_global')
        excluded = row.get('episode_rollout/censored_games_global', 0)
        if (not isinstance(games, int) or games <= 0 or not isinstance(wins, int) or not 0 <= wins <= games
                or not isinstance(excluded, int) or excluded < 0 or row.get('games_per_rollout_global') != games + excluded
                or row.get('training_source') != rows[-1].get('training_source')
                or (recent and row['rollout_round'] != recent[-1][0] - 1)):
            break
        recent.append((row['rollout_round'], wins, games))
        if len(recent) == 3 * width:
            break
    windows = []
    for start in range(0, len(recent), width):
        part = recent[start:start + width]
        if len(part) < width and (windows or len(part) < 2):
            break
        wins = sum(r[1] for r in part)
        games = sum(r[2] for r in part)
        windows.append(dict(first=part[-1][0], last=part[0][0], wins=wins, games=games, rate=wins/games))
    return windows[::-1]


# Local launch times in Asia/Shanghai, at the precision supported by the launch receipts.
# worklog/2026-12-01, 12-02, 12-05 (Beijing and job 44825), 12-06 (job 44995).
TRAINING_STARTS = {
    'a20heart-v2-r1': ('2026-12-01', '战士 R1'),
    'a20heart-v2-r2': ('2026-12-02', '战士 R2'),
    'stage2_ddp4_v2aligned_pure_ppo_24h': ('2026-12-05T14', '北京 PPO'),
    'stage2_ddp2_v2aligned_pure_ppo_gmac': ('2026-12-05T23', '开封 64'),
    'stage2_ddp2_v2aligned_pure_ppo_gmac128': ('2026-12-06T02:30', '开封 128'),
    'stage2_ddp4_v23_pure_ppo_24h': ('2026-12-06T14:51', '北京 v23'),
    'stage2_ddp4_v23_pure_ppo_24h_softplus': ('2026-12-06T15:43', '北京 Softplus'),
}


def chart_snapshot(state, page, history_cache):
    """Project the fields used by the plots. The full monitor API remains available."""
    fields = history_cache.get('fields')
    if fields is None:
        fields = set(re.findall(r'''['"]([a-zA-Z0-9_.]+(?:/[a-zA-Z0-9_.]+)*)['"]''', page.read_text(encoding='utf-8')))
        fields.update(('rollout_round','global_timesteps','transitions_global','iteration_wall_sec','rollout_sec','backward_sec',
                       'sync_sec','checkpoint_sec','optimizer_steps','completed_full_games_global','games_per_rollout_global',
                    'training_win_rate','training_win_scope','training_wins','training_games','training_source','ascension'))
        history_cache['fields'] = fields
    prefixes = ('upper/policy_loss_epoch_', 'upper/value_loss_epoch_', 'upper/kl_epoch_', 'upper/campfire_', 'episode_rollout/', 'v2/')
    def project(rows):
        # Token PPO archives already contain the chart-ready per-round metrics.
        # Keep the same raw values and denominators available after a run ends.
        selected = [r if 'token/game_actions' in r else
                    {k:v for k,v in r.items() if k in fields or k.startswith(prefixes)} for r in rows]
        if selected and selected[0].get('v2/stage2'):
            total = 0
            for number, row in enumerate(selected, 1):
                seconds = row.get('v2/stage2_col_s')
                if seconds and row.get('v2/sampling_rows') is not None:
                    row.setdefault('v2/stage2_collect_sps', row['v2/sampling_rows'] / seconds)
                if row.get('rollout_round') != number or not isinstance(row.get('training_games'), int):
                    total = None
                if total is not None:
                    total += row['training_games']
                    row.setdefault('v2/completed_total', total)
        return selected
    result = {k:v for k,v in state.items() if k not in ('rows', 'ranks', 'comparisons', 'live_comparisons', 'sts2_rank_rounds', 'mainline_pending', 'original_pending_times', 'original_pending_card_limits', 'original_pending_returns', 'original_pending_directions', 'search_budget_records')}
    result['rows'] = state['rows']
    if state.get('original_mainline') and state.get('rollout_mode') == 'complete_games':
        result['training_win_windows'] = cohort_win_windows(state['rows'])
        result['training_win_window_scope'] = 'complete_cohort'
    elif state.get('original_mainline'):
        result['training_win_windows'] = rolling_win_windows(state['rows'])
        result['training_win_window_scope'] = 'legacy_last_400'
    else:
        result['training_win_windows'] = win_windows(state['rows'])
        result['training_win_window_scope'] = 'round_natural_games'
    result['ranks'] = [{k:v for k,v in r.items() if k != 'cursor'} for r in state['ranks']]
    result['comparisons'] = []
    for history in state.get('comparisons', []):
        rows = history['rows'];entry = history_cache.get(history['run_id'])
        if entry is None or entry[0] is not rows:
            entry = rows, project(rows)
            history_cache[history['run_id']] = entry
        result['comparisons'].append(dict(history, rows=entry[1]))
    for ref in state.get('live_comparisons', []):
        path = Path(ref['state_file'])
        name = ref['run_id']
        entry = history_cache.get(('live', name))
        if not path.is_file():
            continue
        version = path.stat().st_mtime_ns
        if entry is None or entry[0] != version:
            other = json.loads(path.read_bytes())
            if other['run_id'] != name:
                raise ValueError('live comparison belongs to a different training run')
            rows = [r for r in other['rows'] if r['rollout_round'] > ref['branch_round']]
            if any(r['training_source'] != name for r in rows):
                raise ValueError('live comparison contains a different training branch')
            info = {key: other[key] for key in ('run_id', 'label', 'iteration_steps', 'rollout_mode', 'updated_at')}
            for key in ('training_start_bjt', 'training_short_name'):
                if key in ref or key in other:
                    info[key] = ref.get(key) or other.get(key)
            info.update(branch_round=ref['branch_round'], branch_step=ref['branch_step'],
                        default_visible=True, original_mainline=True, rows=project(rows))
            if ref.get('monitor_kind') == 'v2':
                info.update({k: other[k] for k in ('monitor_kind', 'ranks', 'ascension', 'poll_error', 'training_curve_scopes')})
                if ref.get('archived') or ref.get('format') == 'stage2_archive':
                    info['training_activity'] = dict(state='stopped', source='archive')
                elif 'training_activity' in other:
                    info['training_activity'] = other['training_activity']
                elif ref.get('format') == 'stage2_pure_ppo':
                    alive = [rank.get('alive') for rank in other['ranks']]
                    status = 'unknown'
                    if alive and not other['poll_error']:
                        if all(value is True for value in alive):
                            status = 'running'
                        elif all(value is False for value in alive):
                            status = 'stopped'
                    info['training_activity'] = dict(state=status, source='ranks', checked_at=other['updated_at'])
                if 'inventory_available' in other:
                    info['inventory_available'] = other['inventory_available']
                info.update(mainline=True, original_mainline=False, default_visible=False)
            entry = version, info
            history_cache[('live', name)] = entry
        result['comparisons'].append(entry[1])
    for run in [result, *result['comparisons']]:
        if run.get('run_id') in TRAINING_STARTS:
            start, name = TRAINING_STARTS[run['run_id']]
            run.setdefault('training_start_bjt', start)
            run.setdefault('training_short_name', name)
    return result
