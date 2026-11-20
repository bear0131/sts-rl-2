"""Retain original PPO terminal events and work counts for the 8773 monitor."""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import pickle
import time
import zipfile


def write_record(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, separators=(',', ':')) + '\n')
    os.replace(temp, path)


def checkpoint(path, dest, *, include_work=True):
    manifest = path / 'manifest.json'
    if not manifest.is_file():
        return 0, 0
    saved = json.loads(manifest.read_bytes())
    number = saved['rollout_round']
    assert int(path.name.split('-')[1]) == saved['global_step']
    record = dest / f'round-{number}-checkpoint.json'
    counts_file = dest / f'round-{number}-work.json'
    if (not record.exists() or 'rewards' not in json.loads(record.read_bytes())
            or (include_work and not counts_file.exists())):
        with zipfile.ZipFile(path / 'model.zip') as archive:
            model = json.loads(archive.read('data'))
        assert model['ppo_rollouts_completed'] == number
        info = pickle.loads(base64.b64decode(model['ep_info_buffer'][':serialized:']))
        write_record(record, dict(round=number, rank=saved['rank'], step=saved['global_step'],
            manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
            totals=model['pure_rl_game_totals'], lengths=[int(e['l']) for e in info],
            rewards=[float(e['r']) for e in info]))
        if not include_work:
            return manifest.stat().st_mtime_ns, number
        search = model['deck_search_last_stats']
        game = model['_independent_rollout_diagnostic']
        tiers = model['_small_playout_stats']
        work = {tier: {name: int(tiers[tier + '/' + name]) for name in
                    ('decisions','simulations','tree_transitions','playout_transitions')}
                for tier in ('common','elite','boss')}
        assert sum(row['simulations'] for row in work.values()) == search['chains']
        write_record(counts_file, dict(round=number, rank=saved['rank'], step=saved['global_step'],
            real_actions=int(game['real_rows']), game_transitions=int(game['simulator_transitions']),
            selection_prefixes=int(game['selection_prefix_decisions']), search=search, tiers=work))
    return manifest.stat().st_mtime_ns if manifest.is_file() else 0, number


def collect(run, rank, dest):
    dest.mkdir(exist_ok=True)
    plan = json.loads((dest.parent / 'train-plan.json').read_bytes())
    argv = plan['argv']
    assert Path(plan['run']) == run and rank == plan['rank']
    n_envs = int(argv[argv.index('--n-envs') + 1])
    base_round = 0
    for flag in ('--fork-state', '--resume-state'):
        if flag in argv:
            parent = Path(argv[argv.index(flag) + 1])
            _, base_round = checkpoint(parent, dest, include_work=False)
            assert base_round > 0
    sampler = run / 'full480'
    seeds_path = sampler / 'collection-game-seeds.json'
    live = sampler / 'collection-progress.json'
    previous = None
    while True:
        try:
            generations = [checkpoint(p, dest) for p in (run / 'recovery' / f'rank{rank}').glob('step-*') if p.is_dir()]
            modified = live.stat().st_mtime_ns
            started = seeds_path.stat().st_mtime_ns
            parents = [(0, base_round)] + [(t, n) for t, n in generations if 0 < t <= started]
            if parents and modified >= started and previous != (started, modified):
                number = max(parents)[1] + 1
                snapshot = json.loads(live.read_bytes())
                ids = json.loads(seeds_path.read_bytes())['actual_game_ids']
                if snapshot['actual_game_ids'] == ids and len(ids) == n_envs and seeds_path.stat().st_mtime_ns == started:
                    events = list(snapshot['terminals'].values())
                    # Insertion order is completion order in full_seeded.record_end.
                    partial = dict(round=number, rank=rank, sampler_start_ns=started,
                        progress_ns=modified, sampler_seconds=snapshot['full_wall'],
                        slots_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                        wins=[int(e['win']) for e in events], floors=[int(e['floor']) for e in events],
                        lengths=[int(e['actions']) for e in events])
                    write_record(dest / f'round-{number}-prefix.json', partial)
                    previous = started, modified
            if (run / f'rank{rank}.exit.json').is_file():
                return
        except (FileNotFoundError, json.JSONDecodeError, zipfile.BadZipFile):
            pass
        time.sleep(6)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['observe'])
    parser.add_argument('run', type=Path)
    parser.add_argument('rank', type=int)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    collect(args.run, args.rank, args.dest)
