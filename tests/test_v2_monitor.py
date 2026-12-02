import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tools.monitor_lineage import chart_snapshot
from tools.v2_monitor import act_counts, combine, read_rank, refresh, replay_from_checkpoint
from tools.v2_trajectories import RELIC_CATALOG_VERSION, canonical_relics, catalog, collect, fill_relic_images, handle


def receipt(rank, number=1):
    count = rank + 1
    behavior = {}
    for kind, action in [('gold', 'taken'), ('relic', 'taken'), ('potion', 'taken'),
                         ('card', 'skipped'), ('camp_fullhp', 'smith')]:
        behavior.update({kind + '_opp': count, kind + '_' + action: rank})
    return dict(run_id='heart', round=number, rank=rank, world=4, ascension=20,
                weight_sha256=str(number), wall_sec=2, global_steps_per_sec=128,
                episodes_local=dict(count=count, heart_wins=int(rank == 3), act3_clears=1,
                                    act4_entries=int(rank > 0), truncated=1, avg_floor=10 * rank,
                                    avg_reward=.1 * rank, avg_keys=rank),
                episodes_global=dict(count=10, heart_wins=1, act3_clears=4, act4_entries=3),
                train=dict(updates=8, update_sec=.3, sync_sec=.1, ev_all=.5),
                rollout=dict(rollout_sec=1.5, mcts_mid_evals=rank+2, mcts_exit_evals=1,
                             searched_roots=2, combat_multi_roots=3),
                probes={'probe_hp_plus10_mean': .01} if rank == 0 and number % 2 == 0 else {},
                behavior_local=behavior)


REF = dict(run_id='heart', ascension=20, iteration_steps=256, label='V2')
CONFIG = dict(ports=[1, 2, 3, 4], v2_comparison=REF)


class V2Monitor(unittest.TestCase):
    def test_relic_keys_use_game_display_names_and_preserve_exact_ids(self):
        names = {"NeowsBlessing": {"NAME": "Neow's Lament"}, "Bag of Marbles": {"NAME": "Bag of Marbles"},
                 "Molten Egg 2": {"NAME": "Molten Egg"}, "Boot": {"NAME": "The Boot"},
                 "Other": {"NAME": "Boot"}, "A": {"NAME": "T-win"}, "B": {"NAME": "Twin"}}
        expected = {"Neows Lament": "NeowsBlessing", "Bag Of Marbles": "Bag of Marbles",
                    "Molten Egg": "Molten Egg 2", "Boot": "Boot", "The Boot": "Boot", "TWIN": "TWIN"}
        self.assertEqual(canonical_relics(expected, names), expected)

    def test_catalog_repairs_cached_art_and_absent_old_relics_once(self):
        from unittest.mock import patch
        previous = {"cards": {"Bash": {"name": "打击"}}, "relics": {
            "Molten Egg": {"name": "Molten Egg", "image": "obsolete"}, "The Boot": {"image": None}}}
        fixed = {"Molten Egg": {"name": "熔火之蛋", "image": "egg"}, "The Boot": {"name": "靴子", "image": "boot"}}
        settings = {"game_jar": "game.jar", "directory": "."}
        with patch('tools.v2_trajectories.subprocess.run') as worker:
            worker.return_value.stdout = json.dumps(dict(cards={}, relics=fixed, relic_art_version=RELIC_CATALOG_VERSION))
            repaired = catalog(settings, [], previous)
            self.assertEqual(json.loads(worker.call_args.kwargs['input'])[2], [dict(deck=[], relics=sorted(fixed))])
            self.assertEqual(repaired["relics"], fixed)
            self.assertEqual(repaired["cards"], previous["cards"])
            self.assertIs(catalog(settings, [dict(deck=[], relics=["The Boot"])], repaired), repaired)
            worker.assert_called_once()

    def test_relic_art_falls_back_only_to_unique_canonical_filename(self):
        from io import BytesIO
        from zipfile import ZipFile
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('the local game artwork worker requires Pillow')
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            jar = tmp / 'game.jar'
            with ZipFile(jar, 'w') as archive:
                for name, color in [('largeRelics/burningBlood', 'red'), ('relics/burningBlood', 'blue'),
                                    ('largeRelics/PenNib', 'black'), ('largeRelics/pen_nib', 'white')]:
                    buf = BytesIO()
                    Image.new('RGBA', (32, 32), color).save(buf, 'PNG')
                    archive.writestr('images/' + name + '.png', buf.getvalue())
            relics = {key: {'image': None} for key in ['Burning Blood', 'Pen Nib', 'Unknown']}
            fill_relic_images(jar, tmp, relics)
            with Image.open(tmp / Path(relics['Burning Blood']['image']).name) as art:
                self.assertEqual(art.getpixel((0, 0)), (255, 0, 0, 255))
            self.assertIsNone(relics['Pen Nib']['image'])
            self.assertIsNone(relics['Unknown']['image'])

    def test_recover_early_act_counts_under_both_reward_schedules(self):
        # Ten games: six reached act 2, three reached act 3, and one reached act 4.
        for key, fourth in ((.02, 0), (.005, .045)):
            settings = dict(floor_reward=.002, act1_bonus=.1, act2_bonus=.2, act3_bonus=.3,
                            heart_bonus=1., key_bonus=key, act4_entry_bonus=fourth)
            reward = (.002*201 + .1*6 + .2*3 + .3 + key*18 + fourth + 1) / 10
            episode = dict(count=10, avg_act=2., avg_floor=20.1, act3_clears=1, act4_entries=1,
                           avg_keys=1.8, avg_reward=reward, heart_wins=1)
            self.assertEqual(act_counts(episode, settings), (6, 3))
            self.assertIsNone(act_counts(dict(episode, avg_reward=reward+.001), settings))
            self.assertEqual(act_counts(dict(episode, act1_clears=6, act2_clears=3), None), (6, 3))
        self.assertIsNone(act_counts(episode, None))

    def test_inventories_wait_for_matching_rank_and_weight(self):
        state = refresh(CONFIG, {}, lambda config, ref, rank, after: dict(
            rank=rank, inventory_rounds=[1], reports=[receipt(rank)]))
        game = dict(slot=0, terminal=False, seed='9876543210123456789', deck=[['Bash', 1]], relics=['Pen Nib'])
        def reader(cfg, rank, n):
            return dict(schema_version=1, rank=rank, round=n, run_id='heart', weight_sha256=str(n), ascension=20,
                        slots=1, rows=[game], captured_at=100 + rank)
        def artwork(settings, rows, previous):
            return dict(cards={'Bash': {'name': '痛击'}}, relics={'Pen Nib': {'name': '钢笔尖'}})
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(CONFIG, trajectories={})
            path = Path(tmp)/'inventories.json'
            state['ranks'][0]['inventory_rounds'] = []
            self.assertEqual(collect(cfg, state, path, {}, reader, artwork), {})
            self.assertFalse(path.exists())
            state['ranks'][0]['inventory_rounds'] = [1]
            with self.assertRaisesRegex(ValueError, 'training receipt'):
                collect(cfg, state, path, {}, lambda *a: dict(reader(*a), weight_sha256='wrong'), artwork)
            snap = collect(cfg, state, path, {}, reader, artwork)
            self.assertEqual([r['rank'] for r in snap['rows']], list(range(4)))
            self.assertEqual(snap['rows'][0]['deck'], game['deck'])
            self.assertEqual(snap['rows'][0]['relics'], game['relics'])
            self.assertEqual(json.loads(path.read_bytes()), snap)
            self.assertIs(collect(cfg, state, path, snap, reader, artwork), snap)

    def test_trajectory_route_uses_selected_training_and_retains_legacy_api(self):
        from io import BytesIO
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            page = tmp/'trajectories.html'
            page.write_text('<a href="/">返回</a>' + "fetch('/api/trajectories',{cache:'no-store'})", encoding='utf8')
            cfg = dict(run_id='old', v2_comparison=dict(REF, inventory_file=str(tmp/'new.json')))
            req = Mock(path='/trajectories', wfile=BytesIO())
            self.assertTrue(handle(req, cfg, page))
            self.assertIn(b'/api/trajectories?run=heart', req.wfile.getvalue())
            req = Mock(path='/trajectories?run=heart&coverage=complete&group=system&axis=relative&range=30&rank=2', wfile=BytesIO())
            self.assertTrue(handle(req, cfg, page))
            self.assertIn(b'href="/?run=heart&amp;group=system&amp;range=30&amp;axis=relative"', req.wfile.getvalue())
            self.assertIn(b'/api/trajectories?run=heart&coverage=complete', req.wfile.getvalue())
            req = Mock(path='/api/trajectories?run=heart', wfile=BytesIO())
            self.assertTrue(handle(req, cfg, page))
            waiting = json.loads(req.wfile.getvalue())
            self.assertEqual(waiting['run_id'], 'heart')
            self.assertFalse(waiting['rows'])
            self.assertIn('同轮快照', waiting['error'])
            archived_path = tmp/'r1.json'
            archived_path.write_text(json.dumps(dict(run_id='r1', captured_at=100, rows=[{'deck': ['Bash']}])))
            cfg['live_comparisons'] = [dict(run_id='r1', monitor_kind='v2', inventory_file=str(archived_path))]
            req = Mock(path='/api/trajectories?run=r1', wfile=BytesIO())
            self.assertTrue(handle(req, cfg, page))
            self.assertEqual(json.loads(req.wfile.getvalue())['rows'][0]['deck'], ['Bash'])
            req = Mock(path='/api/trajectories?run=old')
            self.assertFalse(handle(req, cfg, page))
            self.assertEqual(req.path, '/api/trajectories')
            req = Mock(path='/trajectories?run=unconfigured')
            self.assertTrue(handle(req, cfg, page))
            req.send_error.assert_called_once_with(404)

    def test_reconnect_uses_v2_ranks_for_curves_and_inventories_and_preserves_complete_history(self):
        from io import BytesIO
        from unittest.mock import Mock

        hosts = ['retained-0', 'new-1', 'new-2', 'retained-3']
        ports = [5001, 5002, 5003, 5004]
        from tools.token_trajectories import rank_ssh
        ssh = dict(hosts=hosts, ports=ports, ssh_known_hosts='v2-known-hosts', session_ssh_python='local-python')
        def check_session(config, rank):
            argv = rank_ssh(config, rank)
            self.assertEqual(argv[0], 'local-python')
            self.assertEqual(argv[2:], [hosts[rank], str(ports[rank]), 'v2-known-hosts'])
        def receipts(config, ref, rank, after):
            check_session(config, rank)
            self.assertEqual((config['hosts'], config['ports'], config['ssh_known_hosts']), (hosts, ports, 'v2-known-hosts'))
            return dict(rank=rank, inventory_rounds=[1], reports=[receipt(rank, n) for n in range(after+1, 3)])
        def inventory(config, rank, number):
            check_session(config, rank)
            self.assertEqual((config['hosts'][rank], config['ports'][rank]), (hosts[rank], ports[rank]))
            game = dict(slot=0, terminal=False, seed=str(rank), deck=[['Bash', 1]], relics=['Pen Nib'])
            return dict(schema_version=1, rank=rank, round=number, run_id='heart', weight_sha256=str(number),
                        ascension=20, slots=1, rows=[game], captured_at=100+number)
        with tempfile.TemporaryDirectory() as tmp:
            complete, live = Path(tmp)/'complete.json', Path(tmp)/'live.json'
            cfg = dict(CONFIG, run_id='old', hosts=['old']*4, ssh_known_hosts='old-trust', trajectories={},
                       v2_comparison=dict(REF, ssh=ssh, inventory_file=str(complete), live_inventory_file=str(live)))
            state = refresh(cfg, {}, receipts)
            self.assertEqual(cfg['hosts'], ['old']*4)
            self.assertEqual(cfg['ports'], [1, 2, 3, 4])
            self.assertEqual([r['ssh_port'] for r in state['ranks']], ports)
            self.assertEqual([r['rollout_round'] for r in state['rows']], [1, 2])
            def save(previous):
                return collect(cfg, state, live, previous, inventory, lambda *args: {}, complete_path=complete)
            def api(query):
                req = Mock(path='/api/trajectories?run=heart'+query, wfile=BytesIO())
                self.assertTrue(handle(req, cfg, None))
                return json.loads(req.wfile.getvalue())
            first = save({})
            self.assertTrue(first['complete'])
            self.assertEqual(json.loads(complete.read_bytes()), first)
            old = {k: v for k, v in first.items() if k not in ('complete', 'present_ranks', 'total_ranks', 'last_complete_round')}
            complete.write_text(json.dumps(old), encoding='utf8')
            self.assertEqual(api('&coverage=complete')['present_ranks'], [0, 1, 2, 3])
            self.assertIs(api('&coverage=complete')['complete'], True)
            state['ranks'][0]['inventory_rounds'] = [1, 2]
            self.assertIs(save(first), first)
            for i, r in enumerate(state['ranks']):
                r['inventory_rounds'] = [2] if i in (0, 3) else []
            partial = save(first)
            self.assertFalse(partial['complete'])
            self.assertEqual((partial['rollout_round'], partial['present_ranks'], partial['total_ranks']), (2, [0, 3], 4))
            self.assertEqual({r['rank'] for r in partial['rows']}, {0, 3})
            self.assertEqual((api('')['last_complete_round'], api('&coverage=complete')['rollout_round']), (1, 1))
            self.assertEqual(json.loads(complete.read_bytes()), old)
            self.assertIs(save(partial), partial)
            for r in state['ranks']:
                r['inventory_rounds'] = [2]
            recovered = save(partial)
            self.assertTrue(recovered['complete'])
            self.assertEqual(recovered['present_ranks'], [0, 1, 2, 3])
            self.assertEqual(api('')['last_complete_round'], 2)
            self.assertEqual(json.loads(complete.read_bytes()), recovered)

    def test_old_rank_directory_does_not_identify_a_migrated_trainer_as_alive(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp/'heart'/'rank2').mkdir(parents=True)
            proc = tmp/'proc'/'47'
            proc.mkdir(parents=True)
            cluster = tmp/'cluster.json'
            args = ['python', '-m', 'sts2.v2.train', '--run-id', 'heart', '--cluster', str(cluster)]
            (proc/'cmdline').write_bytes(b'\0'.join(os.fsencode(a) for a in args))
            cluster.write_text('{"rank":0}')
            self.assertFalse(read_rank(tmp, 'heart', 2, 0, tmp/'proc')['alive'])
            cluster.write_text('{"rank":2}')
            self.assertEqual(read_rank(tmp, 'heart', 2, 0, tmp/'proc')['pid'], 47)

    def test_round_weights_and_independent_units(self):
        rows = [receipt(i) for i in range(4)]
        merged = combine(rows, 256)
        self.assertEqual((merged['training_wins'], merged['training_games']), (1, 10))
        self.assertEqual(merged['game/floor_mean'], 20)
        self.assertEqual(merged['v2/act4_entry_rate'], .3)
        self.assertEqual(merged['v2/act3_clear_rate'], .4)
        self.assertEqual(merged['v2/search_mid_leaves'], 14)
        self.assertEqual(merged['v2/search_exit_leaves'], 4)
        self.assertEqual(merged['optimizer_steps'], 8)
        self.assertEqual(merged['v2/sampling_rows_per_sec'], 128)
        self.assertNotIn('transitions_global', merged)
        self.assertNotIn('v2/probe_hp_plus10_mean', merged)
        self.assertEqual(merged['v2/card_skipped_rate'], .6)
        for r in rows:
            for key in r['episodes_local']:
                r['episodes_local'][key] = 0
            r['episodes_global'] = dict.fromkeys(r['episodes_global'], 0)
            r['behavior_local'] = dict.fromkeys(r['behavior_local'], 0)
        self.assertIsNone(combine(rows, 256)['training_win_rate'])
        self.assertIsNone(combine(rows, 256)['v2/card_skipped_rate'])

    def test_partial_rank_retries_and_resume_without_duplicates(self):
        latest = [2, 2, 2, 1]
        def reader(config, ref, rank, after):
            if latest[rank] is None:
                raise OSError('offline')
            return dict(rank=rank, alive=True, reported_round=latest[rank], saved_round=1,
                        reports=[receipt(rank, n) for n in range(after+1, latest[rank]+1)])
        first = refresh(CONFIG, {}, reader)
        self.assertEqual([r['rollout_round'] for r in first['rows']], [1])
        latest[0] = None
        offline = refresh(CONFIG, first, reader)
        self.assertEqual(offline['rows'], first['rows'])
        self.assertEqual(offline['ranks'][0]['connection_error'], 'offline')
        self.assertEqual(offline['ranks'][0]['reported_round'], 2)
        latest[:] = [2] * 4
        caught_up = refresh(CONFIG, offline, reader)
        self.assertEqual([r['rollout_round'] for r in caught_up['rows']], [1, 2])
        self.assertEqual(caught_up['rows'][1]['v2/probe_hp_plus10_mean'], .01)
        self.assertEqual(refresh(CONFIG, caught_up, reader)['rows'], caught_up['rows'])

    def test_inconsistent_receipts_do_not_advance(self):
        for key, wrong in [('weight_sha256', 'other'), ('ascension', 0), ('round', 4),
                           ('run_id', 'other'), ('global_steps_per_sec', 1)]:
            def reader(config, ref, rank, after):
                report = receipt(rank)
                if rank == 3:
                    report[key] = wrong
                return dict(rank=rank, reports=[report])
            with self.subTest(key=key):
                state = refresh(CONFIG, {}, reader)
                self.assertTrue(state['poll_error'])
                self.assertEqual(state['rows'], [])
        reports = [receipt(i) for i in range(4)]
        reports[0]['episodes_global']['heart_wins'] = 0
        with self.assertRaisesRegex(ValueError, 'episode counts'):
            combine(reports, 256)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            combine(reports[:3], 256)

    def test_budget_changes_accumulate_actual_samples_and_align_inventories(self):
        def reader(config, ref, rank, after):
            batch = []
            for n, samples in enumerate((256, 512, 768), start=1):
                if n <= after:
                    continue
                report = receipt(rank, n)
                report["global_steps_per_sec"] = samples / report["wall_sec"]
                report["rollout"].update(game_actions=samples // 4 - 1, exit_anchors=1)
                report["train"]["updates"] = 4 * n
                batch.append(report)
            return dict(rank=rank, reports=batch, inventory_rounds=[2])

        initial = refresh(CONFIG, {}, reader)
        state = refresh(CONFIG, dict(run_id="heart", rows=initial["rows"][:1]), reader)
        self.assertEqual(state["rows"], initial["rows"])
        self.assertEqual(state["iteration_steps"], 768)
        self.assertEqual([r["global_timesteps"] for r in state["rows"]], [256, 768, 1536])
        with tempfile.TemporaryDirectory() as tmp:
            def inventory(cfg, rank, number):
                game = dict(slot=0, terminal=False, seed="17", deck=[], relics=[])
                return dict(schema_version=1, rank=rank, run_id="heart", round=number,
                            weight_sha256=str(number), ascension=20, slots=1, rows=[game], captured_at=100)
            snap = collect(dict(CONFIG, trajectories={}), state, Path(tmp)/"snap.json", {},
                           inventory, lambda *args: {})
            self.assertEqual((snap["rollout_round"], snap["global_step"]), (2, 768))

    def test_rollback_keeps_shared_history_and_replaces_the_same_run_tail(self):
        def original(config, ref, rank, after):
            return dict(rank=rank, reports=[receipt(rank, n) for n in range(after+1, 6)])

        old = refresh(CONFIG, {}, original)

        def restarted(config, ref, rank, after):
            self.assertEqual(after, 1)
            return dict(rank=rank, reports=[receipt(rank, 2), dict(receipt(rank, 3), weight_sha256='new-3')])

        current = replay_from_checkpoint(CONFIG, old, 2, restarted)
        self.assertEqual(current['rows'][:2], old['rows'][:2])
        self.assertEqual([r['v2/weight_sha256'] for r in current['rows']], ['1', '2', 'new-3'])
        self.assertEqual([r['v2/weight_sha256'] for r in old['rows']], ['1', '2', '3', '4', '5'])

        def different_parent(config, ref, rank, after):
            return dict(rank=rank, reports=[dict(receipt(rank, 2), weight_sha256='other-parent')])

        with self.assertRaisesRegex(ValueError, 'checkpoint mismatch'):
            replay_from_checkpoint(CONFIG, old, 2, different_parent)
        with self.assertRaisesRegex(ValueError, 'missing V2 rank receipts'):
            replay_from_checkpoint(CONFIG, old, 2, lambda *args: dict(rank=args[2], reports=[]))

    def test_partially_written_last_receipt_is_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'heart' / 'rank0'
            folder.mkdir(parents=True)
            (folder/'round-1.json').write_text(json.dumps(receipt(0)), encoding='utf8')
            (folder/'round-2.json').write_text('{', encoding='utf8')
            inventories = folder/'inventories'
            inventories.mkdir()
            for n in (1, 2, 5):  # Round 5 belongs to the abandoned continuation.
                (inventories/f'round-{n}.json').touch()
            result = read_rank(tmp, 'heart', 0, 0)
            self.assertEqual(result['reported_round'], 1)
            self.assertEqual([r['round'] for r in result['reports']], [1])
            self.assertEqual(result['inventory_rounds'], [1])
            (folder/'round-2.json').write_text(json.dumps(receipt(0, 2)), encoding='utf8')
            result = read_rank(tmp, 'heart', 0, 1)
            self.assertEqual(result['reported_round'], 2)
            self.assertEqual(result['inventory_rounds'], [1, 2])

    def test_live_curve_refresh_preserves_watchdog_identity_and_ascension(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'live.json'
            page = Path(tmp)/'page.html'
            page.write_text("'game/floor_mean'", encoding='utf8')
            ref = dict(REF, state_file=str(path), monitor_kind='v2', branch_round=0, branch_step=0)
            main = dict(run_id='old', ascension=20, rows=[], ranks=[], default_monitor_run='heart',
                        comparisons=[dict(run_id='earlier', ascension=0, rows=[])], live_comparisons=[ref])
            cache = {}
            ranks = [dict(rank=i, alive=True) for i in range(4)]
            rows = []
            for n in (1, 2):
                rows.append(combine([receipt(i, n) for i in range(4)], 256))
                state = dict(REF, rows=rows, ranks=ranks, monitor_kind='v2', updated_at=n,
                             rollout_mode='fixed_steps', poll_error=None, training_curve_scopes={})
                path.write_text(json.dumps(state), encoding='utf8')
                os.utime(path, (n, n))
                result = chart_snapshot(main, page, cache)
                self.assertEqual((result['run_id'], result['default_monitor_run']), ('old', 'heart'))
                self.assertEqual([r['ascension'] for r in result['comparisons']], [0, 20])
                other = result['comparisons'][-1]
                self.assertEqual(other['ranks'], ranks)
                self.assertEqual(other['rows'][-1]['rollout_round'], n)
                self.assertEqual(other['rows'][-1]['game/floor_mean'], 20)

    @unittest.skipUnless(shutil.which('node'), 'requires node')
    def test_ascension_labels_for_zero_unknown_and_mixed_runs(self):
        script = (Path(__file__).resolve().parents[1]/'tools'/'v2_monitor_dashboard.js').read_text(encoding='utf8')
        script = 'const specs=[];\n' + script + """
const assert = require('node:assert/strict');
const rows=[3,0,7].map((training_games,i)=>({rollout_round:i+1,training_games}));
assert.equal(completedV2Games(rows),10);
assert.equal(completedV2Games([]),0);
assert.equal(completedV2Games(rows.slice(1)),null);
assert.equal(completedV2Games([rows[0],rows[2]]),null);
assert.equal(completedV2Games([{rollout_round:1}]),null);
const probe = specs.find(s => s[0].startsWith('V2 资源探针'));
assert.equal(probe[1].length, 7);
assert.equal(probe[1].length, probe[2].length);
assert(probe[1].includes('v2/probe_hp250_vs_200_mean') && probe[1].includes('v2/probe_potion_slot_max_err'));
assert.equal(new Set(v2MetricColors).size, 7);
assert.equal(ascensionLabel({label:'A0 · 父训练', rows:[]}), 'A0 · 父训练');
assert.equal(ascensionLabel({run_id:'旧档', rows:[{}]}), '进阶未记录 · 旧档');
assert.equal(ascensionLabel({label:'训练', ascension:20, rows:[
  {rollout_round:3, ascension:0}, {rollout_round:4, ascension:20}
]}), 'A0（第 3 轮起） → A20（第 4 轮起） · 训练');
"""
        subprocess.run(['node'], input=script.encode('utf8'), check=True)
