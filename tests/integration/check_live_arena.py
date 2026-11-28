"""Read the public observation of each real fight directly from its persistent CUDA state."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import time

import gpu_search_bridge
import numpy as np
import torch

from check_training_program_gpu import Module
from sts2.decision.upper_tokens import EXIT
from sts2.game import encode, native_actions
from sts2.learning.live_combat_rows import LiveCombatRows
from sts2.search.flex_runtime import BattleArena
from sts2.session import Session


class PublicReader:
    def __init__(self, binary, arena, codec, extra_kernels=()):
        self.module = Module(binary, ['live_public_layout', 'live_public_rows', 'live_root_choices', *extra_kernels])
        self.decoder = codec.decoder
        self.cards = self.decoder.tables['card'].to(device='cuda', dtype=torch.int32)
        layout = torch.empty(6, device='cuda', dtype=torch.int32)
        self.module.launch('live_public_layout', [layout], grid=1, threads=1)
        self.layout = layout.tolist()
        expected = [*arena.modules.identity['rules']['abi_layout'], self.decoder.layout['categorical_width'],
                    self.decoder.layout['scalar_width'], self.decoder.layout['card_count'], encode.DECK_SLOTS]
        if self.layout != expected:
            raise ValueError(f'reader layout {self.layout} differs from real arena {expected}')
        capacity = arena.m
        def allocate(width, dtype):
            return torch.empty((capacity, width), device='cuda', dtype=dtype)
        self.categorical = allocate(self.layout[2], torch.int32)
        self.scalars = allocate(self.layout[3], torch.float32)
        self.piles = allocate(6 * encode.N_CARDS, torch.float32).view(capacity, 6, encode.N_CARDS)
        self.misc = allocate(encode.DECK_SLOTS, torch.int64)
        self.bits = allocate(native_actions.AUTOREGRESSIVE_SIZE, torch.int32)
        self.outcome = allocate(1, torch.int32).flatten()
        self.keys = allocate(native_actions.AUTOREGRESSIVE_SIZE, torch.int64)
        self.meta = allocate(3, torch.int32)

    def publish(self, arena, indices, device_prefix):
        n = indices.numel()
        arrays = [arena.arena, indices, device_prefix, self.cards, self.categorical, self.scalars,
                  self.piles, self.misc, self.bits, self.outcome]
        self.module.launch('live_public_rows', arrays, [encode.N_CARDS, int(encode.UPGRADE_SCALE), n],
                           grid=n, threads=8)
        self.module.launch('live_root_choices', [arena.arena, indices, self.bits, self.keys, self.meta],
                           [n], grid=n, threads=8)
    def read(self, arena, slots, prefixes, opening):
        indices = torch.as_tensor(slots, device='cuda', dtype=torch.int32)
        device_prefix = torch.as_tensor(prefixes, device='cuda', dtype=torch.int32)
        self.publish(arena, indices, device_prefix)
        return self.decode(slots, prefixes, opening)

    def decode(self, slots, prefixes, opening):
        n = len(slots)
        fields = (self.categorical, self.scalars, self.piles, self.misc, self.bits, self.outcome)
        c, f, piles, misc, bits, outcome = (v[:n].cpu() for v in fields)
        keys = self.keys[:n].cpu().numpy().view(np.uint64)
        states = self.meta[:n].cpu().numpy()
        live = np.flatnonzero(outcome.numpy() == 0)
        if len(live) != n:
            c, f, piles, misc = (x[live] for x in (c, f, piles, misc))
        observations = {}
        if not len(live):
            return observations, bits.numpy(), keys, states
        root_fields = ('relics','relic_counters','outer_deck_misc','pending_card_slot','pending_potion_slot',
                       'arg_step','player_buffs','monster_buffs','selected_card_ids','selected_card_upgrades')
        roots = {key:torch.from_numpy(np.stack([opening[i][key] for i in live])) for key in root_fields}
        result = self.decoder.decode(roots, torch.arange(len(live)), f, c, piles, misc, bits[live] != -1,
                                     torch.as_tensor(prefixes)[live], outcome[live], ())
        result['monster_buffs'].masked_fill_(result['monster_scalars'][:, :, :1] == 0, 0.)
        result['run_hp'] = result['player_scalars'][:, (0, 1, 5)]
        # The public codec accumulates each card's normalized upgrade in pile order.
        result['pile_upgrade_sums'] = piles[:, 3:]
        # Some grid choices reveal the first selected card while a second pick is pending.
        # The public layout has one more slot than the native two-card combat grid.
        grid_width = self.decoder.layout['grid_selection_slots']
        selected = self.decoder.tables['card'][c[:, 224:224 + grid_width].long()]
        upgrades = f[:, self.decoder.pick + 196:self.decoder.pick + 196 + grid_width]
        result['selected_card_ids'] = torch.zeros_like(roots['selected_card_ids'])
        result['selected_card_ids'][:, :grid_width] = selected
        result['selected_card_upgrades'] = torch.zeros_like(roots['selected_card_upgrades'])
        result['selected_card_upgrades'][:, :grid_width] = upgrades / encode.UPGRADE_SCALE
        fields = {k:x.numpy().astype(opening[0][k].dtype, copy=False) for k,x in result.items()}
        for j, i in enumerate(live):
            row = dict(opening[i])
            row.update((key,value[j]) for key,value in fields.items())
            observations[slots[i]] = row
        return observations, bits.numpy(), keys, states


def check(cp, actions, gold, binary):
    games = [Session(None, split_targets=True) for _ in cp['games']]
    obs = [game.restore(record) for game,record in zip(games, cp['games'], strict=True)]
    codec = LiveCombatRows()
    arena = BattleArena(len(games), deck=True)
    reader = PublicReader(binary, arena, codec)
    openings, native_fights = {}, {}
    mismatches, examples, choice_mismatches, root_mismatches = Counter(), {}, Counter(), Counter()
    by_input, seen = Counter(), {k:hashlib.sha256() for k in obs[0]}
    counts, end_records = Counter(), []
    balances = cp['balances'].copy()
    seconds = 0.
    try:
        if hashlib.sha256(actions.astype('<i8',copy=False).tobytes()).hexdigest() != gold['hashes']['actions']:
            raise ValueError('the 568 action tape changed')
        for step, chosen in enumerate(actions):
            for k, h in seen.items():
                h.update(np.stack([v[k] for v in obs]).tobytes())
            slots, prefixes, loads, reference_bits = [], [], {}, []
            for i, (game, row) in enumerate(zip(games, obs, strict=True)):
                if row['phase'][0] != EXIT or row['combat_exit_anchor'].any():
                    continue
                env, battle = game.env, game.env.thick.bc
                if i not in openings:
                    record = gpu_search_bridge.State(battle).snapshot()
                    if not record['portable']:
                        counts['unrepresented'] += 1
                        continue
                    loads[i], openings[i], native_fights[i] = record, row, battle
                if battle is not native_fights[i]:
                    raise ValueError('a game slot changed combat without retiring the old state')
                p = native_actions.SPLIT_MODE | sum(1 << j for j in (env._multi or ()))
                if env._pending is not None:
                    p |= (native_actions.source_group(env._pending) + 1) << 10
                native = np.full(native_actions.AUTOREGRESSIVE_SIZE, 0xffffffff, np.uint32)
                for button, bits in env._joint_policy_actions():
                    native[button] = bits
                slots.append(i)
                prefixes.append(p)
                reference_bits.append(native.view(np.int32))
            arena.load(loads)
            counts['imports'] += len(loads)
            if slots:
                start = time.perf_counter()
                current, bits, keys, states = reader.read(arena, slots, prefixes, [openings[i] for i in slots])
                seconds += time.perf_counter() - start
                if len(current) != len(slots):
                    raise ValueError('a completed fight was scheduled for a live decision')
                counts['observed_live_decisions'] += len(slots)
                for row, i in enumerate(slots):
                    kind = str(int(native_fights[i].input_state))
                    by_input[kind] += 1
                    if not np.array_equal(bits[row], reference_bits[row]):
                        choice_mismatches[kind] += 1
                    if obs[i]['combat_legal'].sum() > 1 and 'Runic Dome' not in games[i].env.thick.gc.relic_ids():
                        boss = bool(obs[i]['combat_is_boss'].any())
                        state = gpu_search_bridge.State(native_fights[i])
                        plan = state.root_plan(41, 1024 if boss else 256, 1., 200, boss)
                        lookup = dict(zip(plan['action_bits'], plan['semantic'], strict=True))
                        native = reference_bits[row].view(np.uint32)
                        reference = np.array([lookup.get(int(x), 0) for x in native],dtype=np.uint64)
                        meta = [plan['snapshot']['input_state'], plan['snapshot']['outcome'], plan['max_hp']]
                        if not np.array_equal(keys[row], reference) or not np.array_equal(states[row], meta):
                            root_mismatches[kind] += 1
                        counts['search_root_headers'] += 1
                for key in seen:
                    actual = np.stack([current[i][key] for i in slots])
                    expected = np.stack([obs[i][key] for i in slots])
                    if actual.shape != expected.shape:
                        raise ValueError((key,actual.shape,expected.shape))
                    a = np.ascontiguousarray(actual).view(np.uint8).reshape(len(slots), -1)
                    b = np.ascontiguousarray(expected).view(np.uint8).reshape(len(slots), -1)
                    wrong = np.flatnonzero((a != b).any(1))
                    if len(wrong):
                        mismatches[key] += len(wrong)
                        if key not in examples:
                            r = int(wrong[0]);offset = int(np.flatnonzero(a[r] != b[r])[0]) // actual.dtype.itemsize
                            examples[key] = dict(step=step,slot=slots[r],input_state=int(native_fights[slots[r]].input_state),
                                index=offset,proposed=actual[r].flat[offset].item(),expected=expected[r].flat[offset].item())
            bits_to_apply, departed, deferred = {}, [], []
            for i, (game, button) in enumerate(zip(games, chosen, strict=True)):
                row, reward, term, trunc, info = game.step(button, previous_observation=obs[i], batch_combat=True)
                counts['transitions'] += int(info.get('simulator_transition') is not False)
                balances[i] += reward
                if i in native_fights:
                    if info.get('simulator_transition') is not False:
                        bits_to_apply[i] = (*arena.versions[i], int(info['native_action']))
                    if term or trunc or game.env.thick.bc is not native_fights[i] or native_fights[i].is_battle_over:
                        departed.append(i)
                        del native_fights[i], openings[i]
                if term or trunc:
                    if term and not trunc:
                        pos = game._position()
                        end_records.append([int(pos['outcome']=='PLAYER_VICTORY' or pos['act']>3),pos['floor'],
                                            float(balances[i]),pos['act'],i])
                    balances[i] = 0.
                    row = game.reset(None)
                if row is None:
                    deferred.append(i)
                else:
                    obs[i] = row
            if deferred:
                codec.publish(deferred, games, obs)
            arena.step(bits_to_apply)
            counts['native_actions'] += len(bits_to_apply)
            arena.drop(departed)
        for k, h in seen.items():
            if h.hexdigest() != gold['hashes'][k]:
                raise ValueError(('reference observation changed', k))
        if (end_records != gold['ends'] or counts['transitions'] != gold['work']['transitions']
                or counts['search_root_headers'] != gold['work']['search_roots']):
            raise ValueError('the reference run disagreed on endings or simulation work')
        return dict(rank=cp['rank'],steps=len(actions),slots=len(games),real_actions=actions.size,
                    optimizer_updates=0,search_leaves=0,counts=counts,observations=len(seen),by_input=by_input,
                    different_rows_by_field=mismatches,first_difference=examples,different_native_bits=choice_mismatches,
                    different_root_headers=root_mismatches,
                    read_and_decode_seconds=seconds,layout=reader.layout,binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
    finally:
        reader.module.close()
        arena.close()
        for game in games:
            game.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','actions','reference','binary','output'):
        ap.add_argument(name,type=Path)
    a = ap.parse_args()
    torch.set_num_threads(1)
    cp = torch.load(a.checkpoint, map_location='cpu',weights_only=False)
    result = check(cp,np.load(a.actions,allow_pickle=False),json.loads(a.reference.read_bytes())['results'][0],a.binary)
    a.output.write_text(json.dumps(result))
    if (result['different_rows_by_field'] or result['different_native_bits'] or result['different_root_headers']
            or result['counts'].get('unrepresented')):
        raise ValueError(dict(fields=result['different_rows_by_field'],bits=result['different_native_bits'],examples=result['first_difference']))
