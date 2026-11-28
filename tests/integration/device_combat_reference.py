"""Compare native CUDA combat with the archived full-game sampler and its checkpoint format."""

import numpy as np
import torch
from collections import Counter

from sts2.game import native_actions
from sts2.game.native_actions import AUTOREGRESSIVE_SIZE
from sts2.search.root_totals import action_layout, device_means


def pcg_words(states):
    """Pack checkpoint PCG64 streams. A double draw leaves the saved uint32 cache intact."""
    mask = (1 << 64) - 1
    words = []
    for state in states:
        if state["bit_generator"] != "PCG64":
            raise ValueError("real-game draws require PCG64 checkpoint states")
        data = state["state"]
        words.append([data["state"] & mask, data["state"] >> 64, data["inc"] & mask, data["inc"] >> 64])
    return np.asarray(words, dtype=np.uint64)


class CombatActor:
    """Real game state, split-action prefixes, native buttons and policy RNG indexed by game slot."""

    def __init__(self, arena, reader, random_states):
        self.arena, self.reader = arena, reader
        self.device = arena.arena.device
        self.capacity = arena.m
        if len(random_states) != self.capacity:
            raise ValueError("expected one persistent action RNG per game slot")
        self.random = torch.as_tensor(pcg_words(random_states).view(np.int64), device=self.device)
        self.draws = torch.empty(self.capacity, device=self.device, dtype=torch.int64)
        self.all_slots = torch.arange(self.capacity, device=self.device, dtype=torch.int32)
        self.prefix = torch.zeros(self.capacity, device=self.device, dtype=torch.int32)
        self.bits = torch.full((self.capacity, AUTOREGRESSIVE_SIZE), -1, device=self.device, dtype=torch.int32)

    def admit(self, snapshots, prefixes):
        """Only an entering fight imports a snapshot and its initial public decision."""
        if snapshots.keys() != prefixes.keys():
            raise ValueError("each entering battle needs its action prefix")
        if not snapshots:
            return
        self.arena.load(snapshots)
        slots = torch.tensor(list(snapshots), device=self.device, dtype=torch.int32)
        index = slots.long()
        prefix = torch.tensor([prefixes[s] for s in snapshots], device=self.device, dtype=torch.int32)
        self.prefix.index_copy_(0, index, prefix)
        self.reader.publish(self.arena, slots, prefix)
        self.bits.index_copy_(0, index, self.reader.bits[:len(slots)])

    def draw(self):
        self.arena.launch("paired_pcg_probe", [self.random, self.draws], [self.capacity, 1], grid=self.capacity)

    def advance(self, logp, slots, index, actions, transitions, *, draw=True):
        # Prefix-only target/selection decisions do not execute a simulator transition.
        if draw:
            self.draw()
        self.reader.module.launch("live_sample_button", [logp, self.draws, self.all_slots, actions], [self.capacity],
                                  grid=32*self.capacity, threads=32)
        n = slots.numel()
        if not n:
            return
        chosen = actions.index_select(0, index)
        prefix = self.prefix.index_select(0, index)
        bits = self.bits.index_select(0, index)
        self.reader.module.launch("live_apply_button", [self.arena.arena, slots, prefix, bits, chosen,
                                  transitions, self.arena.revisions], [n], grid=n, threads=2)
        self.prefix.index_copy_(0, index, prefix)
        self.reader.publish(self.arena, slots, prefix)
        self.bits.index_copy_(0, index, self.reader.bits[:n])


class ResidentCombat:
    """One owner for every live fight. A saved successor is the only settlement input."""

    def __init__(self, search, games, reader_factory):
        import gpu_search_bridge
        from sts2.learning.live_combat_rows import LiveCombatRows
        from sts2.search.flex_runtime import BattleArena

        self.bridge = gpu_search_bridge.State
        self.games = games
        if search.arena is None:
            search.arena = BattleArena(len(games), deck=True)
        self.arena = search.arena
        self.reader = reader_factory(self.arena, LiveCombatRows())
        self.slots, self.inputs = {}, {}
        self.counts = Counter()

    def prepare(self, observations):
        from sts2.decision.upper_tokens import EXIT
        from sts2.game.vocab import PHASE_VOCAB

        missing = Counter()
        for obs in observations:
            if obs["combat_exit_anchor"].any():
                missing["exit_anchor"] += 1
            elif obs["phase"][0] != EXIT:
                missing[PHASE_VOCAB[obs["phase"][0]]] += 1
        if missing:
            screens = ", ".join(f"{name}={count}" for name, count in sorted(missing.items()))
            raise RuntimeError(f"missing GPU room transitions before dispatch: {screens}")
        entering, prefixes = {}, {}
        for slot, (game, obs) in enumerate(zip(self.games, observations, strict=True)):
            if slot in self.slots:
                continue
            env = game.env
            if env.thick.bc is None:
                raise ValueError(f"live combat observation without a battle at slot {slot}")
            state = self.bridge(env.thick.bc).snapshot()
            if not state["portable"] or state["input_state"] not in (1, 2) or state["outcome"] != 0:
                raise ValueError(f"cannot import battle {slot}, input {state['input_state']}, "
                                 f"outcome {state['outcome']}, queued {state['queue_size']}")
            prefix = native_actions.SPLIT_MODE | sum(1 << j for j in (env._multi or ()))
            if env._pending is not None:
                prefix |= (native_actions.source_group(env._pending) + 1) << 10
            entering[slot], prefixes[slot] = state, prefix
            self.slots[slot] = dict(opening=obs, prefix=prefix)
        self.actor.admit(entering, prefixes)
        if entering:
            self.published(list(entering))
        self.counts["resident_imports"] += len(entering)

    def published(self, ids):
        rows, bits, keys, meta = self.reader.decode(ids, [self.slots[i]["prefix"] for i in ids],
                                                    [self.slots[i]["opening"] for i in ids])
        for j, slot in enumerate(ids):
            if slot in rows:
                self.inputs[slot] = bits[j], keys[j], meta[j]
        return rows, {s: int(meta[j, 1]) for j, s in enumerate(ids)}

    def request(self, slot, observation, nonce, budget, boss, buttons):
        from sts2.search.finite_plan import PAIRED_TERMINAL, paired_worlds

        bits, keys, meta = self.inputs[slot]
        if not np.array_equal(np.sort(buttons), np.flatnonzero(bits != -1)):
            raise ValueError(f"device root buttons disagree at slot {slot}")
        epoch, revision = self.arena.versions[slot]
        return dict(mirror=(slot, epoch, revision), mirror_state=dict(input_state=int(meta[0]), outcome=int(meta[1])),
                    max_hp=int(meta[2]), eligible=True, nonce=nonce, budget=budget, temperature=1., depth_limit=200,
                    boss=boss, prefix=self.slots[slot]["prefix"], action_bits=bits[buttons].view(np.uint32),
                    semantic=keys[buttons], contract=PAIRED_TERMINAL, worlds=paired_worlds(nonce, len(buttons), budget),
                    order=np.arange(len(buttons)), observation=observation, relics=observation["relics"],
                    relic_counters=observation["relic_counters"], value_target="pre-reward-anchor")

    def export(self, slots):
        if not slots:
            return {}
        indices = torch.as_tensor(slots, dtype=torch.int32, device=self.actor.device)
        words = torch.empty((len(slots), 8192), dtype=torch.int64, device=indices.device)
        headers = torch.empty((len(slots), 5), dtype=torch.int32, device=indices.device)
        self.reader.module.launch("live_export_battles", [self.arena.arena, indices, words, headers],
                                  [len(slots)], grid=len(slots), threads=2)
        words = words.cpu().numpy().view(np.uint64)
        battles = {}
        for row, (slot, header) in enumerate(zip(slots, headers.tolist(), strict=True)):
            length, queued, state, outcome, portable = header
            if not portable:
                raise RuntimeError(f"device battle {slot} cannot be exported: input={state}, "
                                   f"outcome={outcome}, queue={queued}")
            battles[slot] = self.bridge(words[row, :length]).battle_copy()
            self.counts["resident_queued_exports"] += int(queued != 0)
            self.counts["resident_live_queued_exports"] += int(queued != 0 and outcome == 0)
        self.counts["resident_state_handoffs"] += len(slots)
        return battles

    def advance(self, actions, observations):
        ids = list(self.slots)
        if not ids:
            return {}
        kinds, native = {}, {}
        for slot in ids:
            state = self.slots[slot]
            bits = int(self.inputs[slot][0].view(np.uint32)[actions[slot]])
            if bits == 0xffffffff:
                raise ValueError(f"illegal device combat action in slot {slot}")
            kind = kinds[slot] = bits >> 29
            prefix = state["prefix"]
            if kind == 7:
                state["prefix"] = prefix | (((bits & 0xffff) + 1) << 10)
            elif kind == 5:
                state["prefix"] = prefix | (1 << (bits & 0xffff))
            else:
                native[slot] = (3 << 29) | (prefix & 1023) if kind == 6 else bits
                state["prefix"] = native_actions.SPLIT_MODE
                epoch, revision = self.arena.versions[slot]
                self.arena.versions[slot] = epoch, revision + 1
        successors, outcomes = self.published(ids)
        for slot in ids:
            if outcomes[slot]:
                raise RuntimeError(f"missing GPU room settlement at slot {slot}, battle outcome {outcomes[slot]}")
            if self.games[slot].steps + int(kinds[slot] != 7) >= self.games[slot].max_steps:
                raise RuntimeError(f"missing GPU episode reset at slot {slot}")
        result = {}
        for slot in ids:
            game, kind = self.games[slot], kinds[slot]
            env = game.env
            if slot in native:
                env._nosl_value_capture_pending = False
            pending = env._nosl_cpp_pending
            env._episode_action_journal.append(dict(kind="thin", action=int(actions[slot]),
                native_pending=None if pending is None else tuple(map(int, pending))))
            env._nosl_cpp_pending = None
            prefix = self.slots[slot]["prefix"]
            group = ((prefix >> 10) & 15) - 1
            env._pending = None if group < 0 else ("play", group) if group < 10 else ("potion", group - 10)
            if kind == 5:
                env._multi = {j for j in range(10) if prefix & (1 << j)}
            elif kind != 7:
                env._multi = None
            info = dict(simulator_transition=slot in native)
            if kind == 7:
                info.update(target_prefix=True, reused_target_observation=True)
            game.steps += int(kind != 7)
            result[slot] = successors[slot], 0., False, False, info
        self.counts.update(resident_real_native=len(native), resident_live_rows=len(ids))
        return result

    def finish(self):
        for slot, battle in self.export(list(self.slots)).items():
            env = self.games[slot].env
            env.thick.bc = battle
            env._invalidate_backend_cache()
        self.arena.drop(list(self.slots))
        self.slots.clear()
        self.inputs.clear()
        self.reader.module.close()


class CombatTurn:
    """Keep the production teacher's group and softmax shapes while consuming device leaf values."""

    def __init__(self, actor, teacher, inputs, prepared, combat_slots, fight_slots, root_slots, layout, upper):
        self.actor, self.teacher, self.prepared = actor, teacher, prepared
        self.inputs = dict(inputs)
        device = actor.device
        def tensor(values, dtype):
            return torch.as_tensor(values, device=device, dtype=dtype)
        self.combat = tensor(combat_slots, torch.long)
        self.upper = [(tensor(slots, torch.long), logits, value.flatten().float()) for slots, logits, value in upper]
        covered = sorted([*combat_slots, *(int(s) for slots, _, _ in upper for s in slots)])
        if covered != list(range(actor.capacity)):
            raise ValueError("the real combat and upper policy groups must cover each game exactly once")
        self.slots = tensor(fight_slots, torch.int32)
        self.index = self.slots.long()
        self.actions = torch.empty_like(actor.all_slots)
        self.transitions = torch.empty_like(self.slots)
        shape = (len(combat_slots), AUTOREGRESSIVE_SIZE)
        self.q = torch.zeros(shape, device=device, dtype=torch.float32)
        self.visits = torch.zeros(shape, device=device, dtype=torch.int32)
        self.plan = None
        if len(root_slots):
            owners, ids, visits, plan, self.width = action_layout(*layout)
            local = {slot: row for row, slot in enumerate(combat_slots)}
            position = np.array([local[slot] for slot in root_slots], np.int64)[owners]
            self.dest = tensor(position * AUTOREGRESSIVE_SIZE + ids, torch.long)
            self.plan = tensor(plan, torch.int32)
            self.visits.view(-1).index_copy_(0, self.dest, tensor(visits, torch.int32))
        self.inputs.update(search_mean=self.q, search_seen=self.visits > 0)

    def policy(self, leaves):
        if self.plan is not None:
            self.q.view(-1).index_copy_(0, self.dest, device_means(leaves, self.plan, self.width))
        logits, value = self.teacher._combat(self.inputs, prepared=self.prepared)
        full = logits.new_zeros((self.actor.capacity, AUTOREGRESSIVE_SIZE))
        values = value.new_empty(self.actor.capacity, dtype=torch.float32)
        full.index_copy_(0, self.combat, logits)
        values.index_copy_(0, self.combat, value.flatten().float())
        for slots, scores, estimates in self.upper:
            full.index_copy_(0, slots, scores)
            values.index_copy_(0, slots, estimates)
        return full.float().log_softmax(1), values

    def advance(self, leaves, *, draw=True):
        logp, value = self.policy(leaves)
        self.actor.advance(logp, self.slots, self.index, self.actions, self.transitions, draw=draw)
        return logp, value
