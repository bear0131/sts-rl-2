"""Advance real combat directly from evaluated device leaves on the caller's CUDA stream."""

import numpy as np
import torch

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
