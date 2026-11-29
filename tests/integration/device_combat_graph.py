"""Replay a real teacher's leaf-to-next-decision CUDA graph against the CP rollout oracle."""

from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

import gpu_search_bridge as bridge
import numpy as np
import torch

import benchmark_sampling_without_forward as bench
from check_live_arena import PublicReader
from sts2.decision.upper_tokens import EXIT
from sts2.game import native_actions
from device_combat_reference import CombatActor, CombatTurn, pcg_words
from sts2.learning.live_combat_rows import LiveCombatRows
from sts2.learning.token_rollout import stacked
from sts2.search import root_totals
from sts2.search.flex_runtime import BattleArena
from sts2.search.token_search import TokenSearch


def prefix(env):
    selected = sum(1 << index for index in (env._multi or ()))
    source = 0 if env._pending is None else (native_actions.source_group(env._pending) + 1) << 10
    return native_actions.SPLIT_MODE | selected | source


def same(actual, expected, label):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or actual.dtype != expected.dtype or actual.tobytes() != expected.tobytes():
        raise AssertionError((label, actual.shape, expected.shape, actual.dtype.name, expected.dtype.name))


class CombatCommitCheck(CombatActor):
    """Feed an independent recorded policy to the native per-game commit stage."""

    def __init__(self, arena, reader, states):
        super().__init__(arena, reader, states)
        self.cursors = torch.zeros((len(states), 2), device=self.device, dtype=torch.int64)
        self.mailboxes = torch.zeros_like(self.cursors[:, 1]).contiguous()
        self.moved = torch.zeros(len(states), device=self.device, dtype=torch.int32)
        self.outcomes = torch.zeros_like(self.moved)
        self.boundary_words = torch.empty((len(states), 8192), device=self.device, dtype=torch.int64)
        self.boundary_headers = torch.empty((len(states), 5), device=self.device, dtype=torch.int32)
        self.step = 0

    def advance(self, logp, slots, index, actions, transitions, *, draw=True):
        # The checkpoint oracle uses its original PCG tickets for this rule comparison.
        if draw:
            self.draw()
        self.reader.module.launch("live_sample_button", [logp, self.draws, self.all_slots, actions],
                                  [self.capacity], grid=32*self.capacity, threads=32)
        n = slots.numel()
        if n:
            reverse = index.flip((0,))
            jobs = torch.stack((torch.full_like(reverse, self.step), reverse), dim=1)
            count = torch.full((1,), n, device=self.device, dtype=torch.int32)
            self.mailboxes.index_fill_(0, index, (self.step << 3) | 3)
            self.reader.module.launch("rollout_commit_combat", [
                jobs, count, self.arena.arena, self.cursors, self.prefix, self.bits, actions,
                self.arena.revisions, self.moved, self.outcomes, self.mailboxes,
                self.boundary_words, self.boundary_headers], grid=n, threads=2)
            transitions.copy_(self.moved.index_select(0, index))
            self.reader.publish(self.arena, slots, self.prefix.index_select(0, index))
            self.bits.index_copy_(0, index, self.reader.bits[:n])
        # This fixture supplies the upper-room transitions from the archived
        # whole-game reference. They count as public actions in their own lanes.
        upper = torch.ones(self.capacity, device=self.device, dtype=torch.int64)
        upper.index_fill_(0, index, 0)
        self.cursors[:, 1].add_(upper)


class CheckCombat:
    def __init__(self, cp, binary):
        n = len(cp["games"])
        self.arena = BattleArena(n, deck=True)
        self.reader = PublicReader(binary, self.arena, LiveCombatRows(), ("live_sample_button", "rollout_commit_combat"))
        self.actor = CombatCommitCheck(self.arena, self.reader, cp["rng"][:n])
        self.fights, self.openings = {}, {}
        self.ready = {}
        self.pending = None
        self.steps = []
        self.counts = Counter()
        self.reduce = root_totals.action_means
        self.collect = bench.collect_tokens
        self.search = TokenSearch.sample_during

    def complete_step(self, games, observation):
        if self.pending is None:
            return
        turn, graph, slots, expected_q, expected_visits, graph_lp, graph_value = self.pending
        self.pending = None
        completed = len(self.steps) + 1
        assert (self.actor.cursors[:, 1].cpu().numpy() == completed).all()
        status = self.actor.mailboxes.cpu().numpy()[slots]
        outcomes = self.actor.outcomes.cpu().numpy()[slots]
        assert np.array_equal(status, (completed << 3) | np.where(outcomes == 0, 5, 6))
        index = turn.combat.cpu().numpy()
        same(turn.q.cpu().numpy(), expected_q[index], "search_mean")
        same(turn.visits.cpu().numpy(), expected_visits[index], "visit counts")
        chosen, transitions = turn.actions.cpu().numpy(), turn.transitions.cpu().numpy()
        gpu_prefix = self.actor.prefix[turn.index].cpu().numpy()
        public, bits, _, meta = self.reader.decode(slots, gpu_prefix, [self.openings[s] for s in slots])
        words, headers, legal = self.arena.snapshot(slots)
        retired = []
        for i, s in enumerate(slots):
            battle = self.fights[s]
            native = bridge.State(battle)
            record = native.snapshot()
            length, queued, _, state, outcome, choices = (int(x) for x in headers[i])
            same(words[i, :length], np.asarray(record["words"], dtype=np.uint64), ("battle state", s))
            same(legal[i, :choices], np.asarray(native.actions(), dtype=np.uint32), ("native legal choices", s))
            assert (queued,state,outcome) == (record["queue_size"],record["input_state"],record["outcome"])
            assert (state,outcome) == tuple(meta[i,:2])
            self.counts["snapshot_words"] += length
            if battle.is_battle_over or games[s].env.thick.bc is not battle:
                assert outcome and s not in public
                retired.append(s)
                continue
            assert prefix(games[s].env) == int(gpu_prefix[i]) and s in public
            native_bits = np.full(native_actions.AUTOREGRESSIVE_SIZE, 0xffffffff, np.uint32)
            for action, encoded in games[s].env._joint_policy_actions():
                native_bits[action] = encoded
            same(bits[i], native_bits.view(np.int32), ("public buttons", s))
            for key, observed in public[s].items():
                same(observed, observation[key][s], ("successor observation", s, key))
            self.counts["published_decisions"] += 1
        for s in retired:
            del self.fights[s], self.openings[s]
        self.arena.drop(retired)
        self.counts.update(graph_launches=1, combat_actions=len(slots), simulator_transitions=int(transitions.sum()),
                           prefix_actions=len(slots)-int(transitions.sum()), fight_exits=len(retired))
        self.steps.append((chosen, graph_lp.cpu().numpy(), graph_value.cpu().numpy()))
        del graph

    def admission(self, games, observation):
        combat = np.flatnonzero((observation["phase"][:, 0] == EXIT) & ~observation["combat_exit_anchor"].any(1))
        owned, entries, initial = [], {}, {}
        for s in combat.tolist():
            battle = games[s].env.thick.bc
            if s not in self.fights:
                record = bridge.State(battle).snapshot()
                if not record["portable"] or record["input_state"] not in (1, 2):
                    raise ValueError(f"cannot import archived battle at slot {s}")
                entries[s], initial[s] = record, prefix(games[s].env)
                self.fights[s] = battle
                self.openings[s] = {k:v[s].copy() for k,v in observation.items()}
            assert self.fights[s] is battle
            owned.append(s)
        self.actor.admit(entries, initial)
        self.counts["imports"] += len(entries)
        return combat, owned

    @torch.no_grad()
    def search_step(self, search, games, observation, host_work, **kwargs):
        self.complete_step(games, observation)
        self.actor.step = len(self.steps)
        combat, owned = self.admission(games, observation)
        teacher = search.teacher
        root_preparation = search.prepare_roots
        self.ready.clear()
        roots = []
        upper = []
        groups = np.where(observation["combat_exit_anchor"].any(1), -1, observation["phase"][:,0])
        screen_output = teacher._screen_output

        def upper_output(part, screen, value_only):
            logits, value = screen_output(part, screen, value_only)
            event = torch.cuda.Event()
            event.record()
            upper.append((np.flatnonzero(groups == screen), logits, value, event))
            return logits, value

        def independent():
            with patch.object(teacher, "_screen_output", upper_output):
                return host_work()

        def prepare_roots(slots, batch):
            roots.extend(slots)
            return root_preparation(slots, batch)

        def advance(values, offsets, buttons, budgets):
            if self.pending is not None or len(roots) != len(budgets):
                raise RuntimeError("the graph needs the single final leaf range of each admitted root")
            torch.cuda.current_stream().wait_event(self.ready["event"])
            for _, _, _, event in upper:
                torch.cuda.current_stream().wait_event(event)
            turn = CombatTurn(self.actor, teacher, self.ready["inputs"], self.ready["prepared"], combat, owned, roots,
                              (offsets, buttons, budgets), [row[:3] for row in upper])
            # Warm only the stateless model and reduction. A graph replay must consume exactly one RNG draw.
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                turn.policy(values)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                lp, value = turn.advance(values)
            graph.replay()
            self.pending = (turn, graph, owned, None, None, lp, value)
            self.counts.update(search_roots=len(roots), search_leaves=sum(budgets))

        def reducing(values, offsets, buttons, budgets):
            # Submit BEFORE the ordinary implementation returns any means to the CPU.
            advance(values, offsets, buttons, budgets)
            return self.reduce(values, offsets, buttons, budgets)

        with ExitStack() as scope:
            scope.enter_context(patch.object(search,"prepare_roots",prepare_roots))
            scope.enter_context(patch.object(root_totals,"action_means",reducing))
            means, visits, counts = self.search(search,games,observation,independent,**kwargs)
        if self.pending is None:
            raise RuntimeError("this CP regression requires at least one searched combat root per step")
        turn, graph, slots, _, _, lp, value = self.pending
        self.pending = turn, graph, slots, means, visits, lp, value
        return means, visits, counts

    def collecting(self, model, games, observations, *args, **kwargs):
        original = model.teacher.prepare_rollout_combat
        def prepare(part):
            prepared = original(part)
            event = torch.cuda.Event()
            event.record()
            self.ready.update(inputs=part, prepared=prepared, event=event)
            return prepared
        with patch.object(model.teacher, "prepare_rollout_combat", prepare):
            data = self.collect(model, games, observations, *args, **kwargs)
        self.complete_step(games, stacked(observations))
        buf = data[0]
        assert len(self.steps) == len(buf.actions)
        for t, (chosen, lp, value) in enumerate(self.steps):
            same(chosen, buf.actions[t].astype(np.int32), ("on-policy actions", t))
            same(lp, buf.behavior[t], ("behavior distribution", t))
            same(value, buf.values[t], ("teacher values", t))
        self.counts["device_sampled_actions"] = int(buf.actions.size)
        rng = args[5]
        same(self.actor.random.cpu().numpy().view(np.uint64), pcg_words([r.bit_generator.state for r in rng]),
             "all per-game policy RNG streams")
        return data

    def close(self):
        self.reader.module.close()
        self.arena.close()


def main():
    checkpoint, binary, output, horizon = sys.argv[1:]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert cp["round"] == 568 and len(cp["games"]) == 128
    check = CheckCombat(cp, binary)
    def dispatch(*args, **kwargs):
        return check.search_step(*args, **kwargs)
    try:
        with patch.object(bench, "collect_tokens", check.collecting), patch.object(TokenSearch, "sample_during", dispatch):
            result = bench.run(cp, int(horizon), "normal", [], [], 4, False)
        assert result["work"]["search_leaves"] == check.counts["search_leaves"]
        report = {k:result[k] for k in ("hashes","ends","work","real_actions","optimizer_updates")}
        report.update(rank=cp["rank"], horizon=int(horizon), checked=dict(check.counts),
                      public_fields=len(next(iter(check.openings.values()), {})), device=torch.cuda.get_device_name(),
                      kernels=check.reader.module.resources)
        Path(output).write_text(json.dumps(report))
        print("verified", report["checked"], flush=True)
    finally:
        check.close()


if __name__ == "__main__":
    main()
