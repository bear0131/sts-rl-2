"""Time the device handoff as the real actor in the verified resident collector."""

from contextlib import ExitStack
from functools import partial
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
from textwrap import dedent
from unittest.mock import patch

import numpy as np
import torch

import benchmark_sampling_without_forward as bench
import perf569_owner_worker as owner
from check_live_arena import PublicReader
from sts2.checkpoint import observation_digest
from sts2.decision.upper_tokens import EXIT
from sts2.learning.device_combat import CombatActor, CombatTurn
from sts2.game.vocab import RELIC_VOCAB_INDEX
from sts2.search.paired_roots import PairedTokenRoots
from sts2.search.device_root_order import DeviceRootOrder
from sts2.search.token_search import TokenSearch


class JoinedGames(owner.ResidentGames):
    def bind_rng(self, rng, search, gpu_order):
        self.rng = rng
        self.actor = CombatActor(self.arena, self.reader, [g.bit_generator.state for g in rng])
        self.rank = search.random
        self.planner = None
        if gpu_order:
            self.planner = DeviceRootOrder(self.rank.bit_generator.state, self.actor.capacity, self.actor.bits.shape[1],
                device=self.actor.device, normal_budget=search.cfg.normal_budget, boss_budget=search.cfg.boss_budget)

    def order_roots(self, obs, inverse):
        ready = ((obs["phase"][:,0] == EXIT) & ~obs["combat_exit_anchor"].bool().any(1)
                 & ~(obs["relics"] == RELIC_VOCAB_INDEX["Runic Dome"]).any(1))
        self.planner.advance(obs["combat_legal"].index_select(0,inverse),ready.index_select(0,inverse),
                             obs["combat_is_boss"].bool().any(1).index_select(0,inverse))

    def root_slots(self):
        # The existing native world initializer still accepts host arrays at its admission boundary.
        header = torch.stack((self.planner.sizes,self.planner.budgets,self.planner.nonce),dim=1).cpu().numpy()
        self.root_headers = header
        self.button_order = self.planner.order.cpu().numpy()
        slots = np.flatnonzero(header[:,0]).tolist()
        self.counts["device_ordered_roots"] += len(slots)
        return slots

    def choice_order(self, slot):
        n,budget,nonce = self.root_headers[slot]
        return int(budget), int(nonce), self.button_order[slot,:n].astype(np.int64)

    def prepare(self, observations):
        old = set(self.slots)
        super().prepare(observations)
        entering = [s for s in self.slots if s not in old]
        if entering:
            index = torch.tensor(entering, device=self.actor.device)
            prefix = torch.tensor([self.slots[i]["prefix"] for i in entering], device=index.device, dtype=torch.int32)
            self.actor.prefix.index_copy_(0, index, prefix)
            self.actor.bits.index_copy_(0, index, self.reader.bits[:len(entering)])
        self.actor.draw()
        self.turn = None

    def early_upper(self, slots, logp):
        upper = torch.as_tensor(slots, dtype=torch.int32, device=logp.device)
        full = logp.new_zeros((self.actor.capacity, logp.shape[1]))
        full.index_copy_(0, upper.long(), logp)
        actions = torch.empty_like(upper)
        self.reader.module.launch("live_sample_button", [full, self.actor.draws, upper, actions],
                                  [len(slots)], grid=32*len(slots), threads=32)
        return actions

    @torch.inference_mode(False)
    @torch.no_grad()
    def prepare_turn(self):
        teacher, inputs, order, groups, ready, stream = self.context
        torch.cuda.current_stream().wait_stream(stream)
        selected = np.flatnonzero(groups[order] == EXIT)
        section = slice(selected[0], selected[-1]+1)
        part = {k:v[section] for k,v in inputs.items()}
        upper = [(np.flatnonzero(groups == screen), *output) for screen,output in ready.items() if screen != EXIT]
        root_slots, layout = self.leaf_plan
        self.turn = CombatTurn(self.actor, teacher, part, ready[EXIT], order[selected], list(self.slots),
                               root_slots, layout, upper)
        self.combat_order = order[selected]

    def after_leaves(self, leaves):
        self.lp, self.value = self.turn.advance(leaves, draw=False)
        self.counts["joined_real_steps"] += 1
        self.counts["joined_real_game_actions"] += self.actor.capacity
        self.counts["joined_combat_actions"] += len(self.slots)
        return self.combat_order, self.turn.q.cpu().numpy(), self.turn.visits.cpu().numpy()

    def behavior(self):
        if self.turn is None:
            raise RuntimeError("CP568 resident comparison requires a searched combat decision")
        return self.lp.cpu().numpy(), self.value, self.turn.actions.cpu().numpy()

    def accept_versions(self, complete):
        for slot, (epoch, revision, _) in complete.items():
            self.arena.versions[slot] = (epoch, revision + 1)

    def published(self, ids):
        rows,bits,keys,meta = self.reader.decode(ids,[self.slots[s]["prefix"] for s in ids],
                                                [self.slots[s]["opening"] for s in ids])
        for row,slot in enumerate(ids):
            if slot in rows:
                self.inputs[slot] = bits[row],keys[row],meta[row]
        return rows,{s:int(meta[row,1]) for row,s in enumerate(ids)}

    def finish(self):
        for rng, words in zip(self.rng, self.actor.random.cpu().numpy().view(np.uint64), strict=True):
            state = rng.bit_generator.state
            state["state"]["state"] = int(words[0]) | (int(words[1]) << 64)
            rng.bit_generator.state = state
        if self.planner is not None:
            self.planner.restore_generator(self.rank)
        super().finish()


def edit(fn, changes):
    original = inspect.unwrap(fn)
    code = dedent(inspect.getsource(original))
    for old, new in changes:
        if code.count(old) != 1:
            raise ValueError((fn.__qualname__, old[:75], code.count(old)))
        code = code.replace(old,new)
    scope = dict(original.__globals__)
    exec(compile(code,inspect.getfile(original),"exec"),scope)
    return scope[fn.__name__]


def installed(scope, gpu_order):
    # These interception points belong to the archived resident collector. The ordinary run
    # sees the identical source and compiled rules, including settlement and checkpoint restore.
    collect = bench.collect_tokens
    code = inspect.getsource(inspect.unwrap(collect))
    start = code.index("            if grouped_upload:\n                input_buffers.update_fields(features, order)")
    end = code.index("        if any(actions[slot]", start)
    changes = [
        ("    search_owner.resident = resident",
         f"    resident.bind_rng(rng, search_owner, {gpu_order})\n    search_owner.resident = resident"),
        ("early_host = torch.empty(buf.behavior.shape[1:], dtype=torch.float32, pin_memory=True)",
         "early_host = torch.empty(cfg.slots, dtype=torch.int32, pin_memory=True)"),
        ("        draws = np.fromiter((r.random() for r in rng), np.float64) if upper_stream is not None else None",
         "        resident.context = teacher, inputs, order, groups, ready, upper_stream"
         + ("\n        resident.order_roots(inputs, inverse)" if gpu_order else "")),
        ("early_host[:len(upper_slots)].copy_(scores, non_blocking=True)",
         "early_host[:len(upper_slots)].copy_(resident.early_upper(upper_slots, scores), non_blocking=True)"),
        ("choices, _ = sample_buttons(early_host[:len(upper_slots)].numpy(), draws[upper_slots])",
         "choices = early_host[:len(upper_slots)].numpy()"),
        ("                means, visits, counters = search_owner.sample_during",
         "                    resident.prepare_turn()\n                means, visits, counters = search_owner.sample_during"),
        (code[start:end],"        batch.update(features)\n        host, values, actions = resident.behavior()\n"
         "        probs = np.exp(host.astype(np.float64))\n"),
    ]
    candidate = edit(collect,changes)
    reduce = inspect.getsource(inspect.unwrap(PairedTokenRoots.__call__))
    start = reduce.index("        from .root_totals import action_means")
    end = reduce.index('        self.counts["search_boss_roots"]', start)
    # Function bodies are dedented by one class level when compiled in isolation.
    block = dedent(reduce[start:end])
    old = "".join("    "+line if line.strip() else line for line in block.splitlines(keepends=True))
    search_changes = [
        ("    self.owners = torch.repeat_interleave(", "    self.resident.leaf_plan = slots, (offsets, all_buttons, budgets)\n"
         "    self.owners = torch.repeat_interleave("), (old,
        "    combat, q, seen = self.resident.after_leaves(self.values)\n"
        "    means[combat] = q\n    visits[combat] = seen\n")]
    if gpu_order:
        method = dedent(reduce)
        begin = method.index("    slots = [")
        finish = method.index("    self.counts = Counter()",begin)
        search_changes.append((method[begin:finish], "    slots = self.resident.root_slots()\n"))
        begin = method.index("        budget = self.cfg.boss_budget")
        finish = method.index("        public_row =",begin)
        search_changes.append((method[begin:finish], "        budget, nonce, buttons = self.resident.choice_order(slot)\n"))
    search = edit(PairedTokenRoots.__call__, search_changes)
    advance = edit(owner.ResidentGames.advance, [
        ("self.arena.step(complete)", "self.accept_versions(complete)"),
        ("successors,outcomes=self.observe(ids)", "successors,outcomes=self.published(ids)"),
    ])
    scope.enter_context(patch.object(owner,"PublicReader",partial(PublicReader,
        extra_kernels=("live_sample_button","live_apply_button"))))
    scope.enter_context(patch.object(JoinedGames,"advance",advance))
    scope.enter_context(patch.object(owner,"ResidentGames",JoinedGames))
    scope.enter_context(patch.object(PairedTokenRoots,"__call__",search))
    scope.enter_context(patch.object(bench,"collect_tokens",candidate))
    return scope


def run(cp, horizon, mode, policy, chunks, labels):
    pending, final, rngs, checks = {}, {}, [], {}
    root_order = hashlib.sha256()
    rank_rng = []
    close = bench.Session.close
    with ExitStack() as scope:
        if mode in ("joined","ordered"):
            installed(scope,mode=="ordered")
        collect = bench.collect_tokens
        request = owner.ResidentGames.request
        closing = TokenSearch.close
        def order(resident,slot,observation,nonce,budget,boss,buttons):
            root_order.update(np.asarray([slot,nonce,budget,len(buttons),*buttons],dtype="<i8").tobytes())
            return request(resident,slot,observation,nonce,budget,boss,buttons)
        def close_search(search):
            rank_rng.append(search.random.bit_generator.state)
            return closing(search)
        def capture(model, games, observations, *args, **kwargs):
            data = collect(model,games,observations,*args,**kwargs)
            checks.update({k:v for k,v in data[1].items() if k.startswith("joined_") or k=="device_ordered_roots"})
            rngs.extend(g.bit_generator.state for g in args[5])
            pending.update((id(game),(i,obs)) for i,(game,obs) in enumerate(zip(games,observations,strict=True)))
            return data
        def verify(game):
            if id(game) in pending:
                i, obs = pending.pop(id(game))
                snapshot = game.snapshot(obs)
                digest = observation_digest(game.restore(snapshot))
                assert digest == snapshot["visible_observation_sha256"]
                final[i] = digest
            close(game)
        scope.enter_context(patch.object(bench,"collect_tokens",capture))
        scope.enter_context(patch.object(bench.Session,"close",verify))
        scope.enter_context(patch.object(owner.ResidentGames,"request",order))
        scope.enter_context(patch.object(TokenSearch,"close",close_search))
        result = bench.run(cp,horizon,policy,chunks,labels,4,False)
    assert not pending and len(final) == len(cp["games"])
    end = hashlib.sha256(json.dumps([final[i] for i in range(len(final))]).encode()).hexdigest()
    rng = hashlib.sha256(json.dumps(rngs,sort_keys=True).encode()).hexdigest()
    output = {k:result[k] for k in ("hashes","ends","work","real_actions","optimizer_updates")}
    assert len(rank_rng) == 1
    output.update(final_observations=end, rng=rng, rank_rng=rank_rng[0], root_order=root_order.hexdigest())
    return dict(mode=mode,policy=policy,seconds=result["sample_seconds"],checked=checks,output=output)


def main():
    cpfile, out, steps, schedule = sys.argv[1:]
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp = torch.load(cpfile,map_location="cpu",weights_only=False)
    assert cp["round"] == 568 and len(cp["games"]) == 128
    if alternate := os.environ.get("STS_EXTRA_COHORT"):
        extra = torch.load(alternate,map_location="cpu",weights_only=False)
        assert extra["round"] == 569 and extra["rank"] == cp["rank"] and len(extra["games"]) == 128
        cp["games"] += extra["games"]
        cp["rng"] = [*cp["rng"][:-2], *extra["rng"][:-2], *cp["rng"][-2:]]
        for key in ("balances","starts"):
            cp[key] = np.concatenate((cp[key],extra[key]))
        cp["signature"]["config"]["slots"] = len(cp["games"])
    chunks, labels = [], []
    record = dict(rank=cp["rank"],horizon=int(steps),runs=[])
    for mode, policy in json.loads(schedule):
        row = run(cp,int(steps),mode,policy,chunks,labels)
        actual = row.pop("output")
        if "reference" not in record:
            assert (mode == "ordinary" or os.environ.get("STS_SINGLE_MEASUREMENT") == "1") and policy == "normal"
            record["reference"] = actual
        row["differences"] = [k for k,v in actual.items() if record["reference"][k] != v]
        record["runs"].append(row)
        tmp = Path(out).with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(out)
        print(mode,policy,row["seconds"],row["differences"],row["checked"],flush=True)
        if row["differences"]:
            raise RuntimeError(row["differences"])


if __name__ == "__main__":
    main()
