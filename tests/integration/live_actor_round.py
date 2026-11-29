"""Run the frozen combat teacher and real game commit from live CUDA rule notifications."""

import ctypes as ct
from contextlib import ExitStack
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import gpu_search_bridge
import numpy as np
import torch

import settled_exit_round as settled
from check_training_program_gpu import Module
from sts2.decision.upper_tokens import EXIT
from sts2.search import paired_roots
from sts2.search import root_totals
from sts2.search.device_loop import DeviceLoop


P, Int, U = ct.c_void_p, ct.c_int, ct.c_uint64


class Rows(ct.Structure):
    _fields_ = [("owners", Int)] + [
        (key, P)
        for key in (
            "layout",
            "leaves",
            "settled",
            "phase",
            "mean",
            "visits",
            "selected",
            "posted",
            "bell",
        )
    ]


def address(x):
    return x.data_ptr() if isinstance(x, torch.Tensor) else x


def array(values):
    return torch.as_tensor(values, device="cuda")


def zeros(shape, dtype=torch.int32):
    return torch.zeros(shape, device="cuda", dtype=dtype)


def call(fn, *args, stream=None):
    rc = fn(
        *(address(x) for x in args), (stream or torch.cuda.current_stream()).cuda_stream
    )
    if rc:
        raise RuntimeError(f"{fn.__name__} returned CUDA error {rc}")


class LiveActor(settled.Settled):
    def __init__(self, cp, site, observer, live, audit, acting_tape):
        super().__init__(cp, site, observer)
        self.api = ct.CDLL(str(site / "actor_queue.so"))
        for name, signature in {
            "Bind": [P, Rows, P],
            "Terminals": [P] * 7 + [Int, Int, P],
            "Offer": [P, Int, P],
            "Create": [ct.POINTER(P), P, P, P],
            "Destroy": [P],
            "Open": [P, P, P, P],
            "Close": [P, P, P],
            "Flush": [P, P],
            "Inputs": [P, Int, P, P, P, P, P],
            "Choose": [P, Int, P, P, P, P, P, U, P, P, P, P, P, P, P, P],
            "Committed": [P, P, P],
        }.items():
            getattr(self.api, "stsActor" + name).argtypes = signature
        self.live = live
        self.board = zeros(ct.sizeof(Rows), torch.uint8)
        self.actor_stream = torch.cuda.Stream()
        # This regression replays archived decisions. Keep their tickets on the
        # device for the entire run, independently addressable by game and step.
        tickets = np.empty((768, self.owners), np.uint64)
        for lane, state in enumerate(cp["rng"][: self.owners]):
            gen = np.random.default_rng()
            gen.bit_generator.state = state
            tickets[:, lane] = gen.bit_generator.random_raw(len(tickets))
        self.archive_tickets = array(tickets.view(np.int64))
        self.graph = None
        self.history = []
        self.arena = None
        self.handle = P()
        self.previous = None
        self.copied = 0
        self.audit = audit
        self.acting_tape = acting_tape

    def verify_successors(self):
        if self.previous is None:
            return
        slots, battles = self.previous
        self.previous = None
        previous = dict(zip(slots, battles, strict=True))
        if not self.audit:
            return previous
        # Compare the complete debug snapshot, including any unexecuted effects
        # in a finished fight. The exitBattle transfer omits that dead queue.
        memories, headers, legal = self.arena.snapshot(slots)
        for i, (length, queued, _, state, outcome, choices) in enumerate(
            headers.tolist()
        ):
            native = gpu_search_bridge.State(battles[i])
            expected = native.snapshot()
            assert (queued, state, outcome) == (
                expected["queue_size"],
                expected["input_state"],
                expected["outcome"],
            )
            assert np.array_equal(
                legal[i, :choices], np.asarray(native.actions(), np.uint32)
            )
            assert np.array_equal(
                memories[i, :length], np.asarray(expected["words"], np.uint64)
            ), (
                "real successor",
                len(self.history),
                slots[i],
                queued,
                outcome,
                length,
                len(expected["words"]),
            )
        return previous

    def connect_games(self, arena, slots, games, requests):
        # The same live arena is the source of the search pool's device-to-device
        # root copy. Send the completed GPU state into the next real search.
        old = self.verify_successors() or {}
        if self.arena is None:
            self.arena = arena
            self.module_live = Module(self.live, ["rollout_commit_combat"])
            self.prefix = zeros(self.owners)
        assert self.arena is arena
        keep = {int(s) for s in slots if s in old and old[s] is games[s].env.thick.bc}
        arena.drop(sorted(set(old) - keep))
        self.continued = len(keep)
        entering = {
            int(s): requests[i]["snapshot"]
            for i, s in enumerate(slots)
            if s not in keep
        }
        arena.load(entering)
        ordered = list(map(int, slots))
        expected = [requests[i]["prefix"] for i in range(len(slots))]
        new = [i for i, s in enumerate(ordered) if s in entering]
        if new:
            self.prefix[array(np.array([ordered[i] for i in new], np.int64))] = array(
                np.array([expected[i] for i in new], np.int32)
            )
        assert self.prefix[ordered].tolist() == expected
        revisions = arena.revisions[ordered].tolist()
        for owner, (slot, revision) in enumerate(zip(ordered, revisions, strict=True)):
            epoch = arena.versions[slot][0]
            arena.versions[slot] = (epoch, revision)
            request = requests[owner]
            request["mirror"] = (slot, epoch, revision)
            # Some archived validators still read the snapshot header. No host
            # battle words are available at the search pool's submission point.
            request["snapshot"] = dict(request["snapshot"], words=())
            request["mirror_state"] = {
                k: request["snapshot"][k] for k in ("input_state", "outcome")
            }
        self.previous = ordered, [games[s].env.thick.bc for s in ordered]

    def begin(self, pool, search):
        fresh = self.current is not search.exits
        super().begin(pool, search)
        if not fresh:
            return
        slots, orders, budgets, offsets, requests, games, obs = self.input
        self.slots = list(map(int, slots))
        n = len(slots)
        self.n = n
        combat = np.flatnonzero(
            (obs["phase"][:, 0] == EXIT) & ~obs["combat_exit_anchor"].any(1)
        )
        pos = {int(slot): i for i, slot in enumerate(combat)}
        self.dest = array(np.array([(s, pos[s]) for s in slots], np.int32))
        layout = np.zeros((n, 201), np.int32)
        bits = np.full((self.owners, 198), -1, np.int32)
        for owner, (s, buttons) in enumerate(zip(slots, orders, strict=True)):
            layout[owner, :3] = offsets[owner], budgets[owner], len(buttons)
            layout[owner, 3 : 3 + len(buttons)] = buttons
            bits[s, buttons] = np.asarray(
                requests[owner]["action_bits"], np.uint32
            ).view(np.int32)
        self.layout = array(layout)
        self.settled, self.phase, self.selected = (zeros(n) for _ in range(3))
        self.means, self.visits = zeros((n, 198), torch.float32), zeros((n, 198))
        self.posted = zeros(4)
        rows = Rows(
            n,
            *(
                address(x)
                for x in (
                    self.layout,
                    search.values,
                    self.settled,
                    self.phase,
                    self.means,
                    self.visits,
                    self.selected,
                    self.posted,
                )
            ),
            None,
        )
        call(self.api.stsActorBind, self.board, rows)
        self.count, self.jobs = zeros(1), zeros((n, 2), torch.int64)
        self.buttons = torch.full((self.owners,), -1, device="cuda", dtype=torch.int32)
        self.behavior = zeros((n, 198), torch.float32)
        self.cursors = zeros((self.owners, 2), torch.int64)
        self.ordinal = search.steps - 1
        self.cursors[:, 1].fill_(self.ordinal)
        self.mailboxes = zeros(self.owners, torch.int64)
        self.boundary_words = torch.empty((self.owners, 8192), device="cuda", dtype=torch.int64)
        self.boundary_headers = torch.empty((self.owners, 5), device="cuda", dtype=torch.int32)
        self.bits = array(bits)
        self.moved, self.outcomes = zeros(self.owners), zeros(self.owners)
        self.tickets = self.archive_tickets[self.ordinal]
        self.part = {k: array(v[combat]) for k, v in obs.items()}
        self.part["search_mean"] = zeros((len(combat), 198), torch.float32)
        self.part["search_seen"] = zeros((len(combat), 198), torch.bool)
        # Model rows retain the archived teacher's exact shapes and within-group order.
        # This fixture deliberately includes the cost of rebuilding the prepared model graph.
        self.actor_stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(self.actor_stream),
            torch.autocast("cuda", enabled=False),
        ):
            self.prepared = search.teacher.prepare_rollout_combat(self.part)
            if self.acting_tape is None:
                self.final_logits, self.final_values = search.teacher._combat(
                    self.part, prepared=self.prepared
                )
            else:
                # The frozen acting model has one canonical result per game and
                # decision. Ready packets need not follow the recording order.
                saved_slots, logits, values = self.acting_tape[self.ordinal]
                assert np.array_equal(combat, saved_slots)
                self.final_logits, self.final_values = logits.clone(), values.clone()
            assert (
                self.final_logits.is_contiguous() and self.final_values.is_contiguous()
            )
            assert self.final_logits.dtype == self.final_values.dtype == torch.float32
            self.graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(self.graph, stream=self.actor_stream):
                self.capture_actor(search.teacher, combat)
        self.handle = P()
        rc = self.api.stsActorCreate(
            ct.byref(self.handle),
            self.board.data_ptr(),
            self.graph.raw_cuda_graph(),
            self.actor_stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(
                f"creating the combat actor graph returned CUDA error {rc}"
            )
        torch.cuda.current_stream().wait_stream(self.actor_stream)
        self.bells = []

    def capture_actor(self, teacher, combat):
        call(
            self.api.stsActorInputs,
            self.board,
            self.n,
            self.dest,
            self.part["search_mean"],
            self.part["search_seen"],
            self.count,
        )
        if self.acting_tape is None:
            logits, val = teacher._combat(self.part, prepared=self.prepared)
        else:
            _, logits, val = self.acting_tape[self.ordinal]
        full = logits.new_zeros((self.owners, 198))
        full.index_copy_(0, self.combat_index, logits)
        lp = full.float().log_softmax(1).index_select(0, self.combat_index)
        call(
            self.api.stsActorChoose,
            self.board,
            self.n,
            self.dest,
            lp,
            logits,
            val.flatten().float(),
            self.tickets,
            self.ordinal,
            self.jobs,
            self.count,
            self.buttons,
            self.behavior,
            self.final_logits,
            self.final_values,
            self.mailboxes,
        )
        self.module_live.launch(
            "rollout_commit_combat",
            [
                self.jobs,
                self.count,
                self.arena.arena,
                self.cursors,
                self.prefix,
                self.bits,
                self.buttons,
                self.arena.revisions,
                self.moved,
                self.outcomes,
                self.mailboxes,
                self.boundary_words,
                self.boundary_headers,
            ],
            grid=self.n,
            threads=2,
        )
        call(self.api.stsActorCommitted, self.board, self.count)

    def collect(self):
        super().collect()
        p = self.pool
        call(
            self.api.stsActorTerminals,
            self.board,
            self.roots,
            p.root_generation,
            p.budgets,
            p.root_done,
            p.outcomes,
            p.step_status,
            p.m,
            p.budget_cap,
        )

    def read_previous(self):
        super().read_previous()
        call(self.api.stsActorOffer, self.board, self.owners, stream=self.stream)

    def serve(self, original, loop):
        bell = zeros(1)
        self.bells.append(bell)
        rc = self.api.stsActorOpen(
            self.handle,
            bell.data_ptr(),
            torch.cuda.current_stream().cuda_stream,
            self.actor_stream.cuda_stream,
        )
        if rc:
            raise RuntimeError(f"arming the combat actor returned CUDA error {rc}")
        original(loop)
        call(self.api.stsActorClose, self.handle, bell)

    def finish(self, exits, values):
        distinct = super().finish(exits, values)
        call(self.api.stsActorOffer, self.board, self.n)
        self.actor_stream.wait_stream(torch.cuda.current_stream())
        call(self.api.stsActorFlush, self.handle, stream=self.actor_stream)
        torch.cuda.current_stream().wait_stream(self.actor_stream)
        posted, committed, early, model_calls = self.posted.tolist()
        assert posted == committed == self.n and self.phase.tolist() == [2] * self.n
        assert self.cursors[self.slots, 1].tolist() == [self.ordinal + 1] * self.n
        self.history.append(
            dict(
                slots=self.slots,
                actions=self.buttons[self.slots].tolist(),
                roots=posted,
                continued=self.continued,
                model_calls=model_calls,
                model_rows=model_calls * len(self.combat_index),
                early=early,
                transitions=int(self.moved.sum()),
                windows=len(self.bells),
                behavior=self.behavior.cpu(),
                value=self.final_values.flatten()
                .index_select(0, self.dest[:, 1].long())
                .cpu(),
            )
        )
        assert self.api.stsActorDestroy(self.handle) == 0
        self.handle = P()
        if self.audit and len(self.history) % 128 == 0:
            print(
                "verified actor decisions through step", len(self.history), flush=True
            )
        return distinct

    def close(self):
        super().close()
        if self.handle:
            self.api.stsActorDestroy(self.handle)
        if self.arena:
            self.module_live.close()


def trial(
    cp, site, observer, ref, live, audit, *, acting_tape=None, chunks=None, labels=None
):
    actor = LiveActor(cp, site, observer, live, audit, acting_tape)
    submit, run_loop = paired_roots.RootQueue.submit, DeviceLoop.run
    launch = settled.BattlePool.launch
    collect = settled.bench.collect_tokens

    def request(queue, requests, send):
        env = inspect.currentframe().f_back.f_locals
        actor.connect_games(
            env["self"].pool.mirror, env["slots"], env["games"], requests
        )
        actor.input = tuple(
            env[k] for k in ("slots", "all_buttons", "budgets", "offsets")
        ) + (requests, env["games"], env["observation"])
        obs = env["observation"]
        actor.combat_index = array(
            np.flatnonzero(
                (obs["phase"][:, 0] == EXIT) & ~obs["combat_exit_anchor"].any(1)
            )
        )
        return submit(queue, requests, send)

    def search_launch(pool, name, tensors, ints=(), *args, **kwargs):
        if name == "battle_copy":
            assert tensors[0].data_ptr() == actor.arena.arena.data_ptr()
            actor.copied += int(ints[0])
        if name == "stream_load":
            raise AssertionError("host snapshot at search admission")
        return launch(pool, name, tensors, ints, *args, **kwargs)

    def choose(logp, chosen):
        step = actor.history[-1]
        slots = step["slots"]
        assert np.array_equal(
            logp[slots].view(np.int32), step["behavior"].numpy().view(np.int32)
        ), ("real behavior", len(actor.history))
        assert np.array_equal(chosen[slots], step["actions"]), (
            "sampled buttons",
            len(actor.history),
        )
        chosen[slots] = step["actions"]
        step["used"] = True
        return chosen

    original = inspect.unwrap(collect)
    source = inspect.getsource(original)
    marker = '        if replay_actions is not None:\n            stats["proposal_agreement"]'
    assert source.count(marker) == 1
    scope = dict(original.__globals__, choose_native=choose)
    exec(
        compile(
            source.replace(
                marker, "        actions = choose_native(host, actions)\n" + marker
            ),
            inspect.getfile(original),
            "exec",
        ),
        scope,
    )
    archived_collect = scope[original.__name__]

    def collecting(*args, **kw):
        teacher = args[0].teacher
        forward, independent_combat = teacher.rollout_forward, teacher._combat

        def published(part, *, prepared):
            if audit or acting_tape is not None:
                # During fixed replay this consumes the original teacher-tape
                # label at its canonical position. No network runs in replay.
                expected = independent_combat(part, prepared=prepared)
                if audit:
                    for x, y in zip(
                        expected, (actor.final_logits, actor.final_values), strict=True
                    ):
                        assert torch.equal(x.view(torch.int32), y.view(torch.int32)), (
                            "combat readout",
                            len(actor.history),
                        )
            return actor.final_logits, actor.final_values

        def final_forward(*args, **kwargs):
            with patch.object(teacher, "_combat", published):
                return forward(*args, **kwargs)

        with patch.object(teacher, "rollout_forward", final_forward):
            data = archived_collect(*args, **kw)
        actor.arena.drop(list(actor.verify_successors()))
        buf = data[0]
        for i, step in enumerate(actor.history):
            slots = step["slots"]
            assert step.pop("used") and np.array_equal(
                buf.actions[i, slots], step.pop("actions")
            )
            assert np.array_equal(
                buf.values[i, slots].view(np.int32),
                step.pop("value").numpy().view(np.int32),
            )
            del step["behavior"], step["slots"]
        return data

    def delivered(values, offsets, buttons, budgets):
        assert len(budgets) == actor.n
        counts = np.minimum(budgets, [len(row) for row in buttons])
        owners = np.repeat(np.arange(actor.n), counts)
        ids = np.concatenate([row[:n] for row, n in zip(buttons, counts, strict=True)])
        index = array(owners * 198 + ids)
        return (
            owners,
            ids,
            actor.visits.flatten().index_select(0, index).cpu().numpy(),
            actor.means.flatten().index_select(0, index).cpu().numpy(),
        )

    with ExitStack() as stack:
        stack.enter_context(patch.object(settled, "Settled", return_value=actor))
        stack.enter_context(patch.object(paired_roots.RootQueue, "submit", request))
        stack.enter_context(patch.object(settled.BattlePool, "launch", search_launch))
        stack.enter_context(
            patch.object(DeviceLoop, "run", lambda loop: actor.serve(run_loop, loop))
        )
        stack.enter_context(patch.object(settled.bench, "collect_tokens", collecting))
        stack.enter_context(patch.object(root_totals, "action_means", delivered))
        result = settled.run(
            cp,
            site,
            observer,
            ref,
            audit=audit,
            mode="normal" if acting_tape is None else "replay",
            chunks=chunks,
            labels=labels,
        )
    assert (
        len(actor.history) == 768
        and sum(d["roots"] for d in actor.history)
        == result["output"]["work"]["search_roots"]
    )
    result["decisions"] = actor.history
    assert actor.copied == result["output"]["work"]["search_roots"]
    result["device_root_copies"] = actor.copied
    print(
        "native actor",
        {key: sum(s[key] for s in actor.history) for key in actor.history[0]},
        flush=True,
    )
    return result


def record_actors(cp, chunks, labels):
    tape = []
    collect = settled.bench.collect_tokens

    def recording(*args, **kwargs):
        teacher = args[0].teacher
        forward, combat = teacher.rollout_forward, teacher._combat

        def acting(obs, screens, inverse, ready):
            def record(part, *, prepared):
                logits, value = combat(part, prepared=prepared)
                screen = next(i for i, (s, _) in enumerate(screens) if s == EXIT)
                start = sum(n for _, n in screens[:screen])
                slots = torch.where(
                    (inverse >= start) & (inverse < start + len(logits))
                )[0]
                tape.append((slots.cpu().numpy(), logits.detach(), value.detach()))
                return logits, value

            with patch.object(teacher, "_combat", record):
                return forward(obs, screens, inverse, ready)

        with patch.object(teacher, "rollout_forward", acting):
            return collect(*args, **kwargs)

    with patch.object(settled.bench, "collect_tokens", recording):
        result = settled.bench.run(cp, 768, "record", chunks, labels, 4, False)
    assert len(tape) == 768
    return result, tape


def main():
    checkpoint, observer, reference, live = map(Path, sys.argv[1:5])
    cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
    site = Path(__file__).resolve().parent
    ref = json.loads(reference.read_bytes())
    fixed = "--fixed" in sys.argv[5:]
    path = site / "result.json"
    if fixed:
        chunks, labels = [], []
        recording, acting_tape = record_actors(cp, chunks, labels)
        assert settled.outputs(recording) == ref["output"]
        result = dict(rank=cp["rank"], round=cp["round"], output=ref["output"])
    else:
        result = trial(cp, site, observer, ref, live, True)
    variants = ["original", "device"] if not cp["rank"] else ["device", "original"]
    if fixed:
        variants += variants[::-1]
    result["runs"] = []
    path.write_text(json.dumps(result))
    for variant in variants:
        if variant == "device":
            report = trial(
                cp,
                site,
                observer,
                ref,
                live,
                False,
                **(
                    dict(acting_tape=acting_tape, chunks=chunks, labels=labels)
                    if fixed
                    else {}
                ),
            )
        else:
            source = settled.bench.run(
                cp,
                768,
                "replay" if fixed else "normal",
                chunks if fixed else [],
                labels if fixed else [],
                4,
                False,
            )
            report = dict(
                output=settled.outputs(source),
                seconds=source["sample_seconds"],
                wall=source["wall_seconds"],
            )
        assert report["output"] == ref["output"]
        report["variant"] = variant
        report["mode"] = "replay" if fixed else "normal"
        result["runs"].append(report)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result))
        tmp.replace(path)
        print(variant, report["seconds"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    main()
