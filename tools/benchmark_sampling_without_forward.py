"""Replay the production entity search from a training checkpoint, without optimizer steps.

The reference timer surrounds collect_tokens, including its CUDA completion. Loading
the checkpoint and opening/closing the search pool are outside every mode's timer.
"""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import ExitStack, contextmanager
import ctypes
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch
import triton
import triton.language as tl

from sts2.decision.upper_tokens import TokenMemory
from sts2.learning.token_ppo import TokenAgent, TokenConfig
from sts2.learning.token_rollout import collect_tokens
from sts2.search import shared_policy
from sts2.search.combo_model import GraphScorer
from sts2.search.frame_modules import FrameModules
from sts2.search.frame_pipeline import FramePipeline
from sts2.search.step_pipeline import StepPipeline
from sts2.search.token_search import TokenSearch
from sts2.session import Session


@contextmanager
def use_observer(path, *, split_decisions=False, carry_relics=False, branch_inputs=False):
    if path is None:
        yield
        return
    from sts2.search.run_device import check, lib, ptr

    with path.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    old_load = FrameModules.load
    def load(modules, layout, deck, schema):
        old_load(modules, layout, deck, schema)
        if branch_inputs:
            modules.bind_branch_observer(path, checksum, layout, allow_dense_mask=True)
            return
        if "training_policy_inputs" not in modules.functions:
            raise ValueError("the paired control must use the same policy input ABI")
        handle = ptr()
        check(lib.cuModuleLoad(ctypes.byref(handle), str(path).encode()), "load paired observer")
        modules.handles.append(handle)
        symbols = (("decision_normal_rows", "decision_exception_rows") if split_decisions
                   else ("training_chain_inputs",) if carry_relics else ("training_policy_inputs",))
        for name in ("successor_layout", *symbols):
            fn = ptr()
            check(lib.cuModuleGetFunction(ctypes.byref(fn), handle, name.encode()), name)
            modules.functions[name] = fn
        sizes = torch.empty(2, dtype=torch.int64, device="cuda")
        modules.launch("successor_layout", [sizes], [], 1, threads=1)
        if sizes.tolist() != list(layout):
            raise ValueError("paired observer has incompatible battle and action sizes")
        label = "split_decisions" if split_decisions else "chain_relics" if carry_relics else "public_facts_inputs"
        modules.identity[label] = {"sha256": checksum}

    with ExitStack() as stack:
        stack.enter_context(patch.object(FrameModules, "load", load))
        if split_decisions:
            allocate = FramePipeline.allocate
            launch = FrameModules.launch

            def allocate_queue(frame, key):
                allocate(frame, key)
                frame.modules.exception_rows = frame.buffers["live"].new_empty(frame.F + 1)

            def launch_decision(modules, name, tensors, ints, grid, **kwargs):
                if name != "training_decision":
                    return launch(modules, name, tensors, ints, grid, **kwargs)
                queue = modules.exception_rows
                queue[:1].zero_()
                arrays = [*tensors, queue]
                # Original grid is one thread per row, 32 threads per block.
                # The common writer uses four warps per block, one warp per row.
                launch(modules, "decision_normal_rows", arrays, ints, grid * 8, threads=128)
                launch(modules, "decision_exception_rows", arrays, ints, grid, threads=32)

            stack.enter_context(patch.object(FramePipeline, "allocate", allocate_queue))
            stack.enter_context(patch.object(FrameModules, "launch", launch_decision))
        if carry_relics:
            allocate = FramePipeline.allocate
            launch = FrameModules.launch

            def allocate_carried(frame, key):
                allocate(frame, key)
                pool = frame.pool
                state = torch.zeros((pool.n, 2, 400), dtype=torch.uint8, device=pool.arena.device)
                frame.modules.carried_relics = (pool.arena, state, pool.root_generation)
                frame.modules.carried_input_builds = 0

            def launch_carried(modules, name, tensors, ints, grid, **kwargs):
                if name == "training_policy_inputs":
                    arena, state, generations = modules.carried_relics
                    if tensors[0] is arena:
                        modules.carried_input_builds += 1
                        return launch(modules, "training_chain_inputs", [*tensors, state, generations], ints, grid, **kwargs)
                return launch(modules, name, tensors, ints, grid, **kwargs)

            stack.enter_context(patch.object(FramePipeline, "allocate", allocate_carried))
            stack.enter_context(patch.object(FrameModules, "launch", launch_carried))
        yield


@triton.jit
def _scores(
    META,
    SCORES,
    DISPATCH,
    SUMMARY,
    ALLOC,
    CUR,
    MAP,
    TAPE,
    ROW_CAP: tl.constexpr,
    SCORE_CAP: tl.constexpr,
    RECORD: tl.constexpr,
    B: tl.constexpr,
    A: tl.constexpr,
):
    n = tl.load(DISPATCH)
    rows = tl.load(CUR)
    scores = tl.load(CUR + 1)
    frame_scores = tl.load(ALLOC)
    if (
        (n > 0)
        & (tl.load(SUMMARY + 2) == 0)
        & (rows + n <= ROW_CAP)
        & (scores + frame_scores <= SCORE_CAP)
    ):
        for base in range(tl.program_id(0) * B, n, tl.num_programs(0) * B):
            ix = base + tl.arange(0, B)
            num = tl.load(META + ix * 4, ix < n, 0)
            start = tl.load(META + ix * 4 + 2, ix < n, 0)
            if RECORD:
                tl.store(MAP + rows + ix, start, ix < n)
                saved = start
            else:
                saved = tl.load(MAP + rows + ix, ix < n, 0)
            for col in range(0, tl.max(num, 0), A):
                a = col + tl.arange(0, A)
                live = (num[:, None] > 1) & (a[None, :] < num[:, None])
                old = SCORES + start[:, None] + a[None, :]
                new = TAPE + scores + saved[:, None] + a[None, :]
                valid = (
                    live
                    & (saved[:, None] >= 0)
                    & (saved[:, None] + a[None, :] < frame_scores)
                )
                if RECORD:
                    tl.store(new, tl.load(old, valid, 0.0), valid)
                else:
                    tl.store(old, tl.load(new, valid, 0.0), valid)


@triton.jit
def _advance(DISPATCH, SUMMARY, ALLOC, CUR):
    n = tl.load(DISPATCH)
    if (n > 0) & (tl.load(SUMMARY + 2) == 0):
        tl.store(CUR, tl.load(CUR) + n)
        tl.store(CUR + 1, tl.load(CUR + 1) + tl.load(ALLOC))


@triton.jit
def _count_choices(META, COUNT, TOTAL):
    row = tl.program_id(0) * 256 + tl.arange(0, 256)
    n = tl.load(COUNT)
    v = tl.load(META + row * 4, row < n, 0)
    tl.atomic_add(TOTAL + 4, tl.sum((v > 1).to(tl.int32), 0), sem="relaxed")


class BranchTape:
    """One resident chunk. Allocation order in the native observer can vary between identical runs."""

    def __init__(self, chunks, mode, chunk_steps):
        self.chunks, self.mode, self.chunk_steps = chunks, mode, chunk_steps
        self.cursor = torch.zeros(2, dtype=torch.int32, device="cuda")
        self.row_map = self.cursor.new_empty(chunk_steps * 2**20)
        self.scores = torch.empty(chunk_steps * 2**22, device="cuda")
        self.valid = None
        self.index = 0
        self.io_seconds = 0.0

    def transfer(self, fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        self.io_seconds += time.perf_counter() - start

    def begin(self):
        def load():
            self.cursor.zero_()
            if self.mode != "record":
                rows, scores = self.chunks[self.index]
                self.valid = (len(rows), len(scores))
                self.row_map[: len(rows)].copy_(rows)
                self.scores[: len(scores)].copy_(scores)

        self.transfer(load)

    def finish(self):
        def flush():
            nr, ns = self.cursor.tolist()
            if nr > len(self.row_map) or ns > len(self.scores):
                raise ValueError(f"branch tape overflow: {(nr, ns)}")
            if self.mode == "record":
                self.chunks.append((self.row_map[:nr].cpu(), self.scores[:ns].cpu()))
            elif self.valid != (nr, ns):
                raise ValueError(
                    f"branch tape counts changed: {self.valid} vs {(nr, ns)}"
                )

        self.transfer(flush)
        self.index += 1

    def copy(self, pool, buffers, grid):
        _scores[(grid,)](
            pool.meta,
            pool.scores,
            buffers["dispatch"],
            buffers["summary"],
            pool.allocator,
            self.cursor,
            self.row_map,
            self.scores,
            len(self.row_map),
            len(self.scores),
            self.mode == "record",
            16,
            16,
        )
        _advance[(1,)](
            buffers["dispatch"], buffers["summary"], pool.allocator, self.cursor
        )


def instrument(stack, search, tape, teacher_rows, mode, horizon):
    without_forward = mode in ("replay", "rules", "empty_relics")
    teacher = search.teacher
    sample = search.sample_with_timings

    def timed_sample(games, obs):
        step = search.steps
        if step % tape.chunk_steps == 0:
            tape.begin()
        value = sample(games, obs)
        if (step + 1) % tape.chunk_steps == 0 or step + 1 == horizon:
            tape.finish()
        return value

    # collect_tokens uses the bound method identity to enable overlapped real environments.
    stack.enter_context(
        patch.object(
            search,
            "sample_with_timings",
            MethodType(lambda _, g, o: timed_sample(g, o), search),
        )
    )

    finish = FramePipeline.finish_branch_scores

    def replay_scores(frame, rows):
        n = min(rows, frame.model.sms * 12)
        if mode == "record":
            finish(frame, rows)
        tape.copy(frame.pool, frame.buffers, n)
        if mode not in ("record", "rules"):
            finish(frame, rows)

    stack.enter_context(patch.object(FramePipeline, "finish_branch_scores", replay_scores))
    if without_forward:
        stack.enter_context(
            patch.object(GraphScorer, "execute", lambda self, *a, **kw: None)
        )
    if mode == "empty_relics":
        allocate = FramePipeline.allocate
        training_inputs = FramePipeline.training_inputs

        def allocate_empty_relics(frame, key):
            allocate(frame, key)
            if "training_policy_inputs" not in frame.modules.functions:
                raise ValueError("relic timing requires the training policy input kernel")
            frame.buffers["replay_empty_relics"] = torch.zeros_like(frame.pool.root_relics)

        def inputs_with_empty_relics(frame, roots, rows):
            # Only the student's projection receives empty IDs. Keep the actual
            # inventory for rules, teacher leaf values and real game decisions.
            with patch.object(frame.pool, "root_relics", frame.buffers["replay_empty_relics"]):
                training_inputs(frame, roots, rows)
            frame.counts["relic_diagnostic_input_builds"] += 1

        stack.enter_context(patch.object(FramePipeline, "allocate", allocate_empty_relics))
        stack.enter_context(patch.object(FramePipeline, "training_inputs", inputs_with_empty_relics))
    if mode == "rules":
        # This separate ablation keeps native legal action generation, selection,
        # simulator rules and completion. The main replay retains all input work.
        launch = FrameModules.launch

        def rule_launch(modules, name, tensors, ints, grid, **kwargs):
            if name in {"pack_short", "pack_deck_encoded", "training_policy_inputs", "training_plan_inputs",
                        "branch_live_vectors", "branch_live_input_view"}:
                pool = search.pool
                w = pool.frame_pipeline.buffers
                _count_choices[(triton.cdiv(pool.frame_pipeline.launch_rows, 256),)](
                    pool.meta, w["dispatch"], w["totals"]
                )
                return
            if name in {"deck_mask_features", "pack_medium", "pack_long", "training_encode_tokens"}:
                return
            return launch(modules, name, tensors, ints, grid, **kwargs)

        stack.enter_context(patch.object(FrameModules, "launch", rule_launch))
        stack.enter_context(
            patch.object(shared_policy, "prepare", lambda *args, **kw: None)
        )

    count = [0]
    original_read, head = teacher._state_readouts, teacher.policy_head.forward

    def read(states, actions=None, *, capture=False, prefix=None):
        if capture or teacher.value_token is None:
            raise ValueError("this replay requires the production value-token rollout")
        label = (
            len(states),
            tuple(states[0].present.shape),
            None if actions is None else tuple(actions.present.shape),
        )
        if not without_forward:
            v, encoded, _, _ = original_read(
                states, actions, capture=capture, prefix=prefix
            )
            logits = head(encoded) if encoded is not None else None
            if mode == "record":
                teacher_rows.append(
                    (label, v.detach(), None if logits is None else logits.detach())
                )
        if mode != "record":
            saved_label, v, logits = teacher_rows[count[0]]
            if label != saved_label:
                raise ValueError(
                    f"teacher input layout changed at {count[0]}: {label} vs {saved_label}"
                )
        count[0] += 1
        return v, logits, None, None

    stack.enter_context(patch.object(teacher, "_state_readouts", read))
    stack.enter_context(
        patch.object(teacher.policy_head, "forward", lambda logits: logits)
    )
    if without_forward:

        def prefix(obs, phase):
            state, _ = teacher._state(obs, phase)
            n, length, width = state.vectors.shape
            heads = teacher.layers[0].heads
            zero = state.vectors.new_zeros(()).expand(n, heads, length, width // heads)
            return teacher._make_prefix(
                obs,
                phase,
                TokenMemory([(zero, zero)] * len(teacher.layers), state.present),
                None,
            )

        def project(cache):
            memory = []
            for i, projection in zip(
                search.student.teacher_layers, search.student.keys, strict=True
            ):
                key = cache.layers[i][0]
                z = key.new_zeros(()).expand(*key.shape[:-1], projection.out_features)
                memory.append((z, z))
            return TokenMemory(memory, cache.present)

        stack.enter_context(patch.object(teacher, "prepare_prefix", prefix))
        stack.enter_context(patch.object(search.student, "_project", project))
    return count


def profile_live_chains(stack, groups):
    """Use the existing host receipt to count useful work and elapsed time per submission."""
    tick = StepPipeline.tick

    def measured(frame, *, deferred=False, steps=1):
        pool = frame.pool
        active = pool.active_count
        before = pool.step_last.copy()
        started = time.perf_counter()
        finish = tick(frame, deferred=deferred, steps=steps)

        def account():
            after = pool.step_last
            bound = next((n for n in (256, 2048, 8192, 32768) if active <= n), None)
            group = groups[str(bound) if bound else "above_32768"]
            group.update(
                submissions=1,
                seconds=time.perf_counter() - started,
                rows=after[6] - before[6],
                frames=after[14] - before[14],
            )

        if not deferred:
            account()
            return

        def completed():
            finish()
            account()

        return completed

    stack.enter_context(patch.object(StepPipeline, "tick", measured))


def run(checkpoint, horizon, mode, chunks, labels, chunk_steps, profile_load):
    cfg = replace(TokenConfig(**checkpoint["signature"]["config"]), horizon=horizon)
    signature = checkpoint["signature"]
    if not signature.get("split_targets") or not signature.get("value_token"):
        raise ValueError("expected a split-target teacher with a dedicated value token")
    if checkpoint["round"] + 1 < cfg.anchor_round:
        raise ValueError("the next production rollout has not enabled search yet")
    games = [Session(None, split_targets=True) for _ in checkpoint["games"]]
    board = [
        game.restore(s) for game, s in zip(games, checkpoint["games"], strict=True)
    ]
    model = (
        TokenAgent.from_checkpoint(games[0].env.observation_space, checkpoint)
        .cuda()
        .eval()
    )
    rng = [np.random.default_rng() for _ in checkpoint["rng"]]
    for gen, state in zip(rng, checkpoint["rng"], strict=True):
        gen.bit_generator.state = state
    search = TokenSearch(model, cfg, rng[-2], batch_completed_roots=True, step_batch=8)
    tape = None if mode == "normal" else BranchTape(chunks, mode, chunk_steps)
    groups = defaultdict(Counter)
    try:
        with ExitStack() as stack:
            if profile_load:
                profile_live_chains(stack, groups)
            count = (
                instrument(stack, search, tape, labels, mode, horizon) if tape else [0]
            )
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            buf, stats, ends = collect_tokens(
                model,
                games,
                board,
                checkpoint["starts"].copy(),
                checkpoint["balances"].copy(),
                deque(checkpoint["recent"], maxlen=400 // signature["world"]),
                cfg,
                checkpoint["round"] + 1,
                rng[:-2],
                lambda _: None,
                search=search.sample_with_timings,
                reuse_target_observation=True,
            )
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        if tape and (len(chunks) != tape.index or count[0] != len(labels)):
            raise ValueError("incomplete tape consumption")
        if mode == "empty_relics" and not search.pool.frame_pipeline.counts["relic_diagnostic_input_builds"]:
            raise ValueError("replay did not exercise the diagnostic observer")
        observer = search.pool.frame_pipeline.modules if search.pool is not None else None
        decision_workers = None
        if search.pool is not None and search.pool.turn_workers and search.pool.decision_continuation is not None:
            fields = ("applied", "fused_targets", "fused_end_turns", "turn_worker_rows", "general_worker_rows")
            if search.pool.action_workers:
                fields += ("turns_after_player_action", "consecutive_end_turns")
            if search.pool.event_workers:
                fields += ("player_to_turn", "player_to_general", "forced_ends_in_cold", "native_player_to_turn")
            decision_workers = {key: search.pool.step_counts[key] for key in fields}
        if mode != "rules" and observer is not None and "chain_relics" in observer.identity and not observer.carried_input_builds:
            raise ValueError("replay did not use branch-owned inputs")
        if mode != "rules" and observer is not None and "branch_inputs" in observer.identity:
            builds = search.pool.frame_pipeline.counts
            if not (builds["branch_input_builds"] or builds["normal_turn_builds"]):
                raise ValueError("replay did not exercise the branch input writer")
        hashes = {
            k: hashlib.sha256(np.ascontiguousarray(v).view(np.uint8)).hexdigest()
            for k, v in dict(
                buf.obs,
                actions=buf.actions,
                behavior=buf.behavior,
                values=buf.values,
                rewards=buf.rewards,
                advantages=buf.advantages,
                returns=buf.returns,
                starts=buf.starts,
            ).items()
        }
        work = {
            k: int(stats[k])
            for k in (
                "transitions",
                "search_roots",
                "search_leaves",
                "search_transitions",
                "search_game_actions",
                "search_decisions",
                "search_cutoff",
                "search_exit",
            )
        }
        return dict(
            mode=mode,
            rule_threads=search.pool.rule_apply_threads if search.pool is not None else None,
            interleaved_rule_rows=StepPipeline.interleave_rule_rows,
            rule_group_width=StepPipeline.rule_group_width,
            module_identity=search.pool.modules.identity if search.pool is not None else None,
            branch_state_pages=(search.pool.state_pages.statistics() if search.pool is not None else None),
            branch_input_bytes=(observer.identity.get("branch_inputs", {}).get("allocated_bytes", 0)
                                if observer is not None else 0),
            branch_input_sha256=(observer.identity.get("branch_inputs", {}).get("sha256") if observer else None),
            normal_turn_builds=(search.pool.frame_pipeline.counts["normal_turn_builds"] if observer else 0),
            policy_source_builds=(search.pool.frame_pipeline.counts["policy_source_builds"] if observer else 0),
            decision_workers=decision_workers,
            wall_seconds=seconds,
            transfer_seconds=tape.io_seconds if tape else 0.0,
            sample_seconds=seconds - (tape.io_seconds if tape else 0.0),
            torch_memory_bytes=dict(
                allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
            ),
            real_actions=horizon * cfg.slots,
            optimizer_updates=0,
            teacher_calls=count[0],
            work=work,
            live_chain_groups=dict(groups),
            hashes=hashes,
            ends=ends,
            stage_statistics={
                k: float(v) for k, v in stats.items() if k.startswith("profile_")
            },
        )
    finally:
        search.close()
        for game in games:
            game.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", type=int, default=768)
    parser.add_argument("--chunk", type=int, default=4)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--interleave-rules", action="store_true",
                        help="pair opposite ends of each sorted action tile during this replay")
    parser.add_argument("--rule-group-width", type=int, choices=(256, 1024, 4096, 8192), default=256,
                        help="maximum number of resident branch rows to sort together before applying their actions")
    parser.add_argument(
        "--profile-load",
        action="store_true",
        help="group actual branch rows and host submission latency by starting live-chain count",
    )
    parser.add_argument(
        "--isolate-observation",
        action="store_true",
        help="also measure the remaining path with branch vectors and token packing bypassed",
    )
    observers = parser.add_mutually_exclusive_group()
    observers.add_argument("--facts-observer", type=Path, help="exercise the separately built public-state projector on every real search frame")
    observers.add_argument("--decision-observer", type=Path, help="split ordinary decisions from the queue for special game states")
    observers.add_argument("--chain-observer", type=Path, help="retain the latest relic input on each physical branch")
    observers.add_argument("--branch-observer", type=Path, help="let the student read persistent entity vectors by branch and slot")
    parser.add_argument("--profile-relics", action="store_true",
                        help="pair complete replay with empty inventory in the student projection only")
    args = parser.parse_args()
    if (args.chain_observer or args.branch_observer) and args.profile_relics:
        parser.error("empty-inventory timing and carried inputs require separate controls")
    if min(args.steps, args.chunk) < 1 or args.repeat < 0:
        parser.error("steps and chunk must be positive, repeat must be nonnegative")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    chunks, labels = [], []
    results = []
    modes = ["normal", "record", "replay"] + ["control", "replay"] * args.repeat
    if args.profile_relics:
        if args.repeat < 2:
            parser.error("--profile-relics requires at least two paired repetitions")
        modes = ["normal", "record"]
        for i in range(args.repeat):
            pair = ["replay", "empty_relics"]
            modes.extend(pair if i % 2 == 0 else reversed(pair))
    if args.isolate_observation:
        modes.append("rules")
    for mode in modes:
        with patch.object(StepPipeline, "rule_group_width", args.rule_group_width), patch.object(
            StepPipeline, "interleave_rule_rows", args.interleave_rules
        ), use_observer(
            args.branch_observer or args.chain_observer or args.decision_observer or args.facts_observer,
            split_decisions=args.decision_observer is not None, carry_relics=args.chain_observer is not None,
            branch_inputs=args.branch_observer is not None
        ):
            result = run(cp, args.steps, mode, chunks, labels, args.chunk, args.profile_load)
        if results:
            base = results[0]
            for k in ("hashes", "ends", "work", "real_actions"):
                if result[k] != base[k]:
                    changed = (
                        [n for n in base[k] if result[k].get(n) != base[k][n]]
                        if isinstance(base[k], dict)
                        else k
                    )
                    raise ValueError(f"{mode} changed {k}: {changed}")
        results.append(result)
        output = dict(
            rank=cp["rank"],
            round=cp["round"],
            steps=args.steps,
            slots=len(cp["games"]),
            normal_budget=cp["signature"]["config"]["normal_budget"],
            boss_budget=cp["signature"]["config"]["boss_budget"],
            results=results,
        )
        if args.facts_observer:
            output["facts_observer_sha256"] = hashlib.sha256(args.facts_observer.read_bytes()).hexdigest()
        if args.decision_observer:
            output["decision_observer_sha256"] = hashlib.sha256(args.decision_observer.read_bytes()).hexdigest()
        if args.chain_observer:
            output["chain_observer_sha256"] = hashlib.sha256(args.chain_observer.read_bytes()).hexdigest()
        if args.branch_observer or result["branch_input_sha256"]:
            checksum = result["branch_input_sha256"]
            if args.branch_observer and checksum != hashlib.sha256(args.branch_observer.read_bytes()).hexdigest():
                raise AssertionError("branch input module does not match the requested file")
            if not checksum or not all(r["branch_input_sha256"] == checksum and
                                       (r["branch_input_bytes"] or r["normal_turn_builds"]) for r in results):
                raise AssertionError("branch input allocation or module differs between runs")
            output["branch_observer_sha256"] = checksum
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(output), encoding="utf8")
        temporary.replace(args.output)
        print(mode, result["sample_seconds"], result["work"], flush=True)


if __name__ == "__main__":
    main()
