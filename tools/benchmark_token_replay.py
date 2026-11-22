"""Time the production token search and collector while a frozen old policy drives the game."""

import argparse
from collections import Counter, deque
from dataclasses import replace
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from sts2.checkpoint import Generation, sha256
from sts2.learning.token_ppo import TokenAgent, TokenConfig
from sts2.learning.token_rollout import collect_tokens, stacked
from sts2.search.support import state_digest
from sts2.token_train import value_moments, write_json


def log(row):
    print(json.dumps(row, allow_nan=False), flush=True)


def check_visits(visits, means, expected, observation, cfg):
    boss = observation["combat_is_boss"].any(1)
    budgets = np.where(expected, np.where(boss, cfg.boss_budget, cfg.normal_budget), 0)
    if not np.array_equal(visits.sum(1), budgets):
        raise ValueError("searched roots or per-root budgets differ from the fixed game")
    if (visits < 0).any() or visits[~observation["combat_legal"].astype(bool)].any():
        raise ValueError("search visited an illegal game action")
    if not np.isfinite(means[visits > 0]).all():
        raise ValueError("nonfinite root search evidence")


def compare_branch_work(engine, games, obs, expected):
    """Replay identical logits and exits to time complete search work removed on an unchanged path."""
    from collections import defaultdict
    from contextlib import ExitStack
    from copy import deepcopy
    from unittest.mock import patch
    from sts2.search.token_leaf import ExitValues

    batch = stacked(obs)
    initial = deepcopy(engine.random.bit_generator.state)
    scores, exits = [], []
    real_score = engine.score_student
    real_finish = ExitValues.finish

    def record_score(*args):
        answer = real_score(*args)
        scores.append(answer.detach().clone())
        return answer

    def record_exit(obj, values):
        count = real_finish(obj, values)
        exits.append((values.detach().clone(), count))
        return count

    def run():
        engine.random.bit_generator.state = deepcopy(initial)
        torch.cuda.synchronize()
        start = time.perf_counter()
        means, visits, counts = engine(games, batch)
        torch.cuda.synchronize()
        return means, visits, counts, time.perf_counter() - start

    run()
    with (
        patch.object(engine, "score_student", record_score),
        patch.object(ExitValues, "finish", record_exit),
    ):
        means, visits, counts, _ = run()
    check_visits(visits, means, expected, batch, engine.cfg)
    if counts["search_cutoff"]:
        raise ValueError("live cutoff evaluation requires a separate replay tape")
    elapsed = defaultdict(list)
    modes = ("full_search", "replay_student", "replay_student_inputs_and_exits")
    for offset in range(len(modes)):
        for mode in modes[offset:] + modes[:offset]:
            score_iter, exit_iter = iter(scores), iter(exits)

            def cached_score(cache, obs, owners):
                answer = next(score_iter)
                if len(answer) != len(owners):
                    raise ValueError("student replay frame changed")
                return answer

            def cached_finish(obj, values):
                saved, count = next(exit_iter)
                values.copy_(saved)
                return count

            with ExitStack() as stack:
                if mode != "full_search":
                    stack.enter_context(patch.object(engine, "score_student", cached_score))
                if mode == "replay_student_inputs_and_exits":
                    stack.enter_context(patch.object(engine.decoder, "decode", lambda *a: {}))
                    stack.enter_context(
                        patch.object(engine.decoder, "exit_observation", lambda *a: {})
                    )
                    stack.enter_context(patch.object(ExitValues, "add", lambda *a: None))
                    stack.enter_context(patch.object(ExitValues, "finish", cached_finish))
                actual, repeated, checked, seconds = run()
            np.testing.assert_array_equal(repeated, visits)
            np.testing.assert_array_equal(actual, means)
            if (
                checked != counts
                or (mode != "full_search" and next(score_iter, None) is not None)
                or (mode == "replay_student_inputs_and_exits" and next(exit_iter, None) is not None)
            ):
                raise ValueError("fixed branch work changed")
            elapsed[mode].append(seconds)
    return dict(
        counts=dict(counts),
        score_frames=len(scores),
        exit_groups=len(exits),
        wall_seconds=dict(elapsed),
        median_seconds={k: float(np.median(v)) for k, v in elapsed.items()},
        equal_visits_means_and_counts=True,
    )


def profile_first_search(engine, games, obs, expected):
    """Measure non-overlapping CUDA stream spans on the same warm root batch and random worlds."""
    from collections import defaultdict
    from contextlib import ExitStack
    from copy import deepcopy
    from unittest.mock import patch
    from sts2.search.packed_student import PackedCombatStudent
    from sts2.search.token_leaf import ExitValues

    initial = deepcopy(engine.random.bit_generator.state)
    batch = stacked(obs)

    def run():
        engine.random.bit_generator.state = deepcopy(initial)
        torch.cuda.synchronize()
        start = time.perf_counter()
        means, visits, counts = engine(games, batch)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        check_visits(visits, means, expected, batch, engine.cfg)
        return means, visits, counts, seconds

    run()
    means, visits, counts, reference_seconds = run()
    events = defaultdict(list)
    score_sizes = defaultdict(list)
    score_nested = defaultdict(list)
    frames = []

    def measure(stack, obj, method):
        original = getattr(obj, method)

        def timed(*args, **kwargs):
            name = args[0] if method == "call" else method
            if method == "score_student":
                frames.append(len(args[2]))
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            before.record()
            result = original(*args, **kwargs)
            after.record()
            interval = (before, after)
            if method in ("bind_student", "capture_score", "ordinary"):
                score_nested[method].append(interval)
            else:
                events[name].append(interval)
            if method == "score_student":
                rows = len(args[2])
                bucket = "1-255" if rows < 256 else ("256-4096" if rows <= 4096 else "4097-6144")
                score_sizes[bucket].append((rows, before, after))
            return result

        stack.enter_context(patch.object(obj, method, timed))

    with ExitStack() as stack:
        for obj, name in (
            (engine.native, "call"),
            (engine, "score_student"),
            (engine.fast, "bind_student"),
            (PackedCombatStudent, "capture_score"),
            (PackedCombatStudent, "ordinary"),
            (engine.decoder, "decode"),
            (engine.decoder, "exit_observation"),
            (ExitValues, "add"),
            (ExitValues, "finish"),
        ):
            measure(stack, obj, name)
        actual, repeated, measured, seconds = run()
    np.testing.assert_array_equal(repeated, visits)
    np.testing.assert_allclose(actual, means, atol=1e-3, rtol=0)
    if measured != counts:
        raise ValueError("instrumentation changed search work")
    return dict(
        roots=counts["search_roots"],
        boss_roots=counts["search_boss_roots"],
        leaves=counts["search_leaves"],
        counts=dict(counts),
        warm_seconds=reference_seconds,
        instrumented_seconds=seconds,
        max_mean_difference=float(np.max(np.abs(actual - means))),
        stages={
            name: dict(calls=len(pairs), stream_ms=sum(a.elapsed_time(b) for a, b in pairs))
            for name, pairs in events.items()
        },
        student_rows=sum(frames),
        student_calls=len(frames),
        student_by_rows={
            bucket: dict(
                rows=sum(n for n, _, _ in group),
                calls=len(group),
                stream_ms=sum(a.elapsed_time(b) for _, a, b in group),
            )
            for bucket, group in score_sizes.items()
        },
        student_nested={
            method: dict(
                calls=len(score_nested[method]),
                stream_ms=sum(a.elapsed_time(b) for a, b in score_nested[method]),
            )
            for method in ("bind_student", "capture_score", "ordinary")
        },
        frames_under_256=sum(n < 256 for n in frames),
        frames_over_4096=sum(n > 4096 for n in frames),
    )


def benchmark(args):
    if args.cache_compressed_exits and not args.compressed_kernels:
        raise ValueError("cross-step exit caching is only available in the compact replay")
    if args.compressed_kernels:
        os.environ["STS_FULL480_ARTIFACT_DIR"] = str(args.compressed_kernels.resolve())
        if args.profile_first_search or args.compare_branch_work:
            raise ValueError("the token-student instrumentation requires the expanded student")
    from sts2.search.token_search import TokenSearch
    from sts2.session import Session
    from tools.record_search_actions import action_digest, restore_games, shared_digest

    torch.set_num_threads(1)
    with np.load(args.tape, allow_pickle=False) as tape:
        actions, expected = tape["actions"], tape["searched"]
        legacy = json.loads(tape["metadata"].item())
    ck = torch.load(args.teacher, weights_only=False, map_location="cpu")
    generation = Generation(args.source)
    cfg = replace(TokenConfig(), slots=legacy["slots"], horizon=legacy["horizon"])
    if (
        legacy["format"] != 1
        or legacy["source_manifest"] != sha256(args.source / "manifest.json")
        or legacy["rank"] != ck["rank"]
        or legacy["actions_sha256"] != action_digest(actions)
        or expected.shape != actions.shape
        or actions.shape != (cfg.horizon, cfg.slots)
    ):
        raise ValueError("replay input, checkpoint rank, or action digest mismatch")
    state = generation.rank(legacy["rank"])
    games, obs = restore_games(state)
    template = Session(None)
    agent = TokenAgent(template.env.observation_space).cuda().eval()
    agent.load_state_dict(ck["agent"])
    weights = state_digest(ck["agent"])
    keys = sorted(template.keys)
    template.close()
    if legacy["keys"] != keys or len(games) != cfg.slots:
        raise ValueError("token observation fields or number of games changed")
    # Restore with the original observation contract so its digest is checked.
    # Only the fields of the token training contract enter the timed collector.
    for i, game in enumerate(games):
        game.keys = keys
        obs[i] = {k: obs[i][k] for k in keys}
    rngs = [np.random.default_rng() for _ in ck["rng"]]
    for rng, saved in zip(rngs, ck["rng"], strict=True):
        rng.bit_generator.state = saved
    starts = state["model"]["_last_episode_starts"].copy()
    balances = np.asarray(state["environment"]["episode_returns"], dtype=np.float64).copy()
    teacher_round, rank = ck["round"], ck["rank"]
    del ck, state
    if args.profile_first_search or args.compare_branch_work:
        engine = TokenSearch(agent, cfg, rngs[-2])
        try:
            measure = compare_branch_work if args.compare_branch_work else profile_first_search
            details = measure(engine, games, obs, expected[0])
        finally:
            engine.close()
            for game in games:
                game.close()
        write_json(
            args.output, dict(rank=rank, teacher_round=teacher_round, weights=weights, **details)
        )
        return
    totals, windows = Counter(), []
    search_times = []
    device = torch.cuda.get_device_name()
    log(
        dict(
            event="starting",
            rank=rank,
            slots=cfg.slots,
            steps=cfg.horizon,
            device=device,
            old_round=legacy["source_round"],
            teacher_round=teacher_round,
            new_weights=weights,
        )
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    if args.compressed_kernels:
        from tools.compressed_search_replay import CompressedReplaySearch

        engine = CompressedReplaySearch(
            agent, cfg, rngs[-2], generation, rank, obs[0], cache_exits=args.cache_compressed_exits
        )
    else:
        engine = TokenSearch(agent, cfg, rngs[-2])

    def search_batch(games, observation):
        t = len(search_times)
        t0 = time.perf_counter()
        means, counts, stats = engine(games, observation)
        search_times.append(time.perf_counter() - t0)
        check_visits(counts, means, expected[t], observation, cfg)
        totals.update(stats)
        if t + 1 in (1, 8) or (t + 1) % 64 == 0:
            mark = dict(
                search_batches=t + 1,
                seconds=time.perf_counter() - start,
                search_seconds=sum(search_times),
                search=dict(totals),
            )
            windows.append(mark)
            log(dict(event="search_progress", **mark))
        return means, counts, stats

    try:
        buf, stats, endings = collect_tokens(
            agent,
            games,
            obs,
            starts,
            balances,
            deque(maxlen=400),
            cfg,
            cfg.anchor_round,
            rngs[:-2],
            log,
            search=search_batch,
            replay_actions=actions,
        )
    finally:
        engine.close()
    value_moments(buf)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    final_digest = shared_digest(stacked(obs), keys)
    replay_digest = shared_digest(buf.obs, keys)
    if (
        action_digest(buf.actions) != legacy["actions_sha256"]
        or replay_digest != legacy["observations_sha256"]
        or final_digest != legacy["final_sha256"]
        or len(endings) + stats["censored"] != legacy["games"]
        or totals["search_roots"] != legacy["searched_roots"]
        or len(search_times) != cfg.horizon
    ):
        raise ValueError("actual actions, observations, endings, or searched roots diverged")
    from sys import platform

    if platform == "win32":
        import psutil

        peak_rss_mib = psutil.Process().memory_info().peak_wset / 2**20
    else:
        import resource

        peak_rss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            2**20 if platform == "darwin" else 1024
        )
    result = dict(
        format=1,
        rank=rank,
        device=device,
        torch=str(torch.__version__),
        old_round=legacy["source_round"],
        teacher_round=teacher_round,
        teacher_weights_sha256=weights,
        cubin_sha256=sha256(Path(__file__).resolve().parents[1] / "cuda/token_wave.cubin"),
        slots=cfg.slots,
        steps=cfg.horizon,
        real_game_actions=actions.size,
        real_simulator_transitions=stats["transitions"],
        optimizer_updates=0,
        real_action_sha256=legacy["actions_sha256"],
        observations_sha256=replay_digest,
        final_sha256=final_digest,
        matched_endings=legacy["games"],
        budgets=[cfg.normal_budget, cfg.boss_budget],
        search=dict(totals),
        seconds=elapsed,
        search_seconds=sum(search_times),
        search_batch_median_s=float(np.median(search_times)),
        search_batch_p95_s=float(np.quantile(search_times, 0.95)),
        torch_peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        torch_peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        process_peak_rss_mib=peak_rss_mib,
        new_proposal_matches=stats["proposal_agreement"],
        windows=windows,
        legacy=legacy,
    )
    if args.compressed_kernels:
        result["compressed_lower"] = dict(
            model="frozen legacy transformer64x2",
            ffn=128,
            source_round=legacy["source_round"],
            chain="original StepPipeline",
            step_batch=4,
            root_context="legacy frozen",
            exit_teacher_round=teacher_round,
            dense_exit_rows=engine.checked_exits,
            max_dense_exit_error=engine.max_exit_error,
            native=engine.pool.modules.identity,
        )
        result["compressed_lower"]["chain_counters"] = dict(engine.pool.frame_pipeline.counts)
        if args.cache_compressed_exits:
            result["compressed_lower"]["exact_exit_cache"] = dict(
                engine.context.deck.anchor_cache.stats
            )
    write_json(args.output, result)
    log(dict(event="verified", seconds=elapsed, actions=actions.size, search=dict(totals)))
    for game in games:
        game.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("tape", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--cache-compressed-exits",
        action="store_true",
        help="reuse exact frozen teacher values across consecutive roots",
    )
    parser.add_argument(
        "--compressed-kernels",
        type=Path,
        help="benchmark the legacy compressed lower with the real token teacher at exits",
    )
    parser.add_argument(
        "--compare-branch-work",
        action="store_true",
        help="compare real search, replayed student logits, and replayed decoded inputs and exits",
    )
    parser.add_argument(
        "--profile-first-search",
        action="store_true",
        help="time the first recorded root batch with CUDA events, after a warmup and control",
    )
    benchmark(parser.parse_args())
