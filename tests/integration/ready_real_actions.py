"""Run confirmed host game actions alongside confirmed actions in the resident CUDA game arena."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch


def advance(executor, metrics, resident, actions, observations, completed):
    owned = set(resident.slots)
    if owned.intersection(completed):
        raise ValueError("a resident game has already advanced")
    host = [slot for slot in range(len(actions)) if slot not in owned and slot not in completed]

    def step_host():
        start = time.perf_counter_ns()
        results = {
            slot: resident.games[slot].step(
                actions[slot], previous_observation=observations[slot], batch_combat=True
            )
            for slot in host
        }
        return results, start, time.perf_counter_ns()

    if not host or not owned:
        metrics.append(dict(host=len(host), device=len(owned), concurrent_ms=0))
        return resident.advance(actions, observations)
    future = executor.submit(step_host)
    start = time.perf_counter_ns()
    device = resident.advance(actions, observations)
    end = time.perf_counter_ns()
    if set(device) != owned:
        raise ValueError("resident game results do not match the submitted slots")
    rest, host_start, host_end = future.result()
    metrics.append(
        dict(
            host=len(host),
            device=len(owned),
            concurrent_ms=max(0, min(end, host_end) - max(start, host_start)) / 1e6,
        )
    )
    return {**device, **rest}


@contextmanager
def installed(bench, metrics):
    # The registered resident collector is an isolated benchmark with a single bulk actor call.
    # Preserve its original publication, episode reset order, teacher calls and RNG allocation.
    original = bench.collect_tokens
    source = inspect.getsource(original)
    call = "advanced.update(resident.advance(actions, observations))"
    if source.count(call) != 1:
        raise ValueError("expected the verified resident collector with one real-game admission point")
    with ThreadPoolExecutor(max_workers=1) as executor:

        def dispatch(resident, actions, observations, completed):
            return advance(executor, metrics, resident, actions, observations, completed)

        scope = dict(inspect.unwrap(original).__globals__, advance_confirmed=dispatch)
        source = source.replace(
            call, "advanced.update(advance_confirmed(resident, actions, observations, advanced))"
        )
        exec(compile(source, inspect.getfile(inspect.unwrap(original)), "exec"), scope)
        with patch.object(bench, "collect_tokens", scope[original.__name__]):
            yield


def main():
    # The existing resident verifier restores every final slot and takes the snapshots outside the sample timer.
    mode, stats_path, shim = sys.argv[1:4]
    import benchmark_sampling_without_forward as bench
    from contextlib import nullcontext

    if mode not in ("ordinary", "overlap"):
        raise ValueError(mode)
    metrics = []
    sys.argv = [shim, *sys.argv[4:]]
    with installed(bench, metrics) if mode == "overlap" else nullcontext():
        runpy.run_path(shim, run_name="__main__")
    Path(stats_path).write_text(json.dumps(metrics))


if __name__ == "__main__":
    main()
