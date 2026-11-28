"""Mark exact real actions and search exits whose inputs already exist in a fixed-output sampling run."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
from functools import wraps
import time
from unittest.mock import patch

import numpy as np
import torch


def complete_exit_batch(search, handles):
    if not search.exits.rows or len(handles) != len(search.pool.ledger):
        return False
    covered = sum(search.pool.bank[h.slot]["budget"] for h in handles)
    return covered == search.values.numel()


@contextmanager
def value_while_reaping(statistics):
    """Consume the original exit batch while the sampler counts and releases completed roots."""
    from sts2.search.paired_roots import PairedTokenRoots
    from sts2.search.token_leaf import ExitValues

    complete = PairedTokenRoots.complete_values
    evaluate = ExitValues.finish
    stream = torch.cuda.Stream()
    pending = None

    def submit(search, handles):
        nonlocal pending
        result = complete(search, handles)
        if not complete_exit_batch(search, handles):
            return result
        if pending is not None:
            raise ValueError("previous exits were not consumed")
        exits, values = search.exits, search.values
        source = torch.cuda.current_stream().record_event()
        began = time.perf_counter_ns()
        inference = torch.is_inference_mode_enabled()

        def score():
            with (
                torch.cuda.stream(stream),
                torch.inference_mode(inference),
                torch.no_grad(),
                search.teacher_precision(),
            ):
                stream.wait_event(source)
                end = evaluate(exits, values)
                return end, stream.record_event(), time.perf_counter_ns()

        pending = (exits, values, executor.submit(score), began)
        return result

    def consume(exits, values):
        nonlocal pending
        if pending is None:
            return evaluate(exits, values)
        submitted, destination, future, began = pending
        if submitted is not exits or destination is not values:
            raise ValueError("exit evaluation changed owner or destination")
        called = time.perf_counter_ns()
        count, ready, issued = future.result()
        torch.cuda.current_stream().wait_event(ready)
        statistics.append(
            dict(
                exit_rows=sum(x.numel() for x in exits.rows),
                distinct=count,
                reaping_ms=(called - began) / 1e6,
                issue_ms=(issued - began) / 1e6,
            )
        )
        pending = None
        return count

    with (
        ThreadPoolExecutor(max_workers=1) as executor,
        patch.object(PairedTokenRoots, "complete_values", submit),
        patch.object(ExitValues, "finish", consume),
    ):
        yield
        if pending is not None:
            raise ValueError("exit result was never consumed")


@contextmanager
def installed(session_cls):
    from sts2.learning import token_rollout
    from sts2.search.paired_roots import PairedTokenRoots
    from sts2.search.token_leaf import ExitValues
    from sts2.search.token_search import TokenSearch

    state = {}
    call = PairedTokenRoots.__call__
    prepare = TokenSearch.prepare_roots
    rollout_init = token_rollout.TokenRollout.__init__
    step = session_cls.step
    complete = PairedTokenRoots.complete_values
    exit_finish = ExitValues.finish

    def mark(label):
        torch.cuda.nvtx.mark("work_ready." + str(state["step"]) + "." + label)

    @wraps(call)
    def search(obj, games, observation):
        if state.get("pending"):
            raise ValueError("confirmed combat actions were not consumed before the next step")
        state.update(
            step=obj.steps + 1,
            games=games,
            slots=[],
            early=set(),
            finished=False,
            pending={},
            emitted=False,
            exit_ready=None,
        )
        result = call(obj, games, observation)
        state["finished"] = True
        return result

    @wraps(prepare)
    def roots(obj, slots, observation):
        state["slots"] = list(slots)
        return prepare(obj, slots, observation)

    class CommittedActions(np.ndarray):
        def __setitem__(self, index, actions):
            super().__setitem__(index, actions)
            if not isinstance(index, (int, np.integer)) or not state.get("finished") or state["emitted"]:
                return
            if len(actions) != len(state["games"]):
                raise ValueError("rollout action vector does not cover the original rank")
            state["pending"] = {
                id(game): (slot, int(actions[slot]))
                for slot in state["slots"]
                if id(game := state["games"][slot]) not in state["early"]
                and game.steps + 1 < game.max_steps
            }
            state["emitted"] = True
            if state["pending"]:
                mark("actions." + str(len(state["pending"])))

    @wraps(rollout_init)
    def record_actions(buf, *args, **kwargs):
        rollout_init(buf, *args, **kwargs)
        # Both collector versions commit the final vector after checking legality and before stepping games.
        buf.actions = buf.actions.view(CommittedActions)

    @wraps(step)
    def real(game, action, *args, **kw):
        identity = id(game)
        if "early" in state and not state.get("emitted"):
            state["early"].add(identity)
        row = state.get("pending", {}).pop(identity, None)
        if row is not None:
            slot, expected = row
            if expected != int(action):
                raise ValueError("published real action was changed")
            mark("take_action." + str(slot))
        return step(game, action, *args, **kw)

    @wraps(complete)
    def exited(obj, handles):
        result = complete(obj, handles)
        # The normal 128-environment run admits all roots at once. Require coverage
        # of every logical leaf so no unknown shape or future exit is counted as ready.
        if complete_exit_batch(obj, handles):
            state["exit_ready"] = obj.exits
            mark("exits." + str(sum(x.numel() for x in obj.exits.rows)))
        return result

    @wraps(exit_finish)
    def value(exits, values):
        tracked = exits is state.get("exit_ready")
        if tracked:
            mark("take_exits")
        result = exit_finish(exits, values)
        if tracked:
            mark("valued")
        return result

    with ExitStack() as scope:
        for owner, name, new in (
            (PairedTokenRoots, "__call__", search),
            (TokenSearch, "prepare_roots", roots),
            (session_cls, "step", real),
            (token_rollout.TokenRollout, "__init__", record_actions),
            (PairedTokenRoots, "complete_values", exited),
            (ExitValues, "finish", value),
        ):
            scope.enter_context(patch.object(owner, name, new))
        yield
