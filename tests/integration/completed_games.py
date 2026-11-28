"""Hold a live search leaf until another real environment has published its successor."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import traceback
from unittest.mock import patch

import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.learning import token_rollout


def run(checkpoint, horizon, mode, policy="normal", chunks=None, labels=None):
    import benchmark_sampling_without_forward as bench
    import slaythespire as simulator
    from sts2.search.combo_runtime import BattlePool
    from sts2.search.token_search import TokenSearch

    collect = bench.collect_tokens
    init = TokenSearch.__init__
    advance = token_rollout.advance_search_games
    submit = BattlePool.submit
    reap = BattlePool.reap
    close = TokenSearch.close
    holder, evidence, released, final = {}, {}, {}, []
    searches = []
    cross = mode in ("cross", "cross_hold", "wave")
    hold = mode in ("hold", "cross_hold")
    openings = None

    def initialize(search, *args, **kwargs):
        nonlocal openings
        init(search, *args, **kwargs, release_completed_roots=mode != "ordinary")
        if cross:
            from sts2.search.decision import root_request
            from sts2.search.successor_roots import SuccessorOpenings

            openings = SuccessorOpenings(search, root_request, submit)
            search.offer_successors = openings.offer
        searches.append(search)

    def submitted(pool, requests):
        handles = openings.admit(pool, requests) if cross else submit(pool, requests)
        if not hold or holder or evidence or len(handles) < 2:
            return handles
        for key, handle in reversed(list(handles.items())):
            offset = handle.slot * pool.budget_cap
            budget = requests[key]["budget"]
            live = torch.where(pool.alive[offset:offset + budget] != 0)[0]
            if not len(live):
                continue
            job = offset + int(live[-1].item())
            old_flag = int(pool.alive[job].item())
            pool.alive[job] = 0
            pool.refresh()
            holder.update(pool=pool, job=job, flag=old_flag, handle=handle, budget=budget,
                          slot=int(requests[key]["observation"].index), step=searches[-1].steps)
            break
        return handles

    def advanced(slots, buttons, games, observations, live_rows):
        result = advance(slots, buttons, games, observations, live_rows)
        step = searches[-1].steps
        released[step] = released.get(step, 0) + len(result)
        if holder and not evidence:
            pool, job, handle = holder["pool"], holder["job"], holder["handle"]
            assert holder["step"] == step and pool.ledger.pending[handle.key] == handle
            for slot, button in zip(slots, buttons, strict=True):
                obs, _, term, trunc, _ = result[slot]
                if term or trunc or obs is None:
                    continue
                assert slot != holder["slot"] and np.any(obs["combat_legal"])
                evidence.update(step=step, completed_slot=int(slot), held_slot=holder["slot"], held_leaf=job,
                                held_root_budget=holder["budget"],
                                action=int(button), before=observation_digest(observations[slot]),
                                after=observation_digest(obs), successor_legal=int(np.sum(obs["combat_legal"])))
                break
        return result

    def reaping(pool, **kwargs):
        # The preceding rule wave has returned here. Touch its arena only at
        # this boundary, after the real observation was published on the actor stream.
        if holder and evidence:
            job, handle = holder["job"], holder["handle"]
            done = int(pool.root_done[handle.slot].item())
            assert int(pool.alive[job].item()) == 0 and done < holder["budget"]
            evidence["completed_leaves_of_held_root"] = done
            pool.alive[job] = holder["flag"]
            pool.refresh()
            holder.clear()
        return reap(pool, **kwargs)

    def collecting(model, games, observations, *args, **kwargs):
        keys = list(observations[0])
        result = collect(model, games, observations, *args, **kwargs)
        if hold:
            assert evidence and not holder, "no real environment advanced before the held rule"
            step, slot = evidence["step"], evidence["completed_slot"]
            buf = result[0]
            assert int(buf.actions[step - 1, slot]) == evidence["action"]
            after = observations[slot] if step == horizon else {k: buf.obs[k][step, slot] for k in keys}
            assert observation_digest(after) == evidence["after"]
        final.extend(observation_digest(obs) for obs in observations)
        return result

    def closing(search):
        if sys.exc_info()[0] is not None:
            traceback.print_exc()
        return close(search)

    with ExitStack() as scope:
        if mode == "wave":
            from sts2.search.step_pipeline import StepPipeline
            scope.enter_context(patch.object(StepPipeline, "one_completion_handoff", True))
        if mode != "ordinary" and not hasattr(simulator.UpperValueRuntime, "probe_arrays"):
            from sts_probe_cache import UpperValueRuntime
            scope.enter_context(patch.object(simulator, "UpperValueRuntime", UpperValueRuntime))
        scope.enter_context(patch.object(TokenSearch, "__init__", initialize))
        scope.enter_context(patch.object(TokenSearch, "close", closing))
        scope.enter_context(patch.object(BattlePool, "submit", submitted))
        scope.enter_context(patch.object(BattlePool, "reap", reaping))
        scope.enter_context(patch.object(token_rollout, "advance_search_games", advanced))
        scope.enter_context(patch.object(bench, "collect_tokens", collecting))
        data = bench.run(checkpoint, horizon, policy, chunks if chunks is not None else [],
                         labels if labels is not None else [], 4, False)
    output = {k: data[k] for k in ("hashes", "ends", "work", "real_actions", "optimizer_updates")}
    output["final_observations"] = final
    return dict(mode=mode, policy=policy, seconds=data["sample_seconds"], output=output,
                held=evidence, released=released, openings=openings.report() if cross else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--modes", nargs="+", choices=("ordinary", "hold", "ready", "cross", "cross_hold", "wave"),
                        default=["ordinary", "hold", "ready"])
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    cp = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    assert cp["round"] == 568 and len(cp["games"]) == 128 and "ordinary" in args.modes
    report = dict(rank=cp["rank"], horizon=args.horizon, runs=[])
    def record(result):
        if "reference" not in report:
            assert result["mode"] == "ordinary" and result["policy"] == "normal"
            report["reference"] = result["output"]
        ref, got = report["reference"], result["output"]
        result["fields_changed"] = [k for k in ref["hashes"] if ref["hashes"][k] != got["hashes"][k]]
        result["changed"] = [k for k in ref if ref[k] != got[k]]
        report["runs"].append(result)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        tmp.replace(args.out)
        print(result["mode"], result["policy"], result["changed"], result["fields_changed"], result["held"],
              sum(result["released"].values()), round(result["seconds"], 4), flush=True)
        if result["changed"]:
            raise RuntimeError("early root publication changed the original trajectory")

    for mode in args.modes:
        record(run(cp, args.horizon, mode))
    if args.fixed:
        candidates = [mode for mode in ("cross", "wave") if mode in args.modes]
        if candidates:
            chunks, labels = [], []
            record(run(cp, args.horizon, "ordinary", "record", chunks, labels))
            for mode in ("ordinary", *candidates, *reversed(candidates), "ordinary"):
                record(run(cp, args.horizon, mode, "replay", chunks, labels))
        else:
            for mode in ("ordinary", "ready"):
                chunks, labels = [], []
                for policy in ("record", "replay", "replay"):
                    record(run(cp, args.horizon, mode, policy, chunks, labels))


if __name__ == "__main__":
    main()
