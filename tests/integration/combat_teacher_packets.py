"""Check acting-teacher row compaction on the entire real checkpoint trajectory."""

from dataclasses import replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch
import benchmark_sampling_without_forward as bench
from exit_cache_reference import outputs


def subset(group, rows):
    return replace(group, vectors=group.vectors[rows], present=group.present[rows])


def packets(combat, observation, prepared, size):
    # Keep all original token columns and masks. Only the number of games in
    # a forward changes. Search scores, value token, weights and precision stay fixed.
    logits, values = [], []
    decision = prepared.decision
    for start in range(0, len(decision.ids), size):
        rows = slice(start, start + size)
        selected = replace(
            decision,
            board=subset(decision.board, rows),
            resources=subset(decision.resources, rows),
            actions=subset(decision.actions, rows),
            ids=decision.ids[rows],
            legal=decision.legal[rows],
        )
        scores, estimate = combat(
            {k: v[rows] for k, v in observation.items()},
            prepared=replace(
                prepared, static=subset(prepared.static, rows), decision=selected
            ),
        )
        logits.append(scores)
        values.append(estimate)
    return torch.cat(logits), torch.cat(values)


def trial(checkpoint, size, audit, actions):
    differences = torch.zeros(5, device="cuda", dtype=torch.long)
    maxima = torch.zeros(2, device="cuda")
    calls = rows = count = 0
    collect = bench.collect_tokens
    draws = np.empty((768, len(checkpoint["games"])))
    for i, state in enumerate(checkpoint["rng"][: draws.shape[1]]):
        rng = np.random.default_rng()
        rng.bit_generator.state = state
        draws[:, i] = rng.random(768)
    changed_draws = []

    def collecting(*args, **kwargs):
        teacher = args[0].teacher
        original, combat = teacher.rollout_forward, teacher._combat

        def acting(observation, screens, inverse, ready):
            compact_scores = None

            def compact(obs, *, prepared):
                nonlocal calls, rows, count, compact_scores
                result = packets(combat, obs, prepared, size)
                n = len(result[0])
                calls += (n + size - 1) // size
                rows += n
                count += 1
                if audit:
                    compact_scores = result[0]
                    reference = combat(obs, prepared=prepared)
                    for i, (x, y) in enumerate(zip(reference, result, strict=True)):
                        a, b = x.flatten(1), y.flatten(1)
                        valid = torch.isfinite(a)
                        differences[i] += (
                            (a.view(torch.int32) != b.view(torch.int32)).any(1).sum()
                        )
                        differences[2 + i] += (valid != torch.isfinite(b)).sum()
                        delta = torch.where(valid & torch.isfinite(b), (a - b).abs(), 0)
                        maxima[i] = torch.maximum(maxima[i], delta.max())
                    differences[4] += (
                        reference[0].argmax(1) != result[0].argmax(1)
                    ).sum()
                    return reference
                return result

            with patch.object(teacher, "_combat", compact):
                logits, values = original(observation, screens, inverse, ready)
            if audit:
                from sts2.decision.upper_tokens import EXIT

                start = 0
                for screen, n in screens:
                    if screen == EXIT:
                        break
                    start += n
                assert compact_scores is not None and len(compact_scores) == n
                games = torch.where((inverse >= start) & (inverse < start + n))[0]
                alternative = logits.index_copy(0, games, compact_scores)
                sampled = []
                for scores in (logits, alternative):
                    probs = np.exp(
                        scores.float().log_softmax(1).cpu().numpy().astype(np.float64)
                    )
                    cdf = probs.cumsum(1)
                    sampled.append(
                        (cdf <= (draws[count - 1] * cdf[:, -1])[:, None])
                        .sum(1)
                        .clip(0, cdf.shape[1] - 1)
                    )
                for game in np.flatnonzero(sampled[0] != sampled[1]):
                    changed_draws.append(
                        [
                            count - 1,
                            int(game),
                            int(sampled[0][game]),
                            int(sampled[1][game]),
                        ]
                    )
            return logits, values

        with patch.object(teacher, "rollout_forward", acting):
            data = collect(*args, **kwargs)
            actions.append(data[0].actions.copy())
            return data

    with patch.object(bench, "collect_tokens", collecting):
        result = bench.run(checkpoint, 768, "normal", [], [], 4, False)
    assert count == 768
    return dict(
        output=outputs(result),
        seconds=result["sample_seconds"],
        calls=calls,
        rows=rows,
        differences=differences.tolist(),
        maxima=maxima.tolist(),
        changed_draws=changed_draws,
    )


def main():
    checkpoint, original, destination = map(Path, sys.argv[1:4])
    size = int(sys.argv[4])
    assert size > 0
    cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
    gold = json.loads(original.read_bytes())["output"]
    actions = []
    audit = trial(cp, size, True, actions)
    assert audit["output"] == gold
    report = dict(rank=cp["rank"], size=size, audit=audit)
    destination.write_text(json.dumps(report))
    # In this pass every affected real decision consumes the compact readout.
    used = trial(cp, size, False, actions)
    report["used"] = used
    changed = np.argwhere(actions[0] != actions[1])
    report["changed_real_actions"] = len(changed)
    report["first_real_change"] = None
    if len(changed):
        step, game = map(int, changed[0])
        report["first_real_change"] = [
            step,
            game,
            int(actions[0][step, game]),
            int(actions[1][step, game]),
        ]
    report["changed_fields"] = [
        k for k, v in gold["hashes"].items() if v != used["output"]["hashes"][k]
    ]
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(report))
    temp.replace(destination)
    replay = trial(cp, size, False, actions)
    report["compact_replay"] = replay
    report["reproduces"] = replay["output"] == used["output"]
    temp.write_text(json.dumps(report))
    temp.replace(destination)
    if not report["reproduces"]:
        raise AssertionError(
            "restarting the compact rollout changed its training output"
        )
    print(
        "rows",
        audit["rows"],
        "differences",
        audit["differences"],
        "changed fields",
        report["changed_fields"],
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    main()
