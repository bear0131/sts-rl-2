"""Archive the ordered teacher misses and terminal leaf values for a complete original round."""

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
import benchmark_sampling_without_forward as bench
from sts2.search.token_leaf import ExitValues


def tensor_hash(tensor):
    return sha256(tensor.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


@contextmanager
def witness():
    steps = []
    original = ExitValues.score_features

    def evaluate(exits, features):
        scores = original(exits, features)
        steps.append(
            [
                len(features),
                features.shape[1],
                tensor_hash(features),
                tensor_hash(scores),
            ]
        )
        return scores

    with patch.object(ExitValues, "score_features", evaluate):
        yield steps


def outputs(result):
    return json.loads(
        json.dumps(
            {
                k: result[k]
                for k in ("hashes", "ends", "work", "real_actions", "optimizer_updates")
            }
        )
    )


def finish_witness(method, values, reports, exits):
    distinct = method(exits, values)
    reports.append([int(distinct), values.numel(), tensor_hash(values)])
    return distinct


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    checkpoint = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
    rank = int(checkpoint["rank"])
    site = Path(__file__).resolve().parent
    gold = json.loads((site / f"gold-{rank}.json").read_bytes())
    leaves = []
    finish = ExitValues.finish

    def receive(exits, values):
        return finish_witness(finish, values, leaves, exits)

    with witness() as misses, patch.object(ExitValues, "finish", receive):
        result = bench.run(checkpoint, 768, "normal", [], [], 4, False)
    assert outputs(result) == gold and len(leaves) == 768 and len(misses) > 0
    report = dict(
        rank=rank,
        round=checkpoint["round"] + 1,
        misses=misses,
        leaves=leaves,
        output=gold,
        seconds_with_witness=result["wall_seconds"],
    )
    (site / "result.json").write_text(json.dumps(report))
    print(
        rank,
        len(leaves),
        sum(r[0] for r in misses),
        sum(r[0] for r in leaves),
        sum(r[1] for r in leaves),
        misses[0][:2],
        flush=True,
    )
