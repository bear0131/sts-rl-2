"""Compare one completed native trajectory with its original rank, without updating weights."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from sts2.learning.native_update import digest, episode_results, observation_space, training_batch
from sts2.learning.token_ppo import TokenAgent, TokenConfig


def audit(directory, checkpoint):
    source = Path(__file__).resolve().parents[1] / "worklog/sampling-residual-568.json.gz"
    with gzip.open(source, "rt", encoding="utf-8") as stream:
        reference = json.load(stream)
    schema = json.loads((directory / "schema.json").read_bytes())
    rank = schema["rank"]
    recorded = next(r for r in reference["runs"]["production"] if r["rank"] == rank)
    expected = next(r for r in recorded["results"] if r["mode"] == "normal")
    weights = next(c["sha256"] for c in reference["input_checkpoints"] if c["rank"] == rank)
    if schema["checkpoint_sha256"] != weights or digest(checkpoint) != weights:
        raise ValueError("wrong original checkpoint for the recorded rank")
    if (
        schema["format"] != "sts-native-rollout-v2"
        or schema["weight_round"] != recorded["round"]
        or schema["slots"] != list(range(recorded["slots"]))
        or schema["horizon"] != recorded["steps"]
        or (schema["normal_budget"], schema["boss_budget"])
        != (recorded["normal_budget"], recorded["boss_budget"])
    ):
        raise ValueError("generation, slots, horizon, search budgets or trajectory format differ")

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = TokenConfig(**state["signature"]["config"])
    if cfg.combat_return != "dual-gae" or (cfg.slots, cfg.horizon) != (recorded["slots"], recorded["steps"]):
        raise ValueError("original target configuration and trajectory disagree")
    model = TokenAgent.from_checkpoint(observation_space(), state).cuda().eval()
    buf, done = training_batch(directory, schema, model, cfg, "cuda", outer_lam=None)
    _, endings = episode_results(buf, done, state["balances"])
    columns = dict(buf.obs)
    for key in ("actions", "behavior", "values", "rewards", "advantages", "returns", "starts"):
        columns[key] = getattr(buf, key)
    if len(expected["hashes"]) != 96 or columns.keys() != expected["hashes"].keys():
        raise ValueError("native and historical training field sets differ")
    hashes = {
        key: hashlib.sha256(np.ascontiguousarray(col).view(np.uint8)).hexdigest()
        for key, col in columns.items()
    }
    different = [key for key, value in hashes.items() if value != expected["hashes"][key]]
    stats = json.loads((directory / "collection.json").read_bytes())
    expected_work = dict(
        expected["work"],
        real_actions=expected["real_actions"],
        optimizer_updates=expected["optimizer_updates"],
    )
    work = {key: stats[key] for key in expected_work}
    work_differences = {
        key: [expected_work[key], value] for key, value in work.items() if value != expected_work[key]
    }
    actual_ends = [list(entry) for entry in endings]
    first = next((i for i, (a, b) in enumerate(zip(actual_ends, expected["ends"])) if a != b), None)
    if first is None and len(actual_ends) != len(expected["ends"]):
        first = min(len(actual_ends), len(expected["ends"]))
    return dict(
        rank=rank,
        weight_round=schema["weight_round"],
        checkpoint_sha256=weights,
        score_source=schema["score_source"],
        collector_seconds=stats["rollout_sec"],
        outer_lambda=cfg.room_lambda,
        inner_lambda=cfg.room_lambda,
        matches_reference=not different and not work_differences and first is None,
        hashes=hashes,
        different_fields=different,
        work=work,
        different_work=work_differences,
        ends=actual_ends,
        reference_ending_count=len(expected["ends"]),
        first_different_ending=first,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    report = audit(args.trajectory, args.checkpoint)
    print(json.dumps(report, indent=2, allow_nan=False))
    raise SystemExit(0 if report["matches_reference"] else 1)
