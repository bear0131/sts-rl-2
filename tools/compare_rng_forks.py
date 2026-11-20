"""Compare actual native gradients and whole-round Adam updates from independent rollout forks."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import torch

if __package__:
    from .measure_upper_directions import group_for
    from .weight_directions import compare
else:
    from measure_upper_directions import group_for
    from weight_directions import compare


def native_group(name):
    name = name.removeprefix("core.")
    if name.startswith(("combat.pointer_", "combat.end.", "combat.complete_head.")):
        return "combat_actor_head"
    if name.startswith("combat.value_head."):
        return "combat_value_head"
    if name.startswith("combat."):
        return "combat_encoders"
    return group_for(name)


def analyze(directory):
    torch.set_num_threads(2)
    cases, receipts = {}, {}
    for wave in range(3):
        pins = json.loads((directory / f"direction-setup-{wave}.json").read_bytes())
        sampled = json.loads((directory / f"direction-{wave}-receipts.json").read_bytes())
        for group in range(2):
            rank = 2*group
            name = pins[rank]["id"]
            start = pins[rank:rank+2]
            ids = [h for shard in start for h in shard["observations"]]
            cases[name] = dict(wave=wave, group=group, seed=start[0]["seed"],
                               observations_sha256=hashlib.sha256("".join(ids).encode()).hexdigest(),
                               initial_policy=start[0]["hashes"]["policy.pth"],
                               initial_adam=start[0]["hashes"]["policy.optimizer.pth"],
                               rows=sum(v["metrics"]["rows"] for v in sampled[rank:rank+2]),
                               optimizer_steps=sampled[rank]["metrics"]["optimizer_steps"])
            receipts[name] = [r["metrics"] for r in sampled[rank:rank+2]]
    if len({v["initial_policy"] for v in cases.values()}) != 1 or len({v["initial_adam"] for v in cases.values()}) != 1:
        raise ValueError("forks did not start from the same policy and optimizer")
    if any(v["rows"] != 393216 or v["optimizer_steps"] != 24 for v in cases.values()):
        raise ValueError("forks do not cover a full matched PPO round")
    pairs = {}
    for index, kind in enumerate(("gradient_first_batch", "displacement_first_step", "displacement_full_round")):
        vectors = {}
        for name in cases:
            source = directory / "exact-vectors" / name / f"round-{index}.pth"
            receipt = json.loads(source.with_suffix(".json").read_bytes())
            with source.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != receipt["policy_sha256"]:
                    raise ValueError("measured vector failed verification")
            vectors[name] = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        zero = {key: torch.zeros_like(v) for key, v in next(iter(vectors.values())).items()}
        for a, b in combinations(cases, 2):
            same_start = cases[a]["observations_sha256"] == cases[b]["observations_sha256"]
            same_seed = cases[a]["seed"] == cases[b]["seed"]
            key = a+" vs "+b
            entry = pairs.setdefault(key, dict(same_initial_environments=same_start,
                                               same_sampling_seed=same_seed, metrics={}))
            entry["metrics"][kind] = compare(zero, vectors[a], zero, vectors[b], group_for=native_group)
    return dict(format="sts2.full-round-independent-directions/1", cases=cases,
                per_rank_sampler_receipts=receipts, pairs=pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.write_text(json.dumps(analyze(args.directory), allow_nan=False, indent=2)+"\n", encoding="utf-8", newline="\n")
