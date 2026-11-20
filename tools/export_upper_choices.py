"""Export actual upper decisions and terminal returns from the matched frozen trajectory panel."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

if __package__:
    from .score_frozen_trajectory import select_states
else:
    from score_frozen_trajectory import select_states


def export(checkpoint, donor, output, layout_path, selection_seed):
    from sts2.checkpoint import Generation
    from sts2.learning.collect import stack
    torch.set_num_threads(1)
    model = Generation(checkpoint).rank(0)["model"]
    if not layout_path.exists():
        spaces = {k: {n: np.asarray(x[n]).tolist() for n in ("low", "high")} | {"dtype": x["dtype"]}
                  for k, x in model["observation_space"]["spaces"].items()}
        meta = dict(spaces=spaces, config=model["policy_kwargs"])
        tmp = layout_path.with_suffix(".part")
        tmp.write_bytes(gzip.compress(json.dumps(meta, separators=(",", ":")).encode(), mtime=0))
        tmp.replace(layout_path)
    observations, records = [], []
    for row in donor["roots"]:
        if "exclusion" in row:
            continue
        for obs, item in select_states(model, row, selection_seed):
            if item["kind"] == "upper":
                action = row["journal"][item["step"]][0]
                if action not in item["legal"]:
                    raise ValueError("recorded action is not legal on the replayed observation")
                observations.append(obs)
                records.append(dict(**item, action=action))
    meta = dict(donor=donor["rollout"]["model_digest"], first_seed=donor["rollout"]["seed"],
                selection_seed=selection_seed, rows=records)
    tmp = output.with_suffix(".part")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **stack(observations),
                            _metadata=np.frombuffer(json.dumps(meta, separators=(",", ":")).encode(), dtype=np.uint8))
    tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "donor", "output", "layout"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--selection-seed", default=2035420157, type=int)
    args = parser.parse_args()
    export(args.checkpoint, json.loads(gzip.decompress(args.donor.read_bytes())), args.output,
           args.layout, args.selection_seed)
