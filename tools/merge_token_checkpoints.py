"""Merge contiguous token trainer ranks at a common checkpoint for a smaller ring."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import os

import numpy as np
import torch


def equal(left, right):
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal(left[k], right[k]) for k in left)
    if isinstance(left, (tuple, list)):
        return type(left) is type(right) and len(left) == len(right) and all(map(equal, left, right))
    return left == right


def merge(states, name, world):
    first = states[0]
    sig = first["signature"]
    if not 2 <= world < sig["world"] or len(states) * world != sig["world"]:
        raise ValueError("new ranks must partition the complete old ring evenly")
    ranks = [s["rank"] for s in states]
    rank = ranks[0] // len(states)
    if rank not in range(world) or ranks != list(range(rank * len(states), (rank + 1) * len(states))):
        raise ValueError("expected consecutive source ranks in slot order")
    slots = sig["config"]["slots"]
    combined = dict(first)
    for s in states:
        if s.keys() != first.keys() or any(not equal(first[k], s[k]) for k in
                ("signature", "round", "precision", "agent", "adam", "delta", *(["muon"] if "muon" in first else []))):
            raise ValueError("source weights, optimizer, update or configuration differ")
        if any(len(s[k]) != slots for k in ("games", "starts", "balances")) or len(s["rng"]) != slots + 2:
            raise ValueError("incomplete source environment or RNG state")
    new_sig = deepcopy(sig)
    new_sig.pop("fork_from", None)
    new_sig.update(world=world, run_id=name)
    new_sig["config"]["slots"] = slots * len(states)
    combined.update(rank=rank, signature=new_sig, completed=sum(s["completed"] for s in states))
    for key in ("starts", "balances"):
        combined[key] = np.concatenate([s[key] for s in states])
    combined["games"] = [g for s in states for g in s["games"]]
    combined["rng"] = [g for s in states for g in s["rng"][:-2]] + first["rng"][-2:]
    recent = []
    last = {}
    for shard, s in enumerate(states):
        offset = shard * slots
        def rebase(result):
            if int(result[-1]) not in range(slots):
                raise ValueError("invalid game slot")
            return (*result[:-1], int(result[-1]) + offset)
        # Source checkpoints record local completion order, without timestamps across ranks.
        recent.extend((i - len(s["recent"]), shard, rebase(v)) for i, v in enumerate(s["recent"]))
        for slot, record in s["recent_slots"].items():
            if slot != record[-1]:
                raise ValueError("ending belongs to another slot")
            last[slot + offset] = rebase(record)
    combined["recent"] = [record for _, _, record in sorted(recent)]
    combined["recent_slots"] = last
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("checkpoints", nargs="+", type=Path, help="all source files in rank order")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = [torch.load(p, map_location="cpu", weights_only=False) for p in args.checkpoints]
    n = len(sources)
    if (not 2 <= args.world < n or [s["rank"] for s in sources] != list(range(n))
            or n != sources[0]["signature"]["world"] or n % args.world):
        raise ValueError("need every source rank in order")
    size = n // args.world
    fixed = ["agent", "adam", "delta", "precision", "signature", "round"]
    if "muon" in sources[0]:
        fixed.append("muon")
    if any(not equal(s[k], sources[0][k]) for s in sources[1:] for k in fixed):
        raise ValueError("source ranks do not share a committed optimizer state")
    digests = []
    for p in args.checkpoints:
        with p.open("rb") as f:
            digests.append(hashlib.file_digest(f, "sha256").hexdigest())
    for rank in range(args.world):
        group = sources[rank*size:(rank+1)*size]
        state = merge(group, args.output.name, args.world)
        rd = args.output / f"rank{rank}"
        rd.mkdir(exist_ok=True, parents=True)
        dest = rd / f"checkpoint-{state['round']}.pt"
        if dest.exists():
            raise FileExistsError(dest)
        tmp = dest.with_suffix(".tmp")
        torch.save(state, tmp)
        os.replace(tmp, dest)
        with dest.open("rb") as f:
            checksum = hashlib.file_digest(f, "sha256").hexdigest()
        report = dict(event="topology_handoff", run_id=args.output.name, round=state["round"], rank=rank,
                      world=args.world, parent=group[0]["signature"]["run_id"], source_ranks=[s["rank"] for s in group],
                      slots=len(state["games"]), source_sha256=digests[rank*size:(rank+1)*size], sha256=checksum,
                      search_and_update_rng_source_rank=group[0]["rank"])
        rp = rd / f"round-{state['round']}.json"
        tmp = rp.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        os.replace(tmp, rp)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
