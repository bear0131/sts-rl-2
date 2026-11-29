"""Repartition token trainer ranks at a shared committed checkpoint."""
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


def split(state, name, world, rank):
    """Split a parent rank into contiguous slot ranges without restarting any game."""
    sig = state["signature"]
    old_world, slots = sig["world"], sig["config"]["slots"]
    if world <= old_world or world % old_world:
        raise ValueError("new world must be a multiple of the old world")
    parts = world // old_world
    parent, part = divmod(rank, parts)
    if not 0 <= rank < world or parent != state["rank"] or slots % parts:
        raise ValueError("rank does not own an even range of the source slots")
    if any(len(state[k]) != slots for k in ("games", "balances", "starts")) or len(state["rng"]) != slots + 2:
        raise ValueError("incomplete source environment or RNG state")
    width = slots // parts
    begin, end = part * width, (part + 1) * width
    out = dict(state, rank=rank, signature=deepcopy(sig))
    out["signature"].pop("fork_from", None)
    out["signature"].update(world=world, run_id=name)
    out["signature"]["config"]["slots"] = width
    for key in ("games", "starts", "balances"):
        out[key] = state[key][begin:end]
    rng = list(state["rng"][begin:end])
    for saved in state["rng"][-2:]:
        # The source has one search and one optimizer generator per rank.
        bg = np.random.PCG64()
        bg.state = saved
        rng.append(bg.jumped(part).state if part else saved)
    out["rng"] = rng
    # This counter was saved only in aggregate. Preserve its sum exactly.
    count, rem = divmod(state["completed"], parts)
    out["completed"] = count + (part < rem)
    def record(v):
        slot = int(v[-1])
        if slot not in range(slots):
            raise ValueError("ending outside source rank")
        return (*v[:-1], slot - begin) if begin <= slot < end else None
    out["recent"] = [r for v in state["recent"] if (r := record(v)) is not None]
    out["recent_slots"] = {}
    for slot, v in state["recent_slots"].items():
        if slot != v[-1]:
            raise ValueError("ending belongs to another slot")
        r = record(v)
        if r is not None:
            out["recent_slots"][r[-1]] = r
    return out


def common_weights(states, reports):
    if len(reports) != len(states):
        raise ValueError("one committed round report is required per source")
    weights = set()
    for state, r in zip(states, reports, strict=True):
        signature = state["signature"]
        if (r["run_id"], r["round"], r["rank"], r["world"]) != (
                signature["run_id"], state["round"], state["rank"], signature["world"]):
            raise ValueError("source report does not describe this checkpoint")
        digest = r["weight_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid committed weight digest")
        weights.add(digest)
    if len(weights) != 1:
        raise ValueError("source weight receipts differ")
    return weights.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--world", type=int, required=True)
    parser.add_argument("checkpoints", nargs="+", type=Path, help="all source files in rank order")
    parser.add_argument("--source-reports", nargs="+", type=Path,
                        help="committed per-rank round reports if stored away from their checkpoints")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = [torch.load(p, map_location="cpu", weights_only=False) for p in args.checkpoints]
    n = len(sources)
    if (args.world < 2 or args.world == n or [s["rank"] for s in sources] != list(range(n))
            or n != sources[0]["signature"]["world"] or max(n, args.world) % min(n, args.world)):
        raise ValueError("need every source rank in order")
    size = n // args.world
    fixed = ["agent", "adam", "delta", "precision", "signature", "round"]
    if "muon" in sources[0]:
        fixed.append("muon")
    if any(not equal(s[k], sources[0][k]) for s in sources[1:] for k in fixed):
        raise ValueError("source ranks do not share a committed optimizer state")
    reports = args.source_reports or [p.with_name(f"round-{s['round']}.json") for p, s in zip(args.checkpoints, sources)]
    weights = None
    if args.world > n or args.source_reports or all(p.is_file() for p in reports):
        weights = common_weights(sources, [json.loads(p.read_bytes()) for p in reports])
    digests = []
    for p in args.checkpoints:
        with p.open("rb") as f:
            digests.append(hashlib.file_digest(f, "sha256").hexdigest())
    for rank in range(args.world):
        if args.world > n:
            group = [sources[rank // (args.world // n)]]
            state = split(group[0], args.output.name, args.world, rank)
        else:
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
                      slots=len(state["games"]), source_sha256=[digests[s["rank"]] for s in group], sha256=checksum,
                      search_and_update_rng_source_rank=group[0]["rank"])
        if weights:
            report["weight_sha256"] = weights
        if args.world > n:
            part = rank % (args.world // n)
            report.update(source_slot_start=part * len(state["games"]), rank_rng_jump=part)
        rp = rd / f"round-{state['round']}.json"
        tmp = rp.with_suffix(".tmp")
        tmp.write_text(json.dumps(report))
        os.replace(tmp, rp)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
