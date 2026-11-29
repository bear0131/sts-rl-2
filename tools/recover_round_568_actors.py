"""Recover original actor tickets and surviving action journals without running the sampler."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch


def load_rank(path, number):
    cp = torch.load(path, map_location="cpu", weights_only=False)
    if cp["round"] != number or len(cp["rng"]) != len(cp["games"]) + 2:
        raise ValueError(f"unexpected actor checkpoint at {path}")
    return cp


def recover_slot(start, expected, opened, closed, horizon):
    rng = np.random.PCG64()
    rng.state = start
    tickets = rng.random_raw(horizon)
    if rng.state != expected:
        raise ValueError("actor stream did not reach round 569")
    journal = closed["actions"]
    if opened["backend_seed"] == closed["backend_seed"]:
        earlier = opened["actions"]
        if journal[:len(earlier)] != earlier or len(journal) != len(earlier) + horizon:
            raise ValueError("same episode lost its journal prefix")
        journal = journal[len(earlier):]
    if len(journal) > horizon:
        raise ValueError("reset journal includes more steps than the round")
    actions = np.full(horizon, -1, dtype="<i2")
    for step, entry in enumerate(journal, start=horizon - len(journal)):
        if entry["kind"] != "thin" or not 0 <= entry["action"] < 198:
            raise ValueError("expected one public action per journal row")
        actions[step] = entry["action"]
    return tickets, actions


def recover(archive, resumed, reference, destination):
    with gzip.open(reference, "rt", encoding="utf8") as stream:
        contract = json.load(stream)
    original = sorted(contract["input_checkpoints"], key=lambda x: x["rank"])
    if [row["rank"] for row in original] != list(range(4)):
        raise ValueError("expected the four original rank inputs")
    slots, horizon = 128, 768
    end = {}
    for file in sorted(resumed.glob("rank*/checkpoint-569.pt")):
        cp = load_rank(file, 569)
        for game, state in zip(cp["games"], cp["rng"][:len(cp["games"])], strict=True):
            increment = state["state"]["inc"]
            if increment in end:
                raise ValueError("two final slots share an actor stream")
            end[increment] = (game["base"], state)
    if len(end) != len(original) * slots:
        raise ValueError("incomplete set of final actor streams")

    tickets = np.empty((len(original), horizon, slots), dtype="<u8")
    # A missing prefix belongs to an episode no longer journaled at round 569.
    actions = np.full(tickets.shape, -1, dtype="<i2")
    stats = []
    for row in original:
        rank = row["rank"]
        path = archive / f"rank{rank}/checkpoint-568.pt"
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"wrong round 568 checkpoint for rank {rank}")
        cp = load_rank(path, 568)
        if cp["rank"] != rank or len(cp["games"]) != slots or cp["signature"]["config"]["horizon"] != horizon:
            raise ValueError("wrong slot, rank or horizon")
        states = []
        for slot, (start, game) in enumerate(zip(cp["rng"][:slots], cp["games"], strict=True)):
            closed, expected = end.pop(start["state"]["inc"])
            try:
                raw, journal = recover_slot(start, expected, game["base"], closed, horizon)
            except ValueError as ex:
                raise ValueError(f"rank {rank}, slot {slot}: {ex}") from ex
            tickets[rank, :, slot] = raw
            actions[rank, :, slot] = journal
            states.append(expected)
        known = actions[rank] >= 0
        stats.append(dict(rank=rank, tickets=int(tickets[rank].size),
                          known_actions=int(known.sum()), complete_slots=int(known.all(axis=0).sum()),
                          final_rng_sha256=hashlib.sha256(json.dumps(states, sort_keys=True).encode()).hexdigest(),
                          ticket_sha256=hashlib.sha256(tickets[rank].tobytes()).hexdigest(),
                          journal_sha256=hashlib.sha256(actions[rank].tobytes()).hexdigest()))
    if end:
        raise ValueError("unmatched final actor streams")
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".npz") as output:
        path = Path(output.name)
    try:
        np.savez_compressed(path, real_tickets=tickets, journal_actions=actions)
        path.replace(destination)
    finally:
        path.unlink(missing_ok=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="directory containing the four rank*/checkpoint-568.pt")
    parser.add_argument("resumed", type=Path, help="directory with the original or redistributed round 569 slots")
    parser.add_argument("output", type=Path, help="private NPZ, indexed by original rank, real step, slot")
    args = parser.parse_args()
    reference = Path(__file__).resolve().parents[1] / "worklog/sampling-residual-568.json.gz"
    print(json.dumps(recover(args.archive, args.resumed, reference, args.output), indent=2))
