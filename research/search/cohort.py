"""Evaluate the first game on each requested native RNG lane through its actual ending."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess


def simulate_window(sampler, checkpoint, boundary, modules, preset, directory, offset, steps):
    base = directory / str(offset)
    advanced = base.with_suffix(".stsbat")
    with base.with_suffix(".log").open("w") as log:
        subprocess.run(
            [sampler, checkpoint, boundary, modules / "live.cubin", modules / "room.cubin",
             "--race-preset", preset, "--steps", str(steps), "--episode-log", base.with_suffix(".csv"),
             "--save-advanced", advanced],
            stdout=log, stderr=subprocess.STDOUT, check=True, timeout=900,
        )
    return advanced


def finish_games(audit, sampler, checkpoint, boundary, modules, preset, directory, first, count,
                 chunk, limit, *, first_window_steps=0):
    """An optional completed first window must be from the same caller and run."""
    active = set(range(count))
    games = []
    offset = 0
    while active and offset < limit:
        steps = min(chunk, limit - offset)
        if not offset and first_window_steps:
            steps = first_window_steps
            advanced = directory / "0.stsbat"
        else:
            advanced = simulate_window(sampler, checkpoint, boundary, modules, preset, directory, offset, steps)
        with (directory / f"{offset}.csv").open() as f:
            for row in csv.DictReader(f):
                slot, ordinal = int(row["slot"]), int(row["ordinal"])
                if not offset < ordinal <= offset + steps:
                    raise ValueError("episode ordinal is outside the sampling window")
                if slot in active:
                    games.append(dict(id=first + slot, steps=ordinal, floor=int(row["floor"]),
                                      win=int(row["win"]), truncated=int(row["truncated"])))
                    active.remove(slot)
        offset += steps
        if active and offset < limit:
            ids = directory / f"pending-{offset}.json"
            ids.write_text(json.dumps(sorted(active)))
            boundary = directory / f"pending-{offset}.stsbat"
            subprocess.run([audit, "select-games", advanced, ids, boundary], check=True, timeout=60)
    if active:
        raise RuntimeError(f"{len(active)} games have no ending by decision {limit}")
    games.sort(key=lambda row: row["id"])
    (directory / "games.json").write_text(json.dumps(games))
    return games


def run_games(args):
    import torch

    if min(args.count, args.chunk, args.limit) < 1 or args.first < 0:
        raise ValueError("invalid cohort range or horizon")
    args.out.mkdir(parents=True, exist_ok=False)
    boundary = args.out / "start.stsbat"
    # A frozen policy can start a new game. The resumable checkpoint remains
    # bound to its training boundary and its optimizer is never exported here.
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    frozen = args.out / "model.pt"
    torch.save({key: saved[key] for key in ("rank", "round", "signature", "agent")}, frozen)
    subprocess.run([args.binary, "seed-games", args.template, boundary, str(args.seed),
                    str(args.first), str(args.count), str(saved["rank"]), str(saved["round"])],
                   check=True, timeout=60)
    del saved
    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    manifest = dict(seed=args.seed, first=args.first, count=args.count, preset=args.preset,
                    checkpoint_sha256=digest(args.checkpoint), start_sha256=digest(boundary),
                    live_sha256=digest(args.modules / "live.cubin"), room_sha256=digest(args.modules / "room.cubin"))
    (args.out / "cohort.json").write_text(json.dumps(manifest, indent=2))
    games = finish_games(args.binary, args.sampler, frozen, boundary, args.modules,
                         args.preset, args.out, args.first, args.count, args.chunk, args.limit)
    print(json.dumps(dict(count=len(games), wins=sum(g["win"] for g in games),
                          truncated=sum(g["truncated"] for g in games))))
