"""Recover independent battle snapshots for sts-archive-boundary, before sampling."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import gpu_search_bridge
import numpy as np
import torch

from sts2.checkpoint import observation_digest
from sts2.session import Session


def export(checkpoint, destination):
    archive = Path(__file__).resolve().parents[2] / "worklog/sampling-residual-568.json.gz"
    with gzip.open(archive, "rt", encoding="utf-8") as stream:
        references = json.load(stream)["input_checkpoints"]
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    rank = next((c["rank"] for c in references if c["sha256"] == digest), None)
    if rank is None:
        raise ValueError("checkpoint is outside the original four-rank archive")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["rank"] != rank or state["round"] != 568 or len(state["games"]) != 128:
        raise ValueError("checkpoint metadata differs from the archive")
    records = []
    for slot, saved in enumerate(state["games"]):
        game = Session(None, split_targets=state["signature"]["split_targets"])
        try:
            obs = game.restore(saved)
            if observation_digest(obs) != saved["visible_observation_sha256"]:
                raise ValueError(f"rank {rank} slot {slot} differs from the saved observation")
            if game.env.thick.bc is None or obs["combat_exit_anchor"].any():
                continue
            snapshot = gpu_search_bridge.State(game.env.thick.bc).snapshot()
            if not snapshot["portable"]:
                raise ValueError(f"rank {rank} slot {slot} has a pending opaque effect")
            words = np.asarray(snapshot["words"], dtype="<u8")
            if words.ndim != 1 or not words.size:
                raise ValueError(f"rank {rank} slot {slot} has no battle words")
            records.append(struct.pack("<I", words.size) + words.tobytes())
        finally:
            game.close()
    packet = struct.pack("<I", len(records)) + b"".join(records)
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        staged = Path(staging) / "packet"
        staged.write_bytes(packet)
        try:
            os.link(staged, destination)
        except FileExistsError:
            if destination.read_bytes() != packet:
                raise
    print(f"rank={rank} observations=128 battles={len(records)} "
          f"packet_sha256={hashlib.sha256(packet).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.destination)
