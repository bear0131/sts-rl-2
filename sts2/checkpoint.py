"""Read a complete, content-checked COMBAT49 generation."""

from pathlib import Path
import hashlib
import json

import numpy as np
import torch


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unpack(value):
    if isinstance(value, list):
        return [unpack(v) for v in value]
    if not isinstance(value, dict):
        return value
    kind = value.get("$type")
    if kind == "array":
        return (
            np.frombuffer(value["bytes"].numpy(), dtype=value["dtype"])
            .reshape(value["shape"])
            .copy()
        )
    if kind == "tuple":
        return tuple(unpack(v) for v in value["items"])
    if kind == "deque":
        from collections import deque

        return deque((unpack(v) for v in value["items"]), maxlen=value["maxlen"])
    return {k: unpack(v) for k, v in value.items()}


def observation_digest(obs):
    digest = hashlib.sha256()
    for key, array in sorted(obs.items()):
        value = np.ascontiguousarray(array)
        for part in (
            key.encode(),
            value.dtype.str.encode(),
            repr(value.shape).encode(),
            value.tobytes(),
        ):
            digest.update(part)
    return digest.hexdigest()


def read_generation(directory):
    root = Path(directory)
    meta = json.loads((root / "manifest.json").read_text())
    if meta["format"] != "sts2.checkpoint/1" or meta["ranks"] not in (
        [0],
        list(range(4)),
    ):
        raise ValueError("unsupported or incomplete generation")
    required = {"policy.pt", "adam.pt", "variables.pt"} | {
        f"rank{i}.pt" for i in meta["ranks"]
    }
    if set(meta["files"]) != required:
        raise ValueError("generation file set mismatch")
    for name, digest in meta["files"].items():
        if sha256(root / name) != digest:
            raise ValueError(f"checkpoint checksum mismatch: {name}")
    return meta


def load_rank(directory, rank):
    root = Path(directory)
    meta = read_generation(root)
    if rank not in meta["ranks"]:
        raise ValueError("unknown rank")
    state = unpack(
        torch.load(root / f"rank{rank}.pt", map_location="cpu", weights_only=True)
    )
    obs = state["model"]["_last_obs"]
    if observation_digest(obs) != state["environment"]["last_observation_sha256"]:
        raise ValueError("restored observation mismatch")
    return state


def load_parameters(directory):
    root = Path(directory)
    read_generation(root)
    return tuple(
        torch.load(root / name, map_location="cpu", weights_only=True)
        for name in ("policy.pt", "adam.pt")
    )
