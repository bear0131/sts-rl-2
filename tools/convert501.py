"""Convert the trusted four-shard COMBAT49 128-env projection, with atomic publication."""
import argparse
import base64
from collections import deque
from dataclasses import dataclass, asdict
import hashlib
import io
import json
from pathlib import Path
import pickle
import shutil
import tempfile
import zipfile

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.utils import ConstantSchedule, FloatSchedule

from sts2.checkpoint import load_rank, observation_digest, read_generation, sha256


@dataclass
class RewardState:
    hp: int
    act: int
    floor: int
    outcome: str


def cpu_storage(data):
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


class LegacyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("rl.training.reward", "RewardState"):
            return RewardState
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return cpu_storage
        if module.startswith(("rl.", "env.", "bridge.", "configs.")):
            raise ValueError(f"unreviewed legacy type {module}.{name}")
        return super().find_class(module, name)


class LegacyPickle:
    Unpickler = LegacyUnpickler
    load = pickle.load


def pack(x):
    if isinstance(x, np.ndarray):
        if x.dtype.hasobject:
            raise ValueError("object array in checkpoint")
        raw = np.frombuffer(x.tobytes(order="C"), dtype=np.uint8).copy()
        return {"$type": "array", "shape": list(x.shape), "dtype": x.dtype.str, "bytes": torch.from_numpy(raw)}
    if isinstance(x, np.generic):
        return pack(x.item())
    if isinstance(x, RewardState):
        return {"$type": "reward", **asdict(x)}
    if isinstance(x, spaces.Dict):
        return {"$type": "dict_space", "spaces": {k: pack(v) for k, v in x.spaces.items()}}
    if isinstance(x, spaces.Box):
        return {"$type": "box", "low": pack(x.low), "high": pack(x.high), "dtype": x.dtype.str}
    if isinstance(x, spaces.Discrete):
        return {"$type": "discrete", "n": int(x.n), "start": int(x.start)}
    if isinstance(x, FloatSchedule) and isinstance(x.value_schedule, ConstantSchedule):
        return {"$type": "constant_schedule", "value": float(x(1.0))}
    if isinstance(x, dict):
        if "$type" in x:
            raise ValueError("reserved field in checkpoint")
        return {k: pack(v) for k, v in x.items()}
    if isinstance(x, (tuple, deque)):
        node = {"$type": "tuple" if isinstance(x, tuple) else "deque", "items": [pack(v) for v in x]}
        if isinstance(x, deque):
            node["maxlen"] = x.maxlen
        return node
    if isinstance(x, list):
        return [pack(v) for v in x]
    if x is None or isinstance(x, (int, float, bool, str, bytes, torch.Tensor)):
        return x
    raise TypeError(f"unsupported field: {type(x)}")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def convert(source, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "generation"
        stage.mkdir()
        meta = dict(format="sts2.checkpoint/1", round=501, global_step=394002432,
                    ranks=list(range(4)), slots_per_rank=128, sources=[], files={})
        known = json.loads((Path(__file__).resolve().parents[1] / "tests/round501/sources.json").read_text())
        for rank in meta["ranks"]:
            path = source / f"rank{rank}" / "step-000394002432"
            check(sha256(path / "manifest.json") == known[rank]["manifest"], f"wrong round-501 projection for rank {rank}")
            manifest = json.loads((path / "manifest.json").read_text())
            check((manifest["rank"], manifest["world_size"], manifest["rollout_round"], manifest["global_step"],
                   manifest["config"]["n_envs"]) == (rank, 4, 501, 394002432, 128), "wrong source")
            check(set(manifest["sha256"]) == {"learner.pt", "environment.pt", "model.zip"}, "source file set")
            for name, digest in manifest["sha256"].items():
                check(sha256(path / name) == digest, f"source checksum mismatch: rank{rank}/{name}")
            with zipfile.ZipFile(path / "model.zip") as archive:
                members = {"policy.pth": "policy.pt", "policy.optimizer.pth": "adam.pt",
                           "pytorch_variables.pth": "variables.pt"}
                check(set(archive.namelist()) == set(members) | {"data", "_stable_baselines3_version", "system_info.txt"}, "unexpected model member")
                for name, dest in members.items():
                    with archive.open(name) as src:
                        if rank == 0:
                            with (stage / dest).open("xb") as out:
                                shutil.copyfileobj(src, out)
                            meta["files"][dest] = sha256(stage / dest)
                            torch.load(stage / dest, map_location="cpu", weights_only=True)
                        else:
                            check(hashlib.file_digest(src, "sha256").hexdigest() == meta["files"][dest],
                                  f"rank {rank} differs in {name}")
                data = json.loads(archive.read("data"))
            for key, v in data.items():
                if not isinstance(v, dict) or ":serialized:" not in v:
                    continue
                if key in ("policy_class", "rollout_buffer_class"):
                    import pickletools
                    names = [arg for op, arg, _ in pickletools.genops(base64.b64decode(v[":serialized:"]))
                             if op.name in ("SHORT_BINUNICODE", "BINUNICODE")]
                    expected = ["rl.policies.deck_latent", "DeckLatentPolicy"] if key == "policy_class" else ["rl.algorithms.search_auxiliary", "SearchRolloutBuffer"]
                    check(names == expected, f"unsupported {key}")
                    data[key] = {"policy_class": "deck-latent-combat-v1", "rollout_buffer_class": "search-rollout-v1"}[key]
                else:
                    data[key] = LegacyUnpickler(io.BytesIO(base64.b64decode(v[":serialized:"]))).load()
            state = {"model": data}
            for name in ("learner", "environment"):
                state[name] = torch.load(path / (name + ".pt"), map_location="cpu", pickle_module=LegacyPickle)
            environment = state["environment"]
            check(len(environment["states"]) == 128 and data["n_envs"] == 128 and
                  data["ppo_rollouts_completed"] == 501 and data["num_timesteps"] == state["learner"]["global_step"] == 394002432,
                  "payload geometry or counters mismatch")
            check(np.array_equal(data["_last_episode_starts"], state["learner"]["last_episode_starts"]), "episode boundary mismatch")
            check(observation_digest(data["_last_obs"]) == environment["last_observation_sha256"], "invalid observations")
            name = f"rank{rank}.pt"
            torch.save(pack(state), stage / name)
            meta["files"][name] = sha256(stage / name)
            meta["sources"].append(dict(rank=rank, manifest=sha256(path / "manifest.json"),
                                   parent=manifest["environment_projection"]["parent_manifest_sha256"],
                                   observation=environment["last_observation_sha256"]))
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        read_generation(stage)
        for rank in meta["ranks"]:
            load_rank(stage, rank)
        stage.rename(output)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.source, args.output), indent=2))
