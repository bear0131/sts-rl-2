"""Stage a generation and publish it atomically after verifying every shard."""

from collections import deque
import io
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from sts2.checkpoint import sha256, read_generation


def encode_state(item):
    if isinstance(item, np.ndarray):
        if item.dtype.hasobject:
            raise TypeError("unsupported object array")
        data = torch.from_numpy(np.frombuffer(item.tobytes(), np.uint8).copy())
        return {
            "$type": "array",
            "shape": list(item.shape),
            "dtype": item.dtype.str,
            "bytes": data,
        }
    if isinstance(item, np.generic):
        return encode_state(item.item())
    if isinstance(item, (tuple, deque)):
        value = {
            "$type": "tuple" if isinstance(item, tuple) else "deque",
            "items": [encode_state(v) for v in item],
        }
        if isinstance(item, deque):
            value["maxlen"] = item.maxlen
        return value
    if isinstance(item, dict):
        return {k: encode_state(v) for k, v in item.items()}
    if isinstance(item, list):
        return [encode_state(v) for v in item]
    if torch.is_tensor(item):
        return item.detach().cpu()
    if item is None or isinstance(item, (int, float, bool, str, bytes)):
        return item
    raise TypeError(type(item))


def optimizer_state(adam):
    saved = adam.state_dict()
    return dict(
        param_groups=saved["param_groups"],
        state={
            key: {
                name: (t.detach().cpu() if torch.is_tensor(t) else t)
                for name, t in values.items()
            }
            for key, values in saved["state"].items()
        },
    )


def publish(
    parent,
    out,
    core,
    adam,
    state,
    *,
    rank,
    world,
    slots,
    round_number,
    step,
    exchange=None,
):
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "generation"
        stage.mkdir()
        for name, value in [
            (
                "policy.pt",
                {"core." + k: v.detach().cpu() for k, v in core.state_dict().items()},
            ),
            ("adam.pt", optimizer_state(adam)),
            (
                "variables.pt",
                torch.load(
                    parent / "variables.pt", map_location="cpu", weights_only=True
                ),
            ),
        ]:
            torch.save(value, stage / name)
        payload = io.BytesIO()
        torch.save(encode_state(state), payload)
        shards = (
            {rank: payload.getvalue()}
            if exchange is None
            else exchange.gather(payload.getvalue())
        )
        for i, blob in shards.items():
            (stage / f"rank{i}.pt").write_bytes(blob)
        files = {p.name: sha256(p) for p in sorted(stage.iterdir())}
        meta = dict(
            format="sts2.checkpoint/1",
            round=round_number,
            global_step=step,
            ranks=list(range(world)),
            slots_per_rank=slots,
            parent=sha256(parent / "manifest.json"),
            files=files,
        )
        if exchange:
            for name in ("policy.pt", "adam.pt", "variables.pt"):
                hashes = exchange.gather(files[name].encode())
                if len(set(hashes.values())) != 1:
                    raise ValueError(f"distributed checkpoint disagrees on {name}")
        (stage / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
        read_generation(stage)
        if exchange:
            exchange.scalars(dict(staged=1.0))
        stage.rename(out)
    return meta


def retire_oldest(created):
    """Only retire directories published in this invocation, after a successor is committed."""
    import shutil

    oldest = created[0]
    retired = oldest.with_name(".retiring-" + oldest.name)
    oldest.rename(retired)
    shutil.rmtree(retired)
    created.pop(0)
