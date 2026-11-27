import hashlib
import json
from pathlib import Path
from .run_device import artifact_directory


def schema_digest():
    return json.loads(
        (Path(__file__).resolve().parents[2] / "cuda/inputs.json").read_text()
    )["deck/deck_schema.h"]


def battle_layout(build):
    if not build.get("training_battle"):
        return [16864, 112]
    if "rule_program_layout" in build:
        sizes = build["rule_program_layout"]
        if (not isinstance(sizes, list) or len(sizes) != 2 or
                any(type(size) is not int or size <= 0 for size in sizes)):
            raise ValueError("invalid rule-program battle/action sizes")
        return sizes
    pending_only = "training/event_queue.h" in build["training_sources"]
    return [6512 if pending_only else 8248, 56]


def binary(kind):
    root = artifact_directory()
    manifest = Path(__file__).resolve().parents[2] / "cuda/inputs.json"
    receipt = json.loads((root / "build.json").read_text())
    if (
        receipt["format"] != "sts2.cuda/1"
        or receipt["inputs"] != hashlib.sha256(manifest.read_bytes()).hexdigest()
    ):
        raise ValueError("wrong material generation")
    path = root / (
        {"builder": "token_builder", "observer": "observer", "rules": "rules", "branch_inputs": "branch_inputs"}[kind]
        + ".cubin"
    )
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    if checksum != receipt["files"][path.name]:
        raise ValueError("kernel checksum: " + path.name)
    return path, checksum
