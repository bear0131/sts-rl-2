"""Prepare an isolated late-stage learning rate trial for the deployed joint learner.

Input is the 8bd1f41f research release. The saved min_lr_ratio stays authoritative
for ordinary restores. A deliberate change must name the exact previous floor.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

TRAINER = "sts2/v2/wmt_stage2.py"
RESTORE = "sts2/v2/joint_checkpoint.py"
HASHES = {
    TRAINER: "a81ef573a6bca67ff63aa6f9fdcc2dc7dce54fc7aa1bf26447a1d03a30b6f1fc",
    RESTORE: "b43379a6b9d26a73f721d4e29056fc3ab56140def91a09a4aa3a86f1a0d212e5",
}

FLOOR_CHECK = '''    previous = getattr(args, "joint_min_lr_from", None)
    if previous is not None:
        if (args.pred_sub_mode != "joint_pred91" or not args.resume_dir
                or args.lr_decay_rounds <= 0
                or args.resume_round < max(args.lr_warmup_rounds, args.lr_decay_start_round) + args.lr_decay_rounds
                or not (0 < args.min_lr_ratio < previous <= 1)
                or old.get("min_lr_ratio") != previous):
            raise ValueError("invalid joint LR floor migration")
        old["min_lr_ratio"] = config["min_lr_ratio"]
'''
CLI = '''    ap.add_argument("--joint-min-lr-from", type=float, default=None,
                    help="Explicit previous minimum ratio for a lower post-decay joint LR on resume")
'''


def insert_once(src: str, anchor: str, text: str) -> str:
    if src.count(anchor) != 1:
        raise ValueError(f"Unexpected source structure at {anchor!r}")
    return src.replace(anchor, text + anchor)


def build(src: Path, dst: Path) -> None:
    """Create a new release directory without modifying any source or run files."""
    src = src.resolve(strict=True)
    dst = dst.resolve()
    if dst == src or src in dst.parents or dst.exists():
        raise ValueError("Destination must be new and outside the original release")
    source = {}
    for name, sha in HASHES.items():
        raw = (src / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Wrong base release for {name}")
        source[name] = raw.decode("utf-8")
    source[TRAINER] = insert_once(source[TRAINER], '    ap.add_argument("--min-lr-ratio",', CLI)
    source[RESTORE] = insert_once(source[RESTORE], "    if old != config:\n", FLOOR_CHECK)
    for name, code in source.items():
        compile(code, name, "exec")
    dst.mkdir(parents=True, exist_ok=False)
    shutil.copytree(src / "sts2", dst / "sts2", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for name, code in source.items():
        (dst / name).write_bytes(code.encode("utf-8"))
    for entry in [src / "build", *src.glob("sts_pred91_select*.so")]:
        (dst / entry.name).symlink_to(entry.resolve(strict=True), target_is_directory=entry.is_dir())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    build(args.source, args.destination)
