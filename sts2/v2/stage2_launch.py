"""CPU admission for Stage 2. The single-node launcher checks before spawning torchrun."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from . import resume_preflight as gate

SOURCE = Path(__file__).with_name("wmt_stage2.py")
RECEIPT = "STS2_STAGE2_LAUNCH_RECEIPT"


def required_path(env):
    value = os.environ.get(env)
    if not value:
        raise ValueError(f"resume requires {env} (see Stage 2 resume in README.md)")
    return Path(value)


def rank_files(root, r, world):
    # Replacing a pinned shard (including by rename) invalidates admission.
    files = []
    for rank in range(world):
        path = root / f"rank{rank}" / f"stage2_r{r:03d}.pt"
        st = path.stat()
        files.append([st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns])
    return files


def environment():
    return {k: os.environ.get(k) for k in gate.ENV}


def binding(args, world, r):
    root = Path(args["resume_dir"]).resolve(strict=True)
    return {"args": args, "root": str(root), "round": r, "world_size": world,
            "source": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
            "env": environment(), "files": rank_files(root, r, world)}


def check(trainer, args, world):
    parent_path = required_path("STS2_PARENT_SOURCE")
    manifest = gate.read(required_path("STS2_PARENT_CONFIG"))
    history = required_path("STS2_PARENT_HISTORY")
    policy_path = os.environ.get("STS2_RESUME_POLICY")
    policy = gate.read(policy_path) if policy_path else {}
    gate.require(world > 0 and manifest.get("world_size", world) == world, "Parent/launcher world size mismatch")
    gate.require(manifest.get("evidence") != "synthetic", "Synthetic evidence cannot admit training")
    parent = gate.Trainer(parent_path)
    r = gate.resolve_round(Path(args["resume_dir"]), args["resume_round"], world)
    stamp = binding(args, world, r)
    old = gate.resolved_parent(manifest, parent, r)
    row = gate.history_row(history, r)
    ck, evidence = gate.checkpoints(dict(args, resume_round=r), world, None,
                                     trusted_pickle=os.environ.get("STS2_TRUSTED_CHECKPOINT") == "1")
    gate.require(evidence == "rank checkpoints", "Real rank checkpoints required")
    env = (manifest["environment"], stamp["env"]) if "environment" in manifest else None
    report = gate.audit(parent, trainer, old, args, ck, row, policy, 5, env)
    report["evidence"] = evidence
    if stamp != binding(args, world, r):
        raise ValueError("Checkpoint or launch inputs changed during preflight")
    return report, stamp


def approved(report):
    if report["status"] != "PASS":
        raise ValueError("preflight BLOCK\n" + "\n".join(report["errors"]))


def admit_worker(args):
    """Runs in the actual trainer before DDP/CUDA, mkdir, or RNG initialization."""
    world = int(os.environ.get("WORLD_SIZE", "1"))
    token = os.environ.get(RECEIPT)
    if token:
        stamp = gate.read(token)
        r = stamp["round"]
        gate.require(stamp == binding(vars(args), world, r), "Stale or mismatched Stage 2 launch receipt")
        return r
    # Existing machine-local torchrun launch scripts also enforce the gate.
    if world > 1 and args.resume_round <= 0:
        raise ValueError("For distributed latest resume, use stage2_launch to pin one round for all ranks, "
                         "or pass an explicit --resume-round to torchrun")
    report, stamp = check(gate.Trainer(SOURCE), vars(args), world)
    approved(report)
    return stamp["round"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nproc-per-node", type=int, required=True)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--manifest-out", type=Path, help="Create a new per-launch manifest after admission")
    ap.add_argument("--report", type=Path, help="Write the full parameter and schedule report")
    ap.add_argument("args", nargs=argparse.REMAINDER, help="-- followed by the actual wmt_stage2 arguments")
    opt = ap.parse_args(argv)
    try:
        gate.require(opt.nproc_per_node > 0 and opt.args[:1] == ["--"], "Expected positive worker count and --")
        trainer = gate.Trainer(SOURCE)
        tokens = opt.args[1:]
        args = trainer.parse(tokens)
        gate.require(args["resume_dir"] and not args["eval_only_ckpt"] and not args["init_from_ckpt"],
                     "Expected a Stage 2 resume command")
        # torchrun defaults OMP_NUM_THREADS to 1 when spawning multiple workers.
        env = os.environ.copy()
        if opt.nproc_per_node > 1 and "OMP_NUM_THREADS" not in env:
            os.environ["OMP_NUM_THREADS"] = env["OMP_NUM_THREADS"] = "1"
        report, stamp = check(trainer, args, opt.nproc_per_node)
        if opt.report:
            opt.report.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        if report["status"] != "PASS":
            print("preflight BLOCK", *report["errors"], sep="\n", file=sys.stderr)
            return 1
        if opt.manifest_out:
            gate.save_manifest(opt.manifest_out, tokens, args, trainer.sha256, opt.nproc_per_node,
                               stamp["round"], stamp["env"], report["evidence"])
        print(f"preflight PASS R{stamp['round']}, {opt.nproc_per_node} rank(s)", flush=True)
        if opt.check_only:
            return 0
        with tempfile.TemporaryDirectory(prefix="sts2-stage2-") as tmp:
            receipt = Path(tmp) / "admission.json"
            receipt.write_text(json.dumps(stamp, allow_nan=False))
            env[RECEIPT] = str(receipt)
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc-per-node={opt.nproc_per_node}", "--module", "sts2.v2.wmt_stage2", *tokens]
            return subprocess.run(cmd, env=env).returncode
    except Exception as exc:
        print(f"preflight INPUT_ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
