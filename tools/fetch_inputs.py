"""Fetch the four private round-501 shards or the qualified CUDA build inputs through SSH aliases."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def fetch(ssh, host, remote, output):
    if not host or host.startswith("-"):
        raise ValueError("expected an SSH hostname or alias")
    with output.open("xb") as sink:
        subprocess.run([*ssh, host, "cat -- " + remote], stdout=sink, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["round501", "generation", "cuda", "fixed"])
    p.add_argument("destination", type=Path)
    p.add_argument("--ssh-config", type=Path, help="optional private OpenSSH config")
    p.add_argument(
        "--rank", type=int, choices=range(4), help="rank of the fixed replay tapes"
    )
    p.add_argument("hosts", nargs="+", help="SSH alias(es), in rank order")
    args = p.parse_args()
    if (args.kind == "fixed") != (args.rank is not None):
        p.error("--rank is required only for fixed recordings")
    ssh = ["ssh"] if args.ssh_config is None else ["ssh", "-F", str(args.ssh_config)]
    out = args.destination
    needed = 4 if args.kind == "round501" else 1
    if (
        len(args.hosts) != needed
        or out.exists()
        or any(not host or host.startswith("-") for host in args.hosts)
    ):
        p.error(f"expected {needed} SSH aliases and a new directory")
    root = Path(__file__).resolve().parents[1]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as name:
        stage = Path(name) / "verified"
        stage.mkdir()
        if args.kind == "round501":
            from sts2.checkpoint import sha256

            known = json.loads((root / "tests/round501/sources.json").read_text())
            for rank, host in enumerate(args.hosts):
                rel = f"rank{rank}/step-000394002432"
                part = stage / rel
                part.mkdir(parents=True)
                prefix = "/root/autodl-tmp/sts-rl-2/materials/source501/" + rel + "/"
                fetch(ssh, host, prefix + "manifest.json", part / "manifest.json")
                if sha256(part / "manifest.json") != known[rank]["manifest"]:
                    raise ValueError(f"wrong source for rank {rank}")
                files = json.loads((part / "manifest.json").read_text())["sha256"]
                for file in ["environment.pt", "learner.pt", "model.zip"]:
                    fetch(ssh, host, prefix + file, part / file)
                    if sha256(part / file) != files[file]:
                        raise ValueError(f"corrupt rank {rank}/{file}")
        elif args.kind == "fixed":
            import hashlib

            known = json.loads(
                (root / "tests/round501/replay-inputs.json").read_text()
            )[args.rank]
            (stage / "fixed").mkdir()
            for relative, expected in known.items():
                if relative.startswith("fixed/"):
                    target = stage / relative
                    fetch(
                        ssh,
                        args.hosts[0],
                        "/root/autodl-tmp/sts-rl-2/materials/" + relative,
                        target,
                    )
                    with target.open("rb") as stream:
                        if (
                            hashlib.file_digest(stream, "sha256").hexdigest()
                            != expected
                        ):
                            raise ValueError(f"corrupt replay: {relative}")
        elif args.kind == "generation":
            from sts2.checkpoint import read_generation, sha256

            prefix = "/root/autodl-tmp/sts-rl-2/round501/"
            fetch(ssh, args.hosts[0], prefix + "manifest.json", stage / "manifest.json")
            if (
                sha256(stage / "manifest.json")
                != "3900a0cc5e2306474455ce41f2211eb7fd2581ccdd63c84c1832f749328b5777"
            ):
                raise ValueError("unexpected round-501 generation")
            for name in json.loads((stage / "manifest.json").read_text())["files"]:
                fetch(ssh, args.hosts[0], prefix + name, stage / name)
            read_generation(stage)
        else:
            import hashlib
            import tarfile

            expected = json.loads((root / "cuda/inputs.json").read_text())
            # Select exact immutable members, including targets of the upstream directory links.
            with tempfile.TemporaryFile() as packet:
                subprocess.run(
                    [
                        *ssh,
                        args.hosts[0],
                        "cat /root/autodl-tmp/sts-rl-2/materials/cuda-input.tgz",
                    ],
                    stdout=packet,
                    check=True,
                )
                packet.seek(0)
                with tarfile.open(fileobj=packet, mode="r:gz") as tar:
                    for relative, digest in expected.items():
                        stream = tar.extractfile(
                            tar.getmember("cuda-input/" + relative)
                        )
                        target = stage / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open("xb") as f:
                            shutil.copyfileobj(stream, f)
                        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                            raise ValueError(f"corrupt CUDA input {relative}")
        stage.rename(out)


if __name__ == "__main__":
    main()
