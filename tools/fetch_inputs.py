"""Fetch the four private round-501 shards or the qualified CUDA build inputs through SSH aliases."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def fetch(host, remote, output):
    if not host or host.startswith("-"):
        raise ValueError("expected an SSH hostname or alias")
    with output.open("xb") as sink:
        subprocess.run(["ssh", host, "cat -- " + remote], stdout=sink, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["round501", "cuda"])
    p.add_argument("destination", type=Path)
    p.add_argument("hosts", nargs="+", help="SSH alias(es), in rank order")
    args = p.parse_args()
    out = args.destination
    needed = 4 if args.kind == "round501" else 1
    if len(args.hosts) != needed or out.exists():
        p.error(f"expected {needed} SSH aliases and a new directory")
    root = Path(__file__).resolve().parents[1]
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as name:
        stage = Path(name) / "verified"
        stage.mkdir()
        if args.kind == "round501":
            from sts2.checkpoint import sha256
            known = json.loads((root/"tests/round501/sources.json").read_text())
            for rank, host in enumerate(args.hosts):
                rel = f"rank{rank}/step-000394002432"
                part = stage / rel
                part.mkdir(parents=True)
                prefix = "/root/combat49-bench128-20261117/initial128/" + rel + "/"
                fetch(host, prefix + "manifest.json", part / "manifest.json")
                if sha256(part / "manifest.json") != known[rank]["manifest"]:
                    raise ValueError(f"wrong source for rank {rank}")
                files = json.loads((part / "manifest.json").read_text())["sha256"]
                for file in ["environment.pt", "learner.pt", "model.zip"]:
                    fetch(host, prefix + file, part / file)
                    if sha256(part / file) != files[file]:
                        raise ValueError(f"corrupt rank {rank}/{file}")
        else:
            import hashlib
            import tarfile
            expected = json.loads((root/"cuda/inputs.json").read_text())
            # Select exact immutable members, including targets of the upstream directory links.
            with tempfile.TemporaryFile() as packet:
                subprocess.run(["ssh", args.hosts[0],
                    "cd /root/combat49-bench128-20261117/best-repo-artifacts-v1 && "
                    "tar chzf - dependency-snapshot deck/continuation-simulator deck/deck_schema.h deck/compact-observation-device.h"],
                    stdout=packet, check=True)
                packet.seek(0)
                with tarfile.open(fileobj=packet, mode="r:gz") as tar:
                    for relative, digest in expected.items():
                        stream = tar.extractfile(tar.getmember(relative))
                        target = stage / relative
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open("xb") as f:
                            shutil.copyfileobj(stream, f)
                        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                            raise ValueError(f"corrupt CUDA input {relative}")
        stage.rename(out)


if __name__ == "__main__":
    main()
