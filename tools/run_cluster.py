"""Start all four ranks with one command and keep a local log for each SSH session."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="absolute generation directory on the four machines")
    p.add_argument("run_id", help="new run name, shared by the four machines")
    p.add_argument("hosts", nargs=4, help="four SSH aliases in rank order")
    p.add_argument("--ssh-config", type=Path, help="optional private OpenSSH config")
    p.add_argument(
        "--home", default="/root/autodl-tmp/sts-rl-2", help="remote installation root"
    )
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--seconds", type=int, default=1600)
    p.add_argument("--microbatch", type=int, default=256)
    p.add_argument(
        "--keep-last",
        type=int,
        default=0,
        help="retain this many generations from this run (zero keeps all)",
    )
    args = p.parse_args()
    if args.keep_last < 0:
        p.error("--keep-last must be nonnegative")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", args.run_id):
        p.error("invalid run name")
    if (
        not PurePosixPath(args.source).is_absolute()
        or not PurePosixPath(args.home).is_absolute()
        or min(args.rounds, args.seconds, args.microbatch) < 1
        or len(set(args.hosts)) != 4
        or any(not x or x.startswith("-") for x in args.hosts)
    ):
        p.error(
            "expected absolute remote paths, four distinct SSH hosts and positive budgets"
        )
    home = PurePosixPath(args.home)
    command = shlex.join(
        [
            "env",
            f"STS2_HOME={home}",
            str(home / "current/tools/run_rank.sh"),
            args.source,
            str(home / args.run_id),
            args.run_id,
            "--rounds",
            str(args.rounds),
            "--seconds",
            str(args.seconds),
            "--microbatch",
            str(args.microbatch),
            "--keep-last",
            str(args.keep_last),
        ]
    )
    logs = Path("runs/local/cluster") / args.run_id
    logs.mkdir(parents=True)
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]
    if args.ssh_config:
        ssh.extend(["-F", str(args.ssh_config)])

    def run(pair):
        rank, host = pair
        with (logs / f"rank{rank}.log").open("xb") as file:
            proc = subprocess.run(
                [*ssh, host, command],
                stdin=subprocess.DEVNULL,
                stdout=file,
                stderr=subprocess.STDOUT,
            )
        return proc.returncode

    print(f"Rank logs: {logs.resolve()}", flush=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        codes = list(executor.map(run, enumerate(args.hosts)))
    print(f"Rank exit codes: {codes}", flush=True)
    return int(any(codes))


if __name__ == "__main__":
    raise SystemExit(main())
