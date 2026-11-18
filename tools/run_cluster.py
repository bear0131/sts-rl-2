"""Start all four ranks with one command and keep a local log for each SSH session."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import time


def timing_report(logs, codes, elapsed, expected_rounds):
    stages = ("collection_seconds", "update_seconds", "save_seconds", "round_seconds")
    starts, ranks, errors = [], [], []
    for rank, code in enumerate(codes):
        start, rounds = None, {}
        with (logs / f"rank{rank}.log").open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if not line.startswith("{"):
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("event") == "start":
                    start = row
                if all(k in row for k in (*stages, "round", "rows", "global_step", "adam_steps", "search_rows")):
                    number = row["round"]
                    if number in rounds:
                        errors.append(f"rank {rank} reported round {number} twice")
                    rounds[number] = row
        wrong_count = expected_rounds > 0 and len(rounds) != expected_rounds
        if code or start is None or start.get("rank") != rank or wrong_count:
            target = f"/{expected_rounds}" if expected_rounds else ""
            errors.append(f"rank {rank}: exit {code}, {len(rounds)}{target} rounds")
        starts.append(start)
        ranks.append(rounds)

    # Each rank already reports global rows. Only search_rows is a rank-local count.
    shared = set.intersection(*(set(rows) for rows in ranks))
    if any(rows.keys() != shared for rows in ranks):
        errors.append("ranks did not report the same rounds")
    if not shared:
        errors.append("no round was reported by all four ranks")
    def common_config(start):
        fields = ("source_sha256", "slots", "horizon", "optimizer_group", "microbatch", "world_size",
                  "seed", "round_limit", "sampling_limit_seconds")
        # Converted 501 shards carry distinct seeds for their own search RNG.
        search = {k: v for k, v in start.get("search_config", {}).items() if k != "seed"}
        return [*(start.get(k) for k in fields), search]

    if all(starts) and any(common_config(start) != common_config(starts[0]) for start in starts[1:]):
        errors.append("source or training configuration differs across ranks")
    summary = []
    for number in sorted(shared):
        rows = [r[number] for r in ranks]
        if any(len({r[k] for r in rows}) != 1 for k in ("rows", "global_step", "adam_steps")):
            errors.append(f"round {number} has inconsistent counters")
            continue
        summary.append(dict(round=number, global_rows=rows[0]["rows"], global_step=rows[0]["global_step"],
                            adam_steps=rows[0]["adam_steps"], search_roots=sum(r["search_rows"] for r in rows),
                            second_slowest={k: sorted(r[k] for r in rows)[-2] for k in stages}))
    return dict(group_wall_seconds=elapsed, exit_codes=codes, complete=not errors, errors=errors,
                starts=starts, rounds=summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", help="absolute generation directory on the four machines")
    p.add_argument("run_id", help="new run name, shared by the four machines")
    p.add_argument("hosts", nargs=4, help="four SSH aliases in rank order")
    p.add_argument("--ssh-config", type=Path, help="optional private OpenSSH config")
    p.add_argument(
        "--home", default="/root/autodl-tmp/sts-rl-2", help="remote installation root"
    )
    p.add_argument("--learning-rate", type=float, help="override the saved Adam learning rate")
    p.add_argument("--action-value-tolerance", type=float, help="override the checkpoint search Q tolerance")
    p.add_argument("--rounds", type=int, default=2, help="additional rounds (0 continues indefinitely)")
    p.add_argument("--seconds", type=int, help="total sampling deadline in seconds (default 1600 for finite runs)")
    p.add_argument("--microbatch", type=int, help="override the trainer's four-rank physical batch size")
    p.add_argument(
        "--keep-last",
        type=int,
        default=0,
        help="retain this many generations from this run (zero keeps all)",
    )
    args = p.parse_args()
    if args.keep_last < 0:
        p.error("--keep-last must be nonnegative")
    if args.rounds < 0:
        p.error("--rounds must be nonnegative")
    if args.seconds is not None and args.seconds < 1:
        p.error("--seconds must be positive")
    if args.seconds is None and args.rounds:
        args.seconds = 1600
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", args.run_id):
        p.error("invalid run name")
    if (
        not PurePosixPath(args.source).is_absolute()
        or not PurePosixPath(args.home).is_absolute()
        or (args.microbatch is not None and args.microbatch < 1)
        or len(set(args.hosts)) != 4
        or any(not x or x.startswith("-") for x in args.hosts)
    ):
        p.error(
            "expected absolute remote paths, four distinct SSH hosts and a positive microbatch"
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
            *(["--learning-rate", str(args.learning_rate)] if args.learning_rate is not None else []),
            *(["--action-value-tolerance", str(args.action_value_tolerance)] if args.action_value_tolerance is not None else []),
            "--rounds",
            str(args.rounds),
            *(["--seconds", str(args.seconds)] if args.seconds is not None else []),
            "--keep-last",
            str(args.keep_last),
            *(["--microbatch", str(args.microbatch)] if args.microbatch is not None else []),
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
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=4) as executor:
        codes = list(executor.map(run, enumerate(args.hosts)))
    report = timing_report(logs, codes, time.monotonic() - started, args.rounds)
    (logs / "timing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Rank exit codes: {codes}", flush=True)
    print(f"Group wall: {report['group_wall_seconds']:.2f}s; timing: {logs / 'timing.json'}", flush=True)
    return int(not report["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
