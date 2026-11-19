"""Start all four ranks with one command and keep a local log for each SSH session."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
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
        if code or start is None or start.get("rank") != rank or len(rounds) != expected_rounds:
            errors.append(f"rank {rank}: exit {code}, {len(rounds)}/{expected_rounds} rounds")
        starts.append(start)
        ranks.append(rounds)

    # Environment rows and synchronized Adam steps are global. Search work is local to each rank.
    shared = set.intersection(*(set(rows) for rows in ranks))
    if len(shared) != expected_rounds:
        errors.append("ranks did not report the same rounds")
    def common_config(start):
        fields = ("source_sha256", "slots", "horizon", "optimizer_group", "microbatch", "world_size", "seed", "adam_learning_rates")
        # Converted 501 shards carry distinct seeds for their own search RNG.
        search = {k: v for k, v in start.get("search_config", {}).items() if k != "seed"}
        return [*(start.get(k) for k in fields), start.get("training_upper_temperature", 1.0), search]

    if all(starts) and any(common_config(start) != common_config(starts[0]) for start in starts[1:]):
        errors.append("source or training configuration differs across ranks")
    summary = []
    for number in sorted(shared):
        rows = [r[number] for r in ranks]
        if any(len({r[k] for r in rows}) != 1 for k in ("rows", "global_step", "adam_steps")):
            errors.append(f"round {number} has inconsistent counters")
            continue
        measured = {}
        work_fields = ("search_leaves", "simulator_transitions")
        if any(field in row for row in rows for field in work_fields):
            if not all(field in row for row in rows for field in work_fields):
                errors.append(f"round {number} is missing rank-local search work")
                continue
            measured = {field: sum(row[field] for row in rows) for field in work_fields}
        summary.append(dict(round=number, global_rows=rows[0]["rows"], global_step=rows[0]["global_step"],
                            adam_steps=rows[0]["adam_steps"], search_roots=sum(r["search_rows"] for r in rows),
                            second_slowest={k: sorted(r[k] for r in rows)[-2] for k in stages}, **measured))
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
    p.add_argument("--upper-temperature", type=float, help="override the saved noncombat training temperature")
    p.add_argument("--action-value-tolerance", type=float, help="override the checkpoint search Q tolerance")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--slots", type=int, help="number of saved environments to resume on each rank")
    p.add_argument("--seconds", type=int, default=1600)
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
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", args.run_id):
        p.error("invalid run name")
    if (
        not PurePosixPath(args.source).is_absolute()
        or not PurePosixPath(args.home).is_absolute()
        or min(args.rounds, args.seconds) < 1
        or (args.microbatch is not None and args.microbatch < 1)
        or (args.slots is not None and args.slots < 1)
        or (args.upper_temperature is not None and (not math.isfinite(args.upper_temperature) or args.upper_temperature <= 0))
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
            *(["--slots", str(args.slots)] if args.slots is not None else []),
            *(["--learning-rate", str(args.learning_rate)] if args.learning_rate is not None else []),
            *(["--upper-temperature", str(args.upper_temperature)] if args.upper_temperature is not None else []),
            *(["--action-value-tolerance", str(args.action_value_tolerance)] if args.action_value_tolerance is not None else []),
            "--rounds",
            str(args.rounds),
            "--seconds",
            str(args.seconds),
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
