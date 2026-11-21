"""Check completion on the two physical devices assigned to an independent trial."""

import os
import signal
import time


def cleanup_failed_session(pid, returncode):
    """Release GPU workers and SSH tunnels left in a failed trainer's dedicated POSIX session."""
    if returncode == 0:
        return
    try:
        os.killpg(pid, signal.SIGTERM)
        time.sleep(2)
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def ordered_host_responses(records, ranks):
    """Distinguish an unreachable SSH host from a failed remote command or a wrong rank."""
    if len(records) != len(ranks) or len(set(ranks)) != len(ranks):
        raise ValueError("expected one response per assigned rank")
    unreachable = []
    for rank, record in zip(ranks, records):
        if "error" in record and "rank" not in record:
            if record.get("transport_error"):
                unreachable.append(rank)
                continue
            raise RuntimeError(f"remote command failed on rank {rank}: {record['error']}")
        if record.get("rank") != rank:
            raise ValueError(f"expected rank {rank}, received {record.get('rank')}")
    if unreachable:
        raise ConnectionError(f"SSH unavailable on ranks {unreachable}")
    return [{k: v for k, v in record.items() if k != "port"} for record in records]


def resume_arguments(argv, checkpoint, completed_round, target_round):
    """Resume a finite study on its common checkpoint with its original stopping round."""
    if completed_round >= target_round:
        raise ValueError("no training rounds remain")
    args = list(argv)
    state_flags = [i for i, arg in enumerate(args) if arg in ("--fork-state", "--resume-state")]
    if len(state_flags) != 1 or args.count("--updates") != 1:
        raise ValueError("expected one native training state and a finite update count")
    i = state_flags[0]
    args[i:i + 2] = ["--resume-state", str(checkpoint)]
    if "--checkpoint" in args:
        args[args.index("--checkpoint") + 1] = str(checkpoint).rstrip("/") + "/model.zip"
    args[args.index("--updates") + 1] = str(target_round - completed_round)
    return args


def evaluation_finished(records, ranks, expected_jobs):
    """Return as soon as this pair can hand off its GPUs, validating both terminal receipts."""
    if (len(ranks) != 2 or len(set(ranks)) != 2 or expected_jobs < 1 or len(records) != 2
            or {r["rank"] for r in records} != set(ranks)):
        raise ValueError("evaluation receipts must cover exactly the assigned pair")
    for row in records:
        result = row["exit"]
        if result is None:
            continue
        if result["code"] != 0 or result["complete"] != expected_jobs:
            raise RuntimeError(f"rank {row['rank']} evaluation ended with {result}")
    return all(r["exit"] is not None for r in records)
