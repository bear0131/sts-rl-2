"""Check completion on the two physical devices assigned to an independent trial."""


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
