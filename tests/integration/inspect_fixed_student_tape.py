"""Read an existing native action tape to count sequential student choices per search leaf."""
import argparse
import json
from pathlib import Path

import numpy as np


def count(tape, budgets):
    if tape.shape[:2] != budgets.shape or tape.ndim != 4 or np.any(budgets < 0) or np.any(budgets > tape.shape[2]):
        raise ValueError("tape dimensions do not match the search budget")
    roots = []
    for step, game in np.ndindex(budgets.shape):
        budget = int(budgets[step, game])
        rows = tape[step, game]
        if np.any(rows[budget:]) or np.any(rows[:budget, 0]):
            raise ValueError("student selection outside a live leaf or at the root action")
        if budget:
            counts = np.count_nonzero(rows[:budget], axis=1)
            roots.append(dict(step=step, owner=game, leaves=budget, decisions=int(counts.sum()),
                              median=float(np.median(counts)), p90=float(np.percentile(counts, 90)),
                              longest=int(counts.max()), forced_only=int(np.count_nonzero(counts == 0))))
    slots = sum(r["longest"] * r["leaves"] for r in roots)
    decisions = sum(r["decisions"] for r in roots)
    critical = np.zeros(budgets.shape[1], dtype=np.int64)
    for r in roots:
        critical[r["owner"]] += r["longest"]
    return dict(roots=len(roots), leaves=int(budgets.sum()), student_choices=decisions,
                leaf_choices_mean=decisions / int(budgets.sum()) if budgets.any() else 0,
                longest_leaf=max((r["longest"] for r in roots), default=0),
                longest_game_chain=int(critical.max(initial=0)),
                synchronized_slots=slots, synchronized_fill=decisions / slots if slots else None,
                roots_detail=roots)


def audit(trajectory, path):
    schema = json.loads((trajectory / "schema.json").read_bytes())
    collection = json.loads((trajectory / "collection.json").read_bytes())
    h, games = schema["horizon"], len(schema["slots"])
    stride, remainder = divmod(path.stat().st_size, h * games * 200)
    normal, boss = schema["normal_budget"], schema["boss_budget"]
    if remainder or not 0 < normal <= boss <= stride:
        raise ValueError("invalid tape capacity or budgets")
    tape = np.memmap(path, dtype="u1", mode="r", shape=(h, games, stride, 200))
    # The trajectory sorts real slots. The tape uses physical owner order.
    # Each occupied leaf establishes a lower bound on this owner's budget.
    # Equality of both totals below proves every root and every budget.
    occupied = np.any(tape, axis=3)
    budget = np.where(occupied.any(axis=2), normal, 0)
    budget[occupied[:, :, normal:].any(axis=2)] = boss
    result = count(tape, budget)
    for name, key in (("roots", "search_roots"), ("leaves", "search_leaves"), ("student_choices", "search_decisions")):
        if result[name] != collection[key]:
            raise ValueError(f"the tape cannot identify all {name} from this trajectory")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("tape", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.trajectory, args.tape)))
