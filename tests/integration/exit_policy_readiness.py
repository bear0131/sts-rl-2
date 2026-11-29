"""Count complete decisions that can reach the actor as soon as their rules finish."""

from contextlib import ExitStack
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from sts2.search.token_leaf import ExitValues
from sts2.search.token_search import TokenSearch
import settled_exit_round as settled


class Readiness(settled.Settled):
    def __init__(self, *args):
        super().__init__(*args)
        self.totals = Counter()
        self.by_step = []

    def allocate(self, pool, search):
        super().allocate(pool, search)
        self.early = torch.zeros(self.owners, device="cuda", dtype=torch.int32)
        self.seen = torch.zeros_like(self.early)
        self.cutoffs = torch.zeros_like(self.early)
        self.misses = torch.zeros_like(self.early)

    def begin(self, pool, search):
        new_step = self.current is not search.exits
        super().begin(pool, search)
        if new_step:
            for table in (self.early, self.seen, self.cutoffs, self.misses):
                table.zero_()

    def collect(self):
        # Match the producer's exact generation and completion predicate before
        # it consumes the generation. Every physical slot can later be reused.
        p = self.pool
        owners = self.roots[:, 1]
        completed = (
            (owners >= 0)
            & (self.roots[:, 0] == p.root_generation)
            & (self.published != p.root_generation)
            & (p.budgets > 0)
            & (p.root_done == p.budgets)
        )
        owner = owners.clamp_min(0)
        self.seen.scatter_add_(0, owner, completed.int())
        self.early.scatter_add_(0, owner, (completed & (p.step_status[0] > 0)).int())
        super().collect()

    def finish(self, exits, values):
        result = super().finish(exits, values)
        n = len(exits.scopes)
        seen, early, misses, cut = torch.stack(
            (self.seen[:n], self.early[:n], self.misses[:n], self.cutoffs[:n])
        ).tolist()
        assert seen == [1] * n and all(v in (0, 1) for v in early)
        counts = Counter(roots=n, teacher_rows=sum(misses), cutoff_leaves=sum(cut))
        for first, ms, cs in zip(early, misses, cut, strict=True):
            if first:
                counts["early_roots"] += 1
                if ms:
                    counts["early_needing_exit_teacher"] += 1
                if cs:
                    counts["early_needing_cutoff_teacher"] += 1
                if not ms and not cs:
                    counts["early_fully_scored"] += 1
            if not ms and not cs:
                counts["fully_scored_without_teacher"] += 1
        self.by_step.append(dict(counts))
        self.totals.update(counts)
        return result


def main():
    cp_path, observer, reference = map(Path, sys.argv[1:4])
    cp = torch.load(cp_path, map_location="cpu", weights_only=False)
    site = Path(__file__).resolve().parent
    ref = json.loads(reference.read_bytes())
    original_teacher = ExitValues.score_features
    original_cutoff = TokenSearch.cutoff_values
    monitor = Readiness(cp, site, observer)

    def score(exits, features):
        owners = features[:, 0].long()
        monitor.misses.scatter_add_(
            0, owners, torch.ones_like(owners, dtype=torch.int32)
        )
        return original_teacher(exits, features)

    def cutoff(search, jobs, owners):
        monitor.cutoffs.scatter_add_(
            0, owners, torch.ones_like(owners, dtype=torch.int32)
        )
        return original_cutoff(search, jobs, owners)

    with ExitStack() as stack:
        stack.enter_context(patch.object(settled, "Settled", return_value=monitor))
        stack.enter_context(patch.object(ExitValues, "score_features", score))
        stack.enter_context(patch.object(TokenSearch, "cutoff_values", cutoff))
        report = settled.run(cp, site, observer, ref)
    counts = monitor.totals
    work = report["output"]["work"]
    assert counts["roots"] == work["search_roots"]
    assert counts["teacher_rows"] == sum(row[0] for row in ref["misses"])
    assert counts["cutoff_leaves"] == work["search_cutoff"]
    assert len(monitor.by_step) == report["steps"] == 768
    report.update(root_dependencies=dict(counts), steps_by_dependency=monitor.by_step)
    (site / "result.json").write_text(json.dumps(report))
    print("root dependencies", dict(counts), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    main()
