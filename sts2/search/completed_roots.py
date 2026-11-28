"""Return completed searches while keeping the frozen teacher's original exit batches."""

from dataclasses import dataclass

import numpy as np
import torch

from .token_leaf import ExitValues


@dataclass
class OwnerExits:
    features: np.ndarray
    first: int
    missing: np.ndarray


class CompletedRoots:
    # ExitValues orders distinct public exits by owner. The cache looks up the
    # whole batch before inserting any misses, and the teacher sees 128 misses
    # at a time. Later roots cannot change any complete preceding block.
    def __init__(self, exits, values, budgets):
        self.exits, self.values = exits, values
        self.cache = getattr(exits, "cache", None)
        if self.cache is not None and not hasattr(self.cache, "probe_arrays"):
            raise ValueError("incremental root delivery requires a read-only exit cache lookup")
        self.offsets = np.r_[0, np.cumsum(budgets)]
        self.owners = [None] * len(budgets)
        self.unscored = np.full(len(budgets), -1, dtype=np.int64)
        self.sent = np.zeros(len(budgets), dtype=bool)
        self.leaf_ids = torch.full_like(values, -1, dtype=torch.int64)
        self.scores = torch.empty_like(values)
        self.distinct = self.prefix = 0
        self.pending_ids = np.empty(0, dtype=np.int64)
        self.pending_features = None

    def cache_inputs(self, features):
        return dict(context=self.exits.scopes[features[:, 0].astype(np.int64)],
                    resources=features[:, 1:])

    def store(self, owners):
        exits = self.exits
        if exits.rows:
            features, inverse = exits.distinct(torch.cat(exits.features))
            rows = features.cpu().numpy()
            self.leaf_ids[torch.cat(exits.rows)] = self.distinct + inverse
            exits.rows.clear()
            exits.features.clear()
            if self.cache is None:
                cached = np.full(len(rows), np.nan, np.float32)
            else:
                cached = self.cache.probe_arrays(self.cache_inputs(rows))
            self.scores[self.distinct:self.distinct + len(rows)].copy_(torch.from_numpy(cached))
        else:
            rows = np.empty((0, 1), dtype=np.float32)
            cached = np.empty(0, dtype=np.float32)
        ids = rows[:, 0]
        if len(ids) and not np.isin(ids, owners).all():
            raise ValueError("an exit belongs to a root that has not completed")
        for owner in owners:
            if self.owners[owner] is not None:
                raise ValueError("root already completed")
            lo, hi = np.searchsorted(ids, (owner, owner + 1))
            missing = np.flatnonzero(np.isnan(cached[lo:hi]))
            self.owners[owner] = OwnerExits(rows[lo:hi], self.distinct + lo, missing)
            self.unscored[owner] = len(missing)
        self.distinct += len(rows)

    def score_prefix(self):
        pieces = []
        while self.prefix < len(self.owners) and self.owners[self.prefix] is not None:
            owner = self.owners[self.prefix]
            if len(owner.missing):
                pieces.append(owner)
            self.prefix += 1
        if pieces:
            ids = [p.first + p.missing for p in pieces]
            rows = [p.features[p.missing] for p in pieces]
            if self.pending_features is not None and len(self.pending_ids):
                rows.insert(0, self.pending_features)
            self.pending_features = np.concatenate(rows)
            self.pending_ids = np.concatenate([self.pending_ids, *ids])
        take = len(self.pending_ids)
        if self.prefix != len(self.owners):
            take -= take % 128
        if not take:
            return
        batch = self.pending_features[:take]
        device = self.values.device
        features = torch.as_tensor(batch, device=device)
        ids = torch.as_tensor(self.pending_ids[:take], device=device)
        self.scores[ids] = ExitValues.score_features(self.exits, features)
        self.unscored -= np.bincount(batch[:, 0].astype(np.int64), minlength=len(self.owners))
        self.pending_features = self.pending_features[take:]
        self.pending_ids = self.pending_ids[take:]

    def receive(self, finished):
        """Include prior hits immediately. Only misses in a partial original block wait."""
        self.store(list(finished))
        self.score_prefix()
        ready = np.flatnonzero((self.unscored == 0) & ~self.sent)
        if len(ready):
            positions = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in ready])
            leaves = torch.as_tensor(positions, device=self.values.device)
            unique = self.leaf_ids[leaves]
            won = unique >= 0
            self.values[leaves[won]] = self.scores[unique[won]]
            self.sent[ready] = True
        return ready

    def finish(self):
        if not self.sent.all() or len(self.pending_ids):
            raise RuntimeError("search finished with unresolved exit values")
        if self.cache is None or not self.distinct:
            return self.distinct
        ordered = [owner for owner in self.owners if len(owner.features)]
        features = np.concatenate([owner.features for owner in ordered])
        sources = np.concatenate([owner.first + owner.missing for owner in ordered])
        missing_rows = np.concatenate([owner.features[owner.missing] for owner in ordered])
        expected = self.cache_inputs(missing_rows)

        def evaluated(missing):
            if any(not np.array_equal(missing[k], v) for k, v in expected.items()):
                raise RuntimeError("exit cache misses changed while the search was in flight")
            indices = torch.as_tensor(sources, device=self.values.device)
            return self.scores[indices].cpu().numpy()

        # Update the native LRU once, in the same canonical order as the old
        # collector. Probing an unfinished root never evicts another root's hit.
        self.cache.forward_arrays(self.cache_inputs(features), evaluated)
        return self.distinct
