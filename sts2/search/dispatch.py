"""Bound physical GPU search roots independently of the number of live games."""

from collections import OrderedDict
from itertools import islice
import pickle


def search_slots(environments, *, calibrated):
    if environments < 1:
        raise ValueError("search needs at least one environment")
    return min(environments, 64 if calibrated else 128)


class RootQueue:
    """One FIFO per CUDA owner. A game keeps its identity until its result is read."""

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("search capacity must be positive")
        self.capacity = capacity
        self.outstanding = set()
        self.waiting = OrderedDict()

    def submit(self, rows, send):
        if not self.outstanding.isdisjoint(rows):
            raise ValueError("search root already pending")
        if not rows:
            return
        free = self.capacity - len(self.outstanding) + len(self.waiting)
        if free >= len(rows):
            send("submit", rows)
            self.outstanding.update(rows)
            return
        entries = iter(rows.items())
        ready = dict(islice(entries, free))
        # A caller can reuse its observation arrays as soon as submit returns.
        delayed = [(i, pickle.dumps(row, protocol=5)) for i, row in entries]
        if ready:
            send("submit", ready)
        self.outstanding.update(rows)
        self.waiting.update(delayed)

    def complete(self, finished, send):
        if not finished:
            return
        if not self.outstanding.issuperset(finished) or not self.waiting.keys().isdisjoint(finished):
            raise ValueError("received a result for a search root that was not dispatched")
        if self.waiting:
            ready = {i: pickle.loads(data) for i, data in islice(self.waiting.items(), len(finished))}
            send("submit", ready)
            for i in ready:
                del self.waiting[i]
        self.outstanding.difference_update(finished)
