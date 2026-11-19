"""Two isolated search owners, one per logical slot parity."""

from collections import Counter
from multiprocessing.connection import wait
import os
from pathlib import Path
import uuid
import numpy as np
from .service import GpuService, ArenaProxy


class SplitService:
    def __init__(self, capacity, policy_path, **options):
        if capacity < 2:
            raise ValueError("two search owners require at least two games")
        registry = Path(os.environ["STS_FULL480_RUN_DIR"]) / (
            "owners-" + uuid.uuid4().hex
        )
        registry.mkdir(parents=True)
        if options["frame"] % 2:
            raise ValueError("dual MPS requires an even frame capacity")
        options = dict(options, frame=options["frame"] // 2)
        self.owners = []
        self.capacity = capacity
        self.cost = [{}, {}]
        self.upper_owner = 0
        self.active_request = {}
        self.serial = 0
        self.arena = ArenaProxy(self, capacity)
        try:
            for i in range(2):
                self.owners.append(
                    GpuService(
                        (capacity + 1 - i) // 2,
                        policy_path,
                        split_id=i,
                        registry=str(registry),
                        **options,
                    )
                )
            for owner in self.owners:
                owner.wait_startup()
        except BaseException:
            for owner in self.owners:
                if owner.process.is_alive():
                    owner.process.terminate()
                    owner.process.join(timeout=10)
            raise
        self.registry = registry

    def is_alive(self):
        return any((s.process.is_alive() for s in self.owners))

    @property
    def process(self):
        return self

    @property
    def requests(self):
        return {i: v[2] for (i, v) in self.active_request.items()}

    @property
    def counts(self):
        return self.owners[0].counts + self.owners[1].counts

    @property
    def outstanding(self):
        return {2 * i + j for (j, s) in enumerate(self.owners) for i in s.outstanding}

    @property
    def status(self):
        parts = [s.status for s in self.owners]
        pools = [s["pool"] for s in parts]
        pc = Counter()
        for pool in pools:
            pc.update(pool.get("counts", {}))
        return dict(
            shards=parts,
            weights_unchanged=all((s["weights_unchanged"] for s in parts)),
            pool=dict(
                shards=pools,
                counts=dict(pc),
                capacity=self.capacity,
                pending=sum((p["pending"] for p in pools)),
                active=sum((p["active"] for p in pools)),
            ),
        )

    def statistics(self):
        for owner in self.owners:
            owner.statistics()
        return self.status

    def begin_call(self, kind, payload):
        assert kind in ("upper", "fallback")
        assert kind not in (v[2] for v in self.active_request.values())
        side = self.upper_owner if kind == "upper" else 0
        if kind == "upper":
            other = 1 - side
            if sum(self.cost[side].values()) > sum(self.cost[other].values()) + 1024:
                self.upper_owner = side = other
        local = self.owners[side].begin_call(kind, payload)
        self.serial += 1
        self.active_request[self.serial] = (side, local, kind)
        return self.serial

    def take_reply(self, ident):
        (side, local, _) = self.active_request[ident]
        (done, answer) = self.owners[side].take_reply(local)
        if done:
            del self.active_request[ident]
        return (done, answer)

    def call(self, kind, payload=None):
        if kind == "upper_statistics":
            parts = [s.call(kind, payload) for s in self.owners]
            assert parts[0].keys() == parts[1].keys()
            return {k: parts[0][k] + parts[1][k] for k in parts[0]}
        if kind == "keys":
            return [self.owners[i % 2].call(kind, [i // 2])[0] for i in payload]
        if kind == "snapshot":
            if not payload:
                return self.owners[0].call(kind, [])
            rows = [self.owners[i % 2].call(kind, [i // 2]) for i in payload]
            return tuple(
                (np.concatenate(items, axis=0) for items in zip(*rows, strict=True))
            )
        raise ValueError(kind)

    def send(self, kind, payload):
        if kind == "load":
            (rows, expected) = payload
        else:
            rows = payload
        for j, s in enumerate(self.owners):
            if kind == "drop":
                ids = [i // 2 for i in rows if i % 2 == j]
                if ids:
                    s.arena.drop(ids)
                continue
            part = {i // 2: v for (i, v) in rows.items() if i % 2 == j}
            if not part:
                continue
            if kind == "step":
                s.arena.step(part)
            elif kind == "load":
                versions = s.arena.load(part)
                assert versions == {
                    i // 2: v for (i, v) in expected.items() if i % 2 == j
                }
            else:
                raise ValueError(kind)

    def submit(self, rows):
        if rows and (not getattr(self, "seeded", False)):
            from .initial_joint_encoder import joint_initial

            joint_initial(self.owners, rows)
            self.seeded = True
        for side, owner in enumerate(self.owners):
            local = {}
            for i, row in rows.items():
                if i % 2 != side:
                    continue
                (env, ep, rev) = row["mirror"]
                assert env == i
                local[i // 2] = dict(row, mirror=(i // 2, ep, rev))
            if local:
                owner.submit(local)
                self.cost[side].update({i: r["budget"] for (i, r) in local.items()})

    def receive(self, timeout=0):
        if timeout and (not any((s.ready_roots for s in self.owners))):
            wait([s.responses._reader for s in self.owners], timeout=timeout)
        result = {}
        for side, owner in enumerate(self.owners):
            for i, row in owner.receive().items():
                self.cost[side].pop(i)
                result[2 * i + side] = row
        return result

    def close(self, cancel=None):
        errors = []
        for s in self.owners:
            try:
                s.close(cancel=cancel)
            except Exception as e:
                errors.append(e)
        if errors:
            raise errors[0]


def search_service_type(capacity):
    if capacity < 1:
        raise ValueError("search needs at least one environment")
    if os.getenv("STS_FULL480_MPS_PLANS") and capacity > 1:
        return SplitService
    return GpuService
