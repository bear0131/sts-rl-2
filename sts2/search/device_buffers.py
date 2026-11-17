import ctypes
import numpy as np
import torch
import triton
from .run_device import lib, ptr, check

STAT = 12
T = 161


class ScoringPool:
    def launch(self, name, tensors, ints=(), wide=(), grid=None, *, threads=32):
        params = (
            [ptr(x.data_ptr()) for x in tensors]
            + [ctypes.c_int(x) for x in ints]
            + [ctypes.c_ulonglong(x) for x in wide]
        )
        args = (ptr * len(params))(*(ctypes.cast(ctypes.byref(x), ptr) for x in params))
        n = self.n if grid is None else grid
        blocks = (n + threads - 1) // threads
        check(
            lib.cuLaunchKernel(
                self.funcs[name],
                blocks,
                1,
                1,
                threads,
                1,
                1,
                0,
                ptr(torch.cuda.current_stream().cuda_stream),
                args,
                None,
            ),
            name,
        )

    def allocate_actions(self, cap):
        self.action_cap = int(cap)
        a = self.arr
        self.bits = a((cap,))
        self.actions = a((cap, 24), torch.float32)
        self.keys = a((cap, 10))
        self.source_rows = a((cap, 10))
        self.targets = a((cap,))
        self.canonical_sources = a((cap, 10))
        self.canonical_targets = a((cap,))
        self.scores = a((cap,), torch.float32)

    def allocate_entities(self, cap):
        cap = triton.cdiv(int(cap), 64) * 64
        self.entity_cap = cap
        a = self.arr
        self.ids = a((cap,))
        self.zones = a((cap,))
        self.monsters = a((cap,))
        self.numbers = a(
            (cap, 64 if getattr(self, "deck_consumer", False) else 16), torch.float32
        )
        self.entity_slots = a((cap,))
        self.extra_slots = a((cap,))

    def public(self):
        ta, te = map(int, self.frame_values[:2])
        hm = self.meta[: self.count].cpu().numpy()
        chunks = self.chunks[: self.count].cpu().numpy()
        state = self.state[: self.count].cpu().numpy()
        a = [
            x[:ta].cpu().numpy()
            for x in [
                self.bits,
                self.actions,
                self.keys,
                self.source_rows,
                self.targets,
            ]
        ]
        e = [
            x[:te].cpu().numpy()
            for x in [self.ids, self.zones, self.monsters, self.numbers]
        ]
        out = []
        for i in range(self.count):
            na, ne, start, valid = map(int, hm[i])
            assert valid
            logical = np.arange(ne)
            physical = chunks[i, logical // 64] + logical % 64
            root = int(self.logical_host[self.base + i]) % self.m
            out.append(
                dict(
                    state=state[i],
                    action_bits=a[0][start : start + na].view(np.uint32),
                    actions=a[1][start : start + na],
                    keys=a[2][start : start + na],
                    source_rows=a[3][start : start + na],
                    target_slots=a[4][start : start + na],
                    entities=dict(
                        ids=e[0][physical],
                        zones=e[1][physical],
                        monsters=e[2][physical],
                        numbers=e[3][physical],
                    ),
                    inventory=self.root_inventory[root]["inventory"],
                )
            )
        return out
