"""Projected teacher tokens shared by the native combat entities in each search lane."""

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT


class EntityPrefixBank:
    def __init__(self, search):
        self.search = search
        self.layers = []
        self.lengths = self.owners = None
        self.capacity = self.used = 0
        self.disabled = False
        self.variants = {}

    def store(self, memory, offset):
        rows, length = memory.present.shape
        end = offset + rows
        if not self.layers or end > len(self.lengths) or length > self.capacity:
            cap = max(self.capacity, ((length + 31) // 32) * 32)
            count = max(2 * self.search.cfg.slots, 1 << (end - 1).bit_length(),
                        len(self.lengths) if self.lengths is not None else 0)
            # attention_tile consumes static keys and values as FP16. Convert
            # each frozen prefix once, at publication, before any branch reads it.
            new = [(k.new_empty((count, k.shape[1], cap, k.shape[3]), dtype=torch.float16),
                    v.new_empty((count, v.shape[1], cap, v.shape[3]), dtype=torch.float16))
                   for k, v in memory.layers]
            lengths = memory.present.new_zeros(count, dtype=torch.int32)
            if offset:
                lengths[:offset].copy_(self.lengths[:offset])
                for (a, b), (k, v) in zip(new, self.layers, strict=True):
                    a[:offset, :, :self.capacity].copy_(k[:offset])
                    b[:offset, :, :self.capacity].copy_(v[:offset])
            self.layers, self.lengths, self.capacity = new, lengths, cap
        # UpperTokens.pack moves valid slots to the beginning, preserving their order.
        self.lengths[offset:end].copy_(memory.present.sum(1))
        for (a, b), (k, v) in zip(self.layers, memory.layers, strict=True):
            a[offset:end, :, :length].copy_(k)
            b[offset:end, :, :length].copy_(v)
        self.used = end

    def roots(self, memory):
        self.variants.clear()
        self.store(memory, 0)

    def bind(self, pool):
        self.pool = pool
        self.owners = pool.arr((pool.n,)).zero_()
        self.root_ids = pool.arr((pool.m,)).zero_()
        if "deck_cache_relics" in pool.frame_pipeline.modules.functions:
            width = 65 + pool.flat.input_tables.defines["LIVE_RELIC_COUNT"]
            pool.relic_cache = pool.arr((pool.m, width), torch.float32)

    def assign(self, handles):
        p = self.pool
        indices = p.upload([h.slot for h in handles], np.int64)
        logical = p.upload([h.key for h in handles], np.int32)
        self.root_ids[indices] = logical
        if hasattr(p, "relic_cache"):
            p.frame_pipeline.modules.launch("deck_cache_relics", [
                indices.int(), p.flat.input_tables.bindings, p.root_relics,
                p.root_counters, p.relic_cache], [], len(handles), threads=64)
        self.owners.view(p.m, p.budget_cap).index_copy_(0, indices, logical[:, None].expand(-1, p.budget_cap))

    def refresh_branches(self, lanes, physical, misc):
        roots = self.root_ids[physical.long()]
        unique, inverse = torch.unique(torch.cat((roots[:, None], misc), 1), dim=0, return_inverse=True)
        keys = [row.tobytes() for row in unique.cpu().numpy()]
        unseen = [i for i, key in enumerate(keys) if key not in self.variants]
        if unseen:
            selected = unique[unseen]
            part = {k: x[selected[:, 0].long()] for k, x in self.search.roots.items()}
            part["outer_deck_misc"] = selected[:, 1:].contiguous()
            with self.search.teacher_precision():
                fresh = self.search.student.prepare_prefix(self.search.teacher.prepare_prefix(part, EXIT))
            offset = self.used
            self.store(fresh.memory, offset)
            self.variants.update((keys[index], offset + i) for i, index in enumerate(unseen))
        self.owners[lanes.long()] = self.owners.new_tensor([self.variants[key] for key in keys])[inverse]

    def tensors(self):
        return (self.lengths, self.owners, *(x for layer in self.layers for x in layer))

    def close(self):
        self.layers.clear()
        self.variants.clear()
        self.search = self.pool = self.lengths = self.owners = self.root_ids = None
