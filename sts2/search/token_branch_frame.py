"""Reusable native-observation and new token-student graphs for a bucket of live branches."""

import torch


class TokenBranchFrame:
    def __init__(self, size, raw, decoder, roots, fields):
        self.decoder, self.roots, self.fields = decoder, roots, fields
        self.size = size
        self.raw = [x.new_empty((size, *x.shape[1:])) for x in raw]
        self.indices = torch.empty(size, dtype=torch.long, device=raw[0].device)
        self.owners = torch.empty_like(self.indices)
        self.selection = torch.empty(size, dtype=torch.int32, device=raw[0].device)
        self.graph = self.scorer = self.obs = self.model = None

    def load(self, raw, active, active_owners, selection):
        n = len(active)
        self.indices[:n].copy_(active)
        self.owners[:n].copy_(active_owners)
        self.selection[:n].copy_(selection)
        if n != self.size:
            self.indices[n:].copy_(active[-1:].expand(self.size - n))
            self.owners[n:].copy_(active_owners[-1:].expand(self.size - n))
            self.selection[n:].copy_(selection[-1:].expand(self.size - n))
        for dst, src in zip(self.raw, raw, strict=True):
            torch.index_select(src, 0, self.indices, out=dst)

    def decode(self):
        scalars, categories, piles, misc, bits, status = self.raw
        return self.decoder.decode(
            self.roots, self.owners, scalars, categories, piles, misc, bits != -1,
            self.selection, status, self.fields, check_upgrades=False,
        )

    def prepare(self, tokenizer, student, cache):
        d = self.decoder
        d.ensure_card_stats(self.raw[0][:, d.hand:d.hand + 20:2])
        signature = tuple(v.data_ptr() for v in d.card_stats.values())
        if self.graph is None or signature != self.card_tables:
            self.close()
            self.decode()
            torch.cuda.synchronize(self.owners.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.obs = self.decode()
            self.graph.replay()
            self.card_tables = signature
        else:
            self.graph.replay()
        self.model = tokenizer, student, cache
        return self.obs

    def scores(self, count):
        if self.scorer is None:
            tokenizer, student, cache = self.model
            self.scorer = tokenizer.bind_student(
                student, cache, self.obs, self.owners, head_tile=32, reserve_variable_shapes=True)
        return self.scorer(self.obs, self.owners)[:count]

    def close(self):
        if self.scorer is not None:
            self.scorer.close()
        if self.graph is not None:
            self.graph.reset()
        self.graph = self.scorer = self.obs = self.model = None
