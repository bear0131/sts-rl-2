"""Paired full-budget combat rollouts with the token student and shared pre-reward critic."""

from collections import Counter
import ctypes
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from sts2.decision.upper_tokens import EXIT
from sts2.decision.token_distillation import PlayoutPrefix
from sts2.decision.upper_tokens import TokenMemory
from .combat_tokens import FrozenCombatTokenizer
from .decision import root_request
from .finite_plan import paired_worlds
from .frame_modules import FrameModules
from .run_device import check, initialize, lib, ptr
from .token_leaf import ExitValues, TokenLeafDecoder


@lru_cache(maxsize=1)
class WaveKernels:
    launch = FrameModules.launch

    def __init__(self):
        initialize()
        self.closed = False
        self.handle = ptr()
        file = Path(__file__).resolve().parents[2] / "cuda/token_wave.cubin"
        check(
            lib.cuModuleLoad(ctypes.byref(self.handle), str(file).encode()),
            "load token wave",
        )
        self.functions = {}
        for name in (
            "stream_load",
            "token_start",
            "token_forced",
            "token_frame",
            "token_apply",
            "token_free",
        ):
            f = ptr()
            check(
                lib.cuModuleGetFunction(ctypes.byref(f), self.handle, name.encode()),
                name,
            )
            self.functions[name] = f

    def call(self, name, arrays, n, *extra):
        self.launch(name, arrays, [*extra, n], (n + 31) // 32)


class TokenSearch:
    def __init__(self, agent, config, random):
        self.teacher, self.student = agent.teacher, agent.student
        self.cfg, self.random = config, random
        self.native = WaveKernels()
        self.decoder = TokenLeafDecoder("cuda")
        self.fast = None
        self.frame_size = 6144
        self.packed_frames = {}
        self.bound_prefix = None
        self.rollout_steps = 0

    def close(self):
        for _, _, model in self.packed_frames.values():
            model.close()
        self.packed_frames.clear()
        self.bound_prefix = None

    def refresh_prefix(self, fresh, slots):
        """Keep stable K/V addresses for captured graphs and replace their contents for each set of roots."""
        rows, length = fresh.memory.present.shape
        capacity = ((length + 15) // 16) * 16
        cache = self.bound_prefix
        if (
            cache is None
            or cache.memory.present.shape[0] < slots
            or cache.memory.present.shape[1] < length
            or cache.fields != fresh.fields
        ):
            self.close()

            def allocate(x):
                return x.new_zeros((slots, x.shape[1], capacity, x.shape[3]))

            layers = [(allocate(k), allocate(v)) for k, v in fresh.memory.layers]
            memory = TokenMemory(
                layers, fresh.memory.present.new_zeros((slots, capacity))
            )
            cache = PlayoutPrefix(
                memory,
                fresh.fields,
                fresh.source.new_zeros((slots, fresh.source.shape[1])),
                fresh.teacher_signature,
                fresh.student_signature,
            )
            self.bound_prefix = cache
        cache.memory.present.zero_()
        cache.memory.present[:rows, :length].copy_(fresh.memory.present)
        cache.source[:rows].copy_(fresh.source)
        for (dest_k, dest_v), (k, v) in zip(
            cache.memory.layers, fresh.memory.layers, strict=True
        ):
            dest_k[:rows, :, :length].copy_(k)
            dest_v[:rows, :, :length].copy_(v)
        return cache

    @torch.no_grad()
    def __call__(self, games, observation):
        self.rollout_steps += 1
        live = (observation["phase"][:, 0] == EXIT) & ~observation[
            "combat_exit_anchor"
        ].any(1)
        slots = [
            i
            for i in np.flatnonzero(live & (observation["combat_legal"].sum(1) > 1))
            if "Runic Dome" not in games[i].env.thick.gc.relic_ids()
        ]
        means = np.zeros_like(observation["combat_legal"], dtype=np.float32)
        visits = np.zeros_like(means, dtype=np.int32)
        stats = Counter()
        if not slots:
            if self.rollout_steps == self.cfg.horizon:
                self.close()
            return means, visits, stats
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.fast is None:
                self.fast = FrozenCombatTokenizer(self.teacher)
            roots = {
                k: torch.as_tensor(v[slots], device="cuda")
                for k, v in observation.items()
            }
            prefix = self.teacher.prepare_prefix(roots, EXIT)
            student_prefix = self.refresh_prefix(
                self.student.prepare_prefix(prefix), len(games)
            )
            jobs, actions, bits, semantic, worlds, multi, snaps = (
                [],
                [],
                [],
                [],
                [],
                [],
                [],
            )
            for root, i in enumerate(slots):
                env = games[i].env
                boss = bool(observation["combat_is_boss"][i].any())
                budget = self.cfg.boss_budget if boss else self.cfg.normal_budget
                nonce = int(self.random.integers(2**63 - 1))
                plan = root_request(
                    env,
                    {k: v[i] for k, v in observation.items()},
                    nonce,
                    budget,
                    boss=boss,
                )
                if not plan["eligible"]:
                    raise ValueError(
                        "native combat search cannot represent this real root"
                    )
                snaps.append(plan["snapshot"]["words"])
                ids = np.flatnonzero(observation["combat_legal"][i])
                buttons = [a for a, _ in sorted(env._joint_policy_actions())]
                if buttons != ids.tolist():
                    raise RuntimeError("search native IDs differ from game action mask")
                order = self.random.permutation(len(ids))
                selected = order[np.arange(budget) % len(ids)]
                jobs.extend([root] * budget)
                actions.extend(ids[selected])
                bits.extend(plan["action_bits"][selected])
                semantic.extend(plan["semantic"][selected])
                worlds.append(
                    paired_worlds(nonce, len(ids), budget)[
                        np.arange(budget) // len(ids)
                    ]
                )
                multi.append(plan["prefix"])
            owner = torch.as_tensor(jobs, device="cuda", dtype=torch.int32)
            first = torch.as_tensor(
                np.asarray(bits, np.uint32).view(np.int32), device="cuda"
            )
            keys = torch.as_tensor(
                np.asarray(semantic, np.uint64).view(np.int64), device="cuda"
            )
            seeds = torch.as_tensor(
                np.concatenate(worlds).view(np.int64), device="cuda"
            )
            start_prefix = torch.as_tensor(multi, dtype=torch.int32, device="cuda")
            inputs = torch.zeros((len(slots), 8192), dtype=torch.int64, device="cuda")
            lengths = torch.tensor(
                [len(s) for s in snaps], dtype=torch.int32, device="cuda"
            )
            for i, s in enumerate(snaps):
                inputs[i, : len(s)] = torch.from_numpy(
                    np.asarray(s, np.uint64).view(np.int64)
                )
            native_roots = torch.empty(
                (len(slots), 16864), dtype=torch.uint8, device="cuda"
            )
            made = torch.zeros_like(lengths)
            root_ids = torch.arange(len(slots), dtype=torch.int32, device="cuda")
            self.native.call(
                "stream_load",
                [native_roots, made, root_ids, inputs, lengths],
                len(slots),
            )
            values = []
            try:
                # Keep a backlog behind the scoring frame so finished lanes
                # can immediately admit fresh branches from the same real roots.
                state_capacity = 4 * self.frame_size
                groups = (len(jobs) + state_capacity - 1) // state_capacity
                group_size = (len(jobs) + groups - 1) // groups
                for start in range(0, len(jobs), group_size):
                    sl = slice(start, start + group_size)
                    v, counts = self.wave(
                        roots,
                        prefix,
                        student_prefix,
                        native_roots,
                        owner[sl],
                        first[sl],
                        keys[sl],
                        seeds[sl],
                        start_prefix,
                    )
                    values.append(v)
                    stats.update(counts)
            finally:
                if self.rollout_steps == self.cfg.horizon:
                    self.close()
                self.native.call("token_free", [native_roots], len(slots))
            results = torch.cat(values).cpu().numpy()
        if not np.isfinite(results).all():
            raise FloatingPointError("nonfinite search leaf values")
        rows = np.asarray(slots)[jobs]
        sums = np.zeros(means.shape, np.float64)
        np.add.at(sums, (rows, actions), results)
        np.add.at(visits, (rows, actions), 1)
        np.divide(sums, visits, out=means, where=visits > 0)
        stats.update(
            search_roots=len(slots),
            search_boss_roots=int(observation["combat_is_boss"][slots].any(1).sum()),
            search_leaves=len(jobs),
        )
        return means, visits, stats

    def wave(
        self,
        roots,
        prefix,
        student_prefix,
        native_roots,
        owners,
        first,
        keys,
        seeds,
        start_prefix,
    ):
        n = len(owners)
        fields = tuple(dict.fromkeys((*self.fast.fields, *prefix.fields)))

        def empty(shape, dtype=torch.int32):
            return torch.empty(shape, dtype=dtype, device="cuda")

        states = empty((n, 16864), torch.uint8)
        rng, selection, counts = empty((n, 4), torch.int64), empty(n), empty((n, 3))
        capacity = min(self.frame_size, n)
        cursor = capacity
        lanes = torch.arange(capacity, device="cuda", dtype=torch.int32)
        layout = self.decoder.layout
        cat, scalars = (
            empty((capacity, layout["categorical_width"])),
            empty((capacity, layout["scalar_width"]), torch.float32),
        )
        piles = empty((capacity, 6, layout["card_count"]), torch.float32)
        misc = empty((capacity, 96), torch.int64)
        bits, status, options, draws = (
            empty((capacity, 198)),
            empty(capacity),
            empty(capacity),
            empty(capacity, torch.float64),
        )
        values = torch.zeros(n, dtype=torch.float32, device="cuda")
        self.native.call(
            "token_start",
            [
                native_roots,
                states,
                owners,
                first,
                keys,
                seeds,
                start_prefix,
                rng,
                selection,
                counts,
            ],
            n,
        )
        counts_by_kind = Counter()
        exits = ExitValues(self.teacher, prefix, roots)
        try:
            while len(lanes):
                size = len(lanes)
                self.native.call(
                    "token_forced", [states, lanes, selection, counts], size, 200
                )
                self.native.call(
                    "token_frame",
                    [
                        states,
                        lanes,
                        selection,
                        counts,
                        status,
                        bits,
                        cat,
                        scalars,
                        piles,
                        misc,
                        options,
                        draws,
                        rng,
                    ],
                    size,
                    200,
                )
                kind = status[:size]

                def observations(indices):
                    idx = indices.long()
                    ln = lanes[idx].long()
                    own = owners[ln].long()
                    # Derive legality from the signed bit pattern. Several valid multi-pick verbs use bit 31.
                    legal = bits[idx] != -1
                    o = self.decoder.decode(
                        roots,
                        own,
                        scalars[idx],
                        cat[idx],
                        piles[idx],
                        misc[idx],
                        legal,
                        selection[ln],
                        kind[idx],
                        fields,
                    )
                    return ln, own, o

                finished = torch.where((kind == 1) | (kind == 3))[0]
                counts_by_kind["search_exit"] += len(finished)
                if len(finished):
                    ln = lanes[finished].long()
                    own = owners[ln].long()
                    o = self.decoder.exit_observation(
                        roots,
                        own,
                        scalars[finished],
                        cat[finished],
                        misc[finished],
                        kind[finished],
                        (),
                    )
                    exits.add(ln, own, o)
                cutoffs = torch.where(kind == 4)[0]
                counts_by_kind["search_cutoff"] += len(cutoffs)
                for group in cutoffs.split(128):
                    if len(group):
                        ln, _, o = observations(group)
                        values[ln] = (
                            self.teacher._combat(o, value_only=True)[1]
                            .flatten()
                            .float()
                        )
                active = torch.where(kind == 0)[0]
                if len(active):
                    ln, own, o = observations(active)
                    logits = self.score_student(student_prefix, o, own)
                    p = logits.float().softmax(1).double().cumsum(1)
                    action = (p <= draws[active, None] * p[:, -1:]).sum(1)
                    picked = bits[active, action].contiguous()
                    lanes = ln.int().contiguous()
                    self.native.call(
                        "token_apply",
                        [states, lanes, picked, selection, counts],
                        len(lanes),
                    )
                else:
                    lanes = lanes[:0]
                replenish = min(capacity - len(lanes), n - cursor)
                if replenish:
                    new = torch.arange(
                        cursor,
                        cursor + replenish,
                        dtype=lanes.dtype,
                        device=lanes.device,
                    )
                    lanes = torch.cat((lanes, new))
                    cursor += replenish
        finally:
            self.native.call("token_free", [states], n)
        stats = counts.sum(0).tolist()
        counts_by_kind["search_distinct_exits"] = exits.finish(values)
        counts_by_kind.update(
            search_decisions=stats[2],
            search_transitions=stats[1],
            search_game_actions=stats[0],
        )
        return values, counts_by_kind

    def score_student(self, cache, o, owners):
        # The eager implementation takes gathered K/V per logical row. Bound that fallback;
        # the packed path groups tokens by root and avoids materialising a full K/V copy per lane.
        if len(owners) < 256:
            return self.student.branch_logits(
                self.teacher,
                cache,
                o,
                owners,
                tokenizer=self.fast,
                action_queries_only=True,
            )
        size = min(self.frame_size, 1 << (len(owners) - 1).bit_length())
        if size not in self.packed_frames:
            if len(self.packed_frames) >= 3:
                # The full frame is reused as soon as more roots arrive. Keep
                # its private graph pool when disposing of a tail frame.
                largest = max(self.packed_frames)
                oldest = next(key for key in self.packed_frames if key != largest)
                self.packed_frames.pop(oldest)[2].close()
            fixed = {k: v.new_empty((size, *v.shape[1:])) for k, v in o.items()}
            owner_buffer = owners.new_empty(size)
        else:
            fixed, owner_buffer, _ = self.packed_frames[size]
        for dest, src in [
            (owner_buffer, owners),
            *((fixed[k], v) for k, v in o.items()),
        ]:
            dest[: len(src)].copy_(src)
            if len(src) < size:
                dest[len(src) :].copy_(src[-1:].expand_as(dest[len(src) :]))
        if size not in self.packed_frames:
            model = self.fast.bind_student(
                self.student,
                cache,
                fixed,
                owner_buffer,
                head_tile=32,
                reserve_variable_shapes=True,
            )
            self.packed_frames[size] = fixed, owner_buffer, model
        return self.packed_frames[size][2](fixed, owner_buffer)[: len(owners)]
