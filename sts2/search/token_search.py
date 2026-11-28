"""The full-budget search uses the training root queue, BattlePool and StepPipeline."""

import ctypes
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from sts2.decision.token_distillation import PlayoutPrefix
from sts2.decision.token_distillation import EntityPlayoutStudent
from sts2.decision.upper_tokens import EXIT, TokenMemory
from .dispatch import search_slots
from .frame_modules import FrameModules
from .paired_roots import PairedTokenRoots
from .run_device import check, initialize, lib, ptr
from .token_leaf import CachedTokenExits, ExitScopes, ExitValues, TokenLeafDecoder


@lru_cache(maxsize=1)
class TokenObservationKernels:
    launch = FrameModules.launch

    def __init__(self):
        initialize()
        self.closed = False
        self.handle = ptr()
        file = Path(__file__).resolve().parents[2] / "cuda/token_wave.cubin"
        check(
            lib.cuModuleLoad(ctypes.byref(self.handle), str(file).encode()),
            "load token observations",
        )
        self.functions = {}

    def load_function(self, name):
        f = ptr()
        check(lib.cuModuleGetFunction(ctypes.byref(f), self.handle, name.encode()), name)
        self.functions[name] = f

    def call(self, name, arrays, n, *extra):
        if name not in self.functions:
            self.load_function(name)
        self.launch(name, arrays, [*extra, n], (n + 31) // 32)


class TokenSearch(PairedTokenRoots):
    def __init__(self, agent, config, random, *, batch_completed_roots=False, step_batch=4,
                 release_completed_roots=False):
        import slaythespire as simulator

        self.agent, self.teacher, self.cfg, self.random = agent, agent.teacher, config, random
        if not 1 <= step_batch <= 8:
            raise ValueError("native search checks its state every 1 to 8 simulation ticks")
        self.batch_completed_roots = batch_completed_roots
        self.release_completed_roots = release_completed_roots
        self.step_batch = step_batch
        self.pool_student_piles = agent.student.pool_piles
        self.steps = 0
        self.native = TokenObservationKernels()
        self.decoder = TokenLeafDecoder("cuda")
        self.frame_size = 6144
        self.native_frames, self.frame_roots = {}, {}
        self.fast = self.bound_prefix = None
        self.pool = self.arena = None
        self.entity_bank = None
        if isinstance(self.student, EntityPlayoutStudent):
            from .entity_prefix import EntityPrefixBank
            self.entity_bank = EntityPrefixBank(self)
        self.bf16_prefix = self.entity_bank is None
        self.checked_exits = 0
        self.max_exit_error = 0.
        self.cutoff_decoder = None
        self.exit_scopes = ExitScopes()
        self.exit_cache = (simulator.UpperValueRuntime(128 << 20, 8)
                           if getattr(simulator, "array_value_cache_version", 0) == 1 else None)

    @property
    def rollout_steps(self):
        return self.steps

    @property
    def student(self):
        return self.agent.student

    def frame_bucket(self, count):
        return min(self.frame_size, max(64, 1 << (count - 1).bit_length()))

    def score_student(self, cache, observation, owners):
        frame = self.native_frames[self.frame_bucket(len(owners))]
        if frame.obs is not observation or cache is not self.bound_prefix:
            raise ValueError("student scoring must use this frame and its current root prefix")
        return frame.scores(len(owners))

    def release_frames(self):
        for frame in self.native_frames.values():
            frame.close()
        self.native_frames.clear()
        self.frame_roots.clear()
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
            self.release_frames()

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

    def prepare_roots(self, slots, observation):
        from .combo_runtime import BattleArena, BattlePool
        from .token_pool import TokenPolicyFrame

        with self.teacher_precision():
            prefix = self.teacher.prepare_prefix(self.roots, EXIT)
            fresh = self.student.prepare_prefix(prefix)
            if self.entity_bank is not None:
                self.entity_bank.roots(fresh.memory)
            else:
                self.refresh_prefix(fresh, self.cfg.slots)
                if self.fast is None:
                    from .combat_tokens import FrozenCombatTokenizer
                    self.fast = FrozenCombatTokenizer(self.teacher, pool_piles=self.student.pool_piles)
                fields = tuple(dict.fromkeys((*self.fast.fields, *prefix.fields)))
                if not self.frame_roots:
                    self.frame_roots = {k: self.roots[k].new_empty((self.cfg.slots, *self.roots[k].shape[1:]))
                                          for k in fields}
                for k, buffer in self.frame_roots.items():
                    buffer[:len(slots)].copy_(self.roots[k])
        if self.exit_cache is None:
            self.exits = ExitValues(self.teacher, prefix, self.roots)
        else:
            scopes = self.exit_scopes.select(slots, prefix.source.cpu().numpy(), observation["run_keys"][slots])
            self.exits = CachedTokenExits(self.teacher, prefix, self.roots, self.exit_cache, scopes)
        if self.pool is None:
            prototype = {k: v[0] for k, v in observation.items()}
            if self.entity_bank is None:
                tables = SimpleNamespace(prototypes=prototype, defines={"RELIC_WIDTH": prototype["relics"].shape[0]})
                flat = SimpleNamespace(consumer="token-playout", input_tables=tables)
                net, policy_frame = self.student, lambda pool: TokenPolicyFrame(pool, self)
            else:
                from .combo_model import DeckWeights
                from .deck_inputs import DeckInputTables
                with torch.autocast("cuda", enabled=False):
                    flat = DeckWeights(self.student)
                    flat.input_tables = DeckInputTables(self.student, prototype)
                flat.prefix_bank = self.entity_bank
                net, policy_frame = self.student.combat, None
            self.arena = BattleArena(self.cfg.slots, deck=True)
            self.pool = BattlePool(
                self.arena, self.cfg.boss_budget, search_slots=search_slots(self.cfg.slots, calibrated=False),
                net=net, flat=flat,
                frame=min(self.cfg.slots * 1024, 32768), tile=16384, step_batch=self.step_batch,
                policy_frame=policy_frame,
            )
            if self.entity_bank is not None:
                self.pool.step_status[30].fill_(1)
                self.entity_bank.bind(self.pool)
                self.pool.frame_pipeline.score_roots = self.entity_bank.assign
                self.pool.frame_pipeline.complete_values = self.complete_values

    @torch.no_grad()
    def __call__(self, games, observation):
        with self.teacher_precision():
            result = super().__call__(games, observation)
        if self.entity_bank is not None and self.pool is not None:
            frame = self.pool.frame_pipeline
            shared = frame.counts["shared_policy_rows"]
            if "shared_total" in frame.buffers:
                shared += int(frame.buffers["shared_total"].item())
            work = result[2]
            delta = shared - getattr(self, "_previous_shared", 0)
            work["search_shared_student_rows"] = delta
            work["search_computed_student_rows"] = work["search_decisions"] - delta
            self._previous_shared = shared
        return result

    def sample_with_timings(self, games, observation):
        if self.steps % 64 != 32:
            return self(games, observation)
        from .token_profile import measure_search_stages

        (means, visits, work), profile = measure_search_stages(self, games, observation)
        work["profile_batches"] = 1
        work["profile_ms"] = profile["stream_ms"]
        work.update({"profile_ms_" + k: v for k, v in profile["stages_ms"].items()})
        work.update({"profile_student_" + k: v for k, v in profile["within_student_ms"].items()})
        for group, fields in profile["batches"].items():
            work.update({f"profile_{group}_{key}": val for key, val in fields.items()})
        for name, duration in profile.get("native_frame_ms", {}).items():
            work["profile_native_" + name] = duration
        for phase, sample in profile.get("native_phases", {}).items():
            work[f"profile_frame_{phase}_samples"] = 1
            for name, duration in sample["ms"].items():
                work[f"profile_frame_{phase}_{name}_ms"] = duration
        return means, visits, work

    def sample_during(self, games, observation, host_work, *, on_root_results=None):
        """Offer work on independent real environments to one in-flight search batch."""
        self.idle_host_work = host_work
        self._on_root_results = on_root_results
        try:
            return self.sample_with_timings(games, observation)
        finally:
            self.idle_host_work = None
            self._on_root_results = None

    def close(self):
        self.release_frames()
        if self.pool is not None and not self.pool.closed:
            self.pool.close()
            if self.entity_bank is not None:
                frame = self.pool.frame_pipeline
                del frame.score_roots, frame.complete_values
                frame.pool = None
        if self.arena is not None and not self.arena.closed:
            self.arena.close()
        if self.entity_bank is not None:
            self.entity_bank.close()
        self.pool = self.arena = None
        self._root_layout = self._root_upload = None
