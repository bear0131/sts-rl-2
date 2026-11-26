"""Timing adapter for the frozen compact combat policy with the token teacher's actual values."""

import torch

from sts2.decision.upper_tokens import EXIT
from sts2.search.paired_roots import PairedTokenRoots, order_request as order_request
from sts2.search.token_leaf import CachedTokenExits, ExitScopes, ExitValues, exit_inputs as exit_inputs


class CompressedReplaySearch(PairedTokenRoots):
    """Run the existing fused lower inside the fixed-action benchmark only."""

    @torch.no_grad()
    def __init__(self, agent, cfg, random, generation, rank, prototype, *, cache_exits=False):
        from sts2.policy import restore_policy
        from sts2.search.combo_model import DeckWeights
        from sts2.search.combo_runtime import BattleArena, BattlePool
        from sts2.search.deck_inputs import DeckInputTables
        from sts2.search.dispatch import search_slots
        from sts2.search.upper import UpperPolicyInference

        self.cfg, self.random, self.teacher = cfg, random, agent.teacher
        self.cutoff_decoder = None
        torch.set_float32_matmul_precision("highest")
        core, _ = restore_policy(generation, rank, "cuda", optimizer=False)
        core.eval()
        self.context = UpperPolicyInference(core, "cuda", worker_snapshot=True)
        self.arena = BattleArena(cfg.slots, deck=True)
        try:
            flat = DeckWeights(core)
            flat.input_tables = DeckInputTables(core, prototype)
            flat.inference = self.context
            self.pool = BattlePool(
                self.arena,
                cfg.boss_budget,
                search_slots=search_slots(cfg.slots, calibrated=False),
                net=core.combat,
                flat=flat,
                frame=min(cfg.slots * 1024, 32768),
                tile=16384,
                step_batch=4,
            )
        except BaseException:
            self.arena.close()
            self.context.__exit__(None, None, None)
            raise
        # The real root policy lives in collect_tokens and consumes our teacher-valued search evidence.
        self.pool.frame_pipeline.score_roots = lambda handles: None
        self.pool.frame_pipeline.complete_values = self.complete_values
        self.checked_exits = 0
        self.max_exit_error = 0.0
        self.steps = 0
        self.exit_scopes = ExitScopes() if cache_exits else None
        if cache_exits and not self.context.deck.native_anchor_cache:
            raise ValueError("the native exact array cache is required")

    def close(self):
        if not self.pool.closed:
            self.pool.close()
            self.arena.close()
            self.context.__exit__(None, None, None)

    def prepare_roots(self, slots, observation):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prefix = self.teacher.prepare_prefix(self.roots, EXIT)
        if self.exit_scopes is None:
            self.exits = ExitValues(self.teacher, prefix, self.roots)
        else:
            scopes = self.exit_scopes.select(
                slots, prefix.source.cpu().numpy(), observation["run_keys"][slots]
            )
            self.exits = CachedTokenExits(
                self.teacher, prefix, self.roots, self.context.deck.anchor_cache, scopes
            )
