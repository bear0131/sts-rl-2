"""Vectorized rollout collector, room-level Static KV prefix bank, and Batched MCTS driver."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
import numpy as np
import torch
import torch.nn.functional as F

import sts_v2_native as C
from .config import TrainConfig
from .model import AgentV2, PrefixCache, StudentPrefixCache


def _to_device_dict(d: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(v).to(device=device, non_blocking=True) for k, v in d.items()}


class RoomPrefixBank:
    """Maintains per-env-slot cached Teacher + SearchNet Static Prefix KV on GPU.

    Only re-encodes a slot's static prefix S when `prefix_version[slot]` changes
    (once per combat room entrance!).
    """

    def __init__(self, num_envs: int, device: torch.device):
        self.num_envs = num_envs
        self.device = device
        self.versions = np.zeros(num_envs, dtype=np.uint64)
        self.prefix_ref = np.full(num_envs, -1, dtype=np.int32)
        self.slot_s_len = np.ones(num_envs, dtype=np.int32)

        # Dynamically sized GPU caches (allocated on first encode_prefix)
        self.s_cap = 0
        self.t_hidden: torch.Tensor | None = None
        self.t_k: list[torch.Tensor] | None = None
        self.t_v: list[torch.Tensor] | None = None
        self.s_k: list[torch.Tensor] | None = None
        self.s_v: list[torch.Tensor] | None = None
        self.s_valid: torch.Tensor | None = None

        # Compact CPU storage of unique StaticPrefixObs per rollout round (for PPO backward!)
        self.round_prefixes: list[dict[str, np.ndarray]] = []

    def reset_round_store(self) -> None:
        self.round_prefixes = []
        self.prefix_ref.fill(-1)
        # Force storing current in-progress combat rooms into round_prefixes on first touch
        self.versions.fill(0)

    def _ensure_capacity(self, new_s: int, t_cache: PrefixCache, s_cache: StudentPrefixCache) -> None:
        if self.t_hidden is not None and new_s <= self.s_cap:
            return
        cap = max(new_s, 192, self.s_cap * 2 if self.s_cap > 0 else 192)
        N = self.num_envs
        dev = self.device
        dtype = t_cache.s_hidden.dtype
        sdtype = s_cache.k_layers[0].dtype

        def grow_3d(old: torch.Tensor | None, D: int, dt: torch.dtype) -> torch.Tensor:
            buf = torch.zeros((N, cap, D), dtype=dt, device=dev)
            if old is not None:
                buf[:, : self.s_cap] = old
            return buf

        def grow_4d(old: torch.Tensor | None, H: int, hd: int, dt: torch.dtype) -> torch.Tensor:
            buf = torch.zeros((N, H, cap, hd), dtype=dt, device=dev)
            if old is not None:
                buf[:, :, : self.s_cap] = old
            return buf

        def grow_mask(old: torch.Tensor | None) -> torch.Tensor:
            buf = torch.zeros((N, cap), dtype=torch.bool, device=dev)
            if old is not None:
                buf[:, : self.s_cap] = old
            return buf

        self.t_hidden = grow_3d(self.t_hidden, t_cache.s_hidden.shape[2], dtype)
        self.t_k = [
            grow_4d(None if self.t_k is None else self.t_k[i], k.shape[1], k.shape[3], k.dtype)
            for i, k in enumerate(t_cache.k_layers)
        ]
        self.t_v = [
            grow_4d(None if self.t_v is None else self.t_v[i], v.shape[1], v.shape[3], v.dtype)
            for i, v in enumerate(t_cache.v_layers)
        ]
        self.s_k = [
            grow_4d(None if self.s_k is None else self.s_k[i], k.shape[1], k.shape[3], k.dtype)
            for i, k in enumerate(s_cache.k_layers)
        ]
        self.s_v = [
            grow_4d(None if self.s_v is None else self.s_v[i], v.shape[1], v.shape[3], v.dtype)
            for i, v in enumerate(s_cache.v_layers)
        ]
        self.s_valid = grow_mask(self.s_valid)
        self.s_cap = cap

    @torch.no_grad()
    def sync_slots(
        self,
        env: C.VecStsEnv,
        agent: AgentV2,
        slot_ids: np.ndarray,
        cur_versions: np.ndarray,
        use_bf16: bool,
    ) -> np.ndarray:
        """Encode any stale combat/exit slots once and return their `round_prefixes` indices."""
        if len(slot_ids) == 0:
            return np.empty(0, dtype=np.int32)
        stale_mask = (self.versions[slot_ids] != cur_versions[slot_ids]) | (self.prefix_ref[slot_ids] < 0)
        stale_slots = slot_ids[stale_mask]
        if len(stale_slots) > 0:
            pref_np = env.encode_static_prefixes(stale_slots)
            # Store single-row CPU copies in round_prefixes for PPO backward
            for k, sid in enumerate(stale_slots):
                row_dict = {key: val[k : k + 1].copy() for key, val in pref_np.items()}
                self.prefix_ref[sid] = len(self.round_prefixes)
                self.round_prefixes.append(row_dict)

            pref_t = _to_device_dict(pref_np, self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and self.device.type == "cuda"):
                t_cache = agent.teacher.encode_prefix(pref_t)
                s_cache = agent.student.project_static_kv(t_cache)

            S = t_cache.s_hidden.shape[1]
            self._ensure_capacity(S, t_cache, s_cache)
            idx_t = torch.from_numpy(stale_slots).to(device=self.device, dtype=torch.long)

            assert self.t_hidden is not None and self.t_k is not None and self.t_v is not None
            assert self.s_k is not None and self.s_v is not None and self.s_valid is not None
            self.t_hidden[idx_t] = 0
            self.t_hidden[idx_t, :S] = t_cache.s_hidden.to(dtype=self.t_hidden.dtype)
            for i in range(len(self.t_k)):
                self.t_k[i][idx_t] = 0
                self.t_k[i][idx_t, :, :S] = t_cache.k_layers[i].to(dtype=self.t_k[i].dtype)
                self.t_v[i][idx_t] = 0
                self.t_v[i][idx_t, :, :S] = t_cache.v_layers[i].to(dtype=self.t_v[i].dtype)
            for i in range(len(self.s_k)):
                self.s_k[i][idx_t] = 0
                self.s_k[i][idx_t, :, :S] = s_cache.k_layers[i].to(dtype=self.s_k[i].dtype)
                self.s_v[i][idx_t] = 0
                self.s_v[i][idx_t, :, :S] = s_cache.v_layers[i].to(dtype=self.s_v[i].dtype)
            self.s_valid[idx_t] = False
            self.s_valid[idx_t, :S] = t_cache.s_valid
            self.versions[stale_slots] = cur_versions[stale_slots]
            self.slot_s_len[stale_slots] = int(S)

        return self.prefix_ref[slot_ids].copy()

    def gather_teacher(self, slot_ids: np.ndarray) -> PrefixCache:
        idx_t = torch.from_numpy(slot_ids).to(device=self.device, dtype=torch.long)
        assert self.s_valid is not None and self.t_hidden is not None
        assert self.t_k is not None and self.t_v is not None
        s_len = max(1, int(self.slot_s_len[slot_ids].max()))
        return PrefixCache(
            s_hidden=self.t_hidden.index_select(0, idx_t)[:, :s_len],
            k_layers=[k.index_select(0, idx_t)[:, :, :s_len] for k in self.t_k],
            v_layers=[v.index_select(0, idx_t)[:, :, :s_len] for v in self.t_v],
            s_valid=self.s_valid.index_select(0, idx_t)[:, :s_len],
        )

    def gather_student(self, slot_ids: np.ndarray) -> StudentPrefixCache:
        idx_t = torch.from_numpy(slot_ids).to(device=self.device, dtype=torch.long)
        assert self.s_valid is not None and self.s_k is not None and self.s_v is not None
        s_len = max(1, int(self.slot_s_len[slot_ids].max()))
        return StudentPrefixCache(
            k_layers=[k.index_select(0, idx_t)[:, :, :s_len] for k in self.s_k],
            v_layers=[v.index_select(0, idx_t)[:, :, :s_len] for v in self.s_v],
            s_valid=self.s_valid.index_select(0, idx_t)[:, :s_len],
        )


@dataclass
class RolloutBatch:
    """Compact rollout storage for one horizon across `num_envs` slots."""
    num_envs: int
    horizon: int
    # Dense step-level arrays [H, N]
    phases: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    truncs: np.ndarray
    values: np.ndarray
    logps: np.ndarray
    chosen_idx: np.ndarray          # local legal action index chosen (0..n_legal-1)
    tail_values: np.ndarray         # [N] V(s_H) for bootstrap

    # Per-phase stored observation slices + back-pointers (t, env_idx)
    prefixes: list[dict[str, np.ndarray]]
    upper_records: list[dict] = field(default_factory=list)
    combat_records: list[dict] = field(default_factory=list)
    exit_records: list[dict] = field(default_factory=list)

    # Telemetry
    completed_episodes: list[dict] = field(default_factory=list)
    behavior_counters: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)


@torch.no_grad()
def run_batched_mcts(
    env: C.VecStsEnv,
    mcts: C.BatchedMctsEngine,
    agent: AgentV2,
    prefix_bank: RoomPrefixBank,
    combat_ids: np.ndarray,
    prior_out: dict[str, torch.Tensor],
    worlds_per_root: np.ndarray,
    sims_per_world: np.ndarray,
    seed_nonce: int,
    cfg: TrainConfig,
    device: torch.device,
    snapshot_sims: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, float | int]]:
    """Run multi-world virtual-loss wave PUCT MCTS using Static-KV SearchNetV2."""
    B_c = len(combat_ids)
    max_leg = prior_out["prior_logits"].shape[1]
    use_bf16 = cfg.use_bf16 and device.type == "cuda"
    use_teacher_exit = cfg.search.use_teacher_exit_value
    vl_batch = max(1, int(cfg.search.vl_batch))

    prior_probs = F.softmax(prior_out["prior_logits"], dim=-1) * prior_out["legal_mask"].float()
    prior_np = prior_probs.cpu().numpy().astype(np.float32, copy=False)
    rvals_np = prior_out["value"].cpu().numpy().astype(np.float32, copy=False)

    t_cpp = 0.0
    t_gpu = 0.0

    t0 = time.perf_counter()
    mcts.begin_search(
        env, combat_ids, prior_np, rvals_np,
        worlds_per_root.astype(np.int32), sims_per_world.astype(np.int32), int(seed_nonce),
    )
    t_cpp += time.perf_counter() - t0

    max_iters = int(sims_per_world.max()) if B_c > 0 else 0
    snap_wave = max(1, (snapshot_sims + vl_batch - 1) // vl_batch) if snapshot_sims is not None else None
    total_mid = 0
    total_exit = 0
    total_waves = 0
    snap_feats: np.ndarray | None = None
    snap_n: np.ndarray | None = None

    for wave in range(max_iters):
        t0 = time.perf_counter()
        n_mid, mid_slots, mid_obs, n_ex, ex_slots, ex_obs = mcts.select_leaves(env)
        t_cpp += time.perf_counter() - t0
        if n_mid == 0 and n_ex == 0:
            break
        total_waves += 1
        total_mid += n_mid
        total_exit += n_ex

        t0 = time.perf_counter()
        if n_mid > 0:
            s_pref = prefix_bank.gather_student(mid_slots)
            has_sel = bool(mid_obs["n_select"].any())
            m_t = _to_device_dict(mid_obs, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                s_out = agent.student(s_pref, m_t, has_sel=has_sel)
            mid_vals = s_out["value"].cpu().numpy().astype(np.float32, copy=False)
            mid_probs = (F.softmax(s_out["logits"], dim=-1) * s_out["legal_mask"].float()).cpu().numpy().astype(np.float32, copy=False)
        else:
            mid_vals = np.empty(0, dtype=np.float32)
            mid_probs = np.empty((0, 1), dtype=np.float32)

        if n_ex > 0:
            e_t = _to_device_dict(ex_obs, device)
            if use_teacher_exit:
                t_pref = prefix_bank.gather_teacher(ex_slots)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, ex_vals_t, _ = agent.teacher.forward_exit(t_pref, e_t)
            else:
                s_ex_pref = prefix_bank.gather_student(ex_slots)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    _, ex_vals_t = agent.student.forward_exit(s_ex_pref, e_t)
            ex_vals = ex_vals_t.cpu().numpy().astype(np.float32, copy=False)
        else:
            ex_vals = np.empty(0, dtype=np.float32)
        t_gpu += time.perf_counter() - t0

        t0 = time.perf_counter()
        mcts.backup_leaves(env, mid_vals, mid_probs, ex_vals)
        if snap_wave is not None and (wave + 1) == snap_wave:
            snap_feats, _, snap_n = mcts.extract_root_stats(env, max_leg)
        t_cpp += time.perf_counter() - t0

    t0 = time.perf_counter()
    feats, q_arr, n_arr = mcts.extract_root_stats(env, max_leg)
    t_cpp += time.perf_counter() - t0
    counts: dict[str, float | int] = {
        "mcts_trees": int(mcts.total_trees),
        "mcts_waves": total_waves,
        "mcts_mid_evals": total_mid,
        "mcts_exit_evals": total_exit,
        "mcts_cpp_sec": t_cpp,
        "mcts_gpu_sec": t_gpu,
    }
    return feats, q_arr, n_arr, snap_feats, snap_n, counts


@torch.no_grad()
def collect_rollout(
    env: C.VecStsEnv,
    mcts: C.BatchedMctsEngine,
    agent: AgentV2,
    prefix_bank: RoomPrefixBank,
    cfg: TrainConfig,
    round_idx: int,
    rng: np.random.Generator,
    device: torch.device,
) -> RolloutBatch:
    """Collect `horizon * num_envs` transitions with Static-KV caching & intermediate-state MCTS."""
    agent.eval()
    prefix_bank.reset_round_store()
    env.drain_completed()
    env.drain_behavior_counters()

    N = cfg.num_envs
    H = cfg.horizon
    use_bf16 = cfg.use_bf16 and device.type == "cuda"
    scfg = cfg.search
    search_active = (round_idx >= scfg.search_start_round)
    adaptive_active = search_active and (round_idx >= scfg.adaptive_start_round)

    phases_buf = np.empty((H, N), dtype=np.int8)
    rewards_buf = np.zeros((H, N), dtype=np.float32)
    dones_buf = np.zeros((H, N), dtype=np.int8)
    truncs_buf = np.zeros((H, N), dtype=np.int8)
    values_buf = np.zeros((H, N), dtype=np.float32)
    logps_buf = np.zeros((H, N), dtype=np.float32)
    chosen_buf = np.zeros((H, N), dtype=np.int16)

    upper_records: list[dict] = []
    combat_records: list[dict] = []
    exit_records: list[dict] = []

    t_start = time.perf_counter()
    t_mcts = 0.0
    t_mcts_cpp = 0.0
    t_mcts_gpu = 0.0
    t_env = 0.0
    t_nn = 0.0
    tot_roots = 0
    tot_searched_roots = 0
    tot_mcts_waves = 0
    tot_mid_evals = 0
    tot_exit_evals = 0
    tier_counts = [0, 0, 0]
    voi_samples = 0

    for t in range(H):
        phases, versions, rooms, acts, floors = env.get_phases_and_versions()
        phases_buf[t] = phases
        actions = np.zeros(N, dtype=np.int32)

        # ---- 1. Upper (overworld) slots ----
        upper_ids = np.where(phases == C.PHASE_UPPER)[0].astype(np.int32)
        if len(upper_ids) > 0:
            t0 = time.perf_counter()
            u_obs_np = env.encode_upper_batch(upper_ids)
            t_env += time.perf_counter() - t0

            t0 = time.perf_counter()
            u_t = _to_device_dict(u_obs_np, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                u_out = agent.teacher.forward_upper(u_t)
            logits = u_out["logits"]
            logp_all = F.log_softmax(logits, dim=-1)
            probs = logp_all.exp() * u_out["legal_mask"].float()
            # Sample from policy
            choice = torch.multinomial(probs.clamp_min(1e-12), 1).squeeze(-1)
            lp = logp_all.gather(1, choice.unsqueeze(-1)).squeeze(-1)

            choice_np = choice.cpu().numpy()
            lp_np = lp.cpu().numpy()
            val_np = u_out["value"].cpu().numpy()
            t_nn += time.perf_counter() - t0

            for k, sid in enumerate(upper_ids):
                c_idx = int(choice_np[k])
                actions[sid] = int(u_obs_np["legal_action_id"][k, c_idx])
                chosen_buf[t, sid] = c_idx
                logps_buf[t, sid] = float(lp_np[k])
                values_buf[t, sid] = float(val_np[k])

            upper_records.append({
                "t": t,
                "slots": upper_ids,
                "obs": u_obs_np,
                "chosen_idx": choice_np.astype(np.int16),
                "old_logp": lp_np.astype(np.float32),
                "old_value": val_np.astype(np.float32),
            })

        # ---- 2. Combat Exit Anchor slots ----
        exit_ids = np.where(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
        if len(exit_ids) > 0:
            t0 = time.perf_counter()
            pref_refs = prefix_bank.sync_slots(env, agent, exit_ids, versions, use_bf16)
            ex_obs_np = env.encode_exit_batch(exit_ids)
            t_env += time.perf_counter() - t0

            t0 = time.perf_counter()
            t_pref = prefix_bank.gather_teacher(exit_ids)
            ex_t = _to_device_dict(ex_obs_np, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                _, ex_val, _ = agent.teacher.forward_exit(t_pref, ex_t)
            ex_val_np = ex_val.cpu().numpy()
            t_nn += time.perf_counter() - t0

            for k, sid in enumerate(exit_ids):
                actions[sid] = 0
                values_buf[t, sid] = float(ex_val_np[k])
                logps_buf[t, sid] = 0.0

            exit_records.append({
                "t": t,
                "slots": exit_ids,
                "prefix_refs": pref_refs,
                "obs": ex_obs_np,
                "old_value": ex_val_np.astype(np.float32),
            })

        # ---- 3. Live Combat slots ----
        combat_ids = np.where(phases == C.PHASE_COMBAT)[0].astype(np.int32)
        if len(combat_ids) > 0:
            t0 = time.perf_counter()
            pref_refs = prefix_bank.sync_slots(env, agent, combat_ids, versions, use_bf16)
            cb_obs_np = env.encode_combat_batch(combat_ids)
            t_env += time.perf_counter() - t0

            B_c = len(combat_ids)
            max_leg = cb_obs_np["legal_action_id"].shape[1]
            n_leg_np = cb_obs_np["n_legal"]
            multi_mask = n_leg_np >= 2
            tot_roots += int(multi_mask.sum())

            # Teacher Prior pass (BEFORE search — gives strong prior_logits + V + action_hidden!)
            t0 = time.perf_counter()
            t_pref = prefix_bank.gather_teacher(combat_ids)
            cb_t = _to_device_dict(cb_obs_np, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                prior_out = agent.teacher.forward_combat_prior(t_pref, cb_t)
            t_nn += time.perf_counter() - t0

            search_feats_np = np.zeros((B_c, max_leg, C.SEARCH_FEAT_DIM), dtype=np.float32)
            budget_target_np = np.full(B_c, -1, dtype=np.int8)  # -1 = not a VoI probe

            # Determine per-root search budget (W, M)
            worlds = np.zeros(B_c, dtype=np.int32)
            sims = np.zeros(B_c, dtype=np.int32)
            is_probe = np.zeros(B_c, dtype=bool)

            if search_active and multi_mask.any():
                is_boss_np = cb_obs_np["player_flt"][:, 18] > 0.5
                is_elite_np = cb_obs_np["player_flt"][:, 19] > 0.5

                if adaptive_active:
                    # Use learned Search-Budget Controller (Wish 1!) with probe exploration
                    b_logits = agent.teacher.forward_budget(
                        prior_out["root_summary"],
                        prior_out["prior_logits"],
                        prior_out["legal_mask"],
                        prior_out["value"],
                        prior_out["value_std"],
                        torch.from_numpy(is_boss_np).to(device),
                        torch.from_numpy(is_elite_np).to(device),
                    )
                    b_probs = F.softmax(b_logits, dim=-1)
                    b_choice = torch.multinomial(b_probs, 1).squeeze(-1).cpu().numpy()
                    tiers = cfg.model.budget_tiers
                    u_probe = rng.random(B_c)
                    for k in range(B_c):
                        if not multi_mask[k]:
                            continue
                        if u_probe[k] < scfg.adaptive_probe_prob:
                            # Force deep tier 2 to collect fresh VoI supervision across all 3 tiers!
                            w, m = tiers[-1]
                            is_probe[k] = True
                            tier_counts[len(tiers) - 1] += 1
                        else:
                            ti = int(b_choice[k])
                            w, m = tiers[ti]
                            tier_counts[ti] += 1
                        worlds[k], sims[k] = w, m
                else:
                    # Curriculum training with random search dropout (b=0) + quick + full tiers
                    # so Teacher's prior AND fusion head stay calibrated across all budgets!
                    u_rand = rng.random(B_c)
                    for k in range(B_c):
                        if not multi_mask[k]:
                            continue
                        if u_rand[k] < scfg.no_search_prob:
                            worlds[k], sims[k] = 0, 0
                            tier_counts[0] += 1
                        elif u_rand[k] < scfg.no_search_prob + scfg.quick_search_prob:
                            worlds[k], sims[k] = scfg.quick_worlds, scfg.quick_sims
                            tier_counts[1] += 1
                        else:
                            if is_boss_np[k]:
                                worlds[k], sims[k] = scfg.boss_worlds, scfg.boss_sims
                            elif is_elite_np[k]:
                                worlds[k], sims[k] = scfg.elite_worlds, scfg.elite_sims
                            else:
                                worlds[k], sims[k] = scfg.normal_worlds, scfg.normal_sims
                            tier_counts[2] += 1
                            # Collect free VoI supervision on a fraction of deep roots even pre-adaptive!
                            if rng.random() < scfg.adaptive_probe_prob:
                                is_probe[k] = True

                active_search_idx = np.where((worlds > 0) & (sims > 0))[0]
                if len(active_search_idx) > 0:
                    tot_searched_roots += len(active_search_idx)
                    t0 = time.perf_counter()
                    # Snapshot near Tier-1 total sim budget (~32 sims) for accurate VoI comparison!
                    if is_probe.any():
                        max_pw = max(1, int(worlds[is_probe].max()))
                        snap_sims = max(1, (scfg.quick_worlds * scfg.quick_sims + max_pw - 1) // max_pw)
                    else:
                        snap_sims = None
                    feats_np, q_np, n_np, snap_feats_np, snap_n_np, m_counts = run_batched_mcts(
                        env, mcts, agent, prefix_bank,
                        combat_ids, prior_out, worlds, sims,
                        seed_nonce=int(rng.integers(1, 2**62)),
                        cfg=cfg, device=device, snapshot_sims=snap_sims,
                    )
                    t_mcts += time.perf_counter() - t0
                    search_feats_np = feats_np
                    tot_mcts_waves += int(m_counts["mcts_waves"])
                    tot_mid_evals += int(m_counts["mcts_mid_evals"])
                    tot_exit_evals += int(m_counts["mcts_exit_evals"])
                    t_mcts_cpp += float(m_counts["mcts_cpp_sec"])
                    t_mcts_gpu += float(m_counts["mcts_gpu_sec"])

                    # Compute free VoI optimal budget labels on probed deep roots!
                    if snap_feats_np is not None and snap_n_np is not None and is_probe.any():
                        probe_idx = np.where(is_probe)[0]
                        sf_quick = torch.from_numpy(snap_feats_np[probe_idx]).to(device)
                        sf_deep = torch.from_numpy(feats_np[probe_idx]).to(device)
                        p_idx_t = torch.from_numpy(probe_idx).to(device=device, dtype=torch.long)
                        ah_p = prior_out["action_hidden"].index_select(0, p_idx_t)
                        pl_p = prior_out["prior_logits"].index_select(0, p_idx_t)
                        rs_p = prior_out["root_summary"].index_select(0, p_idx_t)
                        lm_p = prior_out["legal_mask"].index_select(0, p_idx_t)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            l_quick = agent.teacher.forward_combat_fusion(ah_p, pl_p, rs_p, sf_quick, lm_p)
                            l_deep = agent.teacher.forward_combat_fusion(ah_p, pl_p, rs_p, sf_deep, lm_p)
                        p0 = (F.softmax(pl_p, dim=-1) * lm_p.float()).cpu().numpy()
                        p1 = (F.softmax(l_quick, dim=-1) * lm_p.float()).cpu().numpy()
                        p2 = (F.softmax(l_deep, dim=-1) * lm_p.float()).cpu().numpy()
                        v_root_p = prior_out["value"].index_select(0, p_idx_t).cpu().numpy()
                        q_p = q_np[probe_idx]
                        n_p = n_np[probe_idx]
                        q_ref = np.where(n_p > 0, q_p, v_root_p[:, None])
                        e0 = (p0 * q_ref).sum(axis=-1)
                        e1 = (p1 * q_ref).sum(axis=-1)
                        e2 = (p2 * q_ref).sum(axis=-1)
                        lam_c = scfg.adaptive_compute_cost
                        c1 = snap_n_np[probe_idx].sum(axis=-1).astype(np.float32)
                        c2 = n_p.sum(axis=-1).astype(np.float32)
                        u_mat = np.stack([
                            np.zeros_like(e0),
                            (e1 - e0) - lam_c * c1,
                            (e2 - e0) - lam_c * c2,
                        ], axis=-1)
                        best_tier = np.argmax(u_mat, axis=-1).astype(np.int8)
                        budget_target_np[probe_idx] = best_tier
                        voi_samples += len(probe_idx)

            # Final Search-Fusion pass (reduces identically to prior_logits where seen==0!)
            t0 = time.perf_counter()
            sf_t = torch.from_numpy(search_feats_np).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                post_logits = agent.teacher.forward_combat_fusion(
                    prior_out["action_hidden"],
                    prior_out["prior_logits"],
                    prior_out["root_summary"],
                    sf_t,
                    prior_out["legal_mask"],
                )
            logp_all = F.log_softmax(post_logits, dim=-1)
            probs = logp_all.exp() * prior_out["legal_mask"].float()
            choice = torch.multinomial(probs.clamp_min(1e-12), 1).squeeze(-1)
            lp = logp_all.gather(1, choice.unsqueeze(-1)).squeeze(-1)

            choice_np = choice.cpu().numpy()
            lp_np = lp.cpu().numpy()
            val_np = prior_out["value"].cpu().numpy()
            beh_probs_np = probs.cpu().numpy().astype(np.float16)
            t_nn += time.perf_counter() - t0

            for k, sid in enumerate(combat_ids):
                c_idx = int(choice_np[k])
                actions[sid] = int(cb_obs_np["legal_action_id"][k, c_idx])
                chosen_buf[t, sid] = c_idx
                logps_buf[t, sid] = float(lp_np[k])
                values_buf[t, sid] = float(val_np[k])

            combat_records.append({
                "t": t,
                "slots": combat_ids,
                "prefix_refs": pref_refs,
                "obs": cb_obs_np,
                "search_feats": search_feats_np,
                "chosen_idx": choice_np.astype(np.int16),
                "old_logp": lp_np.astype(np.float32),
                "old_value": val_np.astype(np.float32),
                "behavior_probs": beh_probs_np,
                "budget_target": budget_target_np,
            })

        # ---- 4. Step all N environments in parallel! ----
        t0 = time.perf_counter()
        rew, done, trunc, _, _ = env.step_all(actions, True)
        t_env += time.perf_counter() - t0
        rewards_buf[t] = rew
        dones_buf[t] = done
        truncs_buf[t] = trunc

    # ---- Tail value V(s_H) for horizon-boundary GAE bootstrap ----
    tail_values = np.zeros(N, dtype=np.float32)
    phases, versions, _, _, _ = env.get_phases_and_versions()
    u_ids = np.where(phases == C.PHASE_UPPER)[0].astype(np.int32)
    if len(u_ids) > 0:
        u_t = _to_device_dict(env.encode_upper_batch(u_ids), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            tail_values[u_ids] = agent.teacher.forward_upper(u_t)["value"].cpu().numpy()
    e_ids = np.where(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
    if len(e_ids) > 0:
        prefix_bank.sync_slots(env, agent, e_ids, versions, use_bf16)
        e_t = _to_device_dict(env.encode_exit_batch(e_ids), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _, ev, _ = agent.teacher.forward_exit(prefix_bank.gather_teacher(e_ids), e_t)
            tail_values[e_ids] = ev.cpu().numpy()
    c_ids = np.where(phases == C.PHASE_COMBAT)[0].astype(np.int32)
    if len(c_ids) > 0:
        prefix_bank.sync_slots(env, agent, c_ids, versions, use_bf16)
        c_t = _to_device_dict(env.encode_combat_batch(c_ids), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            tail_values[c_ids] = agent.teacher.forward_combat_prior(
                prefix_bank.gather_teacher(c_ids), c_t
            )["value"].cpu().numpy()

    rollout_sec = time.perf_counter() - t_start
    completed = env.drain_completed()
    beh = env.drain_behavior_counters()
    stats = {
        "rollout_sec": rollout_sec,
        "env_sec": t_env,
        "nn_sec": t_nn,
        "mcts_sec": t_mcts,
        "mcts_cpp_sec": t_mcts_cpp,
        "mcts_gpu_sec": t_mcts_gpu,
        "mcts_waves": tot_mcts_waves,
        "steps_per_sec": float(N * H) / max(1e-6, rollout_sec),
        "combat_multi_roots": tot_roots,
        "searched_roots": tot_searched_roots,
        "mcts_mid_evals": tot_mid_evals,
        "mcts_exit_evals": tot_exit_evals,
        "budget_tier_counts": tier_counts,
        "voi_samples": voi_samples,
        "unique_prefixes": len(prefix_bank.round_prefixes),
    }

    return RolloutBatch(
        num_envs=N,
        horizon=H,
        phases=phases_buf,
        rewards=rewards_buf,
        dones=dones_buf,
        truncs=truncs_buf,
        values=values_buf,
        logps=logps_buf,
        chosen_idx=chosen_buf,
        tail_values=tail_values,
        prefixes=prefix_bank.round_prefixes,
        upper_records=upper_records,
        combat_records=combat_records,
        exit_records=exit_records,
        completed_episodes=completed,
        behavior_counters=beh,
        stats=stats,
    )
