"""Vectorized rollout collector, room-level Static KV prefix bank, and Batched MCTS driver."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import time
import numpy as np
import torch
import torch.nn.functional as F

import sts_v2_native as C
from .config import TrainConfig
from .model import AgentV2, IndexedStudentPrefix, PrefixCache, StudentPrefixCache


_MCTS_BG_POOL: ThreadPoolExecutor | None = None


def _get_mcts_bg_pool() -> ThreadPoolExecutor:
    global _MCTS_BG_POOL
    if _MCTS_BG_POOL is None:
        _MCTS_BG_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mcts_cpp")
    return _MCTS_BG_POOL


def _to_device_dict(
    d: dict[str, np.ndarray | torch.Tensor],
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in d.items():
        t = v if isinstance(v, torch.Tensor) else torch.from_numpy(v)
        out[k] = t.to(device=device, non_blocking=non_blocking)
    return out


def _map_max_len_np(obs: dict[str, np.ndarray]) -> int:
    return max(1, int((obs["map_room"] > 0).sum(axis=1).max()))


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
        self.slot_s_len_t = torch.ones(num_envs, dtype=torch.int32, device=device)

        # Dynamically sized GPU caches (allocated on first encode_prefix)
        # Stacked [N, 2*L, H, s_cap, hd] so gather_student/gather_teacher run 1 CUDA kernel instead of 2*L!
        self.s_cap = 0
        self.t_layers = 0
        self.s_layers = 0
        self.t_hidden: torch.Tensor | None = None
        self.t_kv: torch.Tensor | None = None
        self.s_kv: torch.Tensor | None = None
        self.s_valid: torch.Tensor | None = None

        # Compact CPU storage of unique StaticPrefixObs per rollout round (for PPO backward!)
        self.round_prefixes: list[dict[str, np.ndarray]] = []

    def reset_round_store(self) -> None:
        self.round_prefixes = []
        self.prefix_ref.fill(-1)
        # Force storing current in-progress combat rooms into round_prefixes on first touch
        self.versions.fill(0)

    def release_gpu_cache(self) -> None:
        """Free GPU KV cache buffers between rollout and PPO update to maximize training VRAM headroom."""
        self.t_hidden = None
        self.t_kv = None
        self.s_kv = None
        self.s_valid = None
        self.s_cap = 0
        self.versions.fill(0)
        self.prefix_ref.fill(-1)

    def _ensure_capacity(self, new_s: int, t_cache: PrefixCache, s_cache: StudentPrefixCache) -> None:
        if self.t_hidden is not None and new_s <= self.s_cap:
            return
        cap = max(new_s, 192, self.s_cap * 2 if self.s_cap > 0 else 192)
        N = self.num_envs
        dev = self.device
        dtype = t_cache.s_hidden.dtype
        Lt = len(t_cache.k_layers)
        Ls = len(s_cache.k_layers)
        self.t_layers = Lt
        self.s_layers = Ls

        def grow_3d(old: torch.Tensor | None, D: int, dt: torch.dtype) -> torch.Tensor:
            buf = torch.zeros((N, cap, D), dtype=dt, device=dev)
            if old is not None:
                buf[:, : self.s_cap] = old
            return buf

        def grow_5d(old: torch.Tensor | None, n_kv: int, H: int, hd: int, dt: torch.dtype) -> torch.Tensor:
            buf = torch.zeros((N, n_kv, H, cap, hd), dtype=dt, device=dev)
            if old is not None:
                buf[:, :, :, : self.s_cap] = old
            return buf

        def grow_mask(old: torch.Tensor | None) -> torch.Tensor:
            buf = torch.zeros((N, cap), dtype=torch.bool, device=dev)
            if old is not None:
                buf[:, : self.s_cap] = old
            return buf

        tk0 = t_cache.k_layers[0]
        sk0 = s_cache.k_layers[0]
        self.t_hidden = grow_3d(self.t_hidden, t_cache.s_hidden.shape[2], dtype)
        self.t_kv = grow_5d(self.t_kv, 2 * Lt, tk0.shape[1], tk0.shape[3], tk0.dtype)
        self.s_kv = grow_5d(self.s_kv, 2 * Ls, sk0.shape[1], sk0.shape[3], sk0.dtype)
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

            p_map_max = _map_max_len_np(pref_np)
            pref_t = _to_device_dict(pref_np, self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and self.device.type == "cuda"):
                t_cache = agent.teacher.encode_prefix(pref_t, map_max_len=p_map_max)
                s_cache = agent.student.project_static_kv(t_cache)

            S = t_cache.s_hidden.shape[1]
            self._ensure_capacity(S, t_cache, s_cache)
            idx_t = torch.from_numpy(stale_slots).to(device=self.device, dtype=torch.long)

            assert self.t_hidden is not None and self.t_kv is not None
            assert self.s_kv is not None and self.s_valid is not None
            self.t_hidden[idx_t] = 0
            self.t_hidden[idx_t, :S] = t_cache.s_hidden.to(dtype=self.t_hidden.dtype)
            t_stack = torch.stack(t_cache.k_layers + t_cache.v_layers, dim=1).to(dtype=self.t_kv.dtype)
            self.t_kv[idx_t] = 0
            self.t_kv[idx_t, :, :, :S] = t_stack
            s_stack = torch.stack(s_cache.k_layers + s_cache.v_layers, dim=1).to(dtype=self.s_kv.dtype)
            self.s_kv[idx_t] = 0
            self.s_kv[idx_t, :, :, :S] = s_stack
            self.s_valid[idx_t] = False
            self.s_valid[idx_t, :S] = t_cache.s_valid
            self.versions[stale_slots] = cur_versions[stale_slots]
            pos_idx = torch.arange(1, S + 1, device=self.device, dtype=torch.int32)
            true_lens = (t_cache.s_valid.to(torch.int32) * pos_idx.unsqueeze(0)).amax(dim=1).clamp_min(1)
            self.slot_s_len_t[idx_t] = true_lens
            self.slot_s_len[stale_slots] = true_lens.cpu().numpy()

        return self.prefix_ref[slot_ids].copy()

    def gather_teacher(self, slot_ids: np.ndarray) -> PrefixCache:
        idx_t = torch.from_numpy(slot_ids).to(device=self.device, dtype=torch.long)
        assert self.s_valid is not None and self.t_hidden is not None and self.t_kv is not None
        s_len = max(1, int(self.slot_s_len[slot_ids].max()))
        Lt = self.t_layers
        kv_sel = self.t_kv[:, :, :, :s_len].index_select(0, idx_t)
        return PrefixCache(
            s_hidden=self.t_hidden[:, :s_len].index_select(0, idx_t),
            k_layers=[kv_sel[:, i] for i in range(Lt)],
            v_layers=[kv_sel[:, Lt + i] for i in range(Lt)],
            s_valid=self.s_valid[:, :s_len].index_select(0, idx_t),
        )

    def gather_student(self, slot_ids: np.ndarray) -> StudentPrefixCache:
        idx_t = torch.from_numpy(slot_ids).to(device=self.device, dtype=torch.long)
        assert self.s_valid is not None and self.s_kv is not None
        s_len = max(1, int(self.slot_s_len[slot_ids].max()))
        Ls = self.s_layers
        kv_sel = self.s_kv[:, :, :, :s_len].index_select(0, idx_t)
        return StudentPrefixCache(
            k_layers=[kv_sel[:, i] for i in range(Ls)],
            v_layers=[kv_sel[:, Ls + i] for i in range(Ls)],
            s_valid=self.s_valid[:, :s_len].index_select(0, idx_t),
        )

    def view_student_indexed(self, slot_ids: np.ndarray) -> IndexedStudentPrefix:
        """Zero-copy view into `s_kv` / `s_valid` indexed by per-leaf `slot_ids`."""
        assert self.s_valid is not None and self.s_kv is not None
        idx_t = torch.from_numpy(slot_ids).to(device=self.device, dtype=torch.int32)
        return IndexedStudentPrefix(
            kv_bank=self.s_kv,
            s_valid_bank=self.s_valid,
            slot_idx=idx_t,
            slot_s_len=self.slot_s_len_t,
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
    # Optional [H, N] int8 mask: 1 iff PHASE_UPPER with n_legal >= 2 (for skip_trivial_upper_lambda)
    upper_multi: np.ndarray | None = None


SCREEN_CARD_SELECT = 4


@torch.no_grad()
def eval_slot_values(
    env: C.VecStsEnv,
    agent: AgentV2,
    slot_ids: list[int] | np.ndarray,
    phases: list[int] | np.ndarray,
    dones: list[bool] | np.ndarray,
    device: torch.device,
    use_bf16: bool,
) -> np.ndarray:
    """Evaluate Teacher Critic V(s') across arbitrary upper, combat, or exit-anchor slots."""
    K = len(slot_ids)
    vals = np.zeros(K, dtype=np.float32)
    if K == 0:
        return vals

    u_pos = [i for i in range(K) if (not bool(dones[i])) and int(phases[i]) == C.PHASE_UPPER]
    c_pos = [i for i in range(K) if (not bool(dones[i])) and int(phases[i]) == C.PHASE_COMBAT]
    e_pos = [i for i in range(K) if (not bool(dones[i])) and int(phases[i]) == C.PHASE_EXIT_ANCHOR]

    if u_pos:
        sids = np.array([int(slot_ids[i]) for i in u_pos], dtype=np.int32)
        u_obs = env.encode_upper_batch(sids)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            v = agent.teacher.forward_upper(_to_device_dict(u_obs, device))["value"].cpu().numpy()
        for k, idx in enumerate(u_pos):
            vals[idx] = float(v[k])

    if c_pos:
        sids = np.array([int(slot_ids[i]) for i in c_pos], dtype=np.int32)
        pref_t = _to_device_dict(env.encode_static_prefixes(sids), device)
        cb_t = _to_device_dict(env.encode_combat_batch(sids), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pref = agent.teacher.encode_prefix(pref_t)
            v = agent.teacher.forward_combat_prior(pref, cb_t)["value"].cpu().numpy()
        for k, idx in enumerate(c_pos):
            vals[idx] = float(v[k])

    if e_pos:
        sids = np.array([int(slot_ids[i]) for i in e_pos], dtype=np.int32)
        pref_t = _to_device_dict(env.encode_static_prefixes(sids), device)
        ex_t = _to_device_dict(env.encode_exit_batch(sids), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pref = agent.teacher.encode_prefix(pref_t)
            v = agent.teacher.forward_exit(pref, ex_t)
            v_np = v.cpu().numpy()
        for k, idx in enumerate(e_pos):
            vals[idx] = float(v_np[k])

    return vals


@torch.no_grad()
def score_upper_lookahead_batch(
    src_env: C.VecStsEnv,
    scratch_env: C.VecStsEnv,
    cs_env: C.VecStsEnv | None,
    agent: AgentV2,
    src_slots: list[int],
    legal_lists: list[list[int]],
    nonces: list[int],
    device: torch.device,
    use_bf16: bool,
    *,
    resolve_card_select: bool = True,
    max_cs_cards: int = 24,
) -> list[np.ndarray]:
    """Compute leak-free redeterminized 1-step Bellman lookahead `Q_1step(s, a) = r + V(s')`
    for a batch of upper roots in parallel via C++ `expand_upper_lookahead`.

    When an expanded child enters `CARD_SELECT` (e.g. Campfire Smith, Shop Remove, or Event
    card upgrade/remove) and `resolve_card_select=True`, expands its legal card picks (up to
    `max_cs_cards`) into `cs_env` with `nonce=0` (preserving the already-redeterminized
    worldline) and scores the parent with `r1 + max_c [r2_c + (1 - d2_c) * V(s''_c)]`.
    Automatically chunks if total candidates exceed `scratch_env.num_envs`.
    """
    R = len(src_slots)
    if R == 0:
        return []
    cap = int(scratch_env.num_envs)
    out_qs: list[np.ndarray] = [np.zeros(len(la), dtype=np.float32) for la in legal_lists]

    r_start = 0
    while r_start < R:
        # Greedily pack roots into one scratch chunk <= cap
        r_end = r_start
        total_m = 0
        while r_end < R:
            k_r = len(legal_lists[r_end])
            if total_m > 0 and total_m + k_r > cap:
                break
            if k_r > cap:
                raise ValueError(f"root has {k_r} legal actions > scratch_env capacity {cap}")
            total_m += k_r
            r_end += 1

        flat_src = np.empty(total_m, dtype=np.int32)
        flat_aid = np.empty(total_m, dtype=np.int32)
        flat_nonce = np.empty(total_m, dtype=np.uint64)
        flat_dst = np.arange(total_m, dtype=np.int32)
        offsets: list[tuple[int, int, int]] = []
        pos = 0
        for r in range(r_start, r_end):
            la = legal_lists[r]
            k_r = len(la)
            flat_src[pos : pos + k_r] = int(src_slots[r])
            flat_aid[pos : pos + k_r] = la
            flat_nonce[pos : pos + k_r] = np.uint64(nonces[r])
            offsets.append((r, pos, k_r))
            pos += k_r

        rews, dones, truncs, phases, screens = src_env.expand_upper_lookahead(
            scratch_env, flat_src, flat_aid, flat_nonce, flat_dst,
        )
        done_mask = (dones != 0) | (truncs != 0)

        # Optional 2-step value lookahead for CARD_SELECT children (Smith / Shop Remove / Events)
        cs_resolved = np.zeros(total_m, dtype=bool)
        cs_best_val = np.zeros(total_m, dtype=np.float32)
        if resolve_card_select and cs_env is not None:
            cs_parents = [
                j for j in range(total_m)
                if (not done_mask[j]) and int(phases[j]) == C.PHASE_UPPER and int(screens[j]) == SCREEN_CARD_SELECT
            ]
            if cs_parents:
                cs_p_arr = np.array(cs_parents, dtype=np.int32)
                cs_obs = scratch_env.encode_upper_batch(cs_p_arr)
                need_rank = any(int(cs_obs["n_legal"][idx]) > max_cs_cards for idx in range(len(cs_parents)))
                cs_logits = None
                if need_rank:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        cs_logits = agent.teacher.forward_upper(_to_device_dict(cs_obs, device))["logits"].float().cpu().numpy()

                cs_cand_lists: list[list[int]] = []
                for idx in range(len(cs_parents)):
                    nl_c = int(cs_obs["n_legal"][idx])
                    la_c = cs_obs["legal_action_id"][idx, :nl_c]
                    if nl_c <= max_cs_cards:
                        cs_cand_lists.append(la_c.tolist())
                    else:
                        assert cs_logits is not None
                        top_idx = np.argpartition(cs_logits[idx, :nl_c], -max_cs_cards)[-max_cs_cards:]
                        cs_cand_lists.append(la_c[top_idx].tolist())

                cs_cap = int(cs_env.num_envs)
                p_start = 0
                while p_start < len(cs_parents):
                    p_end = p_start
                    cs_m = 0
                    while p_end < len(cs_parents):
                        kc = len(cs_cand_lists[p_end])
                        if cs_m > 0 and cs_m + kc > cs_cap:
                            break
                        if kc > cs_cap:
                            cs_cand_lists[p_end] = cs_cand_lists[p_end][:cs_cap]
                            kc = cs_cap
                        cs_m += kc
                        p_end += 1

                    c_src = np.empty(cs_m, dtype=np.int32)
                    c_aid = np.empty(cs_m, dtype=np.int32)
                    c_non = np.zeros(cs_m, dtype=np.uint64)  # 0 = keep parent's redeterminized worldline!
                    c_dst = np.arange(cs_m, dtype=np.int32)
                    c_offs: list[tuple[int, int, int]] = []
                    cpos = 0
                    for pi in range(p_start, p_end):
                        cands = cs_cand_lists[pi]
                        kc = len(cands)
                        c_src[cpos : cpos + kc] = cs_parents[pi]
                        c_aid[cpos : cpos + kc] = cands
                        c_offs.append((cs_parents[pi], cpos, kc))
                        cpos += kc

                    r2, d2, tr2, ph2, _sc2 = scratch_env.expand_upper_lookahead(
                        cs_env, c_src, c_aid, c_non, c_dst,
                    )
                    d2_mask = (d2 != 0) | (tr2 != 0)
                    v2 = eval_slot_values(cs_env, agent, c_dst, ph2, d2_mask, device, use_bf16)
                    q2 = r2 + np.where(d2_mask, 0.0, v2)
                    for parent_j, c0, kc in c_offs:
                        cs_resolved[parent_j] = True
                        cs_best_val[parent_j] = float(q2[c0 : c0 + kc].max()) if kc > 0 else 0.0
                    p_start = p_end

        # Evaluate all non-done, non-CARD_SELECT children in ONE batched GPU forward pass
        rem_idx = [j for j in range(total_m) if (not done_mask[j]) and (not cs_resolved[j])]
        v1 = np.zeros(total_m, dtype=np.float32)
        if rem_idx:
            rem_vals = eval_slot_values(
                scratch_env,
                agent,
                rem_idx,
                [int(phases[j]) for j in rem_idx],
                [False] * len(rem_idx),
                device,
                use_bf16,
            )
            for k, j in enumerate(rem_idx):
                v1[j] = float(rem_vals[k])

        q_flat = rews + np.where(cs_resolved, cs_best_val, np.where(done_mask, 0.0, v1))
        for r, p0, k_r in offsets:
            out_qs[r] = q_flat[p0 : p0 + k_r].astype(np.float32, copy=True)

        r_start = r_end

    return out_qs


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
    overlap: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, float | int]]:
    """Run multi-world virtual-loss wave PUCT MCTS using Static-KV SearchNetV2.

    When `overlap=True` and `total_trees >= 16` on CUDA, splits trees into two independent
    halves `[0, T//2)` and `[T//2, T)` and double-buffers C++ backup+select on the 16-thread
    CPU pool against GPU SearchNet evaluation — 100% bit-exact with single-group execution.
    """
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

    _empty_v = np.empty(0, dtype=np.float32)
    _empty_p = np.empty((0, 1), dtype=np.float32)

    def _eval_gpu(n_mid: int, mid_slots, mid_obs, n_ex: int, ex_slots, ex_obs):
        nonlocal t_gpu
        if n_mid == 0 and n_ex == 0:
            return _empty_v, _empty_p, _empty_v
        tg0 = time.perf_counter()
        if n_mid > 0:
            s_pref = prefix_bank.view_student_indexed(mid_slots)
            has_sel = bool(mid_obs["n_select"].any())
            m_t = _to_device_dict(mid_obs, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                mid_vals_t, mid_probs_t = agent.student.infer_mid_probs(s_pref, m_t, has_sel=has_sel)
            mid_vals = mid_vals_t.cpu().numpy().astype(np.float32, copy=False)
            mid_probs = mid_probs_t.cpu().numpy().astype(np.float32, copy=False)
        else:
            mid_vals = _empty_v
            mid_probs = _empty_p

        if n_ex > 0:
            e_t = _to_device_dict(ex_obs, device)
            if use_teacher_exit:
                t_pref = prefix_bank.gather_teacher(ex_slots)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    ex_vals_t = agent.teacher.forward_exit(t_pref, e_t)
            else:
                s_ex_pref = prefix_bank.view_student_indexed(ex_slots)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    ex_vals_t = agent.student.infer_exit_value(s_ex_pref, e_t)
            ex_vals = ex_vals_t.cpu().numpy().astype(np.float32, copy=False)
        else:
            ex_vals = _empty_v
        t_gpu += time.perf_counter() - tg0
        return mid_vals, mid_probs, ex_vals

    T = int(mcts.total_trees)
    use_overlap = (
        overlap
        and T >= 16
        and max_iters >= 2
        and hasattr(mcts, "backup_and_select_leaves_range")
    )

    if use_overlap:
        mid_t = T // 2
        pool = _get_mcts_bg_pool()
        done0 = False
        done1 = False

        def _bootstrap_wave():
            nonlocal t_cpp, done0, done1
            tc0 = time.perf_counter()
            l0 = (0, None, None, 0, None, None) if done0 else mcts.select_leaves_range(env, 0, mid_t)
            t_cpp += time.perf_counter() - tc0
            if l0[0] == 0 and l0[3] == 0:
                done0 = True
            fut1 = None if done1 else pool.submit(mcts.select_leaves_range, env, mid_t, T)
            r0 = _eval_gpu(*l0)
            if fut1 is not None:
                tc0 = time.perf_counter()
                l1 = fut1.result()
                t_cpp += time.perf_counter() - tc0
                if l1[0] == 0 and l1[3] == 0:
                    done1 = True
            else:
                l1 = (0, None, None, 0, None, None)
            return l0, r0, l1

        l0, r0, l1 = _bootstrap_wave()
        for wave in range(max_iters):
            n_m = l0[0] + l1[0]
            n_e = l0[3] + l1[3]
            if n_m == 0 and n_e == 0:
                break
            total_waves += 1
            total_mid += n_m
            total_exit += n_e

            is_snap = (snap_wave is not None and (wave + 1) == snap_wave)
            is_last = (wave + 1 >= max_iters)

            if is_snap or is_last:
                fut_b0 = (
                    pool.submit(mcts.backup_leaves_range, env, 0, mid_t, r0[0], r0[1], r0[2])
                    if (l0[0] > 0 or l0[3] > 0)
                    else None
                )
                r1 = _eval_gpu(*l1)
                tc0 = time.perf_counter()
                if fut_b0 is not None:
                    fut_b0.result()
                if l1[0] > 0 or l1[3] > 0:
                    mcts.backup_leaves_range(env, mid_t, T, r1[0], r1[1], r1[2])
                if is_snap:
                    snap_feats, _, snap_n = mcts.extract_root_stats(env, max_leg)
                t_cpp += time.perf_counter() - tc0
                if is_last:
                    break
                l0, r0, l1 = _bootstrap_wave()
            else:
                b0_begin, b0_end = (0, mid_t) if (l0[0] > 0 or l0[3] > 0) else (0, 0)
                s0_begin, s0_end = (0, 0) if done0 else (0, mid_t)
                fut_0 = (
                    pool.submit(
                        mcts.backup_and_select_leaves_range,
                        env, b0_begin, b0_end, r0[0], r0[1], r0[2], s0_begin, s0_end,
                    )
                    if (b0_end > b0_begin or s0_end > s0_begin)
                    else None
                )
                r1 = _eval_gpu(*l1)
                if fut_0 is not None:
                    tc0 = time.perf_counter()
                    next_l0 = fut_0.result()
                    t_cpp += time.perf_counter() - tc0
                    if next_l0[0] == 0 and next_l0[3] == 0:
                        done0 = True
                else:
                    next_l0 = (0, None, None, 0, None, None)

                b1_begin, b1_end = (mid_t, T) if (l1[0] > 0 or l1[3] > 0) else (0, 0)
                s1_begin, s1_end = (0, 0) if done1 else (mid_t, T)
                fut_1 = (
                    pool.submit(
                        mcts.backup_and_select_leaves_range,
                        env, b1_begin, b1_end, r1[0], r1[1], r1[2], s1_begin, s1_end,
                    )
                    if (b1_end > b1_begin or s1_end > s1_begin)
                    else None
                )
                r0 = _eval_gpu(*next_l0)
                if fut_1 is not None:
                    tc0 = time.perf_counter()
                    l1 = fut_1.result()
                    t_cpp += time.perf_counter() - tc0
                    if l1[0] == 0 and l1[3] == 0:
                        done1 = True
                else:
                    l1 = (0, None, None, 0, None, None)
                l0 = next_l0
    else:
        for wave in range(max_iters):
            t0 = time.perf_counter()
            n_mid, mid_slots, mid_obs, n_ex, ex_slots, ex_obs = mcts.select_leaves(env)
            t_cpp += time.perf_counter() - t0
            if n_mid == 0 and n_ex == 0:
                break
            total_waves += 1
            total_mid += n_mid
            total_exit += n_ex

            mid_vals, mid_probs, ex_vals = _eval_gpu(n_mid, mid_slots, mid_obs, n_ex, ex_slots, ex_obs)

            t0 = time.perf_counter()
            mcts.backup_leaves(env, mid_vals, mid_probs, ex_vals)
            if snap_wave is not None and (wave + 1) == snap_wave:
                snap_feats, _, snap_n = mcts.extract_root_stats(env, max_leg)
            t_cpp += time.perf_counter() - t0

    t0 = time.perf_counter()
    feats, q_arr, n_arr = mcts.extract_root_stats(env, max_leg)
    t_cpp += time.perf_counter() - t0
    counts: dict[str, float | int] = {
        "mcts_trees": T,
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
    *,
    scratch_env: C.VecStsEnv | None = None,
    cs_env: C.VecStsEnv | None = None,
    mcts_overlap: bool = False,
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
    # The per-rank NumPy stream is checkpointed. Use it to reproduce action draws on resume.
    action_rng = torch.Generator(device=device).manual_seed(int(rng.integers(0, 2**63 - 1)))
    search_active = (round_idx >= scfg.search_start_round)
    adaptive_active = search_active and (round_idx >= scfg.adaptive_start_round)
    upper_la_active = (
        search_active
        and scfg.upper_lookahead_prob > 0.0
        and scratch_env is not None
    )

    phases_buf = np.empty((H, N), dtype=np.int8)
    upper_multi_buf = np.zeros((H, N), dtype=np.int8)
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
    t_upper_la = 0.0
    t_env = 0.0
    t_nn = 0.0
    tot_roots = 0
    tot_searched_roots = 0
    tot_mcts_waves = 0
    tot_mid_evals = 0
    tot_exit_evals = 0
    tier_counts = [0, 0, 0]
    voi_samples = 0
    ula_samples = 0
    ula_agree_sum = 0.0
    ula_regret_sum = 0.0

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
            u_map_max = _map_max_len_np(u_obs_np)
            u_t = _to_device_dict(u_obs_np, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                u_out = agent.teacher.forward_upper(u_t, map_max_len=u_map_max)
            logits = u_out["logits"]
            logp_all = F.log_softmax(logits, dim=-1)
            probs = logp_all.exp() * u_out["legal_mask"].float()
            # Sample from policy (100% on-policy!)
            choice = torch.multinomial(probs, 1, generator=action_rng).squeeze(-1)
            lp = logp_all.gather(1, choice.unsqueeze(-1)).squeeze(-1)

            choice_np = choice.cpu().numpy()
            lp_np = lp.cpu().numpy()
            val_np = u_out["value"].cpu().numpy()
            t_nn += time.perf_counter() - t0

            n_leg_u = u_obs_np["n_legal"]
            rows_u = np.arange(len(upper_ids))
            actions[upper_ids] = u_obs_np["legal_action_id"][rows_u, choice_np]
            chosen_buf[t, upper_ids] = choice_np
            logps_buf[t, upper_ids] = lp_np
            values_buf[t, upper_ids] = val_np
            upper_multi_buf[t, upper_ids] = (n_leg_u >= 2).astype(np.int8)

            rec_u: dict = {
                "t": t,
                "slots": upper_ids,
                "obs": u_obs_np,
                "chosen_idx": choice_np.astype(np.int16),
                "old_logp": lp_np.astype(np.float32),
                "old_value": val_np.astype(np.float32),
            }

            # Universal leak-free 1-step Upper Lookahead Distillation (location-agnostic across ALL K>=2 screens!)
            if upper_la_active:
                B_u = len(upper_ids)
                max_leg_u = u_obs_np["legal_action_id"].shape[1]
                la_sel = [
                    k for k in range(B_u)
                    if 2 <= int(n_leg_u[k]) <= 24 and rng.random() < scfg.upper_lookahead_prob
                ]
                if la_sel:
                    t_la0 = time.perf_counter()
                    probs_np = probs.float().cpu().numpy()
                    src_list = [int(upper_ids[k]) for k in la_sel]
                    leg_lists = [u_obs_np["legal_action_id"][k, : int(n_leg_u[k])].tolist() for k in la_sel]
                    nonces = [int(rng.integers(1, 2**62)) for _ in la_sel]
                    assert scratch_env is not None
                    q_list = score_upper_lookahead_batch(
                        env, scratch_env, cs_env, agent,
                        src_list, leg_lists, nonces, device, use_bf16,
                        resolve_card_select=scfg.upper_lookahead_resolve_cs,
                    )
                    la_tgt = np.zeros((B_u, max_leg_u), dtype=np.float16)
                    has_la = np.zeros(B_u, dtype=bool)
                    la_mode = str(scfg.upper_lookahead_mode)
                    tau = max(1e-6, float(scfg.upper_lookahead_tau))
                    clip_c = max(0.0, float(scfg.upper_lookahead_clip))
                    for k, q1 in zip(la_sel, q_list):
                        nl = int(n_leg_u[k])
                        p_cur = probs_np[k, :nl]
                        p_cur = np.clip(p_cur, 1e-8, 1.0)
                        p_cur = p_cur / p_cur.sum()
                        if la_mode == "boltzmann":
                            # Confidence-gated scale-aware Boltzmann blend: zero pull on tied noise,
                            # unsticks collapsed 99%/1% optima universally across all K>=2 screens.
                            spread = float(q1.max() - q1.min())
                            gate = min(1.0, spread / tau)
                            tau_s = max(tau, 0.25 * spread)
                            z = np.clip((q1 - float(q1.max())) / tau_s, -30.0, 0.0)
                            p_boltz = np.exp(z)
                            p_boltz = p_boltz / max(1e-12, float(p_boltz.sum()))
                            alpha = 0.5 * gate
                            tgt_p = (1.0 - alpha) * p_cur + alpha * p_boltz
                            tgt_p = tgt_p / max(1e-12, float(tgt_p.sum()))
                        else:
                            q_bar = float((p_cur * q1).sum())
                            adv_1s = q1 - q_bar
                            log_shift = np.clip(adv_1s / tau, -clip_c, clip_c)
                            log_tgt = np.log(p_cur) + log_shift
                            log_tgt -= float(log_tgt.max())
                            tgt_p = np.exp(log_tgt)
                            tgt_p = tgt_p / max(1e-12, float(tgt_p.sum()))
                        la_tgt[k, :nl] = tgt_p.astype(np.float16)
                        has_la[k] = True

                        pi_arg = int(np.argmax(p_cur))
                        q_arg = int(np.argmax(q1))
                        ula_samples += 1
                        if pi_arg == q_arg:
                            ula_agree_sum += 1.0
                        ula_regret_sum += float(q1[q_arg] - q1[pi_arg])
                    rec_u["lookahead_target"] = la_tgt
                    rec_u["has_lookahead"] = has_la
                    t_upper_la += time.perf_counter() - t_la0

            upper_records.append(rec_u)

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
                ex_val = agent.teacher.forward_exit(t_pref, ex_t)
            ex_val_np = ex_val.cpu().numpy()
            t_nn += time.perf_counter() - t0

            actions[exit_ids] = 0
            values_buf[t, exit_ids] = ex_val_np
            logps_buf[t, exit_ids] = 0.0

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
                        torch.from_numpy(is_boss_np).to(device),
                        torch.from_numpy(is_elite_np).to(device),
                    )
                    b_probs = F.softmax(b_logits.float(), dim=-1)
                    tiers = cfg.model.budget_tiers
                    if scfg.deterministic_rollout_budget:
                        p_search = (1.0 - b_probs[:, 0]).cpu().numpy()
                        p_t2 = b_probs[:, -1].cpu().numpy() if len(tiers) >= 3 else p_search
                        b_choice = np.where(
                            (len(tiers) >= 3) & (p_t2 >= scfg.adaptive_t2),
                            len(tiers) - 1,
                            np.where(p_search >= scfg.adaptive_t1, min(1, len(tiers) - 1), 0),
                        )
                    else:
                        b_choice = torch.multinomial(b_probs, 1, generator=action_rng).squeeze(-1).cpu().numpy()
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
                            # Collect free VoI supervision on a fraction of deep roots even pre-adaptive!
                            if rng.random() < scfg.adaptive_probe_prob:
                                is_probe[k] = True
                                if scfg.true_tier_voi_probe:
                                    # Align curriculum probe roots to exact Tier-2 (8x16) semantics from day 1
                                    worlds[k], sims[k] = cfg.model.budget_tiers[-1]
                                else:
                                    if is_boss_np[k]:
                                        worlds[k], sims[k] = scfg.boss_worlds, scfg.boss_sims
                                    elif is_elite_np[k]:
                                        worlds[k], sims[k] = scfg.elite_worlds, scfg.elite_sims
                                    else:
                                        worlds[k], sims[k] = scfg.normal_worlds, scfg.normal_sims
                            else:
                                if is_boss_np[k]:
                                    worlds[k], sims[k] = scfg.boss_worlds, scfg.boss_sims
                                elif is_elite_np[k]:
                                    worlds[k], sims[k] = scfg.elite_worlds, scfg.elite_sims
                                else:
                                    worlds[k], sims[k] = scfg.normal_worlds, scfg.normal_sims
                            tier_counts[2] += 1

                active_search_idx = np.where((worlds > 0) & (sims > 0))[0]
                if len(active_search_idx) > 0:
                    tot_searched_roots += len(active_search_idx)
                    t0 = time.perf_counter()
                    if is_probe.any() and not scfg.true_tier_voi_probe:
                        # Legacy snapshot near Tier-1 total sim budget (~32 sims)
                        max_pw = max(1, int(worlds[is_probe].max()))
                        snap_sims = max(1, (scfg.quick_worlds * scfg.quick_sims + max_pw - 1) // max_pw)
                    else:
                        snap_sims = None
                    feats_np, q_np, n_np, snap_feats_np, snap_n_np, m_counts = run_batched_mcts(
                        env, mcts, agent, prefix_bank,
                        combat_ids, prior_out, worlds, sims,
                        seed_nonce=int(rng.integers(1, 2**62)),
                        cfg=cfg, device=device, snapshot_sims=snap_sims,
                        overlap=mcts_overlap,
                    )
                    if is_probe.any() and scfg.true_tier_voi_probe:
                        # Run true Tier-1 tree (e.g. 4x8) on the ~15% probe subset for exact VoI labels!
                        t1_w, t1_m = cfg.model.budget_tiers[min(1, len(cfg.model.budget_tiers) - 1)]
                        probe_w = np.where(is_probe, t1_w, 0).astype(np.int32)
                        probe_m = np.where(is_probe, t1_m, 0).astype(np.int32)
                        snap_feats_np, _, snap_n_np, _, _, pm_counts = run_batched_mcts(
                            env, mcts, agent, prefix_bank,
                            combat_ids, prior_out, probe_w, probe_m,
                            seed_nonce=int(rng.integers(1, 2**62)),
                            cfg=cfg, device=device, snapshot_sims=None,
                            overlap=mcts_overlap,
                        )
                        tot_mcts_waves += int(pm_counts["mcts_waves"])
                        tot_mid_evals += int(pm_counts["mcts_mid_evals"])
                        tot_exit_evals += int(pm_counts["mcts_exit_evals"])
                        t_mcts_cpp += float(pm_counts["mcts_cpp_sec"])
                        t_mcts_gpu += float(pm_counts["mcts_gpu_sec"])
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
                            l_both = agent.teacher.forward_combat_fusion(
                                torch.cat([ah_p, ah_p], dim=0),
                                torch.cat([pl_p, pl_p], dim=0),
                                torch.cat([rs_p, rs_p], dim=0),
                                torch.cat([sf_quick, sf_deep], dim=0),
                                torch.cat([lm_p, lm_p], dim=0),
                            )
                        n_pr = len(probe_idx)
                        l_quick, l_deep = l_both[:n_pr], l_both[n_pr:]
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
            choice = torch.multinomial(probs, 1, generator=action_rng).squeeze(-1)
            lp = logp_all.gather(1, choice.unsqueeze(-1)).squeeze(-1)

            choice_np = choice.cpu().numpy()
            lp_np = lp.cpu().numpy()
            val_np = prior_out["value"].cpu().numpy()
            beh_probs_np = probs.cpu().numpy().astype(np.float16)
            t_nn += time.perf_counter() - t0

            rows_c = np.arange(B_c)
            actions[combat_ids] = cb_obs_np["legal_action_id"][rows_c, choice_np]
            chosen_buf[t, combat_ids] = choice_np
            logps_buf[t, combat_ids] = lp_np
            values_buf[t, combat_ids] = val_np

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
        u_obs_tail = env.encode_upper_batch(u_ids)
        u_t = _to_device_dict(u_obs_tail, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            tail_values[u_ids] = agent.teacher.forward_upper(u_t, map_max_len=_map_max_len_np(u_obs_tail))["value"].cpu().numpy()
    e_ids = np.where(phases == C.PHASE_EXIT_ANCHOR)[0].astype(np.int32)
    if len(e_ids) > 0:
        prefix_bank.sync_slots(env, agent, e_ids, versions, use_bf16)
        e_t = _to_device_dict(env.encode_exit_batch(e_ids), device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            ev = agent.teacher.forward_exit(prefix_bank.gather_teacher(e_ids), e_t)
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
        "upper_lookahead_sec": t_upper_la,
        "upper_lookahead_samples": ula_samples,
        "upper_lookahead_agree": ula_agree_sum / max(1, ula_samples),
        "upper_lookahead_regret": ula_regret_sum / max(1, ula_samples),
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
        upper_multi=upper_multi_buf,
    )
