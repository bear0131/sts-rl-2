"""Readable CPU search/allocation policies, including an exact mirror of GPU Fast."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .bank import RootLeafBank, RootView
from .sandbox import AllocationResult, RootQuerySession


@dataclass(frozen=True)
class RaceConfig:
    """Mirrors `sts::train::SearchRaceConfig` in `cuda/training/student_frame.h`."""

    w0_normal: int = 3
    w0_boss: int = 5
    step_normal: int = 256
    step_boss: int = 1024
    max_worlds_normal: int = 24
    max_worlds_boss: int = 80
    max_survivors_wave1: int = 0
    z_elim: float = 1.60
    elim_margin: float = 0.008
    tie_margin: float = 0.01
    # Optional targeted-fix knobs (all off by default so base Fast stays exact)
    min_w0_before_elim: int = 0        # if > 0, never eliminate when W < min_w0_before_elim
    variance_floor: float = 0.0        # lower bound on varDiff in paired SE (guards small-W variance collapse)
    prior_rescue_prob: float = 0.0     # keep any action whose no-search prior prob >= threshold past Wave 0
    prior_rescue_topk: int = 0         # keep top-K prior actions past Wave 0
    extra_wave0_on_low_hp: int = 0     # add extra wave-0 worlds when player_hp / max_hp <= low_hp_frac
    low_hp_frac: float = 0.45
    tie_guard_spread: float = 0.0      # if > 0, block Wave-0 stop_tie when best_spread > threshold
    cap_release_se: float = 0.0        # if > 0, release max_worlds once when max survivor paired SE >= threshold
    ext_max_worlds_normal: int = 0     # extended world cap for non-boss when cap_release_se triggers
    ext_max_worlds_boss: int = 0       # extended world cap for boss when cap_release_se triggers
    backfill_mode: str = "paired_diff"  # "paired_diff" (production) | "raw_mean"


FAST_CONFIG = RaceConfig(
    w0_normal=3,
    w0_boss=5,
    step_normal=256,
    step_boss=1024,
    max_worlds_normal=24,
    max_worlds_boss=80,
    max_survivors_wave1=0,
    z_elim=1.60,
    elim_margin=0.008,
    tie_margin=0.01,
)

# Locked targeted fix derived strictly on dev split:
# 1) Block Wave-0 tie_margin early stop when outcome spread is high (> 0.05).
# 2) After Wave 1 reaches max_worlds with >= 2 survivors and paired SE >= 0.020,
#    release max_worlds once to (48 normal / 160 boss) within the existing budget.
FAST_VARGUARD_CONFIG = RaceConfig(
    w0_normal=3,
    w0_boss=5,
    step_normal=256,
    step_boss=1024,
    max_worlds_normal=24,
    max_worlds_boss=80,
    max_survivors_wave1=0,
    z_elim=1.60,
    elim_margin=0.008,
    tie_margin=0.01,
    tie_guard_spread=0.05,
    cap_release_se=0.020,
    ext_max_worlds_normal=48,
    ext_max_worlds_boss=160,
)

BALANCED_CONFIG = RaceConfig(
    w0_normal=4,
    w0_boss=6,
    step_normal=256,
    step_boss=1024,
    max_worlds_normal=32,
    max_worlds_boss=96,
    max_survivors_wave1=0,
    z_elim=1.65,
    elim_margin=0.008,
    tie_margin=0.008,
)

HQ_CONFIG = RaceConfig(
    w0_normal=6,
    w0_boss=10,
    step_normal=256,
    step_boss=1024,
    max_worlds_normal=48,
    max_worlds_boss=160,
    max_survivors_wave1=0,
    z_elim=2.0,
    elim_margin=0.005,
    tie_margin=0.005,
)


def _gpu_t_mult(w: int) -> np.float32:
    if w <= 4:
        return np.float32(1.6)
    if w <= 6:
        return np.float32(1.25)
    if w <= 10:
        return np.float32(1.12)
    return np.float32(1.0)


class CpuRacePolicy:
    """Readable CPU implementation mirroring `rollout_open_search_roots` + `rollout_reduce_ready`.

    Uses `np.float32` arithmetic in reduction/elimination to match the GPU kernel closely,
    and records full wave-by-wave elimination traces for post-mortem diagnosis.
    """

    def __init__(self, cfg: RaceConfig = FAST_CONFIG, name: str = "cpu_fast"):
        self.cfg = cfg
        self.name = name

    def run(self, session: RootQuerySession) -> AllocationResult:
        cfg = self.cfg
        n = session.n_actions
        budget = session.budget
        is_boss = session.is_boss

        target_w0 = cfg.w0_boss if is_boss else cfg.w0_normal
        if cfg.extra_wave0_on_low_hp > 0:
            hp = float(session.meta.get("player_hp", 80))
            mhp = max(1.0, float(session.meta.get("player_max_hp", 80)))
            if hp / mhp <= cfg.low_hp_frac:
                target_w0 += cfg.extra_wave0_on_low_hp
        max_w = cfg.max_worlds_boss if is_boss else cfg.max_worlds_normal
        ext_max_w = (cfg.ext_max_worlds_boss if is_boss else cfg.ext_max_worlds_normal) or max_w
        step_w = cfg.step_boss if is_boss else cfg.step_normal
        w0 = min(target_w0, min(max_w, budget // n))
        # Clamp to available search worlds in the session
        max_w = min(max_w, session.w_search)
        ext_max_w = min(max(ext_max_w, max_w), session.w_search)
        w0 = min(w0, session.w_search)
        cap_extended = False

        prior_probs = np.exp(session.no_search_logp.astype(np.float64))
        prior_probs /= prior_probs.sum()
        prior_top = set()
        if cfg.prior_rescue_topk > 0:
            order = np.argsort(-prior_probs)[: cfg.prior_rescue_topk]
            prior_top = {int(i) for i in order}

        action_sum = np.zeros(n, dtype=np.float32)
        action_cnt = np.zeros(n, dtype=np.int32)
        leaves: list[tuple[int, int, np.float32]] = []

        if w0 <= 0:
            # Mirrors `rollout_open_search_roots` fallback when budget < n
            total = min(budget, n * session.w_search)
            for j in range(total):
                a = j % n
                w = j // n
                v = np.float32(session.query(a, w))
                leaves.append((a, w, v))
                action_sum[a] = np.float32(action_sum[a] + v)
                action_cnt[a] += 1
            wave_worlds = 0
            survivors = list(range(n))
            wave_index = 0
            waves_trace: list[dict[str, Any]] = []
            stop_reason = "fallback_w0_zero"
        else:
            survivors = list(range(n))
            wave_worlds = w0
            wave_index = 0
            waves_trace = []
            for w in range(w0):
                for a in survivors:
                    v = np.float32(session.query(a, w))
                    leaves.append((a, w, v))
                    action_sum[a] = np.float32(action_sum[a] + v)
                    action_cnt[a] += 1
            stop_reason = "running"

            while True:
                used = len(leaves)
                # Pick best among current survivors (strict '>' matches GPU loop)
                best = survivors[0]
                best_m = np.float32(action_sum[best] / np.float32(action_cnt[best])) if action_cnt[best] > 0 else np.float32(-1e30)
                for a in survivors[1:]:
                    if action_cnt[a] <= 0:
                        continue
                    m = np.float32(action_sum[a] / np.float32(action_cnt[a]))
                    if m > best_m:
                        best_m = m
                        best = a

                best_vals = np.zeros(min(wave_worlds, 1024), dtype=np.float32)
                for a, w, v in leaves:
                    if a == best and w < wave_worlds and w < 1024:
                        best_vals[w] = v

                diff_sum = np.zeros(n, dtype=np.float32)
                diff_sq_sum = np.zeros(n, dtype=np.float32)
                for a, w, v in leaves:
                    if w < wave_worlds and w < 1024:
                        d = np.float32(best_vals[w] - v)
                        diff_sum[a] = np.float32(diff_sum[a] + d)
                        diff_sq_sum[a] = np.float32(diff_sq_sum[a] + np.float32(d * d))

                W = wave_worlds
                best_mean = np.float32(action_sum[best] / np.float32(action_cnt[best])) if action_cnt[best] > 0 else np.float32(0.0)
                all_zero = bool(best_mean <= np.float32(1e-4))
                best_spread = np.float32(0.0)
                for w in range(min(W, 1024)):
                    best_spread = np.float32(max(float(best_spread), abs(float(best_vals[w] - best_mean))))

                t_mult = _gpu_t_mult(W)
                z_elim = np.float32(cfg.z_elim)
                elim_margin = np.float32(cfg.elim_margin)
                tie_margin = np.float32(cfg.tie_margin)
                var_floor = np.float32(cfg.variance_floor)

                next_surv = [best]
                max_pair_var = np.float32(0.0)
                max_upper_gap = np.float32(0.0)
                max_surv_se = np.float32(0.0)
                eliminated_details: list[dict[str, Any]] = []

                for a in survivors:
                    if a == best:
                        continue
                    if W >= 2 and action_cnt[a] == W:
                        mean_diff = np.float32(diff_sum[a] / np.float32(W))
                        raw_var = np.float32(
                            (diff_sq_sum[a] - np.float32(W) * mean_diff * mean_diff) / np.float32(W - 1)
                        )
                        var_diff = np.float32(max(0.0, float(raw_var)))
                        eff_var = np.float32(max(float(var_diff), float(var_floor)))
                        se = np.float32(np.sqrt(float(eff_var) / float(W)))

                        det_loss = (not all_zero) and (var_diff <= np.float32(1e-10)) and (mean_diff > elim_margin)
                        thresh = np.float32(max(float(elim_margin), float(z_elim * t_mult * se)))
                        stat_loss = bool(mean_diff > thresh)

                        # Optional targeted-fix guards
                        rescued = False
                        if (det_loss or stat_loss) and wave_index == 0:
                            if cfg.min_w0_before_elim > 0 and W < cfg.min_w0_before_elim:
                                rescued = True
                            elif cfg.prior_rescue_prob > 0.0 and float(prior_probs[a]) >= cfg.prior_rescue_prob:
                                rescued = True
                            elif a in prior_top:
                                rescued = True

                        if (det_loss or stat_loss) and not rescued:
                            eliminated_details.append(
                                {
                                    "action": a,
                                    "wave": wave_index,
                                    "W": W,
                                    "best": best,
                                    "mean_diff": float(mean_diff),
                                    "var_diff": float(var_diff),
                                    "se": float(se),
                                    "det_loss": bool(det_loss),
                                    "stat_loss": bool(stat_loss),
                                }
                            )
                            continue
                        max_pair_var = np.float32(max(float(max_pair_var), float(var_diff)))
                        max_upper_gap = np.float32(max(float(max_upper_gap), float(mean_diff + z_elim * t_mult * se)))
                        max_surv_se = np.float32(max(float(max_surv_se), float(se)))
                    next_surv.append(a)

                if wave_index == 0 and cfg.max_survivors_wave1 > 0 and len(next_surv) > cfg.max_survivors_wave1:
                    keep = cfg.max_survivors_wave1
                    # Mirror GPU selection sort on next_surv[1:]
                    for i in range(1, keep):
                        top = i
                        top_m = float(action_sum[next_surv[i]]) / max(1, int(action_cnt[next_surv[i]]))
                        for j in range(i + 1, len(next_surv)):
                            m = float(action_sum[next_surv[j]]) / max(1, int(action_cnt[next_surv[j]]))
                            if m > top_m:
                                top_m = m
                                top = j
                        if top != i:
                            next_surv[i], next_surv[top] = next_surv[top], next_surv[i]
                    for dropped in next_surv[keep:]:
                        eliminated_details.append({"action": dropped, "wave": wave_index, "W": W, "halved": True})
                    next_surv = next_surv[:keep]

                new_s = len(next_surv)
                stop_single = new_s <= 1
                stop_zero_var = (not all_zero) and W >= 2 and (max_pair_var <= np.float32(1e-10)) and (best_spread <= np.float32(1e-5))
                tie_blocked = (
                    cfg.tie_guard_spread > 0.0
                    and wave_index == 0
                    and float(best_spread) > cfg.tie_guard_spread
                )
                stop_tie = (not all_zero) and (not tie_blocked) and W >= 2 and (max_upper_gap <= tie_margin)
                stop = (W <= 0) or stop_single or stop_zero_var or stop_tie
                cur_max_w = max_w
                if (
                    (not stop)
                    and cfg.cap_release_se > 0.0
                    and (not cap_extended)
                    and W >= max_w
                    and ext_max_w > max_w
                    and float(max_surv_se) >= cfg.cap_release_se
                ):
                    cur_max_w = ext_max_w
                    cap_extended = True
                add_w = 0 if stop else min(step_w, min(max(0, cur_max_w - W), (budget - used) // new_s))

                waves_trace.append(
                    {
                        "wave": wave_index,
                        "W": W,
                        "used_leaves": used,
                        "best": best,
                        "best_mean": float(best_mean),
                        "best_spread": float(best_spread),
                        "max_upper_gap": float(max_upper_gap),
                        "max_surv_se": float(max_surv_se),
                        "all_zero": all_zero,
                        "survivors_in": list(survivors),
                        "survivors_out": list(next_surv),
                        "eliminated": eliminated_details,
                        "add_w": add_w,
                    }
                )

                if add_w > 0:
                    for dw in range(add_w):
                        w = W + dw
                        for a in next_surv:
                            v = np.float32(session.query(a, w))
                            leaves.append((a, w, v))
                            action_sum[a] = np.float32(action_sum[a] + v)
                            action_cnt[a] += 1
                    wave_worlds = W + add_w
                    wave_index += 1
                    survivors = next_surv
                    continue

                if stop_single:
                    stop_reason = "single_survivor"
                elif stop_zero_var:
                    stop_reason = "zero_var"
                elif stop_tie:
                    stop_reason = "tie_margin"
                elif W >= cur_max_w:
                    stop_reason = "max_worlds"
                else:
                    stop_reason = "budget"
                break

        # Final reduction (matches lines 616-631 of successor_branches.cuh)
        if wave_worlds <= 0:
            means = np.zeros(n, dtype=np.float32)
            for a in range(n):
                if action_cnt[a] > 0:
                    means[a] = np.float32(action_sum[a] / np.float32(action_cnt[a]))
        else:
            best_mean = np.float32(action_sum[best] / np.float32(action_cnt[best])) if action_cnt[best] > 0 else np.float32(0.0)
            means = np.zeros(n, dtype=np.float32)
            for a in range(n):
                cnt = int(action_cnt[a])
                if cnt > 0:
                    if cnt == wave_worlds or cfg.backfill_mode == "raw_mean":
                        means[a] = np.float32(action_sum[a] / np.float32(cnt))
                    else:
                        gap = np.float32(diff_sum[a] / np.float32(cnt))
                        means[a] = np.float32(best_mean - np.float32(max(0.0, float(gap))))

        return AllocationResult(
            means=means,
            visits=action_cnt,
            leaves_used=session.leaves_used,
            transitions_used=session.transitions_used,
            draws_used=session.draws_used,
            trace={
                "used_leaves": len(leaves),
                "wave_worlds": wave_worlds,
                "wave_index": wave_index,
                "survivors": list(survivors),
                "stop_reason": stop_reason,
                "cap_extended": cap_extended,
                "waves": waves_trace,
            },
        )


class PairedPrecisionPolicy:
    """Stop after a common pilot only when all estimated action contrasts are precise."""

    name = "paired-precision"
    pilot_worlds = 18
    max_contrast_se = 0.005

    def run(self, session: RootQuerySession) -> AllocationResult:
        n = session.n_actions
        budget = min(session.budget, n * session.w_search)
        pilot = min(budget, n * self.pilot_worlds)
        observed = np.array([session.query(j % n, j // n) for j in range(pilot)], dtype=np.float32)
        sums = np.bincount(np.arange(pilot) % n, weights=observed, minlength=n)
        used = pilot
        if pilot < budget:
            matrix = observed.reshape(self.pilot_worlds, n)
            contrasts = matrix - matrix.mean(axis=1, keepdims=True)
            se = contrasts.std(axis=0, ddof=1) / np.sqrt(self.pilot_worlds)
            if not np.any(np.abs(matrix) > 1e-4) or np.any(se > self.max_contrast_se):
                for j in range(pilot, budget):
                    sums[j % n] += session.query(j % n, j // n)
                used = budget
        visits = ((used + n - 1 - np.arange(n)) // n).astype(np.int32)
        means = (sums / np.maximum(visits, 1)).astype(np.float32)
        return AllocationResult(means, visits, session.leaves_used, session.transitions_used, session.draws_used)


class UniformBudgetPolicy:
    """Exact uniform round-robin policy (matches GPU Normal when budget=None)."""

    def __init__(self, fixed_leaves: int | None = None, name: str | None = None):
        self.fixed_leaves = fixed_leaves
        self.name = name or (f"uniform_{fixed_leaves}" if fixed_leaves is not None else "cpu_normal")

    def run(self, session: RootQuerySession) -> AllocationResult:
        n = session.n_actions
        target = session.budget if self.fixed_leaves is None else self.fixed_leaves
        total = min(target, n * session.w_search)
        sums = np.zeros(n, dtype=np.float64)
        visits = np.zeros(n, dtype=np.int32)
        for j in range(total):
            a = j % n
            w = j // n
            sums[a] += float(session.query(a, w))
            visits[a] += 1
        means = np.zeros(n, dtype=np.float32)
        seen = visits > 0
        means[seen] = (sums[seen] / visits[seen]).astype(np.float32)
        return AllocationResult(
            means=means,
            visits=visits,
            leaves_used=session.leaves_used,
            transitions_used=session.transitions_used,
            draws_used=session.draws_used,
            trace={"target_leaves": target, "used_leaves": total},
        )


def verify_cpu_fast_vs_gpu(
    bank: RootLeafBank,
    indices: list[int] | None = None,
    *,
    mode: str = "exact_leaves",
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Compare CpuRacePolicy(FAST_CONFIG) against recorded GPU Fast outputs root-by-root.

    mode="exact_leaves": replays the GPU Fast run's own leaf values (tests algebraic parity).
    mode="search_matrix": replays the independent Pass-C full search matrix (tests cross-run parity).
    """
    idxs = list(range(len(bank))) if indices is None else list(indices)
    policy = CpuRacePolicy(FAST_CONFIG, name="cpu_fast")

    exact_leaves_match = 0
    exact_visits_match = 0
    exact_survivors_match = 0
    mean_diffs: list[float] = []
    mismatches: list[dict[str, Any]] = []

    for idx in idxs:
        r = bank.root(idx)
        if mode == "exact_leaves":
            session = RootQuerySession.from_sparse_leaves(r, r.gpu_fast_leaf_specs, r.gpu_fast_leaf_values)
        elif mode == "search_matrix":
            session = RootQuerySession.from_root(r)
        else:
            raise ValueError(f"unknown parity mode: {mode}")

        res = policy.run(session)
        leaves_ok = res.leaves_used == r.gpu_fast_used_leaves
        visits_ok = bool(np.array_equal(res.visits, r.gpu_fast_visits))
        surv_ok = list(res.trace["survivors"]) == [int(x) for x in r.gpu_fast_survivors]
        diff = float(np.max(np.abs(res.means - r.gpu_fast_means)))
        mean_diffs.append(diff)
        exact_leaves_match += int(leaves_ok)
        exact_visits_match += int(visits_ok)
        exact_survivors_match += int(surv_ok)
        if not (leaves_ok and visits_ok and surv_ok and diff <= atol):
            mismatches.append(
                {
                    "root_id": idx,
                    "leaves_cpu": res.leaves_used,
                    "leaves_gpu": r.gpu_fast_used_leaves,
                    "visits_ok": visits_ok,
                    "survivors_cpu": res.trace["survivors"],
                    "survivors_gpu": [int(x) for x in r.gpu_fast_survivors],
                    "max_abs_mean_diff": diff,
                }
            )

    total = len(idxs)
    return {
        "mode": mode,
        "roots": total,
        "exact_leaves_match": exact_leaves_match,
        "exact_visits_match": exact_visits_match,
        "exact_survivors_match": exact_survivors_match,
        "max_abs_mean_diff": max(mean_diffs, default=0.0),
        "p99_abs_mean_diff": float(np.percentile(mean_diffs, 99)) if mean_diffs else 0.0,
        "mismatch_count": len(mismatches),
        "sample_mismatches": mismatches[:10],
    }
