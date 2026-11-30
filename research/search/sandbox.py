"""L0 query-and-pay sandbox and independent evaluation scorer.

Design invariants:
1. The researcher can inspect the entire RootLeafBank, but any tested allocator
   interacts strictly through `RootQuerySession` and only observes cells it pays for.
2. Evaluation scores decisions strictly on disjoint `eval_values` (never on queried
   `search_values`), and pairs value regret with exact frozen teacher policy shift.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from .bank import PUBLIC_BUTTONS, RootLeafBank, RootView


@dataclass
class AllocationResult:
    """Output of an L0 allocation policy on one combat root."""

    means: np.ndarray      # float32[n_actions]
    visits: np.ndarray     # int32[n_actions]
    leaves_used: int
    transitions_used: int
    draws_used: int
    trace: dict[str, Any] = field(default_factory=dict)


class RootQuerySession:
    """Strict pay-per-cell oracle over one root's search worlds (hides eval worlds)."""

    def __init__(
        self,
        *,
        root_id: int,
        n_actions: int,
        w_search: int,
        is_boss: bool,
        budget: int,
        no_search_logp: np.ndarray,
        meta: dict[str, Any],
        search_values: np.ndarray,
        search_outcomes: np.ndarray | None = None,
        search_transitions: np.ndarray | None = None,
        search_draws: np.ndarray | None = None,
        forbid_duplicate: bool = True,
    ):
        self.root_id = root_id
        self.n_actions = int(n_actions)
        self.w_search = int(w_search)
        self.is_boss = bool(is_boss)
        self.budget = int(budget)
        self.no_search_logp = np.asarray(no_search_logp, dtype=np.float32).copy()
        self.meta = meta
        self._values = np.asarray(search_values, dtype=np.float32)
        self._outcomes = None if search_outcomes is None else np.asarray(search_outcomes, dtype=np.uint8)
        self._transitions = None if search_transitions is None else np.asarray(search_transitions, dtype=np.uint16)
        self._draws = None if search_draws is None else np.asarray(search_draws, dtype=np.uint16)
        self._forbid_duplicate = forbid_duplicate
        self._queried: dict[tuple[int, int], float] = {}
        self.query_log: list[tuple[int, int, float]] = []
        self.leaves_used = 0
        self.transitions_used = 0
        self.draws_used = 0

    @classmethod
    def from_root(cls, root: RootView, *, forbid_duplicate: bool = True) -> "RootQuerySession":
        return cls(
            root_id=root.root_id,
            n_actions=root.n_actions,
            w_search=root.w_search,
            is_boss=root.is_boss,
            budget=root.budget,
            no_search_logp=root.no_search_logp,
            meta=root.meta,
            search_values=root.search_values,
            search_outcomes=root.search_outcomes,
            search_transitions=root.search_transitions,
            search_draws=root.search_draws,
            forbid_duplicate=forbid_duplicate,
        )

    @classmethod
    def from_sparse_leaves(
        cls,
        root: RootView,
        specs: np.ndarray,
        values: np.ndarray,
    ) -> "RootQuerySession":
        """Build a session backed by the exact GPU Fast run's own (action, world) leaf values."""
        n = root.n_actions
        max_w = int(np.max(specs >> 8)) + 1 if len(specs) else 1
        mat = np.full((n, max_w), np.nan, dtype=np.float32)
        for sp, val in zip(specs, values, strict=True):
            a = int(sp) & 0xFF
            w = int(sp) >> 8
            mat[a, w] = np.float32(val)
        return cls(
            root_id=root.root_id,
            n_actions=n,
            w_search=max_w,
            is_boss=root.is_boss,
            budget=root.budget,
            no_search_logp=root.no_search_logp,
            meta=root.meta,
            search_values=mat,
        )

    def query(self, action_idx: int, world_idx: int) -> float:
        a = int(action_idx)
        w = int(world_idx)
        if not (0 <= a < self.n_actions):
            raise IndexError(f"action_idx {a} out of range [0, {self.n_actions})")
        if not (0 <= w < self.w_search):
            raise IndexError(f"world_idx {w} out of range [0, {self.w_search})")
        key = (a, w)
        if key in self._queried:
            if self._forbid_duplicate:
                raise ValueError(f"duplicate query on (action={a}, world={w})")
            return self._queried[key]
        val = float(self._values[a, w])
        if not np.isfinite(val):
            raise ValueError(f"cell (action={a}, world={w}) is missing/nonfinite")
        self._queried[key] = val
        self.query_log.append((a, w, val))
        self.leaves_used += 1
        if self._transitions is not None:
            self.transitions_used += int(self._transitions[a, w])
        if self._draws is not None:
            self.draws_used += int(self._draws[a, w])
        return val

    def query_wave(self, actions: list[int] | np.ndarray, worlds: range | list[int]) -> list[tuple[int, int, float]]:
        out: list[tuple[int, int, float]] = []
        for w in worlds:
            for a in actions:
                out.append((int(a), int(w), self.query(int(a), int(w))))
        return out


class AllocationPolicy(Protocol):
    name: str

    def run(self, session: RootQuerySession) -> AllocationResult:
        ...


def run_policy_on_bank(
    bank: RootLeafBank,
    policy: AllocationPolicy,
    indices: list[int] | None = None,
) -> list[AllocationResult]:
    idxs = list(range(len(bank))) if indices is None else list(indices)
    results: list[AllocationResult] = []
    for idx in idxs:
        session = RootQuerySession.from_root(bank.root(idx))
        res = policy.run(session)
        if res.leaves_used != session.leaves_used:
            raise AssertionError("allocator reported leaves_used differing from billed queries")
        results.append(res)
    return results


def pack_teacher_search_inputs(
    bank: RootLeafBank,
    results: list[AllocationResult],
    indices: list[int] | None = None,
) -> np.ndarray:
    """Pack allocator (means, visits) into dense float32[M, 198, 2] for GPU `score-teacher`."""
    idxs = list(range(len(bank))) if indices is None else list(indices)
    if len(idxs) != len(results):
        raise ValueError("indices and results lengths differ")
    dense = np.zeros((len(idxs), PUBLIC_BUTTONS, 2), dtype=np.float32)
    for row, (idx, res) in enumerate(zip(idxs, results, strict=True)):
        r = bank.root(idx)
        for a in range(r.n_actions):
            btn = int(r.public_order[a])
            if int(res.visits[a]) > 0:
                dense[row, btn, 0] = np.float32(res.means[a])
                dense[row, btn, 1] = 1.0
    return dense


def gather_legal_logp(bank: RootLeafBank, dense_logp: np.ndarray, indices: list[int] | None = None) -> list[np.ndarray]:
    """Gather dense float32[M, 198] log-probs back into each root's `public_order`."""
    idxs = list(range(len(bank))) if indices is None else list(indices)
    out: list[np.ndarray] = []
    for row, idx in enumerate(idxs):
        r = bank.root(idx)
        out.append(dense_logp[row, r.public_order].astype(np.float32))
    return out


def _kl(logp_p: np.ndarray, logp_q: np.ndarray) -> float:
    p = np.exp(logp_p.astype(np.float64))
    p = p / p.sum()
    lp = np.log(np.maximum(p, 1e-30))
    lq = logp_q.astype(np.float64)
    # Normalize lq in case of tiny FP32 drift
    lq = lq - np.log(np.exp(lq).sum())
    return float(np.sum(p * (lp - lq)))


def evaluate_root_decision(
    root: RootView,
    means: np.ndarray,
    visits: np.ndarray,
    *,
    teacher_logp: np.ndarray | None = None,
    near_opt_eps: tuple[float, ...] = (0.005, 0.01, 0.02),
) -> dict[str, Any]:
    """Evaluate one root's search output on the disjoint `eval_values` and teacher distribution."""
    eval_mat = root.eval_values.astype(np.float64)
    q_eval = eval_mat.mean(axis=1)
    best_eval_idx = int(np.argmax(q_eval))
    best_q = float(q_eval[best_eval_idx])

    # Paired SE of every action vs best_eval_idx on the disjoint eval worlds
    diffs = eval_mat[best_eval_idx : best_eval_idx + 1, :] - eval_mat
    if eval_mat.shape[1] > 1:
        paired_se = diffs.std(axis=1, ddof=1) / np.sqrt(eval_mat.shape[1])
    else:
        paired_se = np.zeros(root.n_actions, dtype=np.float64)

    # Pure Q-value argmax over visited actions (fallback to prior if zero visits)
    seen = np.asarray(visits) > 0
    if np.any(seen):
        masked_q = np.where(seen, np.asarray(means, dtype=np.float64), -np.inf)
        q_pick = int(np.argmax(masked_q))
    else:
        q_pick = int(np.argmax(root.no_search_logp))
    q_regret = float(best_q - q_eval[q_pick])
    q_regret_se = float(paired_se[q_pick])

    # Exact teacher distributions (P_ref = teacher conditioned on 128-world eval_means)
    p_ref = np.exp(root.ref_high_logp.astype(np.float64))
    p_ref /= p_ref.sum()
    ref_expected_q = float(np.dot(p_ref, q_eval))
    ref_argmax = int(np.argmax(p_ref))

    p_norm = np.exp(root.gpu_normal_logp.astype(np.float64))
    p_norm /= p_norm.sum()
    norm_expected_q = float(np.dot(p_norm, q_eval))

    out: dict[str, Any] = {
        "root_id": root.root_id,
        "is_boss": root.is_boss,
        "n_actions": root.n_actions,
        "eval_best_idx": best_eval_idx,
        "eval_best_q": best_q,
        "q_pick": q_pick,
        "q_regret": q_regret,
        "q_regret_se": q_regret_se,
        "ref_expected_q": ref_expected_q,
        "norm_expected_q": norm_expected_q,
    }
    for eps in near_opt_eps:
        key = f"q_near_opt_{int(round(eps * 1000)):03d}"
        out[key] = float(q_regret <= eps)

    if teacher_logp is not None:
        lp = np.asarray(teacher_logp, dtype=np.float64)
        p_alg = np.exp(lp)
        p_alg /= p_alg.sum()
        alg_expected_q = float(np.dot(p_alg, q_eval))
        alg_argmax = int(np.argmax(p_alg))
        pol_regret_vs_opt = float(best_q - alg_expected_q)
        pol_regret_vs_ref = float(ref_expected_q - alg_expected_q)
        pol_regret_vs_norm = float(norm_expected_q - alg_expected_q)
        greedy_regret = float(best_q - q_eval[alg_argmax])
        # Paired SE of (E_{P_ref} - E_{P_alg}) across the W_eval worlds
        w_diff = (p_ref - p_alg) @ eval_mat
        pol_regret_vs_ref_se = float(w_diff.std(ddof=1) / np.sqrt(eval_mat.shape[1])) if eval_mat.shape[1] > 1 else 0.0
        out.update(
            {
                "alg_expected_q": alg_expected_q,
                "policy_regret_vs_opt": pol_regret_vs_opt,
                "policy_regret_vs_ref": pol_regret_vs_ref,
                "policy_regret_vs_ref_se": pol_regret_vs_ref_se,
                "policy_regret_vs_norm": pol_regret_vs_norm,
                "teacher_argmax": alg_argmax,
                "teacher_argmax_flip_vs_ref": float(alg_argmax != ref_argmax),
                "teacher_greedy_regret": greedy_regret,
                "kl_ref_to_alg": _kl(root.ref_high_logp, lp),
                "kl_alg_to_ref": _kl(lp, root.ref_high_logp),
                "kl_norm_to_alg": _kl(root.gpu_normal_logp, lp),
                "tv_vs_ref": float(0.5 * np.abs(p_ref - p_alg).sum()),
                "prob_on_eval_best": float(p_alg[best_eval_idx]),
                "ref_prob_on_eval_best": float(p_ref[best_eval_idx]),
                "entropy_alg": float(-np.sum(p_alg * np.log(np.maximum(p_alg, 1e-30)))),
                "entropy_ref": float(-np.sum(p_ref * np.log(np.maximum(p_ref, 1e-30)))),
            }
        )
        for eps in near_opt_eps:
            key = f"teacher_near_opt_{int(round(eps * 1000)):03d}"
            out[key] = float(greedy_regret <= eps)
    return out
