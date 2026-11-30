"""L0 analysis, A-type mis-elimination audit, budget curves, and L1 counterfactual reporting."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np

from .bank import RootLeafBank, assign_group_splits
from .policies import (
    BALANCED_CONFIG,
    CpuRacePolicy,
    FAST_CONFIG,
    HQ_CONFIG,
    RaceConfig,
    UniformBudgetPolicy,
    verify_cpu_fast_vs_gpu,
)
from .sandbox import (
    AllocationPolicy,
    AllocationResult,
    RootQuerySession,
    evaluate_root_decision,
    gather_legal_logp,
    pack_teacher_search_inputs,
    run_policy_on_bank,
)


def summarize_eval_rows(rows: list[dict[str, Any]], leaves: list[int] | np.ndarray) -> dict[str, Any]:
    """Aggregate per-root evaluation rows without assuming any preset 0%/100% bounds."""
    if not rows:
        return {"roots": 0}
    lv = np.asarray(leaves, dtype=np.float64)
    qr = np.asarray([r["q_regret"] for r in rows], dtype=np.float64)
    qse = np.asarray([r["q_regret_se"] for r in rows], dtype=np.float64)
    k_tail = max(1, int(np.ceil(0.05 * len(qr))))
    qr_sorted = np.sort(qr)

    summary: dict[str, Any] = {
        "roots": len(rows),
        "mean_leaves": float(lv.mean()),
        "median_leaves": float(np.median(lv)),
        "total_leaves": int(lv.sum()),
        "q_regret_mean": float(qr.mean()),
        "q_regret_p95": float(np.percentile(qr, 95)),
        "q_regret_top5pct_mean": float(qr_sorted[-k_tail:].mean()),
        "q_near_opt_005": float(np.mean([r["q_near_opt_005"] for r in rows])),
        "q_near_opt_010": float(np.mean([r["q_near_opt_010"] for r in rows])),
        "q_near_opt_020": float(np.mean([r["q_near_opt_020"] for r in rows])),
        "q_clear_loss_010_2se_rate": float(np.mean((qr > 0.01) & (qr > 2.0 * qse))),
        "q_clear_loss_020_2se_rate": float(np.mean((qr > 0.02) & (qr > 2.0 * qse))),
    }

    if "policy_regret_vs_ref" in rows[0]:
        pr = np.asarray([r["policy_regret_vs_ref"] for r in rows], dtype=np.float64)
        pr_se = np.asarray([r["policy_regret_vs_ref_se"] for r in rows], dtype=np.float64)
        pr_norm = np.asarray([r["policy_regret_vs_norm"] for r in rows], dtype=np.float64)
        tgr = np.asarray([r["teacher_greedy_regret"] for r in rows], dtype=np.float64)
        kl = np.asarray([r["kl_ref_to_alg"] for r in rows], dtype=np.float64)
        kl_n = np.asarray([r["kl_norm_to_alg"] for r in rows], dtype=np.float64)
        tv = np.asarray([r["tv_vs_ref"] for r in rows], dtype=np.float64)
        pr_sorted = np.sort(pr)
        tgr_sorted = np.sort(tgr)

        # 2x2 decomposition: Q-argmax error (>= 0.01) vs Teacher policy regret (>= 0.005)
        q_bad = qr >= 0.01
        p_bad = pr >= 0.005
        summary.update(
            {
                "expected_q_mean": float(np.mean([r["alg_expected_q"] for r in rows])),
                "ref_expected_q_mean": float(np.mean([r["ref_expected_q"] for r in rows])),
                "norm_expected_q_mean": float(np.mean([r["norm_expected_q"] for r in rows])),
                "policy_regret_vs_ref_mean": float(pr.mean()),
                "policy_regret_vs_ref_p95": float(np.percentile(pr, 95)),
                "policy_regret_vs_ref_top5pct_mean": float(pr_sorted[-k_tail:].mean()),
                "policy_regret_vs_norm_mean": float(pr_norm.mean()),
                "policy_worse_than_ref_010_rate": float(np.mean(pr >= 0.01)),
                "policy_better_than_ref_010_rate": float(np.mean(pr <= -0.01)),
                "policy_worse_than_norm_010_rate": float(np.mean(pr_norm >= 0.01)),
                "policy_better_than_norm_010_rate": float(np.mean(pr_norm <= -0.01)),
                "policy_clear_loss_005_2se_rate": float(np.mean((pr > 0.005) & (pr > 2.0 * pr_se))),
                "teacher_greedy_regret_mean": float(tgr.mean()),
                "teacher_greedy_top5pct_mean": float(tgr_sorted[-k_tail:].mean()),
                "teacher_near_opt_005": float(np.mean([r["teacher_near_opt_005"] for r in rows])),
                "teacher_near_opt_010": float(np.mean([r["teacher_near_opt_010"] for r in rows])),
                "teacher_near_opt_020": float(np.mean([r["teacher_near_opt_020"] for r in rows])),
                "teacher_argmax_flip_vs_ref": float(np.mean([r["teacher_argmax_flip_vs_ref"] for r in rows])),
                "kl_ref_to_alg_mean": float(kl.mean()),
                "kl_ref_to_alg_p95": float(np.percentile(kl, 95)),
                "kl_norm_to_alg_mean": float(kl_n.mean()),
                "tv_vs_ref_mean": float(tv.mean()),
                "entropy_alg_mean": float(np.mean([r["entropy_alg"] for r in rows])),
                "entropy_ref_mean": float(np.mean([r["entropy_ref"] for r in rows])),
                "quadrant_both_bad": int(np.sum(q_bad & p_bad)),
                "quadrant_q_bad_policy_ok": int(np.sum(q_bad & ~p_bad)),
                "quadrant_q_ok_policy_bad": int(np.sum(~q_bad & p_bad)),
                "quadrant_both_ok": int(np.sum(~q_bad & ~p_bad)),
            }
        )
    return summary


def audit_wave0_and_late_bloomers(
    bank: RootLeafBank,
    indices: list[int],
    fast_results: list[AllocationResult],
    fast_eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit Wave-0 eliminations and quantify A-type ('early behind, late high-return') mis-eliminations."""
    total_roots = len(indices)
    roots_with_w0_elim = 0
    total_elim_actions = 0
    best_elim_roots: list[dict[str, Any]] = []
    a_type_roots: list[dict[str, Any]] = []
    near_best_elim_count = 0
    elim_kind_counts = Counter()
    best_elim_kind_counts = Counter()
    stop_reason_counts = Counter()

    total_q_regret = 0.0
    total_pol_regret = 0.0
    best_elim_q_regret = 0.0
    best_elim_pol_regret = 0.0
    a_type_q_regret = 0.0
    a_type_pol_regret = 0.0
    non_w0_q_regret = 0.0
    non_w0_pol_regret = 0.0

    for idx, res, ev in zip(indices, fast_results, fast_eval_rows, strict=True):
        r = bank.root(idx)
        stop_reason_counts[res.trace.get("stop_reason", "unknown")] += 1
        qr = float(ev["q_regret"])
        pr = float(ev.get("policy_regret_vs_ref", 0.0))
        total_q_regret += qr
        total_pol_regret += pr

        waves = res.trace.get("waves", [])
        w0_elims = waves[0]["eliminated"] if waves else []
        if w0_elims:
            roots_with_w0_elim += 1
        total_elim_actions += len(w0_elims)

        q_eval = r.eval_means
        best_eval = int(ev["eval_best_idx"])
        best_eval_q = float(q_eval[best_eval])
        kinds = r.meta.get("action_kinds", ["unknown"] * r.n_actions)
        labels = r.meta.get("action_labels", [str(b) for b in r.public_order.tolist()])

        for e in w0_elims:
            a = int(e["action"])
            if a < len(kinds):
                elim_kind_counts[kinds[a]] += 1

        elim_by_action = {int(e["action"]): e for e in w0_elims}
        # Check if any near-optimal action (within 0.005 of best_eval) was eliminated in Wave 0
        best_was_elim = best_eval in elim_by_action
        near_elims = [a for a in elim_by_action if (best_eval_q - float(q_eval[a])) <= 0.005]
        if near_elims:
            near_best_elim_count += 1

        if best_was_elim:
            e = elim_by_action[best_eval]
            w0 = int(e["W"])
            w0_best = int(e["best"])
            # Wave-0 paired advantage of w0_best over best_eval on worlds 0..w0-1
            w0_diffs = r.search_values[w0_best, :w0] - r.search_values[best_eval, :w0]
            # Late search worlds (w0..w_search-1)
            late_mean_a = float(r.search_values[best_eval, w0:].mean()) if r.w_search > w0 else float("nan")
            late_mean_b = float(r.search_values[w0_best, w0:].mean()) if r.w_search > w0 else float("nan")
            eval_advantage_a = float(q_eval[best_eval] - q_eval[w0_best])
            # Paired eval SE of best_eval vs w0_best
            ev_diff = r.eval_values[best_eval].astype(np.float64) - r.eval_values[w0_best].astype(np.float64)
            eval_adv_se = float(ev_diff.std(ddof=1) / np.sqrt(len(ev_diff))) if len(ev_diff) > 1 else 0.0

            # Strict A-type definition:
            # On Wave 0, `best_eval` lost on >= all-but-0 worlds (or every world) AND was eliminated
            # by Fast's paired-t/det rule, YET on disjoint eval worlds `best_eval` truly beats `w0_best`
            # by >= 0.01 (and > 2 * eval_adv_se).
            all_behind_w0 = bool(np.all(w0_diffs > 0.0))
            is_a_type = all_behind_w0 and (eval_advantage_a >= 0.01) and (eval_advantage_a > 2.0 * eval_adv_se)

            if best_eval < len(kinds):
                best_elim_kind_counts[kinds[best_eval]] += 1

            record = {
                "root_id": idx,
                "game_id": r.meta.get("game_id"),
                "fight_id": r.meta.get("fight_id"),
                "act": r.meta.get("act"),
                "floor": r.meta.get("floor"),
                "is_boss": r.is_boss,
                "is_elite": bool(r.meta.get("is_elite", False)),
                "turn": r.meta.get("turn"),
                "player_hp": r.meta.get("player_hp"),
                "player_max_hp": r.meta.get("player_max_hp"),
                "n_actions": r.n_actions,
                "W0": w0,
                "eliminated_action": best_eval,
                "eliminated_button": int(r.public_order[best_eval]),
                "eliminated_kind": kinds[best_eval] if best_eval < len(kinds) else "unknown",
                "eliminated_label": labels[best_eval] if best_eval < len(labels) else str(best_eval),
                "w0_leader": w0_best,
                "w0_leader_button": int(r.public_order[w0_best]),
                "w0_leader_label": labels[w0_best] if w0_best < len(labels) else str(w0_best),
                "w0_diffs": [round(float(x), 4) for x in w0_diffs.tolist()],
                "w0_mean_diff": round(float(e["mean_diff"]), 5),
                "w0_se": round(float(e["se"]), 5),
                "det_loss": bool(e.get("det_loss", False)),
                "stat_loss": bool(e.get("stat_loss", False)),
                "late_search_adv_a": round(late_mean_a - late_mean_b, 5),
                "eval_adv_a": round(eval_advantage_a, 5),
                "eval_adv_se": round(eval_adv_se, 5),
                "is_a_type": is_a_type,
                "q_regret": round(qr, 5),
                "policy_regret_vs_ref": round(pr, 5),
                "kl_ref_to_fast": round(float(ev.get("kl_ref_to_alg", 0.0)), 5),
                "prior_prob_eliminated": round(float(np.exp(r.no_search_logp[best_eval])), 4),
                "ref_prob_eliminated": round(float(np.exp(r.ref_high_logp[best_eval])), 4),
                "fast_prob_eliminated": round(float(np.exp(r.gpu_fast_logp[best_eval])), 4),
            }
            best_elim_roots.append(record)
            best_elim_q_regret += qr
            best_elim_pol_regret += pr
            if is_a_type:
                a_type_roots.append(record)
                a_type_q_regret += qr
                a_type_pol_regret += pr
        else:
            non_w0_q_regret += qr
            non_w0_pol_regret += pr

    best_elim_roots.sort(key=lambda x: x["policy_regret_vs_ref"], reverse=True)
    a_type_roots.sort(key=lambda x: x["policy_regret_vs_ref"], reverse=True)

    return {
        "total_roots": total_roots,
        "roots_with_wave0_elim": roots_with_w0_elim,
        "total_wave0_elim_actions": total_elim_actions,
        "stop_reasons": dict(stop_reason_counts),
        "elim_action_kinds": dict(elim_kind_counts),
        "best_eval_eliminated_roots": len(best_elim_roots),
        "best_eval_eliminated_rate": len(best_elim_roots) / max(1, total_roots),
        "near_best_005_eliminated_roots": near_best_elim_count,
        "best_eval_eliminated_kinds": dict(best_elim_kind_counts),
        "a_type_roots_count": len(a_type_roots),
        "a_type_roots_rate": len(a_type_roots) / max(1, total_roots),
        "total_q_regret_sum": total_q_regret,
        "best_elim_q_regret_sum": best_elim_q_regret,
        "best_elim_q_regret_share": best_elim_q_regret / max(1e-12, total_q_regret),
        "a_type_q_regret_sum": a_type_q_regret,
        "a_type_q_regret_share": a_type_q_regret / max(1e-12, total_q_regret),
        "non_w0_q_regret_sum": non_w0_q_regret,
        "total_policy_regret_sum": total_pol_regret,
        "best_elim_policy_regret_sum": best_elim_pol_regret,
        "a_type_policy_regret_sum": a_type_pol_regret,
        "non_w0_policy_regret_sum": non_w0_pol_regret,
        "top_best_eliminated": best_elim_roots[:20],
        "top_a_type": a_type_roots[:20],
    }


def breakdown_by_strata(
    bank: RootLeafBank,
    indices: list[int],
    eval_rows: list[dict[str, Any]],
    leaves: list[int],
) -> dict[str, dict[str, Any]]:
    """Slice metrics by room type, HP bracket, branching factor, and action type."""
    groups: dict[str, list[tuple[dict[str, Any], int]]] = defaultdict(list)
    for idx, row, lv in zip(indices, eval_rows, leaves, strict=True):
        r = bank.root(idx)
        m = r.meta
        if r.is_boss:
            groups["room:boss"].append((row, lv))
        elif m.get("is_elite"):
            groups["room:elite"].append((row, lv))
        else:
            groups["room:normal"].append((row, lv))

        hp = float(m.get("player_hp", 80))
        mhp = max(1.0, float(m.get("player_max_hp", 80)))
        if hp / mhp <= 0.45:
            groups["hp:low_le_45pct"].append((row, lv))
        else:
            groups["hp:healthy_gt_45pct"].append((row, lv))

        if r.n_actions >= 8:
            groups["branch:high_ge_8"].append((row, lv))
        else:
            groups["branch:low_lt_8"].append((row, lv))

        if m.get("potions"):
            groups["state:has_potion"].append((row, lv))
        if m.get("input_state") == 2:
            groups["state:card_select"].append((row, lv))
        elif m.get("pending_target"):
            groups["state:pick_target"].append((row, lv))
        else:
            groups["state:normal_play"].append((row, lv))

        # Eval-world variance across actions: high-variance vs low-variance roots
        best_a = int(row["eval_best_idx"])
        spread = float(r.eval_values[best_a].std())
        if spread >= 0.12:
            groups["variance:high_std_ge_012"].append((row, lv))
        else:
            groups["variance:low_std_lt_012"].append((row, lv))

    return {
        name: summarize_eval_rows([x[0] for x in items], [x[1] for x in items])
        for name, items in sorted(groups.items())
    }


def evaluate_policy_bundle(
    bank: RootLeafBank,
    indices: list[int],
    policy: AllocationPolicy | None,
    *,
    teacher_logps: list[np.ndarray] | None = None,
    use_gpu_baseline: str | None = None,
) -> tuple[list[AllocationResult] | None, list[dict[str, Any]], dict[str, Any]]:
    """Run an allocator (or read stored GPU baseline) and score on disjoint eval worlds."""
    if use_gpu_baseline is not None:
        rows, leaves = [], []
        for idx in indices:
            r = bank.root(idx)
            if use_gpu_baseline == "gpu_fast":
                means, visits, lp, lv = r.gpu_fast_means, r.gpu_fast_visits, r.gpu_fast_logp, r.gpu_fast_used_leaves
            elif use_gpu_baseline == "gpu_normal":
                means, visits, lp, lv = r.gpu_normal_means, r.gpu_normal_visits, r.gpu_normal_logp, int(r.gpu_normal_visits.sum())
            elif use_gpu_baseline == "no_search":
                means = np.zeros(r.n_actions, dtype=np.float32)
                visits = np.zeros(r.n_actions, dtype=np.int32)
                lp, lv = r.no_search_logp, 0
            elif use_gpu_baseline == "ref_high":
                means = r.eval_values.mean(axis=1).astype(np.float32)
                visits = np.full(r.n_actions, r.w_eval, dtype=np.int32)
                lp, lv = r.ref_high_logp, int(r.n_actions * r.w_eval)
            else:
                raise ValueError(use_gpu_baseline)
            rows.append(evaluate_root_decision(r, means, visits, teacher_logp=lp))
            leaves.append(lv)
        return None, rows, summarize_eval_rows(rows, leaves)

    assert policy is not None
    results = run_policy_on_bank(bank, policy, indices)
    rows = []
    for k, (idx, res) in enumerate(zip(indices, results, strict=True)):
        lp = None if teacher_logps is None else teacher_logps[k]
        rows.append(evaluate_root_decision(bank.root(idx), res.means, res.visits, teacher_logp=lp))
    leaves = [res.leaves_used for res in results]
    return results, rows, summarize_eval_rows(rows, leaves)


def format_root_card(bank: RootLeafBank, root_id: int, fast_res: AllocationResult | None = None) -> str:
    """Render a compact human-readable battle board card for one root."""
    r = bank.root(root_id)
    m = r.meta
    q_eval = r.eval_means
    best_a = int(np.argmax(q_eval))
    ev_diffs = r.eval_values[best_a : best_a + 1, :] - r.eval_values
    ev_se = ev_diffs.std(axis=1, ddof=1) / np.sqrt(r.w_eval)
    p_prior = np.exp(r.no_search_logp.astype(np.float64))
    p_ref = np.exp(r.ref_high_logp.astype(np.float64))
    p_norm = np.exp(r.gpu_normal_logp.astype(np.float64))
    p_fast = np.exp(r.gpu_fast_logp.astype(np.float64))

    monsters_str = ", ".join(f"{x['name']}({x['hp']}/{x['max_hp']}, blk={x['block']})" for x in m.get("monsters", []))
    hand_str = ", ".join(f"{x['name']}({x['cost']})" for x in m.get("hand", []))
    potions_str = ", ".join(m.get("potions", [])) or "none"

    lines = [
        f"### Root #{root_id} | {m.get('fight_id')} | Act {m.get('act')} Floor {m.get('floor')} "
        f"({'Boss' if r.is_boss else ('Elite' if m.get('is_elite') else 'Normal')}) | Turn {m.get('turn')}",
        f"- HP: {m.get('player_hp')}/{m.get('player_max_hp')} (Block {m.get('player_block')}, Energy {m.get('energy')}) | Potions: {potions_str}",
        f"- Monsters: {monsters_str}",
        f"- Hand: {hand_str}",
        f"- Fast leaves: {r.gpu_fast_used_leaves} / {r.budget} (W={r.gpu_fast_wave_worlds}, waves={r.gpu_fast_wave_index + 1}, survivors={r.gpu_fast_survivors.tolist()})",
        "",
        "| Idx | Action | Prior | Eval Q (±SE) | Norm Q (vis) | Fast Q (vis) | P_ref | P_norm | P_fast |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = m.get("action_labels", [str(b) for b in r.public_order.tolist()])
    order = np.argsort(-q_eval)
    for a in order:
        mark = " *" if a == best_a else ""
        lines.append(
            f"| {a}{mark} | {labels[a]} | {p_prior[a]:.3f} | {q_eval[a]:.4f} (±{ev_se[a]:.4f}) | "
            f"{r.gpu_normal_means[a]:.4f} ({int(r.gpu_normal_visits[a])}) | "
            f"{r.gpu_fast_means[a]:.4f} ({int(r.gpu_fast_visits[a])}) | "
            f"{p_ref[a]:.3f} | {p_norm[a]:.3f} | {p_fast[a]:.3f} |"
        )
    if fast_res is not None and fast_res.trace.get("waves"):
        w0 = fast_res.trace["waves"][0]
        elims = [(e["action"], labels[e["action"]], round(e.get("mean_diff", 0.0), 4), round(e.get("se", 0.0), 4)) for e in w0.get("eliminated", [])]
        lines.append("")
        lines.append(f"- Wave 0 (W={w0['W']}): leader=`{labels[w0['best']]}` (mean={w0['best_mean']:.4f}), eliminated={elims}")
    return "\n".join(lines)


def summarize_cf_results(cf_path: str | Path, bank: RootLeafBank | None = None) -> dict[str, Any]:
    """Aggregate L1 same-state paired counterfactual results."""
    data = json.loads(Path(cf_path).read_text(encoding="utf-8"))
    by_case: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in data["results"]:
        by_case[int(row["case_idx"])][row["label"]].append(row)

    cases_summary = []
    for ci, arms in sorted(by_case.items()):
        # Sort replicas identically for paired diffs
        for lbl in arms:
            arms[lbl].sort(key=lambda x: int(x["replica"]))
        arm_stats = {}
        root_id = next(iter(arms.values()))[0]["root_id"]
        for lbl, recs in arms.items():
            done = [r for r in recs if r["done"]]
            wins = [1.0 if r["outcome"] in ("won", "escaped") else 0.0 for r in done]
            hps = [float(r["end_hp"]) for r in done]
            vals = [float(r["exit_value"]) for r in done]
            pots_used = [float(r["start_potions"] - r["end_potions"]) for r in done if r["end_potions"] >= 0]
            arm_stats[lbl] = {
                "button": recs[0]["button"],
                "replicas": len(recs),
                "done": len(done),
                "survival_rate": float(np.mean(wins)) if wins else 0.0,
                "mean_end_hp": float(np.mean(hps)) if hps else 0.0,
                "mean_exit_value": float(np.mean(vals)) if vals else 0.0,
                "mean_potions_used": float(np.mean(pots_used)) if pots_used else 0.0,
            }
        # Paired deltas vs `fast` arm if present
        paired = {}
        if "fast" in arms:
            base = arms["fast"]
            for lbl, recs in arms.items():
                if lbl == "fast":
                    continue
                dv = np.array([float(a["exit_value"]) - float(b["exit_value"]) for a, b in zip(recs, base) if a["done"] and b["done"]])
                dhp = np.array([float(a["end_hp"]) - float(b["end_hp"]) for a, b in zip(recs, base) if a["done"] and b["done"]])
                a_win_b_lose = sum(
                    1 for a, b in zip(recs, base)
                    if a["done"] and b["done"] and a["outcome"] in ("won", "escaped") and b["outcome"] == "lost"
                )
                b_win_a_lose = sum(
                    1 for a, b in zip(recs, base)
                    if a["done"] and b["done"] and b["outcome"] in ("won", "escaped") and a["outcome"] == "lost"
                )
                paired[f"{lbl}_minus_fast"] = {
                    "n_paired": len(dv),
                    "delta_exit_value_mean": float(dv.mean()) if len(dv) else 0.0,
                    "delta_exit_value_se": float(dv.std(ddof=1) / np.sqrt(len(dv))) if len(dv) > 1 else 0.0,
                    "delta_hp_mean": float(dhp.mean()) if len(dhp) else 0.0,
                    "delta_hp_se": float(dhp.std(ddof=1) / np.sqrt(len(dhp))) if len(dhp) > 1 else 0.0,
                    "alt_survives_fast_dies": a_win_b_lose,
                    "fast_survives_alt_dies": b_win_a_lose,
                }
        case_rec: dict[str, Any] = {"case_idx": ci, "root_id": root_id, "arms": arm_stats, "paired": paired}
        if bank is not None and 0 <= root_id < len(bank):
            m = bank.root(root_id).meta
            case_rec["fight_id"] = m.get("fight_id")
            case_rec["act"] = m.get("act")
            case_rec["floor"] = m.get("floor")
            case_rec["is_boss"] = bool(bank.root(root_id).is_boss)
            case_rec["is_elite"] = bool(m.get("is_elite", False))
        cases_summary.append(case_rec)
    return {
        "continuation": data.get("continuation"),
        "replicas": data.get("replicas"),
        "num_cases": len(cases_summary),
        "cases": cases_summary,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pk = sub.add_parser("pack", help="Pack one or more raw dump-bank directories into compact bank.npz + meta.json")
    pk.add_argument("out_dir", type=Path)
    pk.add_argument("dump_dirs", type=Path, nargs="+")
    pk.add_argument("--collect-meta", type=Path)

    vp = sub.add_parser("verify-parity", help="Verify CPU Fast sandbox matches GPU Fast root-by-root")
    vp.add_argument("bank_dir", type=Path)

    au = sub.add_parser("audit", help="Run L0 baseline comparison, A-type audit, and budget curves")
    au.add_argument("bank_dir", type=Path)
    au.add_argument("--out", type=Path, required=True)
    au.add_argument("--split", choices=("dev", "holdout", "all"), default="dev")
    au.add_argument("--budgets", default="8,16,32,64,128,256")

    cf = sub.add_parser("summarize-cf", help="Summarize L1 same-state counterfactual replay results")
    cf.add_argument("cf_json", type=Path)
    cf.add_argument("--bank", type=Path)
    cf.add_argument("--out", type=Path)

    games = sub.add_parser("games", help="Play every game in a fixed seed cohort to its first ending")
    games.add_argument("checkpoint", type=Path)
    games.add_argument("template", type=Path)
    games.add_argument("modules", type=Path)
    games.add_argument("out", type=Path)
    games.add_argument("--binary", default="sts-search-audit")
    games.add_argument("--sampler", default="sts-branch-packet")
    games.add_argument("--preset", required=True)
    games.add_argument("--seed", type=int, required=True)
    games.add_argument("--first", type=int, default=0)
    games.add_argument("--count", type=int, default=128)
    games.add_argument("--chunk", type=int, default=384)
    games.add_argument("--limit", type=int, default=6000)

    args = p.parse_args()
    if args.cmd == "games":
        from .cohort import run_games
        run_games(args)
    elif args.cmd == "pack":
        bank = RootLeafBank.from_raw_dumps(args.dump_dirs, args.collect_meta)
        bank.save(args.out_dir)
        print(json.dumps({"packed_roots": len(bank), "out": str(args.out_dir)}))
    elif args.cmd == "verify-parity":
        bank = RootLeafBank.load(args.bank_dir)
        res = {
            "exact_leaves": verify_cpu_fast_vs_gpu(bank, mode="exact_leaves"),
            "search_matrix": verify_cpu_fast_vs_gpu(bank, mode="search_matrix"),
        }
        print(json.dumps(res, indent=2))
    elif args.cmd == "audit":
        bank = RootLeafBank.load(args.bank_dir)
        dev, holdout = assign_group_splits(bank, group_key="game_id", holdout_fraction=0.5, seed=56801)
        idxs = dev if args.split == "dev" else (holdout if args.split == "holdout" else list(range(len(bank))))
        _, no_rows, no_sum = evaluate_policy_bundle(bank, idxs, None, use_gpu_baseline="no_search")
        _, norm_rows, norm_sum = evaluate_policy_bundle(bank, idxs, None, use_gpu_baseline="gpu_normal")
        _, fast_rows, fast_sum = evaluate_policy_bundle(bank, idxs, None, use_gpu_baseline="gpu_fast")
        _, ref_rows, ref_sum = evaluate_policy_bundle(bank, idxs, None, use_gpu_baseline="ref_high")

        cpu_fast_res = run_policy_on_bank(bank, CpuRacePolicy(FAST_CONFIG), idxs)
        w0_audit = audit_wave0_and_late_bloomers(bank, idxs, cpu_fast_res, fast_rows)
        strata_fast = breakdown_by_strata(bank, idxs, fast_rows, [bank.root(i).gpu_fast_used_leaves for i in idxs])
        strata_norm = breakdown_by_strata(bank, idxs, norm_rows, [int(bank.root(i).gpu_normal_visits.sum()) for i in idxs])

        curve = {}
        for b in [int(x) for x in args.budgets.split(",") if x.strip()]:
            _, _, b_sum = evaluate_policy_bundle(bank, idxs, UniformBudgetPolicy(fixed_leaves=b))
            curve[str(b)] = b_sum

        report = {
            "split": args.split,
            "num_roots": len(idxs),
            "dev_roots": len(dev),
            "holdout_roots": len(holdout),
            "baselines": {
                "no_search": no_sum,
                "gpu_normal": norm_sum,
                "gpu_fast": fast_sum,
                "ref_high": ref_sum,
            },
            "wave0_audit": w0_audit,
            "strata_fast": strata_fast,
            "strata_normal": strata_norm,
            "uniform_q_budget_curve": curve,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report["baselines"], indent=2))
    elif args.cmd == "summarize-cf":
        bank = RootLeafBank.load(args.bank) if args.bank else None
        out = summarize_cf_results(args.cf_json, bank)
        if args.out:
            args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
