"""Build a throwaway diagnostic release pinned to the deployed learner.

This is deliberately not a training flag. Each invocation ends after a single
rollout and never advances a production checkpoint or writes rollout history.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil

TRAINER = "sts2/v2/wmt_stage2.py"
TRAINER_SHA = "a81ef573a6bca67ff63aa6f9fdcc2dc7dce54fc7aa1bf26447a1d03a30b6f1fc"
HELPER = "sts2/v2/step_scan.py"


def patch(src):
    if hashlib.sha256(src.encode()).hexdigest() != TRAINER_SHA:
        raise ValueError("Wrong release")

    def change(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError(f"Expected exactly one occurrence of {old}")
        src = src.replace(old, new)

    change("    flat_workspace: FlatObservationWorkspace | None = None,\n    pred_sub_mode:",
           "    scan_dest: str,\n    flat_workspace: FlatObservationWorkspace | None = None,\n    pred_sub_mode:")
    change("    for ep_idx in range(epochs):", '''    from .step_scan import StepScan
    from .pred91_addon import TARGET_IDX_91 as _scan_idx
    if (pred_sub_mode != "joint_pred91" or pred91_only_grad or decoupled or skip_actor_step or
            opt_muon is None or epoch_audit is not None or step_probe_ctx is not None or
            priorities is not None or packet_rng is not None or eff_target_kl > 0 or
            train_transitions or use_combat_aux or correction or group_by_prefix or
            siblings is not None or old_m_c is not None or old_m_u is not None or n_groups != 8):
        raise RuntimeError("Step scan requires the joint 8-group, no-sampling recipe")
    _scan = StepScan(teacher, opt_adam, opt_muon, rng, scan_dest, _scan_idx)
    for ep_idx in _scan.epochs(epochs):
        if ep_idx == 0:
            m_gpu = {k: torch.zeros((), dtype=torch.float64, device=device) for k in _mkeys}
            processed_rows = 0''')
    change("        for g_idx, (g_upper, g_combat, g_exit) in enumerate(group_splits):",
           "        for g_idx, (g_upper, g_combat, g_exit) in _scan.groups_for(group_splits):")
    change("            processed_rows += len(g_upper) + len(g_combat) + len(g_exit)",
           """            if _scan.real:
                processed_rows += len(g_upper) + len(g_combat) + len(g_exit)
            else:
                _scan_metrics = m_gpu
                m_gpu = {k: torch.zeros_like(v) for k, v in m_gpu.items()}""")
    change("            aux_denom = aux_denoms[g_idx]",
           """            aux_denom = aux_denoms[g_idx]
            vf_denom, pg_denom, kl_denom, aux_total, aux_denom = _scan.denoms(
                g_idx, len(group_splits), vf_denom, pg_denom, kl_denom, aux_total, aux_denom)""")
    change("                        total_u_loss.backward()",
           "                        _scan.loss(total_u_loss, actor_loss, v_loss.sum() / vf_denom)")
    change('                    if pred_sub_mode == "joint_pred91" and pred91_chg_boost is not None:',
           '''                    _scan_ex = _scan_cf = None
                    _scan_v = v_loss.sum() / vf_denom
                    if exit_t is not None:
                        _scan_v = _scan_v + e_sum / vf_denom
                    if pred_sub_mode == "joint_pred91" and pred91_chg_boost is not None:''')
    change("                            total_c_loss = total_c_loss + _p91_coef * (_l_tot_p91 / pred91_w_denom)",
           '''                            total_c_loss = total_c_loss + _p91_coef * (_l_tot_p91 / pred91_w_denom)
                            if _n_ex:
                                _scan_ex = _p91_coef * (_l_sum / pred91_w_denom)
                                _scan.observe(0, _pred91, _yn_t, _yc_t, _mk_t)
                            if _n_cf:
                                _scan_cf = _p91_coef * ((_cf_w * _l_cf_sum) / pred91_w_denom)
                                _scan.observe(1, _pred_cf, _cf_yn_t, _cf_yc_t, _cf_mk_t)''')
    change("                        total_c_loss.backward()",
           "                        _scan.loss(total_c_loss, actor_c_loss, _scan_v, _scan_ex, _scan_cf)")
    change("                    (vf_e.sum() / vf_denom).backward()",
           "                    _scan.loss(vf_e.sum() / vf_denom, value=vf_e.sum() / vf_denom)")
    change("            t_exit_s += time.perf_counter() - t0\n",
           """            t_exit_s += time.perf_counter() - t0
            if not _scan.real:
                m_gpu = _scan_metrics
                _scan.finish()
                continue
""")
    change("                if teacher_muon_params:\n                    gn_a = _partition_grad_l2(teacher_adam_params)",
           """                _scan.before_clip()
                if teacher_muon_params:
                    gn_a = _partition_grad_l2(teacher_adam_params)""")
    change("                if teacher_ema is not None:\n                    teacher_ema.update(teacher)",
           "                _scan.finish(gn_tot)")
    change("    # Release GPU-resident flat obs tables immediately before returning to rollout/eval",
           """    return {"scan_complete": True}
    # Release GPU-resident flat obs tables immediately before returning to rollout/eval""")
    change("            t_upd = ppo_update_teacher_stage2(\n                teacher, opt_adam, opt_muon,",
           '''            _scan_path = os.path.join(args.out_dir, "scan.jsonl")
            if not (args.resume_dir and args.resume_round and r == args.resume_round + 1 and
                    os.path.basename(args.out_dir).startswith("probe") and
                    not os.path.exists(_scan_path) and
                    not os.path.lexists(os.path.join(args.out_dir, "latest"))):
                raise RuntimeError("Use a new probe sandbox only")
            if world_size > 1:
                dist.barrier()
            t_upd = ppo_update_teacher_stage2(
                teacher, opt_adam, opt_muon, scan_dest=_scan_path,''')
    change('            if is_main and t_upd.get("pred91_step_probe"):',
           '''            if t_upd != {"scan_complete": True}:
                raise RuntimeError("Incomplete scan")
            if world_size > 1:
                dist.barrier()
            if is_main:
                print("[step-scan] finished without training checkpoint", flush=True)
            break
            if is_main and t_upd.get("pred91_step_probe"):''')
    compile(src, TRAINER, "exec")
    return src


def build(src: Path, dst: Path) -> None:
    src = src.resolve(strict=True)
    if dst.is_symlink() or dst.exists():
        raise ValueError("Destination must not exist")
    dst = dst.resolve()
    if dst == src or src in dst.parents:
        raise ValueError("Destination must be separate")
    code = patch((src / TRAINER).read_bytes().decode())
    helper = Path(__file__).with_name("step_scan.py").read_bytes()
    compile(helper, HELPER, "exec")
    dst.mkdir(parents=True)
    shutil.copytree(src / "sts2", dst / "sts2", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for path in [TRAINER, HELPER]:
        if (dst/path).is_symlink():
            raise ValueError(path)
    (dst / TRAINER).write_bytes(code.encode())
    (dst / HELPER).write_bytes(helper)
    for entry in [src / "build", *src.glob("sts_pred91_select*.so")]:
        (dst / entry.name).symlink_to(entry.resolve(strict=True), target_is_directory=entry.is_dir())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    build(args.source, args.destination)
