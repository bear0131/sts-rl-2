"""Prepare the R11043 joint policy/value/91-target continuation from 8bd1f41f.

The deployed use_bf16 booleans are legacy AMP enable flags. They stay in the
call signatures for graph/replay compatibility. No bfloat16 tensor path is
reachable in this release. Its CUDA RMS library is built by joint_half_rms.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import textwrap

from prepare_lr_trial import build as prepare_lr

BASE = "6ae1174fdc6e9e63bbaf00ecaf3bb60602b6eae7803f18231384cb91793dde97"


def sub(code, before, after, count=1):
    if code.count(before) != count:
        raise ValueError(f"Unexpected source at {before!r}")
    return code.replace(before, after)


def numeric(code):
    # Keep all token building in FP32 including embedding additions. Only the
    # packed stack entry casts to the active AMP dtype.
    code = sub(code, "_m.use_bf16_gemm = bool(joint_mode)", "_m.use_bf16_gemm = False")
    left = code.index("        if x.is_cuda and self.use_bf16_gemm:")
    right = code.index("\n\n\n", code.index("        return (base + self.fourier_fc2", left))
    return code[:left] + '''            if x.dtype != torch.float32 or self.fc13.weight.dtype != torch.float32:
                raise RuntimeError("Rounded numerical input or weights in joint encoder")
            u, g = self.fc13(feats).chunk(2, dim=-1)
            u_n = F.silu(self.norm(u))
            f_h = F.silu(self.fourier_norm(self.fourier_fc1(f_in)))
            merged = self.fc2(u_n * g) + self.lin_path(xf) + self.fourier_fc2(f_h)
            if merged.dtype != torch.float32:
                raise RuntimeError("Expected IEEE FP32 joint numerical projection")
            return merged''' + code[right:]


def trainer(code):
    code = sub(code, "from .ppo_epoch import PPOEpochAudit",
               "from .ppo_epoch import PPOEpochAudit\nfrom .joint_loss_scale import JointScale\n"
               "_joint_scale = JointScale()")
    code = sub(code, '            annealer.load_state_dict(ck.get("reward_annealer"))',
               '            _joint_scale.resume(ck, world_size)\n'
               '            annealer.load_state_dict(ck.get("reward_annealer"))')
    code = sub(code, '"teacher_ema": teacher_ema.state_dict() if teacher_ema is not None else None,',
               '"joint_fp16_scale": _joint_scale.state_dict(),\n'
               '                        "teacher_ema": teacher_ema.state_dict() if teacher_ema is not None else None,', 3)
    start = code.index("            if not skip_actor_step:\n                opt_adam.zero_grad")
    end = code.index("            t_sync_s += time.perf_counter() - t0", start)
    end = code.index("\n", end)
    body = code[start:end]
    for expr, count in (("total_u_loss", 1), ("total_c_loss", 1),
                        ("(v_loss.sum() / vf_denom)", 2), ("(vf_e.sum() / vf_denom)", 1),
                        ("(torch.stack(_z_p91).sum() * 0.0)", 1)):
        body = sub(body, expr + ".backward()", "_joint_scale.backward(" + expr + ")", count)
    # A shallow snapshot suffices if the scalar metrics are never edited in-place.
    body = re.sub(r'^( +)(m_gpu\["\w+"\]) \+= (.+)$', r'\1\2 = \2 + (\3)', body, flags=re.M)
    if ".backward()" in body or re.search(r'm_gpu\[.+\] \+=', body):
        raise ValueError("Uncovered backward or metric mutation")
    code = code[:start] + '''            if decoupled or skip_actor_step or correction or pred_sub_mode != "joint_pred91":
                raise ValueError("FP16 release only supports the shared-critic joint recipe")
            _counts = partial_grads, fast_sync_steps, packed_groups, standalone_groups
            _before = m_gpu.copy()
            if epoch_audit is not None:
                _seen = {k: len(v) for k, v in epoch_audit.parts.items()}
            while True:
''' + textwrap.indent(body, "    ") + '''
                if _joint_scale.unscale_and_check(teacher, device, world_size):
                    break
                partial_grads, fast_sync_steps, packed_groups, standalone_groups = _counts
                m_gpu = _before.copy()
                if epoch_audit is not None:
                    for _key, _n in _seen.items():
                        del epoch_audit.parts[_key][_n:]
''' + code[end:]
    code = sub(code, '        "grad_norm": gn_mean,',
               '''        "joint_precision": "fp32_inputs_fp16_trunk_fp32_heads",
        "joint_scale": _joint_scale.scale,
        "joint_scale_retries": _joint_scale.retries,
        "grad_norm": gn_mean,''')
    return sub(code, '"bf16": use_bf16,', '"bf16": False, "fp16": use_bf16,')


def generate(name, code):
    if name == "wmt_stage2.py":
        code = trainer(code)
    if name == "pred91_addon.py":
        code = numeric(code)
    if name in ("rollout.py", "ppo.py"):
        code = code.replace("np.float16", "np.float32")
    if name == "rms_native.py":
        code = sub(code, "if not os.path.isabs(path):",
                   'if not os.path.isabs(path) or os.path.basename(path) != "warp384_half.so":')
    code = (code.replace("torch.bfloat16, torch.float16,", "torch.float16,")
            .replace("in (torch.bfloat16, torch.float16)", "in (torch.float16,)")
            .replace("torch.bfloat16", "torch.float16").replace("tl.bfloat16", "tl.float16")
            .replace("BF16", "FP16").replace('"bf16" if rollout_bf16', '"fp16" if rollout_bf16'))
    if "bfloat16" in code:
        raise ValueError(name)
    compile(code, name, "exec")
    return code


def build(src: Path, dst: Path):
    active = sorted(p for p in (src / "sts2/v2").glob("*.py") if b"bfloat16" in p.read_bytes())
    digest = hashlib.sha256(b"".join(p.name.encode() + hashlib.sha256(p.read_bytes()).digest()
                                     for p in active)).hexdigest()
    if digest != BASE:
        raise ValueError("Unexpected joint model/fusion code")
    prepare_lr(src, dst)
    release = dst / "sts2/v2"
    (release / "joint_loss_scale.py").write_bytes(Path(__file__).with_name("joint_loss_scale.py").read_bytes())
    for p in active:
        out = release / p.name
        out.write_bytes(generate(p.name, out.read_bytes().decode()).encode())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    build(args.source, args.destination)
