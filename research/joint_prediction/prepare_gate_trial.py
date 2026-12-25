"""Generate isolated FFN kernels from the deployed 8bd1f41f release.

All implementations contain only the 384 x 1152 SwiGLU forward and backward.
They are called as gated_ffn(x, w13, w2, swap). Set swap=True to materialize
the transposed input projection. Supply FP32 weights, unrounded FP32 inputs
and gradients for the two FP32 variants. Disable autocast and TF32 for the
unfused torch.mm calls too. No model, optimizer or launch file is changed.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


PIN = "e7046fbb972b487d0ca8344db7bbe408d5f3dc90508caf471a3389904e34f2f5"


def specialize(source, *, fp32, small=False):
    if hashlib.sha256(source.encode()).hexdigest() != PIN:
        raise ValueError("Unexpected gate implementation")
    code = source[:source.index('@torch.library.custom_op("sts2::gated_ffn_infer"')]
    code = code[code.index("import torch"):]
    start = code.index("@triton.jit\ndef _combined_infer(")
    code = code[:start] + code[code.index("class _LearnerFFN(", start):]
    if not fp32:
        if small:
            raise ValueError("Keep production tiles for BF16")
        return code
    code = code.replace("tl.bfloat16", "tl.float32").replace("torch.bfloat16", "torch.float32")
    code = code.replace("BF16", "FP32")
    code = code.replace("tl.dot(a,b,z)", 'tl.dot(a,b,z,input_precision="ieee")')
    code = code.replace("tl.dot(a,c,g)", 'tl.dot(a,c,g,input_precision="ieee")')
    if small:
        code = code.replace("triton.cdiv(m, 64) * 9,", "triton.cdiv(m, 32) * 18,")
        code = code.replace("triton.cdiv(m, 64) * 18,", "triton.cdiv(m, 32) * 18,")
        code = code.replace("False, 64, 128, 32, not swap", "False, 32, 64, 16, not swap")
        code = code.replace("True, 64, 64, 64, False", "True, 32, 64, 16, False")
    if ("float16" in code or code.count("tl.dot(") != 2 or code.count('input_precision="ieee"') != 2):
        raise ValueError("Low precision code in the FP32 gate")
    return code



def build(release: Path, destination: Path) -> None:
    release = release.resolve(strict=True)
    if destination.exists() or destination.is_symlink() or destination.resolve().is_relative_to(release):
        raise ValueError("Use a new output directory outside the release")
    raw = (release / "sts2/v2/gate_mm.py").read_bytes().decode()
    modules = {
        "gate_b16.py": specialize(raw, fp32=False),
        "gate_f32.py": specialize(raw, fp32=True),
        "gate_f32s.py": specialize(raw, fp32=True, small=True),
    }
    for name, code in modules.items():
        compile(code, name, "exec", dont_inherit=True)
    destination.mkdir(parents=True)
    for name, code in modules.items():
        with (destination / name).open("xb") as out:
            out.write(code.encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.release, args.destination)
