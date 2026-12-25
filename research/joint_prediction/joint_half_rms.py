"""Build a separate SM120 RMS library for the joint FP16 residual stream."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

SOURCE = "5b313d92c4903f1e755cbcf23d2bdeeed8aa138426761acaad1e06a069808b2e"


def port(raw: bytes) -> str:
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("Unexpected 384-wide RMS implementation")
    code = raw.decode()
    for old, new in (("cuda_bf16.h", "cuda_fp16.h"), ("__nv_bfloat16", "__half"),
                     ("__float2bfloat16_rn", "__float2half_rn"),
                     ("__bfloat162float", "__half2float"), ("BF16", "FP16")):
        if old not in code:
            raise ValueError(old)
        code = code.replace(old, new)
    if "bfloat" in code or "bf16" in code.lower():
        raise ValueError("Incompatible RMS type")
    return code


def build(src: Path, dst: Path, nvcc: Path) -> Path:
    code = port(src.read_bytes())
    dst.mkdir(exist_ok=False)
    cu = dst / "rms384_half.cu"
    lib = dst / "warp384_half.so"
    cu.write_text(code)
    subprocess.run([str(nvcc), "-arch=sm_120", "-O3", "-std=c++17", "-shared",
                    "-Xcompiler", "-fPIC", str(cu), "-o", str(lib)], check=True)
    loaded = ctypes.CDLL(str(lib))
    for symbol in ("launch_rms384_fwd", "launch_rms384"):
        getattr(loaded, symbol)
    return lib
