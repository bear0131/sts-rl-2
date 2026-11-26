"""Build the new observer and playout entry points against the qualified game rules."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

from tools.build_cuda import compile_nvrtc, ROOT


def build(material, nvrtc, output):
    expected = json.loads((ROOT / "inputs.json").read_bytes())
    with tempfile.TemporaryDirectory(dir="/dev/shm") as scratch:
        inp = Path(scratch)
        with tarfile.open(material) as archive:
            for m in archive:
                rel = Path(m.name)
                if rel.parts and rel.parts[0] == "cuda-input":
                    rel = rel.relative_to("cuda-input")
                if m.isfile() and rel.as_posix() in expected:
                    raw = archive.extractfile(m).read()
                    if hashlib.sha256(raw).hexdigest() != expected[rel.as_posix()]:
                        raise ValueError(f"invalid material {rel}")
                    p = inp / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(raw)
        deck = inp / "deck"
        sim = deck / "continuation-simulator"
        flex = inp / "dependency-snapshot/deviceflex141"
        compact = inp / "dependency-snapshot/devicecompact141"
        includes = (
            ROOT,
            sim,
            sim / "include",
            flex,
            flex / "generated",
            flex / "generated/include",
            compact,
            deck,
        )
        options = ["-I" + str(p) for p in includes] + [
            "--std=c++17",
            "--gpu-architecture=sm_120",
            "--device-as-default-execution-space",
            "--fmad=false",
            "--generate-line-info",
            "--display-error-number",
            "--diag-suppress=177",
            "-DSTS_FULL480_DECK=1",
        ]
        tmp = output.with_suffix(".tmp")
        compile_nvrtc(ctypes.CDLL(str(nvrtc)), ROOT / "token_wave.cu", options, tmp)
        tmp.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("material", "nvrtc", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    build(a.material, a.nvrtc, a.output)
