"""Compile qualified SM120 rule, observer and token kernels in an empty output directory."""
from argparse import ArgumentParser
import ctypes as c
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "cuda"


def sha(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def compile_nvrtc(lib, source, options, output):
    handle = c.c_void_p()
    def check(code):
        if code:
            raise RuntimeError(f"NVRTC returned {code}")
    check(lib.nvrtcCreateProgram(c.byref(handle), source.read_bytes(), source.name.encode(), 0, None, None))
    try:
        opts = (c.c_char_p * len(options))(*(v.encode() for v in options))
        rc = lib.nvrtcCompileProgram(handle, len(opts), opts)
        size = c.c_size_t()
        if rc:
            check(lib.nvrtcGetProgramLogSize(handle, c.byref(size)))
            buf = c.create_string_buffer(size.value)
            check(lib.nvrtcGetProgramLog(handle, buf))
            raise RuntimeError(buf.value.decode(errors="replace"))
        check(lib.nvrtcGetCUBINSize(handle, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(handle, buf))
        output.write_bytes(buf.raw)
    finally:
        check(lib.nvrtcDestroyProgram(c.byref(handle)))


def build(inputs, output, nvrtc, nvcc):
    inputs = inputs.resolve()
    expected = json.loads((ROOT / "inputs.json").read_text())
    for relative, digest in expected.items():
        if sha(inputs / relative) != digest:
            raise ValueError(f"CUDA build input mismatch: {relative}")
    lib = c.CDLL(str(nvrtc))
    major, minor = c.c_int(), c.c_int()
    if sha(nvrtc) != "c673cf3b5099d83b98a388a2bb21e5d6f481be3c4bb956e2d74c39cb714d8c63":
        raise ValueError("unexpected NVRTC library")
    if lib.nvrtcVersion(c.byref(major), c.byref(minor)) or (major.value, minor.value) != (13, 2):
        raise ValueError("full480 needs NVRTC 13.2")
    compact = inputs / "dependency-snapshot/devicecompact141"
    flex = inputs / "dependency-snapshot/deviceflex141"
    deck = inputs / "deck"
    continuation = deck / "continuation-simulator"
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "deck"
        stage.mkdir()
        for kind, generated in [("observer", compact / "generated"), ("rules", flex / "generated")]:
            dirs = ([continuation, continuation / "include"] if kind == "rules" else [])
            dirs.extend([flex, generated, generated / "include", compact, ROOT, deck])
            options = ["-I"+str(p) for p in dirs] + ["--std=c++17","--gpu-architecture=sm_120",
                "--device-as-default-execution-space","--fmad=false","--generate-line-info",
                "--display-error-number","--diag-suppress=177","-DSTS_FULL480_DECK=1"]
            compile_nvrtc(lib, ROOT / (kind + "_entry.cu"), options, stage / (kind + ".cubin"))
        subprocess.run([str(nvcc), "-std=c++17", "-arch=sm_120", "--fmad=false", "-DSTS_FULL480_DECK=1",
                        "--cubin", "-I"+str(deck), str(ROOT/"token_builder.cu"), "-o",
                        str(stage/"token_builder.cubin")], check=True)
        files = {f.name: sha(f) for f in sorted(stage.glob("*.cubin"))}
        (stage/"build.json").write_text(json.dumps(dict(format="sts2.cuda/1", files=files,
            inputs=sha(ROOT/"inputs.json"), nvrtc=sha(nvrtc),
            sources={name: sha(ROOT/name) for name in ("rules_entry.cu","observer_entry.cu","token_builder.cu",
                "native/include/state_codec.h","public_action.h","deck_inputs.cuh","split_targets.cuh")},
            nvcc_version=subprocess.check_output([str(nvcc), "--version"], text=True).strip()), indent=2)+"\n")
        stage.rename(output)
    print(json.dumps(files))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ["inputs", "output", "nvrtc", "nvcc"]:
        p.add_argument(name, type=Path)
    a = p.parse_args()
    build(a.inputs, a.output, a.nvrtc, a.nvcc)
