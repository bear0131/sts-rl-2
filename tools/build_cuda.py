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


def compile_nvrtc(lib, source, options, output, *, lto=False):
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
        get_size = lib.nvrtcGetLTOIRSize if lto else lib.nvrtcGetCUBINSize
        get_code = lib.nvrtcGetLTOIR if lto else lib.nvrtcGetCUBIN
        check(get_size(handle, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(get_code(handle, buf))
        output.write_bytes(buf.raw)
    finally:
        check(lib.nvrtcDestroyProgram(c.byref(handle)))


def search_rule_overlay(continuation, directory):
    """Drop the host simulator's process-wide debug checksum in GPU searches."""
    relative = Path("src/combat/BattleContext.cpp")
    original = (continuation / relative).read_text(encoding="utf8")
    increment = "    sum.fetch_add(1, std::memory_order_relaxed);"
    if original.count(increment) != 1:
        raise ValueError("unexpected simulator debug checksum")
    destination = directory / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(original.replace(increment, "", 1), encoding="utf8")
    return directory


def queued_search_overlay(continuation, directory):
    """Eliminate temporary callable copies on the device action queue."""
    battle = directory / "src/combat/BattleContext.cpp"
    source = battle.read_text(encoding="utf8")
    moved = "std::move(actionQueue.popFront())"
    if source.count(moved) != 2:
        raise ValueError("unexpected queue pop")
    battle.write_text(source.replace(moved, "actionQueue.popFront()"), encoding="utf8")
    relative = Path("include/combat/ActionQueue.h")
    queue = (continuation / relative).read_text(encoding="utf8")
    for operation, index in (("pushFront", "front"), ("pushBack", "back")):
        argument = f"{operation}(Action a)"
        assignment = f"callback({index}) = std::move(a.actFunc);"
        if queue.count(argument) != 2 or queue.count(assignment) != 1:
            raise ValueError(f"unexpected queue implementation for {operation}")
        queue = queue.replace(argument, f"{operation}(const Action &a)")
        queue = queue.replace(assignment, f"callback({index}) = a.actFunc;")
        growth = f"::{operation}(const Action &a) {{\n        if (size == getCapacity()) grow();"
        if queue.count(growth) != 1:
            raise ValueError("unexpected queue growth")
        # Growth can relocate stored callbacks. Copy the input first on that rare path.
        queue = queue.replace(growth, f"::{operation}(const Action &a) {{\n"
                              f"        if (size == getCapacity()) {{ Action saved(a); grow(); {operation}(saved); return; }}")
    dest = directory / relative
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("#define STS_SEARCH_QUEUE_DIRECT_COPY 1\n" + queue, encoding="utf8")
    return dest.parents[1]


def build(inputs, output, nvrtc, nvcc, *, training_battle=False):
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
            dirs = ([search_rule_overlay(continuation, Path(tmp) / "rules-include"),
                     continuation, continuation / "include"] if kind == "rules" else [])
            if kind == "rules":
                dirs.insert(0, queued_search_overlay(continuation, Path(tmp) / "rules-include"))
            dirs.extend([flex, generated, generated / "include", compact, ROOT, deck])
            if training_battle:
                from training_battle import overlay, small_world, logical_codec, write

                combat = continuation if kind == "rules" else generated
                directory = Path(tmp) / ("training-" + kind)
                queue = dirs[0] if kind == "rules" else generated / "include"
                factories = overlay(combat, directory, (queue / "combat/ActionQueue.h").read_text(),
                                    card_header=generated / "include/combat/CardManager.h",
                                    battle_source=dirs[1] / "src/combat/BattleContext.cpp" if kind == "rules" else None)
                if kind == "observer":
                    observer_factories = factories
                    write(directory / "state_codec.h", logical_codec((compact / "state_codec.h").read_text()))
                else:
                    if factories != observer_factories:
                        raise ValueError("Rule and observer effect opcodes differ")
                    write(directory / "small_redeterminize.cuh", small_world((generated / "small_redeterminize.cuh").read_text()))
                    write(directory / "training_state_codec.h", logical_codec((ROOT / "native/include/state_codec.h").read_text()))
                dirs.insert(0, directory)
            options = ["-I"+str(p) for p in dirs] + ["--std=c++17","--gpu-architecture=sm_120",
                "--device-as-default-execution-space","--fmad=false","--generate-line-info",
                "--display-error-number","--diag-suppress=177","-DSTS_FULL480_DECK=1"]
            if training_battle:
                options.append("-DSTS_TRAINING_BATTLE=1")
            compile_nvrtc(lib, ROOT / (kind + "_entry.cu"), options, stage / (kind + ".cubin"))
        subprocess.run([str(nvcc), "-std=c++17", "-arch=sm_120", "--fmad=false", "-DSTS_FULL480_DECK=1",
                        "--cubin", "-I"+str(deck), str(ROOT/"token_builder.cu"), "-o",
                        str(stage/"token_builder.cubin")], check=True)
        loop = stage / "libsts_device_loop.so"
        subprocess.run([str(nvcc), "-std=c++17", "-arch=sm_120", "-O3", "--shared", "-Xcompiler=-fPIC",
                        str(ROOT / "device_loop.cu"), "-o", str(loop)], check=True)
        files = {f.name: sha(f) for f in sorted(stage.iterdir())}
        training_sources = {}
        if training_battle:
            training_sources = {str(p.relative_to(ROOT)): sha(p) for p in (ROOT / "training").glob("*") if p.is_file()}
            training_sources["tools/training_battle.py"] = sha(Path(__file__).with_name("training_battle.py"))
        (stage/"build.json").write_text(json.dumps(dict(format="sts2.cuda/1", files=files,
            training_battle=training_battle, training_sources=training_sources, inputs=sha(ROOT/"inputs.json"), nvrtc=sha(nvrtc),
            sources={name: sha(ROOT/name) for name in ("rules_entry.cu","observer_entry.cu","token_builder.cu",
                "device_loop.cu","native/include/state_codec.h","public_action.h","deck_inputs.cuh","split_targets.cuh",
                "training/normal_actions.cuh")},
            nvcc_version=subprocess.check_output([str(nvcc), "--version"], text=True).strip()), indent=2)+"\n")
        stage.rename(output)
    print(json.dumps(files))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ["inputs", "output", "nvrtc", "nvcc"]:
        p.add_argument(name, type=Path)
    p.add_argument("--training-battle", action="store_true")
    a = p.parse_args()
    build(a.inputs, a.output, a.nvrtc, a.nvcc, training_battle=a.training_battle)
