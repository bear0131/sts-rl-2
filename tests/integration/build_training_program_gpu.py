"""Compile the complete engine and independent training rules as SM120 device objects."""
import argparse
import ctypes as c
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from build_cuda import compile_nvrtc, search_rule_overlay, sha
from training_battle import replace_once, write
from training_rule_program import emit


def link(library, objects, output, lto):
    lib = c.CDLL(str(library))
    fn = lambda name: getattr(lib, "__nvJitLink" + name + "_13_2")
    handle = c.c_void_p()
    flags = [b"-arch=sm_120"] + ([b"-lto", b"-fma=0"] if lto else [])
    options = (c.c_char_p * len(flags))(*flags)
    def check(code):
        if code:
            size = c.c_size_t()
            fn("GetErrorLogSize")(handle, c.byref(size))
            buf = c.create_string_buffer(max(1, size.value))
            fn("GetErrorLog")(handle, buf)
            raise RuntimeError(f"device link {code}: {buf.value.decode()}")
    check(fn("Create")(c.byref(handle), len(options), options))
    try:
        for obj in objects:
            check(fn("AddFile")(handle, 3 if lto else 1, str(obj).encode()))
        check(fn("Complete")(handle))
        size = c.c_size_t()
        check(fn("GetLinkedCubinSize")(handle, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(fn("GetLinkedCubin")(handle, buf))
        output.write_bytes(buf.raw)
    finally:
        fn("Destroy")(c.byref(handle))


def build(inputs, out, nvrtc, jitlink, reference, lto, boundaries=False):
    cuda = ROOT / "cuda"
    for name, expected in json.loads((cuda / "inputs.json").read_text()).items():
        if sha(inputs / name) != expected:
            raise ValueError(f"wrong CUDA input: {name}")
    flex = inputs / "dependency-snapshot/deviceflex141"
    compact = inputs / "dependency-snapshot/devicecompact141"
    generated = flex / "generated"
    deck = inputs / "deck"
    continuation = deck / "continuation-simulator"
    out.mkdir(parents=True, exist_ok=True)
    game = out / "game"
    for name in ("include", "src"):
        shutil.copytree(generated / name, game / name, dirs_exist_ok=True)
        shutil.copytree(continuation / name, game / name, dirs_exist_ok=True)
    overlay = search_rule_overlay(continuation, out / "base")
    shutil.copy(overlay / "src/combat/BattleContext.cpp", game / "src/combat")
    program = out / "program"
    if not reference:
        emit(game, program)
    dirs = [program, game, game / "include", flex, generated, generated / "include",
            compact, cuda, deck, Path(__file__).parent]
    flags = ["-I" + str(p) for p in dirs] + ["--std=c++17", "--gpu-architecture=sm_120",
             "--device-as-default-execution-space", "--fmad=false", "--generate-line-info",
             "--diag-suppress=177", "-DSTS_FULL480_DECK=1"]
    if not reference:
        flags += ["--relocatable-device-code=true", "-DSTS_TRAINING_BATTLE=1"]
    if lto:
        flags.append("--dlink-time-opt")
    begin = (game / "src/sim/search/Action.cpp").read_text().split(
        "void search::Action::execute(BattleContext &bc) const {", 1)[1].split("\n}", 1)[0]
    begin = begin.split("#endif", 1)[1]
    begin = begin.replace("*this", "a").replace("getActionType()", "a.getActionType()").replace(
        "getSourceIdx()", "a.getSourceIdx()").replace("getTargetIdx()", "a.getTargetIdx()").replace("return;", "return false;")
    begin = replace_once(begin, "    bc.executeActions();", "    return true;")
    full = (cuda / "rules_entry.cu").read_text().split("#ifdef STS_TRAINING_BATTLE", 1)[0]
    full += ('\n#include "native/include/state_codec.h"\n#include "sim/search/CombatChoices.h"\n#include "split_targets.cuh"\nusing sts::search::ActionType;\n'
             'static bool beginNative(const sts::search::Action &a, sts::BattleContext &bc) {' + begin +
             '\n}\n#include "training_program_gpu.cuh"\n')
    if boundaries:
        full += '#include "training_boundary_gpu.cuh"\n'
    complete = out / "complete.cu"
    write(complete, full)
    lib = c.CDLL(str(nvrtc))
    if reference:
        if lto:
            compile_nvrtc(lib, complete, flags, out / "complete.ltoir", lto=True)
            link(jitlink, [out / "complete.ltoir"], out / "reference.cubin", True)
            return
        compile_nvrtc(lib, complete, flags, out / "reference.cubin")
        return
    fast = out / "advance.cu"
    write(fast, '#include "device_std.h"\n#include "training_program.cpp"\n'
          'extern "C" __global__ void corpus_advance(sts::BattleContext *b, int *status, int n) {\n'
          '    const int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
          '    if (i >= n || !status[i]) return;\n'
          '    training_battle::Program program;\n'
          '    if (training_battle::advance(b[i], program)) status[i] = 0;\n}\n')
    if boundaries:
        with fast.open("a") as f:
            f.write("bool advanceProgram(sts::BattleContext& b) { training_battle::Program rules; "
                    "return training_battle::advance(b, rules); }\n")
    suffix = ".ltoir" if lto else ".o"
    for src in (fast, complete):
        print(f"compiling {src.name}", flush=True)
        compile_nvrtc(lib, src, flags, src.with_suffix(suffix), lto=lto)
    link(jitlink, [fast.with_suffix(suffix), complete.with_suffix(suffix)], out / "program.cubin", lto)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "out", "nvrtc", "jitlink"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--lto", action="store_true")
    parser.add_argument("--boundaries", action="store_true")
    opts = parser.parse_args()
    build(opts.inputs.resolve(), opts.out.resolve(), opts.nvrtc, opts.jitlink, opts.reference, opts.lto, opts.boundaries)
