"""Compile the native container ABI on the active GPU and exercise long container lifetimes."""
import argparse
import ctypes
import json
from pathlib import Path
import shutil
import sys
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from build_cuda import compile_nvrtc, sha
from check_training_program_gpu import Module
from sts2.search.run_device import initialize
from training_container_storage import install
from training_rule_program import emit


def run(inputs, nvrtc):
    cuda = ROOT / "cuda"
    for name, expected in json.loads((cuda / "inputs.json").read_text()).items():
        if sha(inputs / name) != expected:
            raise ValueError(f"unexpected native input {name}")
    flex = inputs / "dependency-snapshot/deviceflex141"
    compact = inputs / "dependency-snapshot/devicecompact141"
    generated = flex / "generated"
    deck = inputs / "deck"
    major, minor = torch.cuda.get_device_capability()
    initialize()
    report = dict(device=torch.cuda.get_device_name(), capability=[major, minor], compiler=sha(nvrtc))
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        program, game = path / "program", path / "game"
        for name in ("include", "src"):
            shutil.copytree(generated / name, game / name, dirs_exist_ok=True)
            shutil.copytree(deck / "continuation-simulator" / name, game / name, dirs_exist_ok=True)
        emit(game, program, flat=True, plain=True)
        paths = [program, game, game / "include", flex, generated, generated / "include",
                 compact, cuda, deck, Path(__file__).parent]
        flags = ["-I" + str(p) for p in paths] + [
            "--std=c++17", f"--gpu-architecture=sm_{major}{minor}", "--device-as-default-execution-space",
            "--fmad=false", "--diag-suppress=177", "-DSTS_FULL480_DECK=1", "-DSTS_TRAINING_BATTLE=1",
            "-DSTS_FLAT_RULES=1", "-DSTS_PLAIN_DECISION=1"]
        source = path / "containers.cu"
        layout = """#include "device_std.h"
#include "combat/BattleContext.h"
#include "sim/search/Action.h"
extern "C" __global__ void layout(int *out) {
    out[0] = sizeof(sts::BattleContext);
    out[1] = sizeof(std::vector<sts::search::Action>);
    out[2] = sizeof(sts::Action);
}
"""
        for variant in ("regular", "compact"):
            if variant == "compact":
                install(program, game, flex)
            source.write_text(layout + ('#include "training_container_regression.cuh"\n' if variant == "compact" else ""))
            binary = path / (variant + ".cubin")
            compile_nvrtc(ctypes.CDLL(str(nvrtc)), source, flags, binary)
            names = ["layout", "check_container_growth"] if variant == "compact" else ["layout"]
            module = Module(binary, names)
            try:
                def launch(name, cells, blocks):
                    result = torch.full((cells,), -1, dtype=torch.int32, device="cuda")
                    module.launch(name, [result], grid=blocks, threads=1)
                    return result.tolist()
                report[variant] = dict(layout=launch("layout", 3, 1), binary=sha(binary))
                if variant == "compact":
                    errors = launch("check_container_growth", 6, 6)
                    if any(errors):
                        raise AssertionError(("action/card/relic/power/count/bomb", errors))
                    report["growth"] = errors
            finally:
                module.close()
    old, new = (report[name]["layout"] for name in ("regular", "compact"))
    assert 0 < new[0] < old[0] and 0 < new[1] < old[1] and new[2] == old[2]
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("nvrtc", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    result = json.dumps(run(a.inputs.resolve(), a.nvrtc.resolve()), indent=2)
    if a.output:
        a.output.write_text(result + "\n")
    print(result)
