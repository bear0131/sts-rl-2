"""Build the two native sampler modules from the pinned simulator inputs."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from build_cuda import queued_search_overlay, search_rule_overlay, sha
from training_rule_program import emit

ROOT = Path(__file__).resolve().parents[1]


def build(inputs, output, compiler, architecture, student_modules=None):
    manifest = json.loads((ROOT / "cuda/inputs.json").read_bytes())
    for name, expected in manifest.items():
        if sha(inputs / name) != expected:
            raise ValueError(f"simulator input differs from the manifest: {name}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".native-build-") as temp:
        stage = Path(temp)
        result = stage / "modules"
        result.mkdir()
        flex = inputs / "dependency-snapshot/deviceflex141"
        compact = inputs / "dependency-snapshot/devicecompact141"
        generated = flex / "generated"
        deck = inputs / "deck"
        continuation = deck / "continuation-simulator"
        game = stage / "game"
        for name in ("src", "include"):
            shutil.copytree(generated / name, game / name, dirs_exist_ok=True)
            shutil.copytree(continuation / name, game / name, dirs_exist_ok=True)
        patched = search_rule_overlay(continuation, stage / "base")
        queued_search_overlay(game, patched)
        shutil.copyfile(patched / "src/combat/BattleContext.cpp", game / "src/combat/BattleContext.cpp")
        shutil.copyfile(patched / "include/combat/ActionQueue.h", game / "include/combat/ActionQueue.h")
        program = stage / "program"
        emit(game, program, flat=True, plain=True)
        cuda = ROOT / "cuda"
        subprocess.run(
            [
                compiler,
                cuda / "training/live_entry.cu",
                result / "live.cubin",
                architecture,
                program,
                game,
                game / "include",
                flex,
                generated,
                generated / "include",
                compact,
                cuda,
                deck,
            ],
            check=True,
        )
        subprocess.run(
            [
                compiler,
                cuda / "training/room_entry.cu",
                result / "room.cubin",
                architecture,
                "--rooms",
                cuda,
                ROOT / "game",
                ROOT / "game/include",
                flex,
            ],
            check=True,
        )
        if student_modules is None:
            from build_packed_student import build as compile_student
            compile_student(result / "packed-student", 410, architecture)
        else:
            spec = json.loads((student_modules / "target.json").read_bytes())
            if spec.get("version") != 2 or spec["architecture"] != architecture or spec["prefix_capacity"] != 410:
                raise ValueError("student module target differs from the sampler")
            shutil.copytree(student_modules, result / "packed-student")
        result.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--compiler", default="sts-compile-rollout")
    parser.add_argument("--architecture", default="sm_120")
    parser.add_argument("--student-modules", type=Path, help="use a previously compiled packed student directory")
    args = parser.parse_args()
    build(args.inputs.resolve(), args.output.resolve(), args.compiler, args.architecture, args.student_modules)
