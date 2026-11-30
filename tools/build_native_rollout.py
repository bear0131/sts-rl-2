"""Build the two native sampler modules from the pinned simulator inputs."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from build_cuda import search_rule_overlay, sha
from native_rule_instructions import emit_native_rules

ROOT = Path(__file__).resolve().parents[1]


def emit_projected_observation(deck, output):
    """Compile the pinned observation schema with the page's immutable candidate list."""
    source = (deck / "compact-observation-device.h").read_text()
    begin = "template <bool IncludePileHistograms = true, typename Output>"
    end = "template <bool IncludePileHistograms = true>\ninline Row pack("
    if source.count(begin) != 1 or source.count(end) != 1:
        raise ValueError("observation schema entry points changed")
    body = source[source.index(begin):source.index(end)]
    for old, new in (
        (begin, "template <bool IncludePileHistograms, typename Output, typename Choices>"),
        ("void packInto(const sts::BattleContext &bc, Output &row)",
         "void packWithChoices(const sts::BattleContext &bc, Output &row, const Choices &choices)"),
        ("    const auto choices = sts::search::combatChoices(bc);\n", ""),
    ):
        if body.count(old) != 1:
            raise ValueError("observation schema candidate input changed")
        body = body.replace(old, new)
    (output / "projected_observation.cuh").write_text(
        "#pragma once\nnamespace compact_leaf {\n" + body + "}\n"
    )


def build(inputs, output, compiler, architecture, student_modules=None, live_flags=(), maxrregcount=80):
    manifest = json.loads((ROOT / "cuda/inputs.json").read_bytes())
    for name, expected in manifest.items():
        if sha(inputs / name) != expected:
            raise ValueError(f"simulator input differs from the manifest: {name}")
    if output.exists():
        raise FileExistsError(output)
    extra_live_flags = list(live_flags)
    if maxrregcount > 0 and not any(flag.startswith("--maxrregcount") for flag in extra_live_flags):
        extra_live_flags.append(f"--maxrregcount={maxrregcount}")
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
        shutil.copyfile(patched / "src/combat/BattleContext.cpp", game / "src/combat/BattleContext.cpp")
        program = stage / "program"
        emit_native_rules(game, program)
        emit_projected_observation(deck, program)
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
                *extra_live_flags,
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
    parser.add_argument("--live-flag", action="append", default=[], help="extra NVRTC flag for live.cubin")
    parser.add_argument("--maxrregcount", type=int, default=80, help="NVRTC register cap for live.cubin (0 disables)")
    args = parser.parse_args()
    build(
        args.inputs.resolve(),
        args.output.resolve(),
        args.compiler,
        args.architecture,
        args.student_modules,
        args.live_flag,
        args.maxrregcount,
    )
