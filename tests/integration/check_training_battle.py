"""Compare the complete combat decision stream on the four round-568 root files."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import training_battle


def build_driver(directory, owned, sampler):
    game = directory / "game"
    for folder in ("include", "src"):
        shutil.copytree(ROOT / "game" / folder, game / folder)
    for sub in ("game/vendor", "src"):
        (directory / sub).symlink_to(ROOT / sub)
    shutil.copy(ROOT / "CMakeLists.txt", directory)
    headers = game / "include"
    codec = (ROOT / "cuda/native/include/state_codec.h").read_text()
    if owned:
        generated = directory / "overlay"
        training_battle.overlay(
            game, generated, (headers / "combat/ActionQueue.h").read_text()
        )
        shutil.copytree(generated / "src", game / "src", dirs_exist_ok=True)
        shutil.copytree(generated / "combat", headers / "combat", dirs_exist_ok=True)
        shutil.copytree(ROOT / "cuda/training", headers / "training")
        codec = training_battle.logical_codec(codec)
    (directory / "state_codec.h").write_text(codec)
    build = directory / "build"
    subprocess.run(
        ["cmake", "-S", directory, "-B", build, "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
    )
    subprocess.run(
        ["cmake", "--build", build, "--target", "sts_game", "--parallel", "8"],
        check=True,
    )
    driver = directory / "replay"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O2",
            "-I" + str(headers),
            "-I" + str(directory),
            "-I" + str(game / "vendor"),
            "-include",
            "combat/BattleContext.h",
            Path(__file__).with_name("training_battle_worlds.cpp"),
            sampler,
            build / "libsts_game.a",
            "-o",
            driver,
        ],
        check=True,
    )
    if owned:
        queue_test = directory / "event-queue"
        subprocess.run(
            ["c++", "-std=c++17", "-fsanitize=address,undefined", "-I" + str(headers),
             "-I" + str(directory), "-I" + str(game / "vendor"),
             Path(__file__).with_name("training_event_queue.cpp"), build / "libsts_game.a",
             "-o", queue_test], check=True,
        )
        subprocess.run([queue_test], check=True)
    return driver


def compare(roots, sampler):
    with tempfile.TemporaryDirectory() as temp:
        reference, candidate = [
            build_driver(Path(temp) / name, owned, sampler)
            for name, owned in (("reference", False), ("candidate", True))
        ]
        with (
            subprocess.Popen([reference, *roots], stdout=subprocess.PIPE) as old,
            subprocess.Popen([candidate, *roots], stdout=subprocess.PIPE) as new,
        ):
            total = 0
            try:
                while True:
                    left, right = old.stdout.read(1 << 20), new.stdout.read(1 << 20)
                    if left != right:
                        raise ValueError(
                            f"Battle streams differ after {total} matching bytes"
                        )
                    if not left:
                        break
                    total += len(left)
                if old.wait() or new.wait():
                    raise RuntimeError("Round-568 battle replay exited early")
            finally:
                for process in (old, new):
                    if process.poll() is None:
                        process.kill()
            print(
                f"Matched {total} bytes of legal actions, logical states and loop counts."
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "roots",
        nargs=4,
        type=Path,
        help="event-roots-r0.bin through event-roots-r3.bin, in order",
    )
    parser.add_argument(
        "--sampler",
        type=Path,
        default=ROOT
        / "runs/local/cuda-input/dependency-snapshot/deviceflex141/generated/src/sim/search/Nosl.cpp",
    )
    args = parser.parse_args()
    compare(args.roots, args.sampler)
