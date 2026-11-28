"""Build an instrumented native engine and check shared rule execution on recorded GPU frames."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
COUNTS = ("frames", "rows", "actions", "transitions", "checked_words", "nonportable")


def insert_once(source, marker, augmented):
    if source.count(marker) != 1:
        raise ValueError(f"unexpected native definition for {marker!r}")
    return source.replace(marker, augmented)


def instrument(game):
    include = game / "include"
    (include / "rule_access.h").write_text(
        "#pragma once\nnamespace rule_access { inline thread_local unsigned used = 0; }\n"
    )
    rng = include / "game/Random.h"
    counter = "        std::int32_t counter;"
    tracked = insert_once(rng.read_text(), counter, counter + """
        std::int32_t ruleReadCounter() const { rule_access::used |= 1; return counter; }
        Random(const Random& rhs) : counter(rhs.counter), seed0(rhs.seed0), seed1(rhs.seed1) {
            rule_access::used |= 1;
        }
        Random& operator=(const Random& rhs) {
            rule_access::used |= 1;
            counter = rhs.counter; seed0 = rhs.seed0; seed1 = rhs.seed1;
            return *this;
        }
""")
    for signature in ("std::uint64_t nextLong() {", "void setCounter(int targetCounter) {"):
        tracked = insert_once(tracked, signature, signature + "\n            rule_access::used |= 1;")
    rng.write_text('#include "rule_access.h"\n' + tracked)

    manager = include / "combat/CardManager.h"
    marker = "        int handNormalityCount = 0;"
    pile_readers = """
        auto& ruleReadDrawPile() { rule_access::used |= 2; return drawPile; }
        const auto& ruleReadDrawPile() const { rule_access::used |= 2; return drawPile; }
"""
    manager.write_text('#include "rule_access.h"\n' + insert_once(manager.read_text(), marker, pile_readers + marker))
    changed = {}
    for path in sorted([*(game / "src").rglob("*.cpp"), *include.rglob("*.h")]):
        if path in (rng, manager):
            continue
        source = path.read_text(encoding="utf8")
        if re.search(r"\b(?:seed0|seed1)\b", source):
            raise ValueError(f"untraced direct RNG seed access in {path.name}")
        # Every row in a group has the same pile length. References, iterators,
        # mutations and element reads conservatively depend on the ordered pile.
        tracked, piles = re.subn(r"\bdrawPile\b(?!\s*\.\s*(?:size|empty)\s*\()", "ruleReadDrawPile()", source)
        tracked, counters = re.subn(r"\b(\w+Rng)\.counter\b", r"\1.ruleReadCounter()", tracked)
        if piles or counters:
            path.write_text(tracked, encoding="utf8")
            changed[path.relative_to(game).as_posix()] = (piles, counters)
    return changed


def build(directory):
    for name in ("include", "src", "vendor"):
        shutil.copytree(ROOT / "game" / name, directory / "game" / name)
    changed = instrument(directory / "game")
    config = (ROOT / "CMakeLists.txt").read_text().split("add_executable(sts-replay", 1)[0]
    source = Path(__file__).with_name("training_rule_worlds.cpp")
    shutil.copy2(source, directory / source.name)
    config += f"""
add_executable(check_rule_worlds training_rule_worlds.cpp)
target_include_directories(check_rule_worlds PRIVATE "{ROOT.as_posix()}/cuda" "{ROOT.as_posix()}/cuda/native/include")
target_link_libraries(check_rule_worlds PRIVATE sts_game)
"""
    (directory / "CMakeLists.txt").write_text(config)
    env = os.environ.copy()
    if os.name == "nt" and shutil.which("g++") and not env.get("CXX"):
        # The frozen native sources rely on iostream in the MinGW build.
        env.update(CXX="g++", CXXFLAGS=(env.get("CXXFLAGS", "") + " -include iostream").strip())
        if shutil.which("ninja"):
            env.setdefault("CMAKE_GENERATOR", "Ninja")
    output = directory / "build"
    for args in (["-S", str(directory), "-B", str(output), "-DCMAKE_BUILD_TYPE=Release"],
                 ["--build", str(output), "--config", "Release", "--target", "check_rule_worlds", "--parallel", "6"]):
        subprocess.run(["cmake", *args], check=True, env=env)
    binary = "check_rule_worlds.exe" if os.name == "nt" else "check_rule_worlds"
    candidates = (output / binary, output / "Release" / binary)
    return next(exe for exe in candidates if exe.is_file()), changed


def check(binary, frames, mode):
    with gzip.open(frames, "rb") as source, tempfile.TemporaryFile() as report:
        with subprocess.Popen([str(binary), mode], stdin=subprocess.PIPE, stdout=report) as proc:
            try:
                shutil.copyfileobj(source, proc.stdin, length=1 << 20)
            except BrokenPipeError:
                pass
            finally:
                proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"{mode} disagreed with the GPU capture in {frames.name}")
        report.seek(0)
        stats = {key: int(val) for key, val in (line.decode().split() for line in report)}
    if not stats.get("rows") or stats["rows"] != stats["native_rows"] + stats.get("shared_rows", 0):
        raise ValueError(f"incomplete accounting for {frames.name}")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frames", type=Path, nargs="+", help="gzip files captured from packed_apply_selected")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="sts-rule-worlds-") as folder:
        binary, changed = build(Path(folder))
        for frames in args.frames:
            control = check(binary, frames, "control")
            shared = check(binary, frames, "shared")
            if any(control[key] != shared[key] for key in COUNTS):
                raise ValueError(f"different control and shared work in {frames.name}")
            with frames.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            print(json.dumps(dict(file=frames.name, sha256=sha, control=control, shared=shared,
                                  instrumented_sites=changed)), flush=True)


if __name__ == "__main__":
    main()
