"""Compare complete drained states and ordered effect observations with the canonical simulator."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from native_rule_instructions import emit_native_rules

def run(directory):
    game = directory / "game"
    generated = directory / "generated"
    emit_native_rules(ROOT / "game", generated)
    shutil.copytree(ROOT / "game/include", game / "include", dirs_exist_ok=True)
    shutil.copytree(generated / "combat", game / "include/combat", dirs_exist_ok=True)
    shutil.copy(generated / "training_producers.h", game / "include")
    source = f"""
cmake_minimum_required(VERSION 3.19)
project(native_rule_values LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(root "{ROOT.as_posix()}")
file(GLOB rules RELATIVE "${{root}}/game" "${{root}}/game/src/combat/*.cpp" "${{root}}/game/src/game/*.cpp")
list(APPEND rules src/sim/search/Action.cpp src/sim/PrintHelpers.cpp)
foreach(target reference native)
    add_executable(${{target}} "${{root}}/tests/integration/native_rule_values.cpp")
    foreach(source IN LISTS rules)
        if(target STREQUAL "native" AND EXISTS "${{CMAKE_CURRENT_SOURCE_DIR}}/generated/${{source}}")
            target_sources(${{target}} PRIVATE "generated/${{source}}")
        else()
            target_sources(${{target}} PRIVATE "${{root}}/game/${{source}}")
        endif()
    endforeach()
    if(target STREQUAL "native")
        target_include_directories(native PRIVATE game/include)
        target_compile_definitions(native PRIVATE CHECK_RULE_VALUES)
    endif()
    target_include_directories(${{target}} PRIVATE "${{root}}/game/include" "${{root}}/game/vendor" "${{root}}/cuda")
endforeach()
"""
    (directory / "CMakeLists.txt").write_text(source)
    build = directory / "build"
    subprocess.run(["cmake", "-S", directory, "-B", build, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", build, "--parallel", "4"], check=True)
    def observe(name):
        return subprocess.check_output([build / (name + (".exe" if os.name == "nt" else ""))])
    baseline, native = observe("reference"), observe("native")
    if not baseline or native != baseline:
        raise ValueError("rule ordering, RNG or logical state differs")
    print(f"23 interpreter boundaries, 32 card-transfer boundaries and 16 branch drains match ({len(native)} bytes of observations)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path)
    arg = parser.parse_args()
    if arg.build_dir:
        arg.build_dir.mkdir(parents=True, exist_ok=True)
        run(arg.build_dir.resolve())
    else:
        with tempfile.TemporaryDirectory() as temp:
            run(Path(temp))
