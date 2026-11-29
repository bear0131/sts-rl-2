"""Build a standalone four-step experiment from a configured native sampler build.

The normal CMake target, its cubins and its source tree are never modified.
On Linux: python build_fixed_student_benchmark.py SOURCE BUILD NEW_DIRECTORY
"""
import argparse
from pathlib import Path
import shlex
import subprocess


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"sampler source no longer matches: {old}")
    return source.replace(old, new)


def build(source, configured, out):
    out.mkdir()
    production = source / "src"
    main = (production / "branch_packet.cpp").read_text()
    graph = (production / "student_graph.h").read_text()
    search = (production / "student_search.inc").read_text()
    graph = replace_once(graph, "F score) {", "F score, bool attach) {")
    graph = replace_once(graph, "body.child(tile->graph.raw_cuda_graph());",
                         "if (attach) body.child(tile->graph.raw_cuda_graph());")
    setup = r"""
    static_assert(offsetof(SearchLeaf, rng) == 0 && studentButtons < 255);
    require(real.window.limit == 4, "fixed-action experiment is limited to four steps");
    auto setting = [](const char *name) -> std::string {
        auto p = std::getenv(name);
        require(p && *p, name);
        return p;
    };
    const auto mode = setting("STS_EXPERIMENT_MODE");
    require(mode == "record" || mode == "control" || mode == "fixed" || mode == "direct", "unknown benchmark mode");
    const bool recording = mode == "record";
    Module probe(setting("STS_EXPERIMENT_CUBIN").c_str());
    const auto tapeFile = setting("STS_EXPERIMENT_TAPE");
    const size_t tapeSize = size_t(leaves) * real.window.limit * 200;
    std::vector<unsigned char> frozen(tapeSize);
    if (!recording) {
        std::ifstream input(tapeFile, std::ios::binary);
        require(bool(input.read(reinterpret_cast<char *>(frozen.data()), tapeSize)) &&
                input.peek() == EOF, "wrong size or missing fixed student actions");
    }
    const auto tape = mem.upload(frozen);
    """
    search = replace_once(search, "    std::vector<at::Tensor> tileStorage;", setup + "\n    std::vector<at::Tensor> tileStorage;")
    search = replace_once(search, "x, mask, tile);\n            });", "x, mask, tile);\n            }, mode != \"fixed\");")
    direct = r"""
            if (mode == "direct") {
                probe.runOn(s, "fixed_ready_choices", (batch + 3) / 4, 128, queues.student, queues.studentNext,
                            queues.rules, queues.ruleNext, queues.shards, progress, pageButtons, real.window.position,
                            tape, cap, leaves, real.window.limit, work, batch);
                return;
            }
    """
    clear = "            check(cuMemsetD8Async(visible"
    search = replace_once(search, clear, direct + "\n" + clear)
    groups = "        for (int group = 0; group < studentGroups; ++group) {"
    search = replace_once(search, groups, groups + '\n            if (mode == "direct") break;')
    hook = r"""
                probe.runOn(s, "fixed_student_choices", tile.rows, 128, tileRows, logits, progress,
                            real.window.position, tape, int(recording), leaves, real.window.limit,
                            int(sizeof(StudentRow)), int(offsetof(StudentRow, task)), int(offsetof(StudentRow, owner)),
                            int(offsetof(StudentRow, legal)), int(sizeof(SearchLeaf)), int(offsetof(SearchLeaf, depth)),
                            int(studentButtons));
    """
    search = replace_once(search, '                live.runOn(s, "rollout_student_choose_tile",',
                          hook + '\n                live.runOn(s, "rollout_student_choose_tile",')
    search = replace_once(search, "    for (;;) {", """    check(cuCtxSynchronize(), "initialize experiment");
    const auto queueBegin = std::chrono::steady_clock::now();
    for (;;) {""")
    search = replace_once(search, "    rules.finish();", """    rules.finish();
    std::cout << "queue_seconds=" << std::chrono::duration<double>(
        std::chrono::steady_clock::now() - queueBegin).count() << std::endl;""")
    audit = r"""
    check(cuMemcpyDtoH(frozen.data(), tape, tapeSize), "check fixed action consumption");
    const auto remainingEntries = std::count_if(frozen.begin(), frozen.end(), [](unsigned char b) {return b != 0;});
    require(static_cast<Word>(remainingEntries) == (recording ? studentDecisions : 0), "incomplete fixed action table");
    if (recording) {
        std::ofstream output(tapeFile, std::ios::binary);
        output.write(reinterpret_cast<const char *>(frozen.data()), tapeSize);
        output.close();
        require(bool(output), "failed to save fixed actions");
    }
    std::cout << "mode=" << mode << " remaining_tape_entries=" << remainingEntries << std::endl;
    """
    search = replace_once(search, "    return result;", audit + "\n    return result;")
    for name, contents in [("branch_packet.cpp", main), ("student_search.inc", search), ("student_graph.h", graph)]:
        (out / name).write_text(contents)
    gpu_source = Path(__file__).with_name("native_student_tape.cu")
    subprocess.run([configured / "sts-compile-rollout", gpu_source, out / "tape.cubin", "sm_120", source / "cuda"], check=True)
    target = configured / "CMakeFiles/sts-branch-packet.dir"
    flags = {}
    for line in (target / "flags.make").read_text().splitlines():
        if " = " in line:
            key, val = line.split(" = ", 1)
            flags[key] = shlex.split(val)
    link = shlex.split((target / "link.txt").read_text())
    obj = out / "fixed.o"
    subprocess.run([link[0], "-I", source / "cuda", "-I", production, *flags["CXX_DEFINES"],
                    *flags["CXX_INCLUDES"], *flags["CXX_FLAGS"], "-c", out / "branch_packet.cpp", "-o", obj], check=True)
    old_object = "CMakeFiles/sts-branch-packet.dir/src/branch_packet.cpp.o"
    link[link.index(old_object)] = str(obj)
    link[link.index("-o") + 1] = str(out / "sample")
    subprocess.run(link, cwd=configured, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "configured", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    build(args.source.resolve(), args.configured.resolve(), args.out.resolve())
