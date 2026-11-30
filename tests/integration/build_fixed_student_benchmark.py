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


def build(source, configured, out, *, check_zone_vectors=False):
    out.mkdir()
    production = source / "src"
    main = (production / "branch_packet.cpp").read_text()
    search = (production / "student_search.inc").read_text()
    setup = r"""
    static_assert(offsetof(SearchLeaf, rng) == 0 && studentButtons < 255);
    require(real.window.limit == 4, "fixed-action experiment is limited to four steps");
    auto setting = [](const char *name) -> std::string {
        auto p = std::getenv(name);
        require(p && *p, name);
        return p;
    };
    const auto mode = setting("STS_EXPERIMENT_MODE");
    const bool auditTargets = mode == "audit-targets";
    require(mode == "record" || mode == "control" || mode == "fixed" || mode == "direct" || auditTargets,
            "unknown benchmark mode");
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
    const auto targetCounts = auditTargets ? mem.allocate(4 * sizeof(Word)) : CUdeviceptr{};
    """
    anchor = "    StudentDeviceGraph packetGraph("
    search = replace_once(search, anchor, setup + "\n" + anchor)
    direct = r"""
            if (mode == "direct") {
                probe.runOn(s, "fixed_ready_choices", (batch + 127) / 128, 128, queues.student,
                            queues.rules, progress, pageButtons, real.window.position,
                            tape, cap, leaves, real.window.limit, work);
                probe.runOn(s, "fixed_retire_choices", 1, 1, queues.student, work);
                return;
            }
    """
    entry = '            live.runOn(s, "rollout_student_inputs",'
    search = replace_once(search, entry, direct + "\n" + entry)
    hook = r"""
                if (mode != "fixed") packed.forward(s, pageInputs, rows);
                if (auditTargets)
                    probe.runOn(s, "count_target_choices", (batch + 127) / 128, 128, frame.tasks, frame.totals,
                            progress, real.window.position, tape, cap, leaves, real.window.limit,
                            pageButtons, targetCounts);
                probe.runOn(s, "fixed_packed_choices", rows, 128, frame.tasks, frame.meta, frame.keys,
                        frame.totals, frame.scores, progress, real.window.position, tape, int(recording),
                        cap, leaves, real.window.limit);
    """
    search = replace_once(search, "                packed.forward(s, pageInputs, rows);", hook)
    search = replace_once(search, "    for (;;) {", """    check(cuCtxSynchronize(), "initialize experiment");
    const auto queueBegin = std::chrono::steady_clock::now();
    for (;;) {""")
    search = replace_once(search, "    rules.finish();", """    rules.finish();
    std::cout << "queue_seconds=" << std::chrono::duration<double>(
        std::chrono::steady_clock::now() - queueBegin).count() << std::endl;""")
    audit = r"""
    if (auditTargets) {
        const auto counts = readback<Word>(targetCounts, 4);
        std::cout << "forced_target=" << counts[0] << " multiple_targets=" << counts[1]
                  << " source_at_cutoff=" << counts[2] << " other_draws=" << counts[3] << std::endl;
        require(counts[0] + counts[1] + counts[2] + counts[3] == studentDecisions, "missing target decision");
    }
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
    if check_zone_vectors:
        from check_zone_vectors import add_counts
        search = add_counts(search)
    for name, contents in [("branch_packet.cpp", main), ("student_search.inc", search)]:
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
    parser.add_argument("--check-zone-vectors", action="store_true",
                        help="read reuse counts from the device module instrumented by check_zone_vectors.py")
    args = parser.parse_args()
    build(args.source.resolve(), args.configured.resolve(), args.out.resolve(), check_zone_vectors=args.check_zone_vectors)
