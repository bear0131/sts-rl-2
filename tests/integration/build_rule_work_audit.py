"""Add per-action rule work accounting to a diagnostic fixed student build."""
from pathlib import Path
from build_fixed_student_benchmark import replace_once


def instrument(source, out):
    out.mkdir(exist_ok=True)
    main = (source / "branch_packet.cpp").read_text()
    text = (source / "student_search.inc").read_text()
    marker = "    auto runRules ="
    text = replace_once(text, marker, '''    Module workProbe("rule-work.cubin");
    const auto workAbi = mem.allocate(3 * sizeof(unsigned));
    workProbe.run("work_layout", 1, 1, workAbi);
    const auto workLayout = readback<unsigned>(workAbi, 3);
    const auto liveAbi = mem.allocate(8 * sizeof(int));
    live.run("rollout_successor_layout", 1, 1, liveAbi);
    require(workLayout[1] == unsigned(readback<int>(liveAbi, 8)[2]) &&
            workLayout[2] == sizeof(SearchLeaf), "rule accounting module ABI mismatch");
    const auto beforeAction = mem.allocate(std::size_t(physicalPages) * workLayout[0], false);
    const auto recordCount = std::size_t(leaves) * real.window.limit * 200;
    const auto actionRecords = mem.allocate(recordCount * sizeof(Word));
''' + marker)
    for site, queue in [("rollout_start_search_actions", "actions"),
                        ("rollout_normal_search_decisions", "normal"), ("rollout_search_decisions", "decisions")]:
        marker = '            live.runOn(s, "' + site + '",'
        if queue == "actions":
            hook = '            workProbe.runOn(s, "work_begin", pageBlocks, 128, batches.actions, storage, progress, beforeAction);'
        else:
            hook = f'            workProbe.runOn(s, "work_end", pageBlocks, 128, batches.{queue}, storage, progress, beforeAction, real.window.position, actionRecords, cap, leaves, real.window.limit);'
        text = replace_once(text, marker, hook + "\n" + marker)
    marker = "    return result;"
    text = replace_once(text, marker, '''    std::ofstream records("rule-work.u64", std::ios::binary);
    for (std::size_t k = 0; k < recordCount;) {
        const auto n = std::min<std::size_t>(1u << 20, recordCount - k);
        const auto chunk = readback<Word>(actionRecords + k * sizeof(Word), n);
        records.write(reinterpret_cast<const char *>(chunk.data()), n * sizeof(Word));
        k += n;
    }
    records.close();
    require(bool(records), "incomplete rule work archive");
''' + marker)
    (out / "branch_packet.cpp").write_text(main)
    (out / "student_search.inc").write_text(text)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed_source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    instrument(args.fixed_source, args.output)
