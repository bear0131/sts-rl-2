"""Attach capture and isolated rule timing to a standalone fixed-student build."""
import argparse
from pathlib import Path
from build_fixed_student_benchmark import replace_once


def instrument(source, out, turn_phases=False):
    out.mkdir(exist_ok=True)
    text = (source / "student_search.inc").read_text()
    mark = "    auto runRules ="
    text = replace_once(text, mark, '''    constexpr int cases = 4096;
    require(std::getenv("STS_RULE_PROBE") && std::getenv("STS_RULE_CASES") && std::getenv("STS_RULE_TIMINGS"),
            "provide rule probe, cases and timing output for this benchmark");
    Module ruleProbe(std::getenv("STS_RULE_PROBE"));
    std::ifstream file(std::getenv("STS_RULE_CASES"), std::ios::binary);
    auto field = [&] {
        std::vector<unsigned> v(cases);
        require(bool(file.read(reinterpret_cast<char *>(v.data()), cases * sizeof(unsigned))),
                "short rule case selection");
        return mem.upload(v);
    };
    const auto caseKeys = field(), caseActions = field(), caseMasks = field();
    require(file.peek() == EOF, "wrong rule selection size");
    const auto sampleBytes = std::size_t(cases) * 8192 * sizeof(Word);
    const auto sampleWords = mem.allocate(sampleBytes, false);
    const auto sampleLengths = mem.allocate(cases * sizeof(int));
    const auto sampleLeaves = mem.allocate(cases * sizeof(SearchLeaf), false);
''' + mark)
    mark = '            live.runOn(s, "rollout_start_search_actions",'
    text = replace_once(text, mark, '''            ruleProbe.runOn(s, "capture_rule_inputs", pageBlocks, 128, batches.actions, storage,
                            progress, real.window.position, caseKeys, cases, cap, leaves,
                            sampleWords, sampleLengths, sampleLeaves);
''' + mark)
    shared = Path(__file__).with_name("native_rule_cases.inc").read_text()
    workload = "native_turn_phases.inc" if turn_phases else "native_rule_ablation.inc"
    body = shared + "\n" + Path(__file__).with_name(workload).read_text()
    text = replace_once(text, "    return result;", "    {\n" + body + "\n    }\n    return result;")
    (out / "student_search.inc").write_text(text)
    (out / "branch_packet.cpp").write_text((source / "branch_packet.cpp").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--turn-phases", action="store_true")
    args = parser.parse_args()
    instrument(args.source, args.out, args.turn_phases)
