"""Make matched standalone benchmarks with or without legal action projection.

Input is a four-step fixed-student benchmark generated from the current sampler.
Both modes upload the native rule trace before the timed queue starts.
"""
import argparse
from pathlib import Path
from build_fixed_student_benchmark import replace_once


def instrument(source, out):
    out.mkdir(exist_ok=True)
    text = (source / "student_search.inc").read_text()
    start = text.index("    static_assert(offsetof(SearchLeaf, rng)")
    end = text.index("    StudentDeviceGraph packetGraph(", start)
    setup = text[start:end]
    text = replace_once(text, setup, "")
    flag = 'mode == "direct" || auditTargets'
    setup = replace_once(setup, flag, 'mode == "direct" || mode == "buttons" || auditTargets')
    setup += '''
    Module choices(setting("STS_CHOICE_CUBIN").c_str());
    CUdeviceptr nativeRecords;
    {
        std::vector<Word> records(tapeSize);
        std::ifstream file(setting("STS_RULE_WORK"), std::ios::binary);
        require(bool(file.read(reinterpret_cast<char *>(records.data()), tapeSize * sizeof(Word)))
                && file.peek() == EOF, "wrong size or missing native action trace");
        nativeRecords = mem.upload(records);
    }
'''
    anchor = "    auto runRules ="
    text = replace_once(text, anchor, setup + anchor)
    anchor = '            live.runOn(s, "rollout_normal_search_decisions",'
    text = replace_once(text, anchor, '''            if (mode == "buttons") {
                choices.runOn(s, "archived_native_choices", pageBlocks, 128, batches.normal, progress,
                              queues.rules, real.window.position, nativeRecords, tape,
                              cap, leaves, real.window.limit);
                return;
            }
''' + anchor)
    # This diagnostic eliminates student packets. Draws are still counted
    # from the leaves and independently checked against the full public tape.
    check = 'studentDecisions == static_cast<Word>(result.draws)'
    text = replace_once(text, check, '(mode == "buttons" ? studentDecisions == 0 : ' + check + ')')
    (out / "student_search.inc").write_text(text)
    (out / "branch_packet.cpp").write_text((source / "branch_packet.cpp").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed_source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    instrument(args.fixed_source, args.output)
