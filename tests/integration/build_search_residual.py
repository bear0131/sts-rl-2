"""Generate a diagnostic fixed-action host to remove leaf exits or complete roots."""
import argparse
from pathlib import Path
from build_fixed_student_benchmark import replace_once


def instrument(source, out):
    out.mkdir(exist_ok=True)
    text = (source / 'student_search.inc').read_text()
    marker = '    auto preparePacket ='
    setup = '''    const auto residualMode = std::string(std::getenv("STS_RESIDUAL_MODE"));
    const bool captureLeaves = residualMode == "capture";
    const bool cachedRoots = residualMode == "half" || residualMode == "roots";
    const bool cachedExits = cachedRoots || residualMode == "exits";
    require(captureLeaves || cachedExits || residualMode == "baseline", "unknown residual experiment");
    Module residual(std::getenv("STS_RESIDUAL_CUBIN"));
    const size_t recordCount = size_t(count) * cap * real.window.limit;
    const char *recordsPath = std::getenv("STS_RESIDUAL_RECORDS");
    auto records = mem.allocate(recordCount * sizeof(Word), captureLeaves);
    if (!captureLeaves) {
        std::vector<Word> values(recordCount);
        std::ifstream file(recordsPath, std::ios::binary);
        require(bool(file.read(reinterpret_cast<char *>(values.data()), recordCount * sizeof(Word)))
                && file.peek() == EOF, "wrong residual archive size");
        check(cuMemcpyHtoD(records, values.data(), values.size()*sizeof(Word)), "upload recorded leaf results");
    }
    const auto bypassed = mem.allocate(4*sizeof(Word));
    auto reduced = scores;
    if (captureLeaves) {
        reduced.rootHead = reinterpret_cast<Word *>(mem.allocate(sizeof(Word)));
        reduced.rootNext = reinterpret_cast<int *>(mem.allocate(count*sizeof(int)));
    }
    const auto rawExits = mem.allocate(exitBatch*sizeof(ExitRow), false);
    const auto rawExitCount = mem.allocate(sizeof(int));
'''
    text = replace_once(text, marker, setup + marker)
    marker = '        live.runOn(stream, "rollout_reduce_ready", std::min(count, 32), 128, scores,'
    text = replace_once(text, marker, '''        if (captureLeaves)
            residual.runOn(stream, "record_complete_root", std::min(count, 32), 128, scores, reduced,
                           progress, played, budgets, real.window.position, records, cap, count);
''' + marker.replace('128, scores,', '128, reduced,'))
    marker = '        live.runOn(stream, "rollout_ready_exits", exitBatch, 128, scores, exits, shards, memo.raw, memo.rawCount);'
    text = replace_once(text, marker, '''        if (cachedExits) {
            check(cuMemsetD32Async(rawExitCount, 0, 1, stream), "clear diagnostic exits");
            live.runOn(stream, "rollout_ready_exits", exitBatch, 128, scores, exits, shards, rawExits, rawExitCount);
            residual.runOn(stream, "use_exit_scores", exitBatch, 64, memo, rawExits, rawExitCount, scores,
                           budgets, real.window.position, records, cap, count, remaining, bypassed);
        } else {
''' + marker + '''
        }''')
    marker = '            live.runOn(s, "rollout_seed_worlds",'
    text = replace_once(text, marker, '''            if (cachedRoots) {
                residual.runOn(s, "use_complete_roots", count, 128, pool, budgets, real.window.position,
                               records, cap, count, int(residualMode == "half"), scores, progress, played, leases,
                               remaining, exitCount, memo.delivered, bypassed);
                if (residualMode == "roots") return;
            }
''' + marker)
    marker = '    require(studentDecisions == static_cast<Word>(result.draws)'
    text = replace_once(text, marker, '''    const auto countsSkipped = readback<Word>(bypassed, 4);
    std::cout << "bypassed_exits=" << countsSkipped[0] << " archived_student_draws=" << countsSkipped[1]
              << " bypassed_leaves=" << countsSkipped[2] << " bypassed_roots=" << countsSkipped[3] << std::endl;
    require(studentDecisions + countsSkipped[1] == static_cast<Word>(result.draws)''')
    text = replace_once(text, '(recording ? studentDecisions : 0)', '(recording ? studentDecisions : countsSkipped[1])')
    marker = '    return result;'
    text = replace_once(text, marker, '''    if (captureLeaves) {
        auto values = readback<Word>(records, recordCount);
        std::ofstream file(recordsPath, std::ios::binary);
        file.write(reinterpret_cast<const char *>(values.data()), values.size()*sizeof(Word));
        file.close();
        require(bool(file), "incomplete recorded leaf results");
    }
''' + marker)
    (out / 'student_search.inc').write_text(text)
    (out / 'branch_packet.cpp').write_text((source / 'branch_packet.cpp').read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    instrument(args.source, args.output)
