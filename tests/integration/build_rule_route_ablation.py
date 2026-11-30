"""Generate matched real and trace-driven rule workers for a fixed window.

The trace-driven workers retain physical pages, roots, public choice tape,
student packets and each leaf's action/effect/decision handoffs.
"""
import argparse
from pathlib import Path
from build_fixed_student_benchmark import replace_once


def instrument(source, out):
    out.mkdir(exist_ok=True)
    text = (source / 'student_search.inc').read_text()
    start = text.index('    static_assert(offsetof(SearchLeaf, rng)')
    end = text.index('    StudentDeviceGraph packetGraph(', start)
    tape = text[start:end]
    text = replace_once(text, tape, '')
    mark = '    auto runRules ='
    setup = '''    require(residualMode == "exits", "supply fixed leaf exit scores for route comparison");
    const auto routeMode = setting("STS_ROUTE_MODE");
    const bool captureRoutes = routeMode == "capture";
    const bool projected = routeMode == "project" || routeMode == "shadow";
    const bool shadow = routeMode == "shadow";
    require(captureRoutes || projected || routeMode == "terminal", "unknown route mode");
    const auto routeFile = setting("STS_ROUTE_FILE");
    struct { CUdeviceptr first, steps, results, position; int cap, games; } trace{};
    {
        auto saved = readback<Word>(records, recordCount);
        std::vector<unsigned> offsets(recordCount);
        Word total = 0;
        for (size_t i=0;i<recordCount;++i) {
            require(total < (1ull<<32), "packed route index overflow");
            offsets[i]=unsigned(total);
            total += (saved[i]>>32)&255;
        }
        require(total && total < (1ull<<32), "invalid packed route count");
        trace={mem.upload(offsets),mem.allocate(total*sizeof(Word),captureRoutes),records,
               reinterpret_cast<CUdeviceptr>(real.window.position),cap,count};
        std::cout << "archived_route_rows=" << total << std::endl;
    }
    const size_t routeRows = [&] {
        const auto last=readback<unsigned>(trace.first+(recordCount-1)*sizeof(unsigned),1)[0];
        const auto lastResult=readback<Word>(records+(recordCount-1)*sizeof(Word),1)[0];
        return size_t(last)+size_t((lastResult>>32)&255);
    }();
    if (!captureRoutes) {
        std::ifstream source(routeFile,std::ios::binary);
        std::vector<Word> chunk(1<<20);
        for(size_t at=0;at<routeRows;at+=chunk.size()) {
            auto bytes=std::min(chunk.size(),routeRows-at)*sizeof(Word);
            require(bool(source.read(reinterpret_cast<char *>(chunk.data()),bytes)),"short route trace");
            check(cuMemcpyHtoD(trace.steps+at*sizeof(Word),chunk.data(),bytes),"load rule routes");
        }
        require(source.peek()==EOF,"oversized route trace");
    }
'''
    text = replace_once(text, mark, tape+setup+mark)
    for stage,queue,effect in [('start_search_actions','actions',0),('continue_effects','effects',1)]:
        marker = f'            live.runOn(s, "rollout_{stage}",'
        geometry = '(physicalPages+31)/32,32' if effect else 'pageBlocks,128'
        text=replace_once(text,marker,f'''            if (captureRoutes)
                residual.runOn(s,"record_rule_route",pageBlocks,128,batches.{queue},progress,trace,{effect});
            if (shadow) {{
                residual.runOn(s,"archived_rule_step",{geometry},batches.{queue},progress,queues,played,trace,{effect});
                return;
            }}
'''+marker)
    marker='            live.runOn(s, "rollout_normal_search_decisions",'
    text=replace_once(text,marker,'''            if (projected) {
                residual.runOn(s,"archived_normal_decision",pageBlocks,128,batches.normal,progress,queues,trace,tape);
                return;
            }
'''+marker)
    marker='            live.runOn(s, "rollout_search_decisions",'
    text=replace_once(text,marker,'''            if (!captureRoutes) {
                residual.runOn(s,"archived_terminal",pageBlocks,128,batches.decisions,storage,progress,leases,
                               queues,scores,budgets,remaining,exitCount,memo.delivered,trace,int(shadow));
                return;
            }
'''+marker)
    marker='                probe.runOn(s, "fixed_ready_choices",'
    text=replace_once(text,marker,'''                if (projected)
                    residual.runOn(s,"archived_packet_choice",(batch+127)/128,128,queues.student,queues.rules,
                                   progress,trace,tape,work);
                else
    '''+marker)
    marker='    return result;'
    text=replace_once(text,marker,'''    if (captureRoutes) {
        std::ofstream dest(routeFile,std::ios::binary);
        for(size_t at=0;at<routeRows;) {
            size_t n=std::min<size_t>(1<<20,routeRows-at);
            const auto chunk=readback<Word>(trace.steps+at*sizeof(Word),n);
            for(auto row:chunk) require(((row>>48)&255)==1,"unvisited archived route");
            dest.write(reinterpret_cast<const char *>(chunk.data()),n*sizeof(Word));
            at+=n;
        }
        dest.close();
        require(bool(dest),"incomplete route trace");
    }
'''+marker)
    (out/'student_search.inc').write_text(text)
    (out/'branch_packet.cpp').write_text((source/'branch_packet.cpp').read_text())


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    instrument(args.source,args.out)
