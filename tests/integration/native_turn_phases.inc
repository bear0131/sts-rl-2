require(std::getenv("STS_TURN_MODULE"), "missing end-turn diagnostic module");
Module turn(std::getenv("STS_TURN_MODULE"));
const auto sourceActions = readback<unsigned>(caseActions, cases);
require(std::all_of(sourceActions.begin(), sourceActions.end(),
                    [](unsigned action){ return (action >> 29) == 4; }), "expected only end turns");
auto restore = [&] {
    live.run("rollout_restore_battles", (cases+7)/8, 8, battles, alive, sampleWords,
             sampleLengths, cases, data, caseOrigins);
};
restore();
ruleProbe.run("stage_rule_cases", blocks, 128, sampleLeaves, caseProgress, caseActions, caseMasks, 0, cases);
live.run("rollout_start_search_actions", blocks, 128, starts, battles, caseProgress, firstMoves, testQueues);
live.run("rollout_collect_rule_stages", blocks, 128, testQueues.rules, testQueues.effects,
         testQueues.normal, testQueues.decisions, collected);
live.run("rollout_continue_effects", (cases+31)/32, 32, collected.effects, battles, caseProgress, testQueues);
live.run("live_export_battles", (cases+7)/8, 8, battles, indices, canonical, goldHeaders, cases);
live.run("rollout_destroy_battles", (cases+7)/8, 8, battles, alive, cases);
restore();
// These roots own the immutable encounter for the life of every phase clone.
struct Checkpoint { CUdeviceptr states, backing, phase; };
Checkpoint saved[5]{{battles, data, mem.allocate(cases*sizeof(int))}};
auto makeCheckpoint = [&] {
    return Checkpoint{mem.allocate(cases*std::size_t(stateBytes), false),
                      mem.allocate(cases*std::size_t(parts[0]), false), mem.allocate(cases*sizeof(int))};
};
auto copy = [&](Checkpoint from, Checkpoint to) {
    turn.run("turn_clone", (cases+7)/8, 8, from.states, from.phase, to.states, to.backing, to.phase, cases);
};
for (int i=1; i<5; ++i) {
    saved[i] = makeCheckpoint();
    copy(saved[i-1], saved[i]);
    turn.run("turn_advance", (cases+31)/32, 32, saved[i].states, saved[i].phase, i, cases);
    const auto phases = readback<int>(saved[i].phase, cases);
    require(std::all_of(phases.begin(), phases.end(), [i](int x){return i <= x && x <= 5;}), "bad phase");
    std::cout << "turn_boundary=" << i << " rows=" << std::count(phases.begin(), phases.end(), i) << std::endl;
}
const auto scratch = makeCheckpoint();
const std::pair<int,int> spans[] = {{0,5},{0,1},{1,2},{2,3},{3,4},{4,5},{1,5},{2,5},{3,5},{0,3}};
constexpr int methods = 20;
CUevent begin,end;
check(cuEventCreate(&begin, CU_EVENT_DEFAULT), "create turn timer");
check(cuEventCreate(&end, CU_EVENT_DEFAULT), "create turn timer");
std::ofstream timings(std::getenv("STS_RULE_TIMINGS"));
for (int rep=-1; rep<12; ++rep) {
    for (int trial=0; trial<methods; ++trial) {
        const int which = rep<0 ? trial : ((rep%2 ? methods-1-trial : trial)*7+rep/2)%methods;
        const auto [from,to] = spans[which%10];
        const int width = which < 10 ? 32 : 2;
        copy(saved[from], scratch);
        check(cuEventRecord(begin,nullptr), "start end-turn interval");
        turn.run("turn_advance", (cases+width-1)/width, width, scratch.states, scratch.phase, to, cases);
        check(cuEventRecord(end,nullptr), "stop end-turn interval");
        check(cuEventSynchronize(end), "wait end-turn interval");
        float ms;
        check(cuEventElapsedTime(&ms,begin,end), "measure end-turn interval");
        if (to < 5)
            turn.run("turn_advance",(cases+width-1)/width,width,scratch.states,scratch.phase,5,cases);
        live.run("live_export_battles",(cases+7)/8,8,scratch.states,indices,actual,actualHeaders,cases);
        ruleProbe.run("check_rule_successors",cases,128,sampleWords,sampleLengths,canonical,goldHeaders,
                      actual,actualHeaders,caseMasks,0,cases);
        turn.run("turn_destroy",(cases+7)/8,8,scratch.states,cases);
        if(rep>=0) timings << rep << ' ' << from << ' ' << to << ' ' << width << ' ' << ms << '\n';
    }
}
for(int i=4;i>0;--i) turn.run("turn_destroy",(cases+7)/8,8,saved[i].states,cases);
live.run("rollout_destroy_battles",(cases+7)/8,8,battles,alive,cases);
check(cuCtxSynchronize(),"validate end-turn checkpoints");
check(cuEventDestroy(begin),"destroy turn timer");
check(cuEventDestroy(end),"destroy turn timer");
timings.close();
require(bool(timings), "incomplete end-turn timings");
