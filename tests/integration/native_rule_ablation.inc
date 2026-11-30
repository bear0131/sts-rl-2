// Included only by the diagnostic host generator. The ordinary sampler is unmodified.
const auto collectedLengths = readback<int>(sampleLengths, cases);
require(std::all_of(collectedLengths.begin(), collectedLengths.end(),
                    [](int length) { return length > 0 && length <= 8192; }), "incomplete rule cases");
const auto testLayout = mem.allocate(8 * sizeof(int));
live.run("rollout_successor_layout", 1, 1, testLayout);
const int stateBytes = readback<int>(testLayout, 8)[2];
live.run("rollout_battle_storage_layout", 1, 1, testLayout);
const auto parts = readback<int>(testLayout, 2);
const auto battles = mem.allocate(cases * std::size_t(stateBytes), false);
const auto data = mem.allocate(cases * std::size_t(parts[0]), false);
const auto caseOrigins = mem.allocate(cases * std::size_t(parts[1]), false);
const auto alive = mem.allocate(cases * sizeof(int));
const auto caseProgress = mem.allocate(cases * sizeof(SearchLeaf), false);
const auto firstMoves = mem.allocate(cases * sizeof(int), false);
const auto canonical = mem.allocate(sampleBytes, false), actual = mem.allocate(sampleBytes, false);
const auto goldHeaders = mem.allocate(5 * cases * sizeof(int), false);
const auto actualHeaders = mem.allocate(5 * cases * sizeof(int), false);
std::vector<int> sequence(cases);
std::iota(sequence.begin(), sequence.end(), 0);
auto *indices = reinterpret_cast<int *>(mem.upload(sequence));
const int words = (cases + 31) / 32, blocks = (cases + 127) / 128;
const auto bits = mem.allocate(4 * words * sizeof(unsigned));
auto ready = [&](int slot) {
    return ReadyPages{reinterpret_cast<unsigned *>(bits) + slot * words, indices, cases};
};
SearchQueues testQueues{};
testQueues.rules = ready(0);
testQueues.effects = ready(1);
testQueues.normal = ready(2);
testQueues.decisions = ready(3);
const auto sizesBuffer = mem.allocate(4 * sizeof(unsigned));
auto batchFor = [&](int slot) {
    return RuleBatch{reinterpret_cast<unsigned *>(sizesBuffer) + slot,
                     reinterpret_cast<int *>(mem.allocate(cases * sizeof(int), false))};
};
RuleBatches collected{batchFor(0), batchFor(1), batchFor(2), batchFor(3)};
RuleBatch starts{reinterpret_cast<unsigned *>(mem.upload(std::vector<unsigned>{unsigned(cases)})), indices};
CUevent begin, dispatched, end;
check(cuEventCreate(&begin, CU_EVENT_DEFAULT), "create rule timing start");
check(cuEventCreate(&dispatched, CU_EVENT_DEFAULT), "create effect timing start");
check(cuEventCreate(&end, CU_EVENT_DEFAULT), "create rule timing end");
std::ofstream timings(std::getenv("STS_RULE_TIMINGS"));
require(bool(timings), "missing rule timing output");
// Warm every mask once. The cyclic order and its reverse balance test position.
for (int rep = -1; rep < 12; ++rep) {
    // Coprime increments interleave both mask and launch width within a repeat.
    for (int trial = 0; trial < 33; ++trial) {
        const int caseIndex = rep < 0 ? trial : ((rep % 2 ? 32 - trial : trial) * 7 + rep) % 33;
        const int mode = caseIndex % 11;
        const int widths[] = {32, 8, 2};
        const int width = widths[caseIndex / 11];
        live.run("rollout_restore_battles", (cases + 7) / 8, 8, battles, alive, sampleWords,
                 sampleLengths, cases, data, caseOrigins);
        ruleProbe.run("stage_rule_cases", blocks, 128, sampleLeaves, caseProgress,
                      caseActions, caseMasks, mode, cases);
        check(cuMemsetD32Async(bits, 0, 4 * words, nullptr), "reset ready pages");
        check(cuMemsetD32Async(sizesBuffer, 0, 4, nullptr), "reset rule counts");
        check(cuEventRecord(begin, nullptr), "time rule entry");
        live.run("rollout_start_search_actions", blocks, 128, starts, battles, caseProgress, firstMoves, testQueues);
        live.run("rollout_collect_rule_stages", blocks, 128, testQueues.rules, testQueues.effects,
                 testQueues.normal, testQueues.decisions, collected);
        check(cuEventRecord(dispatched, nullptr), "time queued effects");
        live.run("rollout_continue_effects", (cases + width - 1) / width, width, collected.effects, battles,
                 caseProgress, testQueues);
        check(cuEventRecord(end, nullptr), "time settled rule");
        check(cuEventSynchronize(end), "finish isolated rules");
        float ms, effectMs;
        check(cuEventElapsedTime(&ms, begin, end), "read rule time");
        check(cuEventElapsedTime(&effectMs, dispatched, end), "read effect time");
        bool takeReference = rep == -1 && trial == 0;
        live.run("live_export_battles", (cases + 7) / 8, 8, battles, indices,
                 takeReference ? canonical : actual, takeReference ? goldHeaders : actualHeaders, cases);
        if (!takeReference)
            ruleProbe.run("check_rule_successors", cases, 128, sampleWords, sampleLengths, canonical,
                          goldHeaders, actual, actualHeaders, caseMasks, mode, cases);
        live.run("rollout_destroy_battles", (cases + 7) / 8, 8, battles, alive, cases);
        if (rep >= 0)
            timings << rep << ' ' << mode << ' ' << width << ' ' << ms << ' ' << effectMs << ' '
                    << readback<unsigned>(sizesBuffer + sizeof(unsigned), 1)[0] << '\n';
    }
}
check(cuCtxSynchronize(), "verify all rule successors");
check(cuEventDestroy(begin), "release timing start");
check(cuEventDestroy(dispatched), "release effect timing start");
check(cuEventDestroy(end), "release timing end");
timings.close();
require(bool(timings), "could not save rule timings");
