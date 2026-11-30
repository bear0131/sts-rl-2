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
