// Replay independent search branches from the GPU corpus on the training host.
// Restore and validation are outside the timed section, as for the GPU rule probe.
#include "combat/BattleContext.h"
#include "game/Game.h"
#include "sim/search/Action.h"
#include "sim/search/CombatChoices.h"
#include "compact-observation.h"
#include "split_targets.cuh"
#include "state_codec.h"
#ifdef _OPENMP
#include <omp.h>
#endif
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

using Word = unsigned long long;
using Battle = sts::BattleContext;
using Action = sts::search::Action;
using Type = sts::search::ActionType;

struct Frame {
    std::array<unsigned, 10> header;
    std::vector<Word> before, after;
};

static std::vector<Frame> readCorpus() {
    std::vector<Frame> frames;
    Frame f;
    while (auto bytes = std::fread(f.header.data(), 1, sizeof(f.header), stdin)) {
        if (bytes != sizeof(f.header) || !f.header[3] || f.header[3] > 4)
            throw std::runtime_error("invalid frame header");
        int k = 8;
        for (auto *words : {&f.before, &f.after}) {
            const auto size = f.header[k++];
            if (!size || size > 8192) throw std::runtime_error("invalid state size");
            words->resize(size);
            if (std::fread(words->data(), sizeof(Word), size, stdin) != size)
                throw std::runtime_error("incomplete state");
        }
        frames.push_back(std::move(f));
    }
    if (frames.empty()) throw std::runtime_error("empty corpus");
    return frames;
}

static Action forced(const Battle &b, int prefix) {
    const int group = split_target::pending(prefix);
    if (group < 0) return Action(Type::END_TURN);
    int target = -1;
    for (int j = 0; j < b.monsters.monsterCount; ++j) {
        if (!b.monsters.arr[j].isTargetable()) continue;
        if (target >= 0) throw std::runtime_error("expected one forced target");
        target = j;
    }
    if (target < 0) throw std::runtime_error("no target");
    return Action(group < 10 ? Type::CARD : Type::POTION, group < 10 ? group : group - 10, target);
}

struct Output {
    unsigned bits = 0;
    int prefix = 0, transitions = 0;
    bool published = false;
    compact_leaf::Row observation;
    std::vector<Action> actions;
};

static void execute(Battle &b, const Frame &f, Output &row, bool publish) {
    int prefix = int(f.header[4]);
    Action action(f.header[6]);
    for (unsigned j = 0; j < f.header[3]; ++j) {
        if (j) action = forced(b, prefix);
        row.bits = action.bits;
        if ((action.bits >> 29) == 7) prefix |= int((action.bits & 0xffff) + 1) << 10;
        else if (action.getActionType() == sts::search::kSelectNext) prefix |= 1 << action.getSourceIdx();
        else {
            if (action.getActionType() == sts::search::kSelectStop)
                Action(Type::MULTI_CARD_SELECT, prefix & split_target::hand_mask).execute(b);
            else action.execute(b);
            prefix &= split_target::mode;
            ++row.transitions;
        }
    }
    row.prefix = prefix;
    if (publish && b.outcome == sts::Outcome::UNDECIDED) {
        row.published = true;
        compact_leaf::packInto(b, row.observation);
        row.actions = Action::enumerateCombatActions(b);
    }
}

static Word hashBytes(Word hash, const void *raw, size_t size) {
    auto bytes = static_cast<const unsigned char *>(raw);
    for (size_t i = 0; i < size; ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    return hash;
}

constexpr int obsWords = 3 + compact_leaf::kCatSize + compact_leaf::kFloatSize;

template<class Put>
static void emitRow(const Output &row, Put put) {
    if (!row.published) return;
    int index = 0;
    put(index++, unsigned(row.prefix));
    put(index++, unsigned(row.actions.size()));
    put(index++, unsigned(row.observation.selectionCount));
    for (auto v : row.observation.categorical) put(index++, unsigned(v));
    for (auto v : row.observation.scalars) {
        unsigned bits;
        static_assert(sizeof(bits) == sizeof(v));
        std::memcpy(&bits, &v, sizeof(bits));
        put(index++, bits);
    }
    for (auto action : row.actions) put(index++, action.bits);
}

struct Packet {
    std::vector<unsigned> offsets, words;
    std::vector<std::vector<unsigned>> parts;
    explicit Packet(int n) : offsets(n + 1), parts(n) {}

    void pack(const std::vector<Output> &rows) {
        const int n = int(rows.size());
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            auto &out = parts[i];
            out.clear();
            emitRow(rows[i], [&](int k, unsigned v) {
                if (v) { out.push_back(unsigned(k)); out.push_back(v); }
            });
        }
        for (int i = 0; i < n; ++i) offsets[i+1] = offsets[i] + unsigned(parts[i].size());
        words.resize(offsets.back());
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
            std::copy(parts[i].begin(), parts[i].end(), words.begin() + offsets[i]);
    }

    void save(const std::string &dir, const std::vector<Output> &rows) const {
        std::ofstream packet(dir + "/packet.bin", std::ios::binary), gold(dir + "/gold.bin", std::ios::binary);
        size_t width = obsWords;
        for (const auto &row : rows) width = std::max(width, obsWords + row.actions.size());
        unsigned layout[] = {unsigned(rows.size()), unsigned(width), unsigned(words.size()), obsWords};
        packet.write(reinterpret_cast<const char *>(layout), sizeof(layout));
        packet.write(reinterpret_cast<const char *>(offsets.data()), offsets.size()*sizeof(unsigned));
        packet.write(reinterpret_cast<const char *>(words.data()), words.size()*sizeof(unsigned));
        for (const auto &row : rows) {
            std::vector<unsigned> dense(width);
            emitRow(row, [&](int k, unsigned v) { dense[k] = v; });
            gold.write(reinterpret_cast<const char *>(dense.data()), width*sizeof(unsigned));
        }
        packet.close(); gold.close();
        if (!packet || !gold) throw std::runtime_error("could not write transfer example");
    }
};

int main(int argc, char **argv) {
    if ((argc != 2 && argc != 3) || std::atoi(argv[1]) < 1) return 2;
    auto frames = readCorpus();
    const int threads = std::atoi(argv[1]), count = int(frames.size());
#ifdef _OPENMP
    omp_set_dynamic(0);
    omp_set_num_threads(threads);
#else
    if (threads != 1) throw std::runtime_error("multiple workers require OpenMP");
#endif
    const bool packetMode = argc == 3;
    Packet packet(packetMode ? count : 0);
    Word expected = 0;
    bool hasExpected = false;
    for (int trial = -1; trial < 8; ++trial) {
        for (int order = 0; order < (packetMode ? 1 : 2); ++order) {
            const bool publish = packetMode || (trial + 1 + order) % 2;
            std::vector<Battle> states(count);
            std::vector<Output> output(count);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < count; ++i) {
                auto &v = frames[i].before;
                device_state::Archive<true> reader{v.data(), int(v.size())};
                reader.field(states[i]);
                if (reader.at != int(v.size())) std::abort();
            }
            auto start = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(static)
            for (int i = 0; i < count; ++i) execute(states[i], frames[i], output[i], publish);
            if (packetMode) packet.pack(output);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            Word checksum = 14695981039346656037ull;
            size_t transitions = 0, rows = 0, bytes = 0;
            std::vector<Word> words;
            for (int i = 0; i < count; ++i) {
                auto &f = frames[i]; const auto &out = output[i];
                words.resize(f.after.size());
                device_state::Archive<false> writer{words.data(), int(words.size())};
                writer.field(states[i]);
                if (writer.at != int(words.size()) || words != f.after || unsigned(out.prefix) != f.header[5]
                    || out.bits != f.header[7]) throw std::runtime_error("native successor differs from GPU row "+std::to_string(i));
                transitions += out.transitions;
                if (!out.published) continue;
                ++rows;
                const auto &obs = out.observation;
                checksum = hashBytes(checksum, obs.categorical.data(), sizeof(obs.categorical));
                checksum = hashBytes(checksum, obs.scalars.data(), sizeof(obs.scalars));
                checksum = hashBytes(checksum, &obs.selectionCount, sizeof(obs.selectionCount));
                for (const auto &action : out.actions) checksum = hashBytes(checksum, &action.bits, sizeof(action.bits));
                bytes += sizeof(obs.categorical) + sizeof(obs.scalars) + sizeof(obs.selectionCount) +
                         sizeof(unsigned) * out.actions.size();
            }
            if (publish && hasExpected && checksum != expected) throw std::runtime_error("unstable observation");
            if (publish) { expected = checksum; hasExpected = true; }
            if (packetMode) {
                bytes = (packet.words.size() + packet.offsets.size()) * sizeof(unsigned);
                if (trial == 7) packet.save(argv[2], output);
            }
            if (trial >= 0) std::printf("%d %d %d %.9f %zu %zu %zu %llu\n", trial, threads,
                                       packetMode ? 2 : int(publish), seconds, transitions, rows, bytes, checksum);
        }
    }
}
