#pragma once
#include "../cuda/rollout/random.h"
#include <array>
#include <istream>
#include <ostream>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace sts::rollout {
inline void validateLanes(const std::vector<Decision>& lanes) {
    if (lanes.empty()) throw std::invalid_argument("empty rollout checkpoint");
    std::unordered_set<U64> keys;
    for (const auto& lane : lanes)
        if (!keys.insert(lane.lane_key).second) throw std::invalid_argument("duplicate logical rollout lane");
}

// This section can be embedded in a larger sampler checkpoint. Its caller
// supplies the expected number of real environments when restoring it.
inline void writeLaneCursors(std::ostream& out, const std::vector<Decision>& lanes) {
    validateLanes(lanes);
    auto word = [&](U64 x) {
        std::array<char, 8> bytes{};
        for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = char(x >> (8 * i));
        out.write(bytes.data(), bytes.size());
    };
    out.write("STSLANES", 8);
    word(random_version);
    word(lanes.size());
    for (const auto& lane : lanes) {
        word(lane.lane_key);
        word(lane.ordinal);
    }
    if (!out) throw std::runtime_error("rollout random checkpoint write failed");
}

inline std::vector<Decision> readLaneCursors(std::istream& in, std::size_t expected) {
    std::array<char, 8> tag{};
    const std::array<char, 8> magic{'S','T','S','L','A','N','E','S'};
    in.read(tag.data(), tag.size());
    if (tag != magic) throw std::invalid_argument("invalid rollout random checkpoint tag");
    auto word = [&]() {
        std::array<unsigned char, 8> bytes{};
        in.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
        if (!in) throw std::invalid_argument("truncated rollout random checkpoint");
        U64 x = 0;
        for (unsigned i = 0; i < bytes.size(); ++i) x |= U64(bytes[i]) << (8 * i);
        return x;
    };
    if (word() != random_version) throw std::invalid_argument("unknown rollout random contract");
    if (word() != expected) throw std::invalid_argument("rollout checkpoint lane count changed");
    std::vector<Decision> lanes(expected);
    for (auto& lane : lanes) lane = {word(), word()};
    validateLanes(lanes);
    return lanes;
}
}
