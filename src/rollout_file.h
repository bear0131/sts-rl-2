#pragma once
#include "mapped_trajectory.h"
#include "training/observation_writer.h"
#include "training/teacher_frame.h"
#include "training/upper_room.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <type_traits>
#include <vector>

namespace sts::train {
struct TrainingTarget {
    long long actions;
    double environmentReward;
    float behavior[198], values, rewards, logp;
    bool starts;
    unsigned char ending;
    std::int16_t endAct, endFloor;
};
class RolloutFile {
    std::filesystem::path target, staging;
    MappedTrajectory observations{sizeof(Observation)}, targets{sizeof(TrainingTarget)};
    std::vector<int> column;
    std::vector<unsigned char> targetsWritten;
    bool observationsReceived = false;
    int count, steps;
    std::size_t size(int t, int owner) const {
        if (t < 0 || t > steps || owner < 0 || owner >= count)
            throw std::out_of_range("native trajectory coordinate");
        return std::size_t(t) * count + column[owner];
    }
    static std::fstream open(const std::filesystem::path &path) {
        std::fstream stream(path, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        return stream;
    }

  public:
    const std::vector<int> &ownerColumns() const { return column; }
    template <class Transfer> void receiveObservations(int received, Transfer copy) {
        if (observationsReceived || received < 0 || std::size_t(received) != std::size_t(count) * (steps + 1))
            throw std::runtime_error("incomplete device observation window");
        observations.receive(copy);
        observationsReceived = true;
    }
    std::filesystem::path nextBoundary() const { return staging / "next-state.stsbat"; }
    RolloutFile(const std::filesystem::path &path, const std::vector<int> &slots, int horizon, int rank,
                int round, const std::string &digest, int normalBudget, int bossBudget)
        : target(path), staging(path.string() + ".partial"), column(slots.size()),
          targetsWritten(slots.size() * std::size_t(horizon)), count(int(slots.size())), steps(horizon) {
        auto order = slots;
        std::sort(order.begin(), order.end());
        if (order.empty() || order.front() < 0 || std::adjacent_find(order.begin(), order.end()) != order.end())
            throw std::invalid_argument("empty or duplicate trajectory slots");
        for (int i = 0; i < count; ++i)
            column[i] = int(std::lower_bound(order.begin(), order.end(), slots[i]) - order.begin());
        if (std::filesystem::exists(target) || !std::filesystem::create_directory(staging))
            throw std::runtime_error("trajectory destination or partial directory already exists");
        observations.create(staging / "observations.bin", slots.size() * (std::size_t(horizon) + 1));
        targets.create(staging / "targets.bin", targetsWritten.size());
        auto schema = open(staging / "schema.json");
        schema << "{\"format\":\"sts-native-rollout-v2\",\"checkpoint_sha256\":\"" << digest
               << "\",\"horizon\":" << steps << ",\"rank\":" << rank << ",\"weight_round\":" << round
               << ",\"score_source\":\"model\",\"normal_budget\":" << normalBudget << ",\"boss_budget\":" << bossBudget
               << ",\"slots\":[";
        for (int i = 0; i < count; ++i)
            schema << (i ? "," : "") << order[i];
        schema << "],\"observation_bytes\":" << sizeof(Observation)
               << ",\"target_bytes\":" << sizeof(TrainingTarget) << ",\"observations\":{";
        bool first = true;
        auto field = [&](const char *name, const char *type, std::size_t offset, int n, int m) {
            schema << (first ? "" : ",") << "\"" << name << "\":[\"" << type << "\"," << offset << ",[" << n;
            if (m)
                schema << "," << m;
            schema << "]]";
            first = false;
        };
#define STS_FIELD(name, type, n, m)                                                                            \
    field(#name,                                                                                               \
          std::is_same_v<type, float>  ? "<f4"                                                                 \
          : std::is_same_v<type, bool> ? "|b1"                                                                 \
                                       : "<i8",                                                                \
          offsetof(Observation, name), n, m);
#include "rollout_fields.inc"
#undef STS_FIELD
        schema << "},\"targets\":{";
        first = true;
        auto scalar = [&](const char *name, const char *type, std::size_t offset) {
            schema << (first ? "" : ",") << "\"" << name << "\":[\"" << type << "\"," << offset << ",[]]";
            first = false;
        };
        scalar("actions", "<i8", offsetof(TrainingTarget, actions));
        field("behavior", "<f4", offsetof(TrainingTarget, behavior), 198, 0);
        scalar("values", "<f4", offsetof(TrainingTarget, values));
        scalar("logp", "<f4", offsetof(TrainingTarget, logp));
        scalar("rewards", "<f4", offsetof(TrainingTarget, rewards));
        scalar("environment_reward", "<f8", offsetof(TrainingTarget, environmentReward));
        scalar("starts", "|b1", offsetof(TrainingTarget, starts));
        scalar("ending", "|u1", offsetof(TrainingTarget, ending));
        scalar("end_act", "<i2", offsetof(TrainingTarget, endAct));
        scalar("end_floor", "<i2", offsetof(TrainingTarget, endFloor));
        schema << "}}";
        schema.close();
    }
    void outcome(int step, int owner, const TrainingTarget &row) {
        const auto index = size(step, owner);
        if (step == steps || targetsWritten.at(index))
            throw std::runtime_error("duplicate or late native target");
        targets.put(index, row);
        targetsWritten[index] = 1;
    }
    void finish(const std::vector<unsigned char> &tailStarts, double seconds, long long actions,
                long long moves, int roots, long long leaves, long long branchActions, long long branchMoves,
                int pages, long long studentDecisions, long long cutoffs, long long searchExits,
                const char *allocation = nullptr) {
        if (!observationsReceived)
            throw std::runtime_error("missing native observation");
        if (std::find(targetsWritten.begin(), targetsWritten.end(), 0) != targetsWritten.end())
            throw std::runtime_error("missing native decision target");
        if (!std::filesystem::is_regular_file(nextBoundary()) ||
            std::filesystem::file_size(nextBoundary()) == 0)
            throw std::runtime_error("missing next game boundary");
        const auto flushStarted = std::chrono::steady_clock::now();
        auto last = open(staging / "tail-starts.bin");
        std::vector<unsigned char> sorted(count);
        for (int i = 0; i < count; ++i)
            sorted[column[i]] = tailStarts.at(i);
        last.write(reinterpret_cast<const char *>(sorted.data()), sorted.size());
        last.close();
        targets.finish();
        observations.finish();
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - flushStarted).count();
        auto stats = open(staging / "collection.json");
        stats << "{\"rollout_sec\":" << seconds << ",\"real_actions\":" << actions
              << ",\"transitions\":" << moves << ",\"search_roots\":" << roots
              << ",\"search_leaves\":" << leaves << ",\"search_game_actions\":" << branchActions
              << ",\"search_decisions\":" << studentDecisions << ",\"search_cutoff\":" << cutoffs
              << ",\"search_exit\":" << searchExits << ",\"search_transitions\":" << branchMoves << ",\"battle_pages\":" << pages
              << ",\"optimizer_updates\":0";
        if (allocation) stats << ",\"search_allocation\":\"" << allocation << '"';
        stats << '}';
        stats.close();
        std::filesystem::rename(staging, target);
    }
};
} // namespace sts::train
