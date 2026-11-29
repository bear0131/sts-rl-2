#pragma once

#include "rollout_checkpoint.h"
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sts::train {
struct Parameter {
    std::string name, dtype;
    std::vector<std::int64_t> shape, stride;
    const unsigned char *data;
    std::size_t bytes;
};
struct EpisodeAction {
    enum class Kind { PublicButton, NativeCombat };
    Kind kind;
    std::uint32_t value;
};
struct Episode {
    std::uint64_t seed;
    std::vector<EpisodeAction> journal;
    std::string expected_observation, expected_mask;
    std::size_t anchorStart, punishmentStart;
};
// Owns the original archive bytes. Views remain valid while this object lives.
// Only data is decoded. The checkpoint's pickle constructors are never called.
class Checkpoint {
    std::shared_ptr<const std::vector<unsigned char>> archive;

  public:
    int rank, round, normalBudget, bossBudget;
    bool sharedHandSlot{};
    std::vector<unsigned char> starts;
    std::vector<std::pair<int,int>> episodeClocks;
    std::string nativeBoundaryDigest;
    std::string_view archiveBytes() const {
        return {reinterpret_cast<const char *>(archive->data()),archive->size()};
    }
    std::vector<Parameter> parameters;
    std::vector<Episode> episodes;
    std::vector<rollout::Decision> lanes;
    static Checkpoint read(const std::filesystem::path &path);
    static Checkpoint readModel(const std::filesystem::path &path);
  private:
    static Checkpoint decode(const std::filesystem::path&, bool includeJournals);
};
} // namespace sts::train
