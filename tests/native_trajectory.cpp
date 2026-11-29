#include "../src/rollout_file.h"
#include <chrono>
#include <iostream>

using namespace sts::train;
namespace fs = std::filesystem;

template <class T> T read(const fs::path &path, int row) {
    std::ifstream file(path, std::ios::binary);
    T value{};
    file.seekg(std::streamoff(row) * sizeof(T));
    file.read(reinterpret_cast<char *>(&value), sizeof(T));
    if (!file)
        throw std::runtime_error("short trajectory");
    return value;
}

int main() {
    const auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto temp = fs::temp_directory_path() / ("sts-native-trajectory-" + std::to_string(id));
    if (!fs::create_directory(temp))
        return 1;
    struct Cleanup {
        fs::path path;
        ~Cleanup() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    } cleanup{temp};
    try {
        const auto path = temp / "trajectory";
        RolloutFile file(path, {7, 2}, 1, 0, 568, std::string(64, '0'), 256, 1024);
        UpperRow upper{};
        upper.owner = 0;
        upper.phase = 3;
        upper.map[104][11] = .5f;
        std::vector<Observation> rows(4);
        const auto &column = file.ownerColumns();
        const ObservationWriter writer{0, 1};
        writer.upper(rows[column[0]], upper);
        UpperRow battle{};
        battle.owner = 1;
        battle.phase = 1;
        TeacherRow decision{};
        decision.owner = 1;
        decision.cut = -1;
        decision.nLegal = 1;
        decision.ids[0] = 11;
        writer.upper(rows[column[1]], battle);
        if (!writer.combat(rows[column[1]], decision)) return 1;
        decision.step = 1;
        decision.anchor = 2;
        writer.upper(rows[2 + column[1]], battle);
        if (!writer.combat(rows[2 + column[1]], decision)) return 1;
        writer.upper(rows[2 + column[0]], upper);
        file.receiveObservations(4, [&](void *destination, std::size_t bytes) {
            if (bytes != rows.size() * sizeof(Observation)) throw std::runtime_error("incorrect window size");
            std::memcpy(destination, rows.data(), bytes);
        });
        TrainingTarget target{};
        target.actions = 11;
        file.outcome(0, 1, target);
        bool duplicate = false;
        try {
            file.outcome(0, 1, target);
        } catch (const std::runtime_error &) {
            duplicate = true;
        }
        if (!duplicate)
            throw std::runtime_error("duplicate decision was accepted");
        target.actions = 119;
        target.environmentReward = .002 + .1;
        target.rewards = float(target.environmentReward);
        file.outcome(0, 0, target);
        std::ofstream(file.nextBoundary(), std::ios::binary).put('x');
        file.finish({1, 0}, 1., 2, 2, 0, 0, 0, 0, 1, 0, 0, 0);
        if (read<TrainingTarget>(path / "targets.bin", 0).actions != 11 ||
            read<TrainingTarget>(path / "targets.bin", 1).actions != 119 ||
            read<TrainingTarget>(path / "targets.bin", 1).environmentReward != .002 + .1 ||
            !read<Observation>(path / "observations.bin", 0).combat_legal[11] ||
            read<Observation>(path / "observations.bin", 1).map_full_features[1259] != .5f ||
            !read<Observation>(path / "observations.bin", 2).combat_exit_anchor[1] ||
            read<unsigned char>(path / "tail-starts.bin", 1) != 1)
            throw std::runtime_error("mixed owner packets failed to round-trip");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
