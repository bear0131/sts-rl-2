#pragma once
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <type_traits>

namespace sts::train {
// Asynchronous packets write each (step, slot) at its final offset.
class MappedTrajectory {
    unsigned char *data{};
    std::size_t width, length{}, rows{};
#ifdef _WIN32
    void *file{}, *section{};
#else
    int file = -1;
#endif
    void release() noexcept;

  public:
    explicit MappedTrajectory(std::size_t rowBytes) : width(rowBytes) {}
    MappedTrajectory(const MappedTrajectory &) = delete;
    MappedTrajectory &operator=(const MappedTrajectory &) = delete;
    ~MappedTrajectory();
    void create(const std::filesystem::path &path, std::size_t count);
    template <class Transfer> void receive(Transfer copy) {
        if (!data) throw std::runtime_error("trajectory mapping is not open");
        copy(data, length);
    }
    template <class Row> void put(std::size_t index, const Row &row) {
        static_assert(std::is_trivially_copyable_v<Row>);
        if (sizeof(Row) != width || index >= rows)
            throw std::out_of_range("trajectory row");
        std::memcpy(data + index * width, &row, width);
    }
    void finish();
};
} // namespace sts::train
