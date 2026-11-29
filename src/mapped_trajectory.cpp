#include "mapped_trajectory.h"
#include <cerrno>
#include <limits>
#include <system_error>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace sts::train {
namespace {
[[noreturn]] void fail(const char *operation) {
#ifdef _WIN32
    throw std::system_error(int(GetLastError()), std::system_category(), operation);
#else
    throw std::system_error(errno, std::generic_category(), operation);
#endif
}
} // namespace
MappedTrajectory::~MappedTrajectory() { release(); }
void MappedTrajectory::release() noexcept {
#ifdef _WIN32
    if (data)
        UnmapViewOfFile(data);
    if (section)
        CloseHandle(section);
    if (file)
        CloseHandle(file);
    section = nullptr;
    file = nullptr;
#else
    if (data)
        munmap(data, length);
    if (file >= 0)
        ::close(file);
    file = -1;
#endif
    data = nullptr;
}
void MappedTrajectory::create(const std::filesystem::path &path, std::size_t count) {
    if (!width || !count || count > std::numeric_limits<std::size_t>::max() / width)
        throw std::length_error("invalid trajectory size");
    rows = count;
    length = count * width;
#ifdef _WIN32
    HANDLE handle = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE)
        fail("create trajectory");
    file = handle;
    ULARGE_INTEGER bytes{};
    bytes.QuadPart = length;
    section = CreateFileMappingW(file, nullptr, PAGE_READWRITE, bytes.HighPart, bytes.LowPart, nullptr);
    if (!section)
        fail("size trajectory");
    data = static_cast<unsigned char *>(MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, length));
    if (!data)
        fail("map trajectory");
#else
    file = ::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (file < 0)
        fail("create trajectory");
    if (ftruncate(file, static_cast<off_t>(length)))
        fail("size trajectory");
    void *mapping = mmap(nullptr, length, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0);
    if (mapping == MAP_FAILED)
        fail("map trajectory");
    data = static_cast<unsigned char *>(mapping);
#endif
}
void MappedTrajectory::finish() {
#ifdef _WIN32
    if (!FlushViewOfFile(data, length) || !FlushFileBuffers(file))
        fail("flush trajectory");
#else
    if (msync(data, length, MS_SYNC) || fsync(file))
        fail("flush trajectory");
#endif
    release();
}
} // namespace sts::train
