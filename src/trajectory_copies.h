#pragma once
#include "rollout_driver.h"
#include <array>
#include <condition_variable>
#include <functional>
#include <mutex>

namespace sts::train::driver {
// Only the transfer must finish before a source packet is reused. File I/O
// runs on a different CPU thread. Memory use is independent of rollout length.
class PacketCopies {
    struct Page {
        void *host{};
        CUevent ready{};
        std::function<void()> consume;
    };
    std::array<Page, 4> pages{};
    std::size_t bytes;
    CUcontext context{};
    std::mutex mutex;
    std::condition_variable changed;
    std::thread writer;
    std::exception_ptr failure;
    unsigned long long submitted{}, retired{};
    bool stopping = false;
    void consume() {
        try {
            check(cuCtxSetCurrent(context), "bind trajectory copy context");
            for (;;) {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return stopping || retired < submitted; });
                if (retired == submitted)
                    return;
                auto &page = pages[retired % pages.size()];
                lock.unlock();
                check(cuEventSynchronize(page.ready), "receive trajectory packet");
                page.consume();
                lock.lock();
                page.consume = {};
                ++retired;
                changed.notify_all();
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            failure = std::current_exception();
            changed.notify_all();
        }
    }
    void release() noexcept {
        for (auto &p : pages) {
            if (p.ready)
                cuEventDestroy(p.ready);
            if (p.host)
                cuMemFreeHost(p.host);
        }
    }

  public:
    explicit PacketCopies(std::size_t capacity) : bytes(capacity) {
        check(cuCtxGetCurrent(&context), "trajectory context");
        try {
            for (auto &p : pages) {
                check(cuMemAllocHost(&p.host, bytes), "pinned trajectory packet");
                check(cuEventCreate(&p.ready, CU_EVENT_DISABLE_TIMING | CU_EVENT_BLOCKING_SYNC),
                      "trajectory event");
            }
            writer = std::thread([this] { consume(); });
        } catch (...) {
            release();
            throw;
        }
    }
    template <class T, class Visitor> void copy(CUdeviceptr device, int n, Visitor visit) {
        if (!n)
            return;
        require(n > 0 && std::size_t(n) * sizeof(T) <= bytes, "trajectory packet exceeds capacity");
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return failure || submitted - retired < pages.size(); });
        if (failure)
            std::rethrow_exception(failure);
        auto &p = pages[submitted % pages.size()];
        const T *host = static_cast<const T *>(p.host);
        p.consume = [host, n, visit] {
            for (int i = 0; i < n; ++i)
                visit(host[i]);
        };
        check(cuMemcpyDtoHAsync(p.host, device, std::size_t(n) * sizeof(T), nullptr),
              "copy completed model inputs");
        check(cuEventRecord(p.ready, nullptr), "publish trajectory packet");
        ++submitted;
        changed.notify_all();
    }
    void drain() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [&] { return failure || submitted == retired; });
        if (failure)
            std::rethrow_exception(failure);
    }
    ~PacketCopies() {
        {
            std::lock_guard lock(mutex);
            stopping = true;
            changed.notify_all();
        }
        if (writer.joinable())
            writer.join();
        cuStreamSynchronize(nullptr);
        release();
    }
};
} // namespace sts::train::driver
