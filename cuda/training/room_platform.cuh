#pragma once
#include "device_std.h"

// Room ownership belongs to one game. Clones can share immutable event
// entrances, continuation frames and maps within that game.
namespace std {
template <class T> class shared_ptr {
    template <class U> friend class shared_ptr;
    T *ptr{};
    int *owners{};

  public:
    shared_ptr() = default;
    shared_ptr(nullptr_t) {}
    explicit shared_ptr(T *p) : ptr(p), owners(p ? new int(1) : nullptr) { assert(!ptr || owners); }
    template <class U> shared_ptr(const shared_ptr<U> &other) : ptr(other.ptr), owners(other.owners) {
        if (owners)
            ++*owners;
    }
    shared_ptr(const shared_ptr &other) : ptr(other.ptr), owners(other.owners) {
        if (owners)
            ++*owners;
    }
    ~shared_ptr() { reset(); }
    shared_ptr &operator=(shared_ptr other) {
        swap(ptr, other.ptr);
        swap(owners, other.owners);
        return *this;
    }
    void reset() {
        if (owners && --*owners == 0) {
            delete ptr;
            delete owners;
        }
        ptr = nullptr;
        owners = nullptr;
    }
    T *operator->() const { return ptr; }
    T &operator*() const { return *ptr; }
    bool operator==(const shared_ptr &other) const { return ptr == other.ptr; }
    explicit operator bool() const { return ptr != nullptr; }
};
template <class T, class... Args> shared_ptr<T> make_shared(Args &&...args) {
    auto *p = new T(static_cast<Args &&>(args)...);
    assert(p);
    return shared_ptr<T>(p);
}

template <> struct bitset<384> {
    uint64_t words[6]{};
    bool test(size_t i) const {
        assert(i < 384);
        return (words[i / 64] >> (i % 64)) & 1;
    }
    void set(size_t i) {
        assert(i < 384);
        words[i / 64] |= uint64_t(1) << (i % 64);
    }
};
template <class T, size_t N> constexpr size_t size(const T (&)[N]) { return N; }
inline float ceil(float v) { return ::ceilf(v); }
inline double ceil(double v) { return ::ceil(v); }
class ifstream;
// Invalid simulator inputs terminate the device invocation at the original
// throw site. The GPU module never unwinds a room into another backend.
struct logic_error {
    explicit logic_error(const char *) {}
};
using runtime_error = logic_error;
using invalid_argument = logic_error;
} // namespace std
