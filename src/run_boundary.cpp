#include "run_boundary.h"
#include "training/room_codec.h"
#include <istream>
#include <ostream>
#include <stdexcept>

namespace sts::train {
namespace {
template <class Stream, bool reading> struct StreamBytes {
    Stream &stream;
    void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }
    void bytes(void *ptr, std::size_t n) {
        if constexpr (reading)
            check(bool(stream.read(static_cast<char *>(ptr), n)), "truncated room boundary");
        else
            check(bool(stream.write(static_cast<const char *>(ptr), n)), "room boundary write failed");
    }
};
} // namespace
void writeRoom(std::ostream &out, const GameContext &g) {
    StreamBytes<std::ostream, false> bytes{out};
    RoomCodec<false, decltype(bytes)>{bytes}.room(const_cast<GameContext &>(g));
}
GameContext readRoom(std::istream &in) {
    GameContext g{};
    StreamBytes<std::istream, true> bytes{in};
    RoomCodec<true, decltype(bytes)>{bytes}.room(g);
    return g;
}
} // namespace sts::train
