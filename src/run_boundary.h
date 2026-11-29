#pragma once
#include "game/GameContext.h"
#include <iosfwd>
namespace sts::train {
// Serialize the room as it stands. Resume instructions and unwitnessed
// reward RNG are data, so loading a room never calls its constructor by seed.
void writeRoom(std::ostream &, const GameContext &);
GameContext readRoom(std::istream &);
} // namespace sts::train
