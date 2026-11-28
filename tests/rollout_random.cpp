#include "../src/rollout_checkpoint.h"
#include <algorithm>
#include <array>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace sts::rollout;

namespace {
void require(bool valid, const char* reason) {
    if (!valid) throw std::runtime_error(reason);
}

auto sample(Decision decision, int actions) {
    std::array<int, public_buttons> buttons{};
    for (int i = 0; i < actions; ++i) buttons[i] = public_buttons - i - 1;
    auto canonical = buttons;
    shuffleButtons(decision, buttons.data(), actions);
    auto sorted = buttons;
    std::sort(sorted.begin(), sorted.begin() + actions);
    std::reverse(canonical.begin(), canonical.begin() + actions);
    require(canonical == sorted, "invalid legal permutation");
    return buttons;
}

void check() {
    const auto known = philox({0,0,0,0}, 0, 0);
    require(known.x == 0x6627e8d5u && known.y == 0xe169c58du &&
            known.z == 0xbc57ac4cu && known.w == 0x9b00dbd8u, "Philox4x32-10 vector");
    const Decision first{newLaneKey(1947, 206), 0x100000025ull};
    const Decision second{importLaneKey(318769, 228), 745};
    const auto expected = sample(first, 17);
    const auto expected_action = ticket(first, Draw::RealAction);
    U64 paired[5], actual[5], other[5];
    writeWorld(first, 7, paired);
    for (int n = public_buttons; n > 1; --n) sample({second.lane_key, second.ordinal + U64(n)}, n);
    std::stringstream saved;
    writeLaneCursors(saved, {second, first});
    const auto restored = readLaneCursors(saved, 2);
    require(sample(restored[1], 17) == expected && ticket(restored[1], Draw::RealAction) == expected_action,
            "another lane or remapping changed the action");
    writeWorld(restored[1], 7, actual);
    writeWorld(restored[1], 6, other);
    require(std::equal(actual, actual + 5, paired) && !std::equal(actual, actual + 5, other) &&
            (actual[3] & 1), "paired common world changed");
    require(ticket(first, Draw::RootNonce) != expected_action &&
            ticket({first.lane_key, first.ordinal + 1}, Draw::RealAction) != expected_action, "random domain");
    bool invalid = false;
    try { writeLaneCursors(saved, {first, first}); } catch (const std::invalid_argument&) { invalid = true; }
    require(invalid, "duplicate logical lanes accepted");
    std::istringstream truncated(saved.str().substr(0, saved.str().size()-1));
    invalid = false;
    try { readLaneCursors(truncated, 2); } catch (const std::invalid_argument&) { invalid = true; }
    require(invalid, "truncated cursor accepted");
}
}

int main() {
    try { check(); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
