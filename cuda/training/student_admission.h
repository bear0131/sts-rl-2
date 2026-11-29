#pragma once
namespace sts::train {
// Ordinary turns only use entity slots 0..25, including the selected target's
// source token. A card-selection screen can expose the full 121-slot vocabulary.
constexpr int normalStudentTokens = 26, selectionStudentTokens = 121;
constexpr int studentPacketRows = 16384, studentAdmissionThreads = studentPacketRows / 32;
struct StudentCharges {
    unsigned selections, growing;
};
}
