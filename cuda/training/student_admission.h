#pragma once
namespace sts::train {
// Ordinary turns only use entity slots 0..25, including the selected target's
// source token. A card-selection screen can expose the full 121-slot vocabulary.
constexpr int normalStudentTokens = 26, selectionStudentTokens = 121;
constexpr int studentPacketRows = 16384, studentAdmissionThreads = studentPacketRows / 32;
// Launch geometry only. Each persistent kernel strides through its exact device counts.
constexpr int studentGridRows[] = {32, 256, 1024, studentPacketRows};
struct StudentCharges {
    unsigned selections, growing;
};
}
