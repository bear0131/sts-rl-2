#pragma once
#include "training/observation_writer.h"

namespace sts::train {
inline Observation &observationDestination(DeviceTrajectory bank, int owner, int step) {
    assert(unsigned(owner) < unsigned(bank.owners) && unsigned(step) <= unsigned(bank.steps));
    const int column = bank.column[owner];
    assert(unsigned(column) < unsigned(bank.owners));
    const int row = step * bank.owners + column;
    if (!threadIdx.x) {
        const int previous = atomicCAS(bank.seen + row, 0, 1);
        assert(previous == 0);
        atomicAdd(bank.arrivals, 1);
    }
    return bank.observations[row];
}
} // namespace sts::train

extern "C" __global__ void room_archive_bases(sts::train::DeviceTrajectory bank, const sts::train::UpperRow *rows,
                                              const sts::train::UpperLane *tail) {
    const auto &r = rows[blockIdx.x];
    assert(unsigned(r.owner) < unsigned(bank.owners));
    if (tail && (r.phase != 1 || tail[r.owner].state == sts::train::InBattle)) return;
    auto *dest = reinterpret_cast<unsigned char *>(bank.bases + r.owner);
    const auto *src = reinterpret_cast<const unsigned char *>(&r);
    for (int i = threadIdx.x; i < sizeof(r); i += blockDim.x) dest[i] = src[i];
}
extern "C" __global__ void room_archive_upper(sts::train::DeviceTrajectory bank, const sts::train::UpperRow *rows,
                                               int tailStep) {
    const auto &r = rows[blockIdx.x];
    if (tailStep >= 0 && r.phase == 1) return;
    auto &dest = observationDestination(bank, r.owner, tailStep >= 0 ? tailStep : r.step);
    sts::train::ObservationWriter{int(threadIdx.x), int(blockDim.x)}.upper(dest, r);
}
extern "C" __global__ void room_archive_combat(sts::train::DeviceTrajectory bank, const sts::train::TeacherRow *rows) {
    const auto &r = rows[blockIdx.x];
    if (r.owner < 0 || r.cut >= 0) return;
    auto &dest = observationDestination(bank, r.owner, r.step);
    const auto &base = bank.bases[r.owner];
    assert(base.phase == 1);
    sts::train::ObservationWriter writer{int(threadIdx.x), int(blockDim.x)};
    writer.upper(dest, base);
    __syncthreads();
    const bool valid = writer.combat(dest, r);
    assert(valid);
}
extern "C" __global__ void room_archive_tail_owners(const sts::train::UpperRow *rows,
        const sts::train::UpperLane *owners, int count, int *sizes, int *combat, int *entrances) {
    const int owner = blockIdx.x * blockDim.x + threadIdx.x;
    if (owner >= count || rows[owner].phase != 1) return;
    combat[atomicAdd(sizes, 1)] = owner;
    if (owners[owner].state != sts::train::InBattle) entrances[atomicAdd(sizes + 1, 1)] = owner;
}
