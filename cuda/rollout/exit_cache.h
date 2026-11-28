#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

// One context serves one frozen teacher on a single CUDA stream. Width includes
// the owner column. Each owner has a distinct positive scope for this submission.
// The other columns are finite public resource floats. A root supplies at most
// maxLeavesPerOwner rows in one arrival. The producer can reuse its packet
// storage as soon as Receive completes on the stream.
struct ExitCache;
struct ExitCounts {
    int distinct, misses, invalid;
};
extern "C" {
cudaError_t stsExitCreate(ExitCache **out, int maxOwners, int maxLeavesPerOwner, int width,
                          std::uint64_t budgetBytes, cudaStream_t stream);
cudaError_t stsExitDestroy(ExitCache *cache);
// All tensor pointers are on device. Begin, Seal, Gather and Finish use the
// context stream. Receive publishes cache hits to values[leafIds] as each packet
// arrives. It never needs future owners, their rows, or a teacher result.
cudaError_t stsExitBegin(ExitCache *cache, const std::int64_t *scopes, float *values, int owners,
                         ExitCounts *counts);
// A rule graph writes the row count on device. The same receive graph can
// replay any number of times with changing packet sizes, including zero. Enqueue
// directly on the rule producer's stream, including during capture. The caller
// orders packets after Begin, before Seal, and with respect to each other.
cudaError_t stsExitReceiveOnStream(ExitCache *cache, const float *features, const std::int64_t *leafIds,
                                   const int *rows, int capacity, cudaStream_t producer);
cudaError_t stsExitSeal(ExitCache *cache);
// Destination has room for counts->misses rows of width floats.
cudaError_t stsExitGather(ExitCache *cache, float *destination);
// Supply one float per miss in submission order. Only misses write leaf values
// in this phase. A failed teacher may abandon the submission without changing LRU.
cudaError_t stsExitFinish(ExitCache *cache, const float *scores);
cudaError_t stsExitAbandon(ExitCache *cache);
}
