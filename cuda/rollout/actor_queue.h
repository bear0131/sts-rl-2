#pragma once
#include <cuda_runtime.h>

// Bound once per group of real games. Physical search slots may be reused.
// A layout row contains the global leaf offset, budget, number of buttons and
// the public buttons in their original round-robin order. The actor owns one
// output row per logical root until the caller has consumed its next action.
struct ActorRows {
    int owners;
    const int* layout;
    float* leaves;
    int* settled;
    int* phase;
    float* mean;
    int* visits;
    int* selected;
    int* posted; // offered roots, committed games, commits observed while rules were live, model calls
    int* bell;
};
struct ActorGraph;
extern "C" {
cudaError_t stsActorBind(ActorRows* device, ActorRows rows, cudaStream_t stream);
cudaError_t stsActorTerminals(ActorRows* board, const long long* roots, const long long* generations,
                              const int* budgets, const int* completed, const int* outcomes,
                              const long long* ruleStatus, int slots, int capacity, cudaStream_t stream);
cudaError_t stsActorOffer(ActorRows* board, int maxOwners, cudaStream_t stream);
// The model graph reads selected[] and the selected roots' immutable means and
// visits. It owns inference, sampling and publication of the new game state.
cudaError_t stsActorCreate(ActorGraph** out, ActorRows* board, cudaGraph_t model, cudaStream_t consumer);
cudaError_t stsActorDestroy(ActorGraph* actor);
// Open arms the consumer before the caller submits any rule work. Its
// kernels can wake the actor while the rest of that rule graph is still running.
// All calls for this actor use the same independent consumer stream.
cudaError_t stsActorOpen(ActorGraph* actor, int* bell, cudaStream_t producer, cudaStream_t consumer);
cudaError_t stsActorClose(ActorGraph* actor, int* bell, cudaStream_t producer);
// Run after the last teacher results arrive, also on the consumer stream.
cudaError_t stsActorFlush(ActorGraph* actor, cudaStream_t consumer);
// destinations[owner] = (game, combat-model row). The model reads its original
// padded tensor shape. Only claimed rows may reach the game or rollout buffer.
cudaError_t stsActorInputs(ActorRows* board, int owners, const int2* destinations,
                          float* means, bool* seen, int* count, cudaStream_t stream);
cudaError_t stsActorChoose(ActorRows* board, int owners, const int2* destinations,
                           const float* logp, const float* logits, const float* values, const unsigned long long* tickets,
                           unsigned long long ordinal, void* jobs, int* count, int* buttons,
                           float* behavior, float* finalLogits, float* finalValues,
                           unsigned long long* mailboxes, cudaStream_t stream);
cudaError_t stsActorCommitted(ActorRows* board, const int* count, cudaStream_t stream);
}
