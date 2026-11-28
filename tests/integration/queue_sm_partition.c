/* The driver supplies two mutually disjoint subsets from one split. */
#include <cuda.h>
#include <stdint.h>
#include <stdlib.h>

struct queue_partition {
    CUgreenCtx context[2];
    CUstream stream[2];
};

void close_queue_partition(struct queue_partition *p) {
    if (!p) return;
    for (int i = 0; i < 2; ++i) {
        if (p->stream[i]) cuStreamDestroy(p->stream[i]);
        if (p->context[i]) cuGreenCtxDestroy(p->context[i]);
    }
    free(p);
}

int open_queue_partition(int device, unsigned requested, struct queue_partition **result,
                         uintptr_t streams[2], unsigned counts[2]) {
    CUdevResource full, pieces[2];
    unsigned groups = 1;
    CUresult rc = cuDeviceGetDevResource(device, &full, CU_DEV_RESOURCE_TYPE_SM);
    if (rc != CUDA_SUCCESS) return rc;
    rc = cuDevSmResourceSplitByCount(&pieces[0], &groups, &full, &pieces[1], 0, requested);
    if (rc != CUDA_SUCCESS) return rc;
    if (groups != 1 || !pieces[0].sm.smCount || !pieces[1].sm.smCount ||
        pieces[0].sm.smCount + pieces[1].sm.smCount != full.sm.smCount)
        return CUDA_ERROR_INVALID_VALUE;
    struct queue_partition *p = calloc(1, sizeof(*p));
    if (!p) return CUDA_ERROR_OUT_OF_MEMORY;
    for (int i = 0; i < 2; ++i) {
        CUdevResourceDesc desc;
        rc = cuDevResourceGenerateDesc(&desc, &pieces[i], 1);
        if (rc == CUDA_SUCCESS)
            rc = cuGreenCtxCreate(&p->context[i], desc, device, CU_GREEN_CTX_DEFAULT_STREAM);
        if (rc == CUDA_SUCCESS)
            rc = cuGreenCtxStreamCreate(&p->stream[i], p->context[i], CU_STREAM_NON_BLOCKING, 0);
        if (rc != CUDA_SUCCESS) {
            close_queue_partition(p);
            return rc;
        }
        streams[i] = (uintptr_t)p->stream[i];
        counts[i] = pieces[i].sm.smCount;
    }
    *result = p;
    return CUDA_SUCCESS;
}

/* Explicit dependencies keep each branch ordered and let the GPU launch the two
   queues for a whole group without a host call at each scoring/rules boundary. */
int build_queue_graph(const uintptr_t children[], const int prior_stage[], const int prior_branch[],
                      unsigned count, CUgraphExec *out) {
    CUgraph graph;
    if (!count) return CUDA_ERROR_INVALID_VALUE;
    CUresult rc = cuGraphCreate(&graph, 0);
    if (rc != CUDA_SUCCESS) return rc;
    CUgraphNode *nodes = calloc(count, sizeof(*nodes));
    if (!nodes) rc = CUDA_ERROR_OUT_OF_MEMORY;
    for (unsigned i = 0; i < count && rc == CUDA_SUCCESS; ++i) {
        CUgraphNode deps[2];
        unsigned n = 0;
        int stage = prior_stage[i], branch = prior_branch[i];
        if (stage >= (int)i || branch >= (int)i || stage < -1 || branch < -1) {
            rc = CUDA_ERROR_INVALID_VALUE;
            break;
        }
        if (stage >= 0) deps[n++] = nodes[stage];
        if (branch >= 0 && branch != stage) deps[n++] = nodes[branch];
        rc = cuGraphAddChildGraphNode(&nodes[i], graph, deps, n, (CUgraph)children[i]);
    }
    if (rc == CUDA_SUCCESS) rc = cuGraphInstantiateWithFlags(out, graph, 0);
    free(nodes);
    cuGraphDestroy(graph);
    return rc;
}
