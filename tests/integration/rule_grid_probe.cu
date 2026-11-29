extern "C" __global__ void observe_grid(unsigned *blocks) {
    if (!blockIdx.x && !threadIdx.x) *blocks = gridDim.x;
}
