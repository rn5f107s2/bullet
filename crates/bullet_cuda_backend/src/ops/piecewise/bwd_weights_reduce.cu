#ifndef STUFF
#define DECL_SIZE 1
#define DECL_CHUNKS 1
#endif

constexpr int Size = DECL_SIZE;
constexpr int Chunks = DECL_CHUNKS;

// Phase 2: reduce the per-chunk workspace slices into the weight gradients.
extern "C" __global__ void kernel(const float* Ws, float* Wg)
{
    const int e = blockIdx.x * blockDim.x + threadIdx.x;

    if (e >= Size)
        return;

    float sum = 0.0F;

    for (int c = 0; c < Chunks; c++)
        sum += Ws[(long long)c * Size + e];

    atomicAdd(&Wg[e], sum);
}
