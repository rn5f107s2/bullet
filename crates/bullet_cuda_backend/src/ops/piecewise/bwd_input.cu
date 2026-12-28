#ifndef STUFF
#define DECL_MAXY 1
#define DECL_OUT 1
#define DECL_NPS 1
#define DECL_NNZ 1
#endif

constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int m = DECL_OUT;
constexpr int N = DECL_NPS;
constexpr int nnz = DECL_NNZ;
constexpr int InSize = N * 64;
constexpr int WStride = m * 12;

// One thread per (feature, block neuron): scatters the input gradient block of
// its feature. Each gradient element is written by at most one thread.
extern "C" __global__ void kernel(
    const int k,
    const int* X,
    const float* W,
    const float* Yg,
    float* Ag)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= nnz * N || loc >= k)
        return;

    const int feat = X[nnz * loc + tid / N];

    if (feat == -1)
        return;

    const int pc = feat / 64;
    const int sq = feat % 64;
    const int row = sq * N + tid % N;

    const float* w = W + row * WStride + pc * m;
    const float* yg = Yg + m * loc;

    float sum = 0.0F;

    for (int j = 0; j < m; j++)
        sum += w[j] * yg[j];

    atomicAdd(&Ag[InSize * loc + row], sum);
}
