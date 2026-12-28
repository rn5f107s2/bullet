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
constexpr int Threads = m * nnz;

// One thread per (output neuron, feature) pair. The output must be initialised
// (to the bias or zero) before this kernel runs.
extern "C" __global__ void kernel(
    const int k,
    const float* W,
    const int* X,
    const float* A,
    float* Y)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= Threads || loc >= k)
        return;

    const int f = tid / m;
    const int j = tid % m;

    const int feat = X[nnz * loc + f];

    if (feat == -1)
        return;

    const int pc = feat / 64;
    const int sq = feat % 64;

    const float* a = A + InSize * loc + sq * N;
    const float* w = W + (sq * N) * WStride + pc * m + j;

    float sum = 0.0F;

    for (int i = 0; i < N; i++)
        sum += a[i] * w[i * WStride];

    atomicAdd(&Y[m * loc + j], sum);
}
