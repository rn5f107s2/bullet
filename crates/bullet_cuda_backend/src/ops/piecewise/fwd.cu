#ifndef STUFF
#define DECL_MAXY 1
#define DECL_OUT 1
#define DECL_NPS 1
#define DECL_NNZ 1
#define DECL_BJ 1
#define BIAS_ARG
#endif

constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int m = DECL_OUT;
constexpr int N = DECL_NPS;
constexpr int nnz = DECL_NNZ;
constexpr int BJ = DECL_BJ;
constexpr int InSize = N * 64;
constexpr int WStride = m * 12;

// One thread per (feature, output neuron) pair. Each block covers all features
// for BJ output neurons of one position, reduces the feature dimension through
// shared memory and writes the final values (bias included) - no atomics on
// global memory.
extern "C" __global__ void kernel(
    const int k,
    const float* W,
    const int* X,
    const float* A,
    float* Y
    BIAS_ARG)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;

    if (loc >= k)
        return;

    const int tid = threadIdx.x;
    const int f = tid / BJ;
    const int j_local = tid % BJ;
    const int j = j_local + BJ * blockIdx.x;

    __shared__ float smem[BJ];

    if (f == 0)
        smem[j_local] = 0.0F;

    __syncthreads();

    const int feat = X[nnz * loc + f];

    float sum = 0.0F;

    if (feat != -1 && j < m) {
        const int pc = feat / 64;
        const int sq = feat % 64;

        const float* a = A + InSize * loc + sq * N;
        const float* w = W + (sq * N) * WStride + pc * m + j;

        for (int i = 0; i < N; i++)
            sum += a[i] * w[i * WStride];
    }

    atomicAdd(&smem[j_local], sum);

    __syncthreads();

    if (f == 0 && j < m)
        Y[m * loc + j] = smem[j_local] + BIAS_LOAD;
}
