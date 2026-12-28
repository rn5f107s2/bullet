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
constexpr int Threads = nnz * N * m;

// One thread per (feature, block neuron, output neuron) pair; accumulates the
// outer product A_block (x) dY into the piece's weight slice.
extern "C" __global__ void kernel(
    const int k,
    const int* X,
    const float* A,
    const float* Yg,
    float* Wg)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= Threads || loc >= k)
        return;

    const int f = tid / (N * m);
    const int rem = tid % (N * m);
    const int i = rem / m;
    const int j = rem % m;

    const int feat = X[nnz * loc + f];

    if (feat == -1)
        return;

    const float g = Yg[m * loc + j];

    if (g == 0.0F)
        return;

    const int pc = feat / 64;
    const int sq = feat % 64;

    const float a = A[InSize * loc + sq * N + i];

    atomicAdd(&Wg[(sq * N + i) * WStride + pc * m + j], a * g);
}
