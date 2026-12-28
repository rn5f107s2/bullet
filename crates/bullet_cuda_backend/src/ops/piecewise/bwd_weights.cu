#ifndef STUFF
#define DECL_OUT 1
#define DECL_NPS 1
#define DECL_BJ 1
#define DECL_CHUNKS 1
#endif

constexpr int m = DECL_OUT;
constexpr int N = DECL_NPS;
constexpr int BJ = DECL_BJ;
constexpr int Chunks = DECL_CHUNKS;
constexpr int InSize = N * 64;
constexpr int WStride = m * 12;

// GEMM style phase 1: each block owns the (square, piece, output tile) tile of
// the weight gradients and accumulates over its chunk of positions in
// registers, gated by the table, then plain-stores the result into its
// workspace slice. No atomics; a second kernel reduces the workspace.
extern "C" __global__ void kernel(
    const int k,
    const float* T,
    const float* A,
    const float* Yg,
    float* Ws)
{
    const int sq = blockIdx.y / 12;
    const int pc = blockIdx.y % 12;
    const int i = threadIdx.x / BJ;
    const int j = threadIdx.x % BJ + BJ * blockIdx.x;

    if (j >= m)
        return;

    const int chunk_size = (k + Chunks - 1) / Chunks;
    const int start = chunk_size * blockIdx.z;
    const int end = min(start + chunk_size, k);

    float acc = 0.0F;

    #pragma unroll 4
    for (int loc = start; loc < end; loc++) {
        if ((int)T[64 * loc + sq] == pc)
            acc += A[InSize * loc + sq * N + i] * Yg[m * loc + j];
    }

    const long long base = (long long)blockIdx.z * (InSize * WStride);
    Ws[base + (sq * N + i) * WStride + pc * m + j] = acc;
}
