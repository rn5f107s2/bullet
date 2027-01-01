#ifndef STUFF
#define DECL_MAXY 1
#define DECL_OUT 1
#define DECL_NPS 1
#define DECL_NNZ 1
#define BIAS_ARG
#define BIAS_BACKPROP
#endif

constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int m = DECL_OUT;
constexpr int N = DECL_NPS;
constexpr int nnz = DECL_NNZ;
constexpr int InSize = N * 64;
constexpr int OutSize = m * 64;
constexpr int WStride = m * 12;

extern "C" __global__ void kernel(
    const int k,
    const int* X,
    const float* A,
    const float* Yg,
    float* Wg
    BIAS_ARG)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= m || loc >= k)
        return;

    const int* tX = X + nnz * loc;
    const float* tA = A + InSize * loc;

    for (int i = 0; i < nnz; i++) {
        const int feat = tX[i];

        if (feat == -1)
            break;

        const int pc = feat / 64;
        const int sq = feat % 64;

        const float g = Yg[OutSize * loc + sq * m + row];

        if (g == 0.0F)
            continue;

        BIAS_BACKPROP

        float* w = Wg + (sq * N) * WStride + pc * m + row;
        const float* a = tA + sq * N;

        for (int j = 0; j < N; j++)
            atomicAdd(&w[j * WStride], a[j] * g);
    }
}
