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
    const float* W,
    const int* X,
    const float* Yg,
    float* Ag)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= InSize || loc >= k)
        return;

    const int sq = row / N;

    int pc = -1;

    const int* tX = X + nnz * loc;

    for (int i = 0; i < nnz; i++) {
        const int feat = tX[i];

        if (feat == -1)
            break;

        if (feat % 64 == sq) {
            pc = feat / 64;
            break;
        }
    }

    if (pc == -1)
        return;

    const float* w = W + row * WStride + pc * m;
    const float* yg = Yg + OutSize * loc + sq * m;

    float sum = 0.0F;

    for (int j = 0; j < m; j++)
        sum += w[j] * yg[j];

    atomicAdd(&Ag[InSize * loc + row], sum);
}
