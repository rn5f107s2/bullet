#ifndef STUFF
#define INV_DERIV 1.0F
#define BIAS_ARG
#define DECL_MAXY 1
#define DECL_M 1
#define DECL_NNZ 1
#define BIAS_BACKPROP
#endif

constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int m = DECL_M;
constexpr int nnz = DECL_NNZ;

constexpr int N = 48;
constexpr int HL = N * 64;
constexpr int M  = HL * 12;

__device__ float op([[maybe_unused]] float x) {
    return INV_DERIV;
}

extern "C" __global__ void kernel(
    const int k,
    const int* X,
    const float* Y,
    const float* Yg,
    float* Ag
    BIAS_ARG)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= nnz * N || loc >= k)
        return;

    const int* tX = X + nnz * loc;
    const int offset = m * loc;

    int index = row / N;

    const int feat = tX[index];

    if (feat == -1)
        return;

    const int pc = feat / 64;
    const int sq = feat % 64;
    const int c  = pc < 6;

    const int idx = row % N;

    const int flip = 7 * !!(sq & 4);

    const int nRow   = pc * HL + idx + (sq ^ flip) * N;
    const int outRow = c  * HL + idx + sq * N;

    const float tE = op(Y[offset + outRow]) * Yg[offset + outRow];

    for (int i = 0; i < nnz; i++) {
        const int j = tX[i] ^ flip;

        if (j <= -1)
            break;

        if (tE != 0.0F)
            /* ????????????? */
            atomicAdd(&Ag[j * M + nRow], tE);
    }
}
