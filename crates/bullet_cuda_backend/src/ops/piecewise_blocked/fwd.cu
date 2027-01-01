#ifndef STUFF
#define DECL_MAXY 1
#define DECL_OUT 1
#define DECL_NPS 1
#define DECL_NNZ 1
#define DECL_OUTSIZE 1
#define BIAS_ARG
#endif

constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int m = DECL_OUT;
constexpr int N = DECL_NPS;
constexpr int nnz = DECL_NNZ;
constexpr int OutSize = DECL_OUTSIZE;
constexpr int InSize = N * 64;
constexpr int WStride = m * 12;

// One thread per output element. The output block of each square is produced solely by
// that square's input block, using the weight slice of the piece on it; blocks of
// squares without an entry are zeroed. No reduction is needed, as each output block has
// exactly one producing square.
extern "C" __global__ void kernel(
    const int k,
    const float* W,
    const int* X,
    const float* A,
    float* Y
    BIAS_ARG)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= OutSize || loc >= k)
        return;

    const int sq = row / m;
    const int j = row % m;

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

    if (pc == -1) {
        Y[OutSize * loc + row] = 0.0F;
        return;
    }

    const float* a = A + InSize * loc + sq * N;
    const float* w = W + (sq * N) * WStride + pc * m + j;

    float sum = BIAS_LOAD;

    for (int i = 0; i < N; i++)
        sum += a[i] * w[i * WStride];

    Y[OutSize * loc + row] = sum;
}
