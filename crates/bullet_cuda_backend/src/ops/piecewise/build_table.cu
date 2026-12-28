#ifndef STUFF
#define DECL_MAXY 1
#define DECL_NNZ 1
#endif

constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int nnz = DECL_NNZ;

// One thread per (position, square): stores the piece occupying the square, or
// -1 if it is empty.
extern "C" __global__ void kernel(const int k, const int* X, float* T)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int sq = threadIdx.x;

    if (sq >= 64 || loc >= k)
        return;

    const int* tX = X + nnz * loc;

    int pc = -1;

    for (int i = 0; i < nnz; i++) {
        const int feat = tX[i];

        if (feat == -1)
            break;

        if (feat % 64 == sq) {
            pc = feat / 64;
            break;
        }
    }

    T[64 * loc + sq] = (float)pc;
}
