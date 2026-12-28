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
constexpr int JT = (m + 31) / 32;

// One warp per feature. Lanes map to output neurons; per block neuron the
// lane values are reduced with shuffles and lane 0 accumulates the result.
extern "C" __global__ void kernel(
    const int k,
    const float* W,
    const int* X,
    const float* Yg,
    float* Ag)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    const int f = tid >> 5;
    const int lane = tid & 31;

    if (f >= nnz || loc >= k)
        return;

    const int feat = X[nnz * loc + f];

    if (feat == -1)
        return;

    const int pc = feat / 64;
    const int sq = feat % 64;

    const float* yg = Yg + m * loc;

    for (int i = 0; i < N; i++) {
        const float* w = W + (sq * N + i) * WStride + pc * m;

        float acc = 0.0F;

        for (int t = 0; t < JT; t++) {
            const int j = lane + 32 * t;

            if (j < m)
                acc += w[j] * yg[j];
        }

        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffff, acc, off);

        if (lane == 0)
            atomicAdd(&Ag[InSize * loc + sq * N + i], acc);
    }
}
