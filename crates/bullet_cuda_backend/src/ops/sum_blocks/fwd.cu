constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int N = DECL_N;

// One thread per output element; sums the 64 blocks of the input position.
extern "C" __global__ void kernel(const int k, const float* A, float* Y)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= N || loc >= k)
        return;

    const float* a = A + 64 * N * loc + i;

    float sum = 0.0F;

    for (int n = 0; n < 64; n++)
        sum += a[n * N];

    Y[N * loc + i] = sum;
}
