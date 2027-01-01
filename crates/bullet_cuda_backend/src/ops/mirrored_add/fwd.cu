constexpr int N = DECL_N;
constexpr int Size = DECL_SIZE;

// One thread per element. Output block n is the sum of lhs block n and rhs block
// (n ^ 56), the square mirrored across the ranks.
extern "C" __global__ void kernel(const int size, const float* L, const float* R, float* Y)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= size)
        return;

    const int row = tid % Size;
    const int blk = row / N;
    const int idx = row % N;

    Y[tid] = L[tid] + R[tid - row + (blk ^ 56) * N + idx];
}
