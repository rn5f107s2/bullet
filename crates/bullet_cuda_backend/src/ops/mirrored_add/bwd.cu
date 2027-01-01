constexpr int N = DECL_N;
constexpr int Size = DECL_SIZE;

// Scatters the output gradients into the rhs gradient blocks of the mirrored squares.
// The mapping is a bijection within each position, so no two threads touch the same
// address; atomics are used because the gradient buffer may already hold contributions
// from other operations.
extern "C" __global__ void kernel(const int size, const float* Yg, float* Rg)
{
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= size)
        return;

    const int row = tid % Size;
    const int blk = row / N;
    const int idx = row % N;

    atomicAdd(&Rg[tid - row + (blk ^ 56) * N + idx], Yg[tid]);
}
