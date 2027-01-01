constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int N = DECL_N;
constexpr int InSize = N * 64;

// One thread per input element; broadcasts the output gradient of its element into
// every block. Atomics are used because the gradient buffer may already hold
// contributions from other operations.
extern "C" __global__ void kernel(const int k, const float* Yg, float* Ag)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= InSize || loc >= k)
        return;

    const int i = row % N;

    atomicAdd(&Ag[InSize * loc + row], Yg[N * loc + i]);
}
