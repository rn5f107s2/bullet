#ifndef STUFF
#define DECL_MAXY 1
#define DECL_OUT 1
#define DECL_NPS 1
#endif

constexpr int MaximumBlocksY = DECL_MAXY;
constexpr int m = DECL_OUT;
constexpr int N = DECL_NPS;
constexpr int InSize = N * 64;
constexpr int WStride = m * 12;

// One thread per input neuron; the square's piece is looked up in the table.
extern "C" __global__ void kernel(
    const int k,
    const float* W,
    const float* T,
    const float* Yg,
    float* Ag)
{
    const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
    const int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= InSize || loc >= k)
        return;

    const int pc = (int)T[64 * loc + row / N];

    if (pc == -1)
        return;

    const float* w = W + row * WStride + pc * m;
    const float* yg = Yg + m * loc;

    float sum = 0.0F;

    for (int j = 0; j < m; j++)
        sum += w[j] * yg[j];

    atomicAdd(&Ag[InSize * loc + row], sum);
}
