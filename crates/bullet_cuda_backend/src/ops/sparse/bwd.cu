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

constexpr int N = 32;
constexpr int HL = N * 64;

__device__ float op([[maybe_unused]] float x) {
    return INV_DERIV;
}

__constant__ unsigned long long PDEP_MASKS[64] = { 9313761861428379900ull, 180779649147207928ull, 289501704256553201ull, 578721933553172707ull, 1157442771889684679ull, 2314886638996029583ull, 4630054752951992351ull, 9332167099941912639ull, 4693051017133095936ull, 9386102034266126336ull, 325459994839412992ull, 578862399935800064ull, 1157444424406451968ull, 2315169224277921536ull, 4702396038298738432ull, 9404792076597477120ull, 2382695594951704581ull, 4765391189886631946ull, 9530782384051519509ull, 614821793888403498ull, 1157867468698878036ull, 2387511056442261672ull, 4775021013356183632ull, 9550042026712432800ull, 1227517875221169417ull, 2455035746147371538ull, 4910072587528181028ull, 9820426645754882633ull, 1266166807559951506ull, 2460276016803784740ull, 4920270554352603208ull, 9840541108721983632ull, 649926803556993297ull, 1299852507602358818ull, 2599985394964833348ull, 5272027288750934408ull, 10544053482285208081ull, 2641361795644138530ull, 5210664902016911428ull, 10421329808328790152ull, 360565047204319521ull, 720848619431928386ull, 1513474457453479044ull, 3026668539441940488ull, 6053056703418732816ull, 12105833031355605537ull, 5764641609241609282ull, 11529284317994846340ull, 70931715758039361ull, 69805837478150786ull, 67835560190051332ull, 63895001335597064ull, 56013883593265168ull, 40251643830346016ull, 8726069087846977ull, 17733613152404610ull, 18158519234058076545ull, 17870294394406601218ull, 17365903408653140996ull, 16357120341912848392ull, 14339554199875883024ull, 10304420820568580128ull, 2233873686488826176ull, 4539804967015580289ull };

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

    const int indexMask = 0b1111111111;

    const int* tX = X + nnz * loc;
    const int offset = m * loc;

    int index = row / N;

    const int raw     = tX[index];
    const int feat    = raw & indexMask;
    const int compact = raw >> 10;

    if (raw == -1)
        return;

    const int pc = feat / 64;
    const int sq = feat % 64;
    const int c  = pc < 6;

    unsigned long long blockerBB = 0;

    // slow pdep make faster in the future

    unsigned long long mask = PDEP_MASKS[sq];
    int srcBit = 1;

    while (mask) {
        const unsigned long long lsb = mask & (-mask);
        mask ^= lsb;

        if (compact & srcBit) {
            blockerBB |= lsb;
        }

        srcBit <<= 1;
    }

    // end pdep


    const int idx = row % N;

    const int flip = 7 * !!(sq & 4);

    const int nRow   = pc * HL + idx + (sq ^ flip) * N;
    const int outRow = c  * HL + idx + sq * N;

    const float tE = op(Y[offset + outRow]) * Yg[offset + outRow];

    for (int i = 0; i < nnz; i++) {
        const int j = tX[i];

        if (j <= -1)
            break;

        const int f = (j & indexMask) ^ flip;
        const int s = j & 0b111111;

        if (tE != 0.0F) {
            /* ????????????? */
            atomicAdd(&Ag[f * 24576 + nRow], tE);

            if (blockerBB & (1ULL << s))
                atomicAdd(&Ag[(768 + f) * 24576 + nRow], tE);
        }
    }
}
