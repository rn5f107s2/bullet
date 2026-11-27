use acyclib::device::{function, operation::DiffableFromOutput};

use crate::{
    CudaDevice,
    kernel::{Expr, Kernel, KernelArgs, KernelInput},
};

const MAXIMUM_BLOCKS_Y: u32 = 32768;

const N: u32 = 32;
const HL: u32 = N * 64;

pub fn kernel(desc: function::SparseAffineActivate<CudaDevice>) -> Kernel {
    let output_shape = desc.weights_shape * desc.input_shape;
    let indices = desc.indices;

    assert_eq!(desc.weights_shape.size(), desc.weights.shape().size());
    assert_eq!(desc.input_shape.size(), indices.shape().size());
    assert_eq!(desc.input_shape.cols(), 1);
    assert_eq!(output_shape.cols(), 1);

    let bias = desc.biases.as_ref().map(|x| x.batch_size().is_some());

    let batched = indices.batch_size().is_some();
    let nnz = indices.sparse().nnz();
    let m = output_shape.rows();
    let vectorise = false;

    let code = kernel_str(bias, nnz, m, desc.activation, vectorise);

    let batch_size = Expr::Var;

    let mut inputs = vec![
        KernelInput::Size(batch_size.clone()),
        KernelInput::Slice {
            slice: desc.weights,
            layout: None,
            mutable: false,
            batched: false,
            shape: desc.weights_shape,
        },
        KernelInput::Slice { slice: indices, layout: Some(nnz), mutable: false, batched, shape: desc.input_shape },
        KernelInput::Slice { slice: desc.output, layout: None, mutable: true, batched, shape: output_shape },
    ];

    if let Some(bias) = desc.biases {
        let batched = bias.batch_size().is_some();
        let shape = bias.shape();
        assert_eq!(shape.size(), output_shape.size());

        inputs.push(KernelInput::Slice { slice: bias, layout: None, mutable: false, batched, shape: output_shape });
    }

    const MAXIMUM_BLOCKS_Y: Expr<i32> = Expr::Const(32768);

    let (chunks, threads, smem) = if vectorise {
        let m4 = m / 4;
        let threads = m4.min(1024);
        let chunks = m4.div_ceil(threads);
        (chunks, threads, 4 * nnz as u32)
    } else {
        let threads = m.min(1024);
        let chunks = m.div_ceil(threads);
        (chunks, threads, 0)
    };

    println!("m: {m}");

    let ky = batch_size.min(&MAXIMUM_BLOCKS_Y);
    let kz = (batch_size + MAXIMUM_BLOCKS_Y - 1) / MAXIMUM_BLOCKS_Y;
    let grid_dim = [Expr::Const(chunks as i32), ky, kz];
    let block_dim = [Expr::Const(threads as i32), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(smem as i32);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("SparseAffineActiveBackward".to_string(), code, args).unwrap() }
}

fn act_str(act: DiffableFromOutput) -> &'static str {
    match act {
        DiffableFromOutput::Identity => "x",
        DiffableFromOutput::ReLU => "x > 0.0F ? x : 0.0F",
        DiffableFromOutput::CReLU => "x < 0.0F ? 0.0F : (x > 1.0F ? 1.0F : x)",
        DiffableFromOutput::SCReLU => "x < 0.0F ? 0.0F : (x > 1.0F ? 1.0F : (x * x))",
        DiffableFromOutput::SqrReLU => "x < 0.0F ? 0.0F : (x * x)",
        DiffableFromOutput::Sigmoid => "1.0F / (1.0F + expf(-x))",
    }
}

fn kernel_str(bias: Option<bool>, nnz: usize, m: usize, activation: DiffableFromOutput, vectorise: bool) -> String {
    let op = format!("__device__ float op(float x) {{ return {}; }}", act_str(activation));

    let code = fallback_kernel(bias);

    let bias_args = if bias.is_some() { ", const float* B" } else { "" };

    let mut pdep_masks = String::new();

    const DIAGS: [u64; 15] = [
        0x0100_0000_0000_0000,
        0x0201_0000_0000_0000,
        0x0402_0100_0000_0000,
        0x0804_0201_0000_0000,
        0x1008_0402_0100_0000,
        0x2010_0804_0201_0000,
        0x4020_1008_0402_0100,
        0x8040_2010_0804_0201,
        0x0080_4020_1008_0402,
        0x0000_8040_2010_0804,
        0x0000_0080_4020_1008,
        0x0000_0000_8040_2010,
        0x0000_0000_0080_4020,
        0x0000_0000_0000_8040,
        0x0000_0000_0000_0080,
    ];


    for square in 0..64u64 {
        if square != 0 {
            pdep_masks.push_str(", ");
        }

        let file = square & 7;
        let rank = square / 8;

        let bit = 1u64 << square;

        let r = (0xffu64 << (rank * 8)) ^ (0x101010101010101u64 << file);
        let b = DIAGS[(7 + file - rank) as usize] ^ DIAGS[(file + rank) as usize].swap_bytes();
        let k =     bit << 8 
                       | bit >> 8 
                       | (if file != 0 { bit >> 1 | bit >> 9 | bit << 7 } else { 0 }) 
                       | (if file != 7 { bit << 1 | bit << 9 | bit >> 7 } else { 0 });

        let mask = (r | b) & !k;

        pdep_masks.push_str(&mask.to_string());
        pdep_masks.push_str("ull");
    }

    format!(
        "
        constexpr int MaximumBlocksY = {MAXIMUM_BLOCKS_Y};

        {op}

        __constant__ unsigned long long PDEP_MASKS[64] = {{ {pdep_masks} }};

        extern \"C\" __global__ void kernel(
            const int k,
            const float* A,
            const int* X,
            float* Y{bias_args})
        {{
            constexpr int m = {m};
            constexpr int nnz = {nnz};
            const int loc = MaximumBlocksY * blockIdx.z + blockIdx.y;
            const int row = blockIdx.x * blockDim.x + threadIdx.x;
            {code}
        }}"
    )
}

fn fallback_kernel(_bias: Option<bool>) -> String {
    format!(
        "
        if (row >= m || loc >= k) return;

        Y[m * loc + row] = 0;

        if (row >= nnz * {N})
            return;

        float sum = 0.0F;

        const int indexMask = 0b1111111111;

        const int featIdx = row / {N};
        const int raw     = X[nnz * loc + featIdx];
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

        while (mask) {{
            const unsigned long long lsb = mask & (-mask);
            mask ^= lsb;

            if (compact & srcBit) {{
                blockerBB |= lsb;
            }}

            srcBit <<= 1;
        }}

        // end pdep

        const int idx = row % {N};

        const int flip = 7 * !!(sq & 4);

        const int nRow   = pc * {HL} + idx + (sq ^ flip) * {N};
        const int outRow = c  * {HL} + idx + sq * {N};

        for (int i = 0; i < nnz; i++) {{
            const int j = X[nnz * loc + i];

            if (j <= -1) break;

            const int f = (j & indexMask) ^ flip;
            const int s = j & 0b111111;

            sum += A[f * 24576 + nRow];

            if (blockerBB & (1ULL << s)) sum += A[(768 + f) * 24576 + nRow];
        }}

        Y[m * loc + outRow] = op(sum);"
    )
}
