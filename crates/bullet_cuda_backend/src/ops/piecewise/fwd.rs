use acyclib::device::{function, tensor::Shape};

use crate::{
    CudaDevice,
    kernel::{Expr, Kernel, KernelArgs, KernelInput},
};

use super::op_params;

const MAXIMUM_BLOCKS_Y: i32 = 32768;

pub fn kernel(desc: function::PiecewiseAffine<CudaDevice>) -> Kernel {
    let (m, n) = op_params(desc.weights_shape);

    assert_eq!(desc.weights_shape.size(), desc.weights.shape().size());
    assert_eq!(desc.input_shape.size(), desc.input.shape().size());
    assert_eq!(desc.input_shape.rows(), desc.weights_shape.rows());
    assert_eq!(desc.input_shape.cols(), 1);
    assert_eq!(desc.output.shape().size(), m);

    let nnz = desc.indices.sparse().nnz();
    let batched = desc.indices.batch_size().is_some();

    let bias = desc.biases.as_ref().map(|x| x.batch_size().is_none());
    assert!(bias.unwrap_or(true), "PiecewiseAffine biases must not be batched!");

    // Each block reduces all features for BJ outputs of one position through
    // shared memory, so it must be able to hold nnz * BJ threads.
    assert!(nnz <= 1024, "PiecewiseAffine requires nnz <= 1024!");
    let bj = m.min(1024 / nnz).max(1);

    let code = include_str!("fwd.cu")
        .lines()
        .skip(8)
        .map(|x| format!("{x}\n"))
        .collect::<String>()
        .replace("DECL_MAXY", &MAXIMUM_BLOCKS_Y.to_string())
        .replace("DECL_OUT", &m.to_string())
        .replace("DECL_NPS", &n.to_string())
        .replace("DECL_NNZ", &nnz.to_string())
        .replace("DECL_BJ", &bj.to_string())
        .replace("BIAS_ARG", if bias.is_some() { ", const float* B" } else { "" })
        .replace("BIAS_LOAD", if bias.is_some() { "B[j]" } else { "0.0F" });

    let batch_size = Expr::Var;

    let indices_shape = desc.indices.shape();

    let threads = nnz * bj;
    let chunks = m.div_ceil(bj);

    let mut inputs = vec![
        KernelInput::Size(batch_size.clone()),
        KernelInput::Slice {
            slice: desc.weights,
            layout: None,
            mutable: false,
            batched: false,
            shape: desc.weights_shape,
        },
        KernelInput::Slice { slice: desc.indices, layout: Some(nnz), mutable: false, batched, shape: indices_shape },
        KernelInput::Slice { slice: desc.input, layout: None, mutable: false, batched, shape: desc.input_shape },
        KernelInput::Slice { slice: desc.output, layout: None, mutable: true, batched, shape: Shape::new(m, 1) },
    ];

    if let Some(bias) = desc.biases {
        let shape = bias.shape();
        assert_eq!(shape.size(), m);

        inputs.push(KernelInput::Slice { slice: bias, layout: None, mutable: false, batched: false, shape });
    }

    const MAXY: Expr<i32> = Expr::Const(MAXIMUM_BLOCKS_Y);

    let ky = batch_size.min(&MAXY);
    let kz = (batch_size + MAXY - 1) / MAXY;
    let grid_dim = [Expr::Const(chunks as i32), ky, kz];
    let block_dim = [Expr::Const(threads as i32), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(0);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("PiecewiseAffineForward".to_string(), code, args).unwrap() }
}
