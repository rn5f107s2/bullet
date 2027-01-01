use acyclib::device::{function, tensor::Shape};

use crate::{
    CudaDevice,
    kernel::{Expr, Kernel, KernelArgs, KernelInput},
    ops::piecewise::op_params,
};

const MAXIMUM_BLOCKS_Y: i32 = 32768;

pub fn kernel(desc: function::PiecewiseAffineBlocked<CudaDevice>) -> Kernel {
    let (m, n) = op_params(desc.weights_shape);
    let out_size = 64 * m;

    assert_eq!(desc.weights_shape.size(), desc.weights.shape().size());
    assert_eq!(desc.input_shape.size(), desc.input.shape().size());
    assert_eq!(desc.input_shape.rows(), desc.weights_shape.rows());
    assert_eq!(desc.input_shape.cols(), 1);
    assert_eq!(desc.output.shape().size(), out_size);

    let nnz = desc.indices.sparse().nnz();
    let batched = desc.indices.batch_size().is_some();

    let bias = desc.biases.as_ref().map(|x| x.batch_size().is_none());
    assert!(bias.unwrap_or(true), "PiecewiseAffineBlocked biases must not be batched!");

    let code = include_str!("fwd.cu")
        .lines()
        .skip(8)
        .map(|x| format!("{x}\n"))
        .collect::<String>()
        .replace("DECL_MAXY", &MAXIMUM_BLOCKS_Y.to_string())
        .replace("DECL_OUT", &m.to_string())
        .replace("DECL_NPS", &n.to_string())
        .replace("DECL_NNZ", &nnz.to_string())
        .replace("DECL_OUTSIZE", &out_size.to_string())
        .replace("BIAS_ARG", if bias.is_some() { ", const float* B" } else { "" })
        .replace("BIAS_LOAD", if bias.is_some() { "B[row]" } else { "0.0F" });

    let batch_size = Expr::Var;

    let indices_shape = desc.indices.shape();

    let threads = out_size.min(1024);
    let chunks = out_size.div_ceil(threads);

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
        KernelInput::Slice { slice: desc.output, layout: None, mutable: true, batched, shape: Shape::new(out_size, 1) },
    ];

    if let Some(bias) = desc.biases {
        let shape = bias.shape();
        assert_eq!(shape.size(), out_size);

        inputs.push(KernelInput::Slice { slice: bias, layout: None, mutable: false, batched: false, shape });
    }

    const MAXY: Expr<i32> = Expr::Const(MAXIMUM_BLOCKS_Y);

    let ky = batch_size.min(&MAXY);
    let kz = (batch_size + MAXY - 1) / MAXY;
    let grid_dim = [Expr::Const(chunks as i32), ky, kz];
    let block_dim = [Expr::Const(threads as i32), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(0);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("PiecewiseAffineBlockedForward".to_string(), code, args).unwrap() }
}
