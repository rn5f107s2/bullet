use acyclib::device::function;

use crate::{
    CudaDevice,
    kernel::{Expr, Kernel, KernelArgs, KernelInput},
    ops::piecewise::op_params,
};

const MAXIMUM_BLOCKS_Y: i32 = 32768;

pub fn weights_kernel(desc: function::BackpropPiecewiseAffineBlockedWeights<CudaDevice>) -> Kernel {
    let (m, n) = op_params(desc.weights_shape);
    let out_size = 64 * m;

    assert_eq!(desc.weights_shape.size(), desc.weights_grads.shape().size());
    assert_eq!(desc.input.shape().size(), desc.weights_shape.rows());
    assert_eq!(desc.output_grads.shape().size(), out_size);

    let nnz = desc.indices.sparse().nnz();
    let batched = desc.indices.batch_size().is_some();

    let bias = desc.biases_grads.as_ref().map(|x| x.batch_size().is_none());
    assert!(bias.unwrap_or(true), "PiecewiseAffineBlocked biases must not be batched!");

    let code = include_str!("bwd_weights.cu")
        .lines()
        .skip(8)
        .map(|x| format!("{x}\n"))
        .collect::<String>()
        .replace("DECL_MAXY", &MAXIMUM_BLOCKS_Y.to_string())
        .replace("DECL_OUT", &m.to_string())
        .replace("DECL_NPS", &n.to_string())
        .replace("DECL_NNZ", &nnz.to_string())
        .replace("BIAS_ARG", if bias.is_some() { ", float* Bg" } else { "" })
        .replace("BIAS_BACKPROP", if bias.is_some() { "atomicAdd(&Bg[sq * m + row], g);" } else { "" });

    let batch_size = Expr::Var;

    let indices_shape = desc.indices.shape();
    let input_shape = desc.input.shape();
    let output_grads_shape = desc.output_grads.shape();

    let mut inputs = vec![
        KernelInput::Size(batch_size.clone()),
        KernelInput::Slice { slice: desc.indices, layout: Some(nnz), mutable: false, batched, shape: indices_shape },
        KernelInput::Slice { slice: desc.input, layout: None, mutable: false, batched, shape: input_shape },
        KernelInput::Slice {
            slice: desc.output_grads,
            layout: None,
            mutable: false,
            batched,
            shape: output_grads_shape,
        },
        KernelInput::Slice {
            slice: desc.weights_grads,
            layout: None,
            mutable: true,
            batched: false,
            shape: desc.weights_shape,
        },
    ];

    if let Some(bias_grads) = desc.biases_grads {
        let shape = bias_grads.shape();
        assert_eq!(shape.size(), out_size);

        inputs.push(KernelInput::Slice { slice: bias_grads, layout: None, mutable: true, batched: false, shape });
    }

    const MAXY: Expr<i32> = Expr::Const(MAXIMUM_BLOCKS_Y);

    let threads = m.min(1024);
    let chunks = m.div_ceil(threads);
    let ky = batch_size.min(&MAXY);
    let kz = (batch_size + MAXY - 1) / MAXY;
    let grid_dim = [Expr::Const(chunks as i32), ky, kz];
    let block_dim = [Expr::Const(threads as i32), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(0);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("PiecewiseAffineBlockedBackwardWeights".to_string(), code, args).unwrap() }
}

pub fn input_kernel(desc: function::BackpropPiecewiseAffineBlockedInput<CudaDevice>) -> Kernel {
    let (m, n) = op_params(desc.weights_shape);
    let in_size = desc.weights_shape.rows();

    assert_eq!(desc.weights.shape().size(), desc.weights_shape.size());
    assert_eq!(desc.output_grads.shape().size(), 64 * m);
    assert_eq!(desc.input_grads.shape().size(), in_size);

    let nnz = desc.indices.sparse().nnz();
    let batched = desc.indices.batch_size().is_some();

    let code = include_str!("bwd_input.cu")
        .lines()
        .skip(8)
        .map(|x| format!("{x}\n"))
        .collect::<String>()
        .replace("DECL_MAXY", &MAXIMUM_BLOCKS_Y.to_string())
        .replace("DECL_OUT", &m.to_string())
        .replace("DECL_NPS", &n.to_string())
        .replace("DECL_NNZ", &nnz.to_string());

    let batch_size = Expr::Var;

    let indices_shape = desc.indices.shape();
    let output_grads_shape = desc.output_grads.shape();
    let input_grads_shape = desc.input_grads.shape();

    let inputs = vec![
        KernelInput::Size(batch_size.clone()),
        KernelInput::Slice {
            slice: desc.weights,
            layout: None,
            mutable: false,
            batched: false,
            shape: desc.weights_shape,
        },
        KernelInput::Slice { slice: desc.indices, layout: Some(nnz), mutable: false, batched, shape: indices_shape },
        KernelInput::Slice {
            slice: desc.output_grads,
            layout: None,
            mutable: false,
            batched,
            shape: output_grads_shape,
        },
        KernelInput::Slice { slice: desc.input_grads, layout: None, mutable: true, batched, shape: input_grads_shape },
    ];

    const MAXY: Expr<i32> = Expr::Const(MAXIMUM_BLOCKS_Y);

    let threads = in_size.min(1024);
    let chunks = in_size.div_ceil(threads);
    let ky = batch_size.min(&MAXY);
    let kz = (batch_size + MAXY - 1) / MAXY;
    let grid_dim = [Expr::Const(chunks as i32), ky, kz];
    let block_dim = [Expr::Const(threads as i32), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(0);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("PiecewiseAffineBlockedBackwardInput".to_string(), code, args).unwrap() }
}
