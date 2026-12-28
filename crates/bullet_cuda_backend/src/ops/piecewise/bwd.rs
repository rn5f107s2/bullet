use acyclib::device::function;

use crate::{
    CudaDevice,
    kernel::{Expr, Kernel, KernelArgs, KernelInput},
};

use super::op_params;

const MAXIMUM_BLOCKS_Y: i32 = 32768;

/// Chunks the batch is split into for the weight gradient kernel; each chunk
/// accumulates its positions in registers and adds one atomic per element.
const CHUNKS: i32 = 8;

pub fn weights_kernel(desc: function::BackpropPiecewiseAffineWeights<CudaDevice>) -> Kernel {
    let (m, n) = op_params(desc.weights_shape);

    assert_eq!(desc.weights_shape.size(), desc.weights_grads.shape().size());
    assert_eq!(desc.input.shape().size(), desc.weights_shape.rows());
    assert_eq!(desc.output_grads.shape().size(), m);
    assert_eq!(desc.table.shape().size(), 64);

    // Threads per block = one (block neuron, output) pair; blocks tile the
    // 768 (square, piece) combinations and the batch chunks.
    let bj = m.min(1024 / n).max(1);
    let threads = n * bj;

    let code = include_str!("bwd_weights.cu")
        .lines()
        .skip(6)
        .map(|x| format!("{x}\n"))
        .collect::<String>()
        .replace("DECL_OUT", &m.to_string())
        .replace("DECL_NPS", &n.to_string())
        .replace("DECL_BJ", &bj.to_string())
        .replace("DECL_CHUNKS", &CHUNKS.to_string());

    let batch_size = Expr::Var;

    let table_batched = desc.table.batch_size().is_some();
    let input_batched = desc.input.batch_size().is_some();
    let grads_batched = desc.output_grads.batch_size().is_some();

    let table_shape = desc.table.shape();
    let input_shape = desc.input.shape();
    let output_grads_shape = desc.output_grads.shape();

    let inputs = vec![
        KernelInput::Size(batch_size.clone()),
        KernelInput::Slice {
            slice: desc.table,
            layout: None,
            mutable: false,
            batched: table_batched,
            shape: table_shape,
        },
        KernelInput::Slice {
            slice: desc.input,
            layout: None,
            mutable: false,
            batched: input_batched,
            shape: input_shape,
        },
        KernelInput::Slice {
            slice: desc.output_grads,
            layout: None,
            mutable: false,
            batched: grads_batched,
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

    let grid_dim = [Expr::Const(m.div_ceil(bj) as i32), Expr::Const(768), Expr::Const(CHUNKS)];
    let block_dim = [Expr::Const(threads as i32), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(0);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("PiecewiseAffineBackwardWeights".to_string(), code, args).unwrap() }
}

pub fn input_kernel(desc: function::BackpropPiecewiseAffineInput<CudaDevice>) -> Kernel {
    let (m, n) = op_params(desc.weights_shape);
    let in_size = desc.weights_shape.rows();

    assert_eq!(desc.weights.shape().size(), desc.weights_shape.size());
    assert_eq!(desc.output_grads.shape().size(), m);
    assert_eq!(desc.input_grads.shape().size(), in_size);
    assert_eq!(desc.table.shape().size(), 64);

    let code = include_str!("bwd_input.cu")
        .lines()
        .skip(5)
        .map(|x| format!("{x}\n"))
        .collect::<String>()
        .replace("DECL_MAXY", &MAXIMUM_BLOCKS_Y.to_string())
        .replace("DECL_OUT", &m.to_string())
        .replace("DECL_NPS", &n.to_string());

    let batch_size = Expr::Var;

    let table_batched = desc.table.batch_size().is_some();
    let grads_batched = desc.output_grads.batch_size().is_some();
    let input_grads_batched = desc.input_grads.batch_size().is_some();

    let table_shape = desc.table.shape();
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
        KernelInput::Slice {
            slice: desc.table,
            layout: None,
            mutable: false,
            batched: table_batched,
            shape: table_shape,
        },
        KernelInput::Slice {
            slice: desc.output_grads,
            layout: None,
            mutable: false,
            batched: grads_batched,
            shape: output_grads_shape,
        },
        KernelInput::Slice {
            slice: desc.input_grads,
            layout: None,
            mutable: true,
            batched: input_grads_batched,
            shape: input_grads_shape,
        },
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

    unsafe { Kernel::new("PiecewiseAffineBackwardInput".to_string(), code, args).unwrap() }
}

pub fn table_kernel(desc: function::PiecewiseAffineBuildTable<CudaDevice>) -> Kernel {
    let nnz = desc.indices.sparse().nnz();
    let batched = desc.indices.batch_size().is_some();

    let code = include_str!("build_table.cu")
        .lines()
        .skip(4)
        .map(|x| format!("{x}\n"))
        .collect::<String>()
        .replace("DECL_MAXY", &MAXIMUM_BLOCKS_Y.to_string())
        .replace("DECL_NNZ", &nnz.to_string());

    let batch_size = Expr::Var;

    let indices_shape = desc.indices.shape();
    let table_shape = desc.table.shape();

    let inputs = vec![
        KernelInput::Size(batch_size.clone()),
        KernelInput::Slice { slice: desc.indices, layout: Some(nnz), mutable: false, batched, shape: indices_shape },
        KernelInput::Slice { slice: desc.table, layout: None, mutable: true, batched, shape: table_shape },
    ];

    const MAXY: Expr<i32> = Expr::Const(MAXIMUM_BLOCKS_Y);

    let ky = batch_size.min(&MAXY);
    let kz = (batch_size + MAXY - 1) / MAXY;
    let grid_dim = [Expr::Const(1), ky, kz];
    let block_dim = [Expr::Const(64), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(0);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("PiecewiseAffineBuildTable".to_string(), code, args).unwrap() }
}
