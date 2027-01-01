use acyclib::{
    dag::NodeId,
    device::{
        function::{self, DeviceFunction},
        tensor::TensorRef,
    },
    graph::{
        Graph, GraphNodeIdTy,
        ir::operation::{GraphIROperationCompilable, sum_blocks::SumBlocks},
    },
};

use crate::{
    CudaDevice, CudaMarker,
    kernel::{Expr, Kernel, KernelArgs, KernelInput},
};

const MAXIMUM_BLOCKS_Y: i32 = 32768;

impl GraphIROperationCompilable<CudaMarker> for SumBlocks {
    fn forward_pass(&self, graph: &Graph<CudaDevice>, output_node: NodeId) -> DeviceFunction<CudaDevice> {
        let input = graph.get_ref(self.input.idx, GraphNodeIdTy::Values);
        let output = graph.get_ref(output_node, GraphNodeIdTy::Values);

        let mut func = DeviceFunction::default();

        func.push(function::MaybeUpdateBatchSize { input: input.clone(), output: output.clone() });
        func.push(fwd_kernel(input, output));

        func
    }

    fn backward_pass(&self, graph: &Graph<CudaDevice>, output_node: NodeId) -> DeviceFunction<CudaDevice> {
        let mut func = DeviceFunction::default();

        if let Some(input_grads) = graph.maybe_get_ref(self.input.idx, GraphNodeIdTy::Gradients) {
            let input = graph.get_ref(self.input.idx, GraphNodeIdTy::Values);
            let output_grads = graph.get_ref(output_node, GraphNodeIdTy::Gradients);

            func.push(function::MaybeUpdateBatchSize { input: input.clone(), output: input_grads.clone() });
            func.push(bwd_kernel(output_grads, input_grads));
        }

        func
    }
}

fn fwd_kernel(input: TensorRef<CudaDevice>, output: TensorRef<CudaDevice>) -> Kernel {
    let input_shape = input.shape();
    let output_shape = output.shape();
    let in_size = input_shape.size();
    let out_size = output_shape.size();

    assert_eq!(in_size, 64 * out_size);

    let code = include_str!("sum_blocks/fwd.cu")
        .replace("DECL_MAXY", &MAXIMUM_BLOCKS_Y.to_string())
        .replace("DECL_N", &out_size.to_string());

    let batch_size = Expr::Var;
    let batched = input.batch_size().is_some();

    let threads = out_size.min(1024);
    let chunks = out_size.div_ceil(threads);

    let inputs = vec![
        KernelInput::Size(batch_size.clone()),
        KernelInput::Slice { slice: input, layout: None, mutable: false, batched, shape: input_shape },
        KernelInput::Slice { slice: output, layout: None, mutable: true, batched, shape: output_shape },
    ];

    const MAXY: Expr<i32> = Expr::Const(MAXIMUM_BLOCKS_Y);

    let ky = batch_size.min(&MAXY);
    let kz = (batch_size + MAXY - 1) / MAXY;
    let grid_dim = [Expr::Const(chunks as i32), ky, kz];
    let block_dim = [Expr::Const(threads as i32), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(0);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("SumBlocksForward".to_string(), code, args).unwrap() }
}

fn bwd_kernel(output_grads: TensorRef<CudaDevice>, input_grads: TensorRef<CudaDevice>) -> Kernel {
    let output_grads_shape = output_grads.shape();
    let input_grads_shape = input_grads.shape();
    let in_size = input_grads_shape.size();
    let out_size = output_grads_shape.size();

    assert_eq!(in_size, 64 * out_size);

    let code = include_str!("sum_blocks/bwd.cu")
        .replace("DECL_MAXY", &MAXIMUM_BLOCKS_Y.to_string())
        .replace("DECL_N", &out_size.to_string());

    let batch_size = Expr::Var;
    let batched = input_grads.batch_size().is_some();

    let threads = in_size.min(1024);
    let chunks = in_size.div_ceil(threads);

    let inputs = vec![
        KernelInput::Size(batch_size.clone()),
        KernelInput::Slice { slice: output_grads, layout: None, mutable: false, batched, shape: output_grads_shape },
        KernelInput::Slice { slice: input_grads, layout: None, mutable: true, batched, shape: input_grads_shape },
    ];

    const MAXY: Expr<i32> = Expr::Const(MAXIMUM_BLOCKS_Y);

    let ky = batch_size.min(&MAXY);
    let kz = (batch_size + MAXY - 1) / MAXY;
    let grid_dim = [Expr::Const(chunks as i32), ky, kz];
    let block_dim = [Expr::Const(threads as i32), Expr::Const(1), Expr::Const(1)];
    let shared_mem_bytes = Expr::Const(0);

    let args = KernelArgs { inputs, grid_dim, block_dim, shared_mem_bytes };

    unsafe { Kernel::new("SumBlocksBackward".to_string(), code, args).unwrap() }
}
