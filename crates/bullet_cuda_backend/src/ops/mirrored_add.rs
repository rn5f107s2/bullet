use acyclib::{
    dag::NodeId,
    device::{
        function::{self, DeviceFunction},
        tensor::TensorRef,
    },
    graph::{Graph, GraphNodeIdTy, ir::operation::GraphIROperationCompilable, ir::operation::binary::MirroredAdd},
};

use crate::{
    CudaDevice, CudaMarker,
    kernel::{Expr, Kernel, KernelArgs, KernelInput},
};

const THREADS: i32 = 512;

impl GraphIROperationCompilable<CudaMarker> for MirroredAdd {
    fn forward_pass(&self, graph: &Graph<CudaDevice>, output_node: NodeId) -> DeviceFunction<CudaDevice> {
        let lhs = graph.get_ref(self.lhs.idx, GraphNodeIdTy::Values);
        let rhs = graph.get_ref(self.rhs.idx, GraphNodeIdTy::Values);
        let output = graph.get_ref(output_node, GraphNodeIdTy::Values);

        let mut func = DeviceFunction::default();

        func.push(function::MaybeUpdateBatchSize { input: lhs.clone(), output: output.clone() });
        func.push(fwd_kernel(lhs, rhs, output));

        func
    }

    fn backward_pass(&self, graph: &Graph<CudaDevice>, output_node: NodeId) -> DeviceFunction<CudaDevice> {
        let mut func = DeviceFunction::default();
        let output_grads = graph.get_ref(output_node, GraphNodeIdTy::Gradients);

        // lhs grads: out_grads adds elementwise, no mirroring involved.
        if let Some(lhs_grads) = graph.maybe_get_ref(self.lhs.idx, GraphNodeIdTy::Gradients) {
            func.push(function::MaybeUpdateBatchSize { input: output_grads.clone(), output: lhs_grads.clone() });
            func.push(function::LinearCombination {
                input_mul: 1.0,
                output_mul: 1.0,
                input: output_grads.clone(),
                output: lhs_grads,
            });
        }

        // rhs grads: out_grads scatter into the mirrored blocks.
        if let Some(rhs_grads) = graph.maybe_get_ref(self.rhs.idx, GraphNodeIdTy::Gradients) {
            func.push(function::MaybeUpdateBatchSize { input: output_grads.clone(), output: rhs_grads.clone() });
            func.push(bwd_kernel(output_grads, rhs_grads));
        }

        func
    }
}

fn fwd_kernel(lhs: TensorRef<CudaDevice>, rhs: TensorRef<CudaDevice>, output: TensorRef<CudaDevice>) -> Kernel {
    let shape = lhs.shape();
    let size = shape.size();
    let n = size / 64;

    assert_eq!(shape, rhs.shape());
    assert_eq!(shape, output.shape());

    let code =
        include_str!("mirrored_add/fwd.cu").replace("DECL_N", &n.to_string()).replace("DECL_SIZE", &size.to_string());

    let batched = lhs.batch_size().is_some();

    let threads = Expr::Const(THREADS);
    let size = Expr::Var * size as i32;
    let blocks = (size.clone() + threads.clone() - 1) / threads.clone();

    let inputs = vec![
        KernelInput::Size(size),
        KernelInput::Slice { slice: lhs, layout: None, mutable: false, batched, shape },
        KernelInput::Slice { slice: rhs, layout: None, mutable: false, batched, shape },
        KernelInput::Slice { slice: output, layout: None, mutable: true, batched, shape },
    ];

    let args = KernelArgs {
        inputs,
        grid_dim: [blocks, Expr::Const(1), Expr::Const(1)],
        block_dim: [threads, Expr::Const(1), Expr::Const(1)],
        shared_mem_bytes: Expr::Const(0),
    };

    unsafe { Kernel::new("MirroredAddForward".to_string(), code, args).unwrap() }
}

fn bwd_kernel(output_grads: TensorRef<CudaDevice>, rhs_grads: TensorRef<CudaDevice>) -> Kernel {
    let shape = rhs_grads.shape();
    let size = shape.size();
    let n = size / 64;

    assert_eq!(shape, output_grads.shape());

    let code =
        include_str!("mirrored_add/bwd.cu").replace("DECL_N", &n.to_string()).replace("DECL_SIZE", &size.to_string());

    let batched = rhs_grads.batch_size().is_some();

    let threads = Expr::Const(THREADS);
    let size = Expr::Var * size as i32;
    let blocks = (size.clone() + threads.clone() - 1) / threads.clone();

    let inputs = vec![
        KernelInput::Size(size),
        KernelInput::Slice { slice: output_grads, layout: None, mutable: false, batched, shape },
        KernelInput::Slice { slice: rhs_grads, layout: None, mutable: true, batched, shape },
    ];

    let args = KernelArgs {
        inputs,
        grid_dim: [blocks, Expr::Const(1), Expr::Const(1)],
        block_dim: [threads, Expr::Const(1), Expr::Const(1)],
        shared_mem_bytes: Expr::Const(0),
    };

    unsafe { Kernel::new("MirroredAddBackward".to_string(), code, args).unwrap() }
}
