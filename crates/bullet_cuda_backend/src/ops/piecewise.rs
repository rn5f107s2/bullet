mod bwd;
mod fwd;

use acyclib::{
    device::{function, tensor::Shape},
    graph::ir::operation::piecewise::PiecewiseAffineImpl,
};

use crate::{CudaDevice, kernel::Kernel};

impl PiecewiseAffineImpl for CudaDevice {
    type BwdInput = Kernel;
    type BwdWeights = Kernel;
    type BwdWeightsReduce = Kernel;
    type BuildTable = Kernel;
    type Fwd = Kernel;

    fn fwd(op: function::PiecewiseAffine<Self>) -> Self::Fwd {
        fwd::kernel(op)
    }

    fn bwd_weights(desc: function::BackpropPiecewiseAffineWeights<Self>) -> Self::BwdWeights {
        bwd::weights_kernel(desc)
    }

    fn bwd_weights_reduce(desc: function::BackpropPiecewiseAffineWeightsReduce<Self>) -> Self::BwdWeightsReduce {
        bwd::weights_reduce_kernel(desc)
    }

    fn bwd_input(desc: function::BackpropPiecewiseAffineInput<Self>) -> Self::BwdInput {
        bwd::input_kernel(desc)
    }

    fn build_table(op: function::PiecewiseAffineBuildTable<Self>) -> Self::BuildTable {
        bwd::table_kernel(op)
    }
}

/// Returns `(n_output, n)` from the weight shape `[64 * n, 12 * n_output]`, where `n` is
/// the number of neurons per square.
pub(crate) fn op_params(weights_shape: Shape) -> (usize, usize) {
    let m = weights_shape.cols() / 12;
    let n = weights_shape.rows() / 64;

    assert_eq!(weights_shape.cols() % 12, 0, "Weight columns must be a multiple of 12!");
    assert_eq!(weights_shape.rows() % 64, 0, "Weight rows must be a multiple of 64!");

    (m, n)
}
