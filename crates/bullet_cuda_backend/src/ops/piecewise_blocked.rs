mod bwd;
mod fwd;

use acyclib::{device::function, graph::ir::operation::piecewise_blocked::PiecewiseAffineBlockedImpl};

use crate::{CudaDevice, kernel::Kernel};

impl PiecewiseAffineBlockedImpl for CudaDevice {
    type BwdInput = Kernel;
    type BwdWeights = Kernel;
    type Fwd = Kernel;

    fn fwd(op: function::PiecewiseAffineBlocked<Self>) -> Self::Fwd {
        fwd::kernel(op)
    }

    fn bwd_weights(desc: function::BackpropPiecewiseAffineBlockedWeights<Self>) -> Self::BwdWeights {
        bwd::weights_kernel(desc)
    }

    fn bwd_input(desc: function::BackpropPiecewiseAffineBlockedInput<Self>) -> Self::BwdInput {
        bwd::input_kernel(desc)
    }
}
