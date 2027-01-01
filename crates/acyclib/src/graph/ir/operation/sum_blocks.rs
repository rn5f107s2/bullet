use crate::{
    device::tensor::Shape,
    graph::ir::{
        BackendMarker, GraphIR, GraphIRError,
        node::AnnotatedNode,
        operation::{GraphIROperationBase, GraphIROperationError, util},
    },
};

/// Sums all blocks of a "blocked" input into a single block.
///
/// The input is a dense tensor of size `64 * N`, organised as 64 blocks of `N` neurons,
/// one per square. The output has size `N` and is the elementwise sum of all 64 input
/// blocks. This is the reduction counterpart of `PiecewiseAffineBlocked`: summing the
/// blocks of its output recovers the output of `PiecewiseAffine`, biases aside.
#[derive(Clone, Debug)]
pub struct SumBlocks {
    pub input: AnnotatedNode,
}

impl<B: BackendMarker> GraphIROperationBase<B> for SumBlocks {
    fn nodes(&self) -> Vec<AnnotatedNode> {
        vec![self.input]
    }

    fn output_shape(&self, ir: &GraphIR<B>) -> Result<Shape, GraphIRError> {
        util::check_dense_eq(ir, &self.input, true)?;

        let shape = self.input.shape;

        if shape.cols() == 1 && shape.rows() % 64 == 0 {
            Ok(Shape::new(shape.rows() / 64, 1))
        } else {
            Err(GraphIRError::Op(GraphIROperationError::InvalidInputShape(shape)))
        }
    }

    fn shorthand(&self) -> String {
        "SumBlocks".to_string()
    }
}
