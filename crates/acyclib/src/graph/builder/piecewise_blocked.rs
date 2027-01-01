use crate::graph::ir::{
    BackendMarker,
    operation::{
        GraphIROperationCompilable, piecewise_blocked::PiecewiseAffineBlocked as PiecewiseAffineBlockedOperation,
    },
};

use super::{GraphBuilderNode, InitSettings};

#[derive(Clone, Copy)]
pub struct PiecewiseAffineBlocked<'a, B: BackendMarker> {
    pub weights: GraphBuilderNode<'a, B>,
    pub bias: Option<GraphBuilderNode<'a, B>>,
}

impl<'a, B: BackendMarker> PiecewiseAffineBlocked<'a, B>
where
    PiecewiseAffineBlockedOperation: GraphIROperationCompilable<B>,
{
    /// Forwards the (batched) dense `input` through this affine, using `indices`
    /// (in `SparseAffine` format, entries `square + piece * 64`) to select both the
    /// input blocks to forward and the piece-specific weight slices to use. Unlike
    /// `PiecewiseAffine`, the output has size `64 * n_output`, organised as one block
    /// of `n_output` neurons per square, and the input block of each square is forwarded
    /// only to its own output block.
    pub fn forward(self, input: GraphBuilderNode<'a, B>, indices: GraphBuilderNode<'a, B>) -> GraphBuilderNode<'a, B> {
        input.builder.apply(PiecewiseAffineBlockedOperation {
            weights: self.weights.node,
            biases: self.bias.map(|b| b.node),
            input: input.node,
            indices: indices.node,
        })
    }

    /// Overrides the weight initialisation, assuming `pieces` active piece-square
    /// entries, each contributing `N` input neurons.
    pub fn init_with_effective_input_size(&self, pieces: usize) {
        let n = self.weights.node.shape.rows() / 64;
        let builder = self.weights.builder.ir();
        let id = builder.get_id(self.weights.node.idx).unwrap();
        *self.weights.builder.init().get_mut(&id).unwrap() =
            InitSettings::Normal { mean: 0.0, stdev: (2.0 / (pieces * n) as f32).sqrt() };
    }
}
