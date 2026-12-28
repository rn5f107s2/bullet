use crate::graph::ir::{
    BackendMarker,
    operation::{GraphIROperationCompilable, piecewise::PiecewiseAffine as PiecewiseAffineOperation},
};

use super::{GraphBuilderNode, InitSettings};

#[derive(Clone, Copy)]
pub struct PiecewiseAffine<'a, B: BackendMarker> {
    pub weights: GraphBuilderNode<'a, B>,
    pub bias: Option<GraphBuilderNode<'a, B>>,
}

impl<'a, B: BackendMarker> PiecewiseAffine<'a, B>
where
    PiecewiseAffineOperation: GraphIROperationCompilable<B>,
{
    /// Forwards the (batched) dense `input` through this affine, using `indices`
    /// (in `SparseAffine` format, entries `square + piece * 64`) to select both the
    /// input blocks to forward and the piece-specific weight slices to use.
    pub fn forward(self, input: GraphBuilderNode<'a, B>, indices: GraphBuilderNode<'a, B>) -> GraphBuilderNode<'a, B> {
        input.builder.apply(PiecewiseAffineOperation {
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
