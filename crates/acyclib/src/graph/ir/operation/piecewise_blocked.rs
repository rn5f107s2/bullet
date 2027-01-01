use crate::{
    dag::NodeId,
    device::{
        Device,
        function::{self, DeviceFunction, DeviceOperation},
        tensor::Shape,
    },
    graph::{
        Graph, GraphNodeIdTy,
        ir::{
            BackendMarker, GraphIR, GraphIRError,
            node::AnnotatedNode,
            operation::{GraphIROperationBase, GraphIROperationCompilable, GraphIROperationError, util},
        },
    },
};

pub trait PiecewiseAffineBlockedImpl: Device {
    type Fwd: DeviceOperation<Self>;
    type BwdWeights: DeviceOperation<Self>;
    type BwdInput: DeviceOperation<Self>;

    fn fwd(op: function::PiecewiseAffineBlocked<Self>) -> Self::Fwd;
    fn bwd_weights(op: function::BackpropPiecewiseAffineBlockedWeights<Self>) -> Self::BwdWeights;
    fn bwd_input(op: function::BackpropPiecewiseAffineBlockedInput<Self>) -> Self::BwdInput;
}

/// A dense-to-dense affine operation on "piece-sparse" inputs, producing one output
/// block per square.
///
/// The input is a dense tensor of size `n_input = 64 * N`, organised as 64 blocks of `N`
/// neurons, one per square. Only the blocks belonging to occupied squares are guaranteed
/// to be non-zero, of which there are at most 32.
///
/// Unlike `PiecewiseAffine`, the contributions of the individual squares are not summed
/// into a single vector. Instead, the output has size `64 * n_output`, organised as 64
/// blocks of `n_output` neurons, and the input block of each square is forwarded only to
/// its own output block, using the set of `n_output` weights that corresponds to the
/// piece on that square.
///
/// The indices input has the same format as for `SparseAffineActivate`, with each entry
/// being `square + piece * 64`. For the entry `(square, piece)`, output block `square`
/// receives `W[square-block, piece-slice] * input[square-block] + bias[square-block]`.
/// Blocks belonging to squares without an entry are zero, biases included, regardless of
/// the contents of their input blocks. Each square is expected to appear at most once in
/// the indices.
///
/// The weights have shape `[n_input, 12 * n_output]`, i.e. each input neuron has 12 sets
/// of `n_output` weights, one per piece, laid out piece-major:
/// `W[i][pc][j] = weights[i * 12 * n_output + pc * n_output + j]`, exactly as for
/// `PiecewiseAffine`.
#[derive(Clone, Debug)]
pub struct PiecewiseAffineBlocked {
    pub weights: AnnotatedNode,
    pub biases: Option<AnnotatedNode>,
    pub input: AnnotatedNode,
    pub indices: AnnotatedNode,
}

impl<B: BackendMarker> GraphIROperationBase<B> for PiecewiseAffineBlocked {
    fn nodes(&self) -> Vec<AnnotatedNode> {
        let mut nodes = vec![self.weights, self.input, self.indices];

        if let Some(b) = self.biases {
            nodes.push(b);
        }

        nodes
    }

    fn output_shape(&self, ir: &GraphIR<B>) -> Result<Shape, GraphIRError> {
        util::check_dense_eq(ir, &self.weights, true)?;
        util::check_dense_eq(ir, &self.input, true)?;
        util::check_dense_eq(ir, &self.indices, false)?;
        util::check_not_batched(ir, &self.weights)?;
        util::check_no_grad(ir, &[&self.indices])?;

        if let Some(b) = &self.biases {
            util::check_dense_eq(ir, b, true)?;
            util::check_not_batched(ir, b)?;
        }

        util::check_same_batching(ir, &[&self.input, &self.indices])?;

        let n_input = self.input.shape.rows();
        let mut check = self.input.shape.cols() == 1 && n_input % 64 == 0;

        check &= self.weights.shape.rows() == n_input && self.weights.shape.cols() % 12 == 0;
        check &= self.indices.shape.cols() == 1;

        let out = Shape::new(64 * (self.weights.shape.cols() / 12), 1);
        check &= self.biases.is_none() || self.biases.unwrap().shape == out;

        check.then_some(out).ok_or(GraphIRError::Op(GraphIROperationError::InvalidInputShape(self.input.shape)))
    }

    fn shorthand(&self) -> String {
        "PiecewiseAffineBlocked".to_string()
    }
}

impl<B: BackendMarker> GraphIROperationCompilable<B> for PiecewiseAffineBlocked
where
    B::Backend: PiecewiseAffineBlockedImpl,
{
    fn forward_pass(&self, graph: &Graph<B::Backend>, output_node: NodeId) -> DeviceFunction<B::Backend> {
        let indices = graph.get_ref(self.indices.idx, GraphNodeIdTy::Values);
        let output = graph.get_ref(output_node, GraphNodeIdTy::Values);

        let mut func = DeviceFunction::default();

        func.push(function::MaybeUpdateBatchSize { input: indices.clone(), output: output.clone() });

        let op = function::PiecewiseAffineBlocked {
            weights: graph.get_ref(self.weights.idx, GraphNodeIdTy::Values),
            weights_shape: self.weights.shape,
            biases: self.biases.map(|b| graph.get_ref(b.idx, GraphNodeIdTy::Values)),
            input: graph.get_ref(self.input.idx, GraphNodeIdTy::Values),
            input_shape: self.input.shape,
            indices,
            output,
        };

        func.push(<B::Backend as PiecewiseAffineBlockedImpl>::fwd(op));

        func
    }

    fn backward_pass(&self, graph: &Graph<B::Backend>, output_node: NodeId) -> DeviceFunction<B::Backend> {
        let mut func = DeviceFunction::default();

        if let Some(weights_grads) = graph.maybe_get_ref(self.weights.idx, GraphNodeIdTy::Gradients) {
            let op = function::BackpropPiecewiseAffineBlockedWeights {
                weights_grads,
                weights_shape: self.weights.shape,
                biases_grads: self.biases.map(|b| graph.get_ref(b.idx, GraphNodeIdTy::Gradients)),
                input: graph.get_ref(self.input.idx, GraphNodeIdTy::Values),
                indices: graph.get_ref(self.indices.idx, GraphNodeIdTy::Values),
                output_grads: graph.get_ref(output_node, GraphNodeIdTy::Gradients),
            };

            func.push(<B::Backend as PiecewiseAffineBlockedImpl>::bwd_weights(op));
        }

        if let Some(input_grads) = graph.maybe_get_ref(self.input.idx, GraphNodeIdTy::Gradients) {
            let input = graph.get_ref(self.input.idx, GraphNodeIdTy::Values);

            func.push(function::MaybeUpdateBatchSize { input: input.clone(), output: input_grads.clone() });

            let op = function::BackpropPiecewiseAffineBlockedInput {
                weights: graph.get_ref(self.weights.idx, GraphNodeIdTy::Values),
                weights_shape: self.weights.shape,
                input_grads,
                indices: graph.get_ref(self.indices.idx, GraphNodeIdTy::Values),
                output_grads: graph.get_ref(output_node, GraphNodeIdTy::Gradients),
            };

            func.push(<B::Backend as PiecewiseAffineBlockedImpl>::bwd_input(op));
        }

        func
    }
}
