use crate::{
    dag::NodeId,
    device::{
        Device,
        function::{self, DeviceFunction, DeviceOperation, Reduce},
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

pub trait PiecewiseAffineImpl: Device {
    type Fwd: DeviceOperation<Self>;
    type BwdWeights: DeviceOperation<Self>;
    type BwdInput: DeviceOperation<Self>;

    fn fwd(op: function::PiecewiseAffine<Self>) -> Self::Fwd;
    fn bwd_weights(op: function::BackpropPiecewiseAffineWeights<Self>) -> Self::BwdWeights;
    fn bwd_input(op: function::BackpropPiecewiseAffineInput<Self>) -> Self::BwdInput;
}

/// A dense-to-dense affine operation on "piece-sparse" inputs.
///
/// The input is a dense tensor of size `n_input = 64 * N`, organised as 64 blocks of `N`
/// neurons, one per square. Only the blocks belonging to occupied squares are guaranteed
/// to be non-zero, of which there are at most 32.
///
/// The indices input has the same format as for `SparseAffineActivate`, with each entry
/// being `square + piece * 64`. For each entry, only the input block belonging to its
/// square is forwarded, using the set of `n_output` weights that corresponds to the
/// entry's piece. Note that blocks belonging to squares without an entry are ignored,
/// regardless of their contents.
///
/// The weights have shape `[n_input, 12 * n_output]`, i.e. each input neuron has 12 sets
/// of `n_output` weights, one per piece, laid out piece-major:
/// `W[i][pc][j] = weights[i * 12 * n_output + pc * n_output + j]`.
#[derive(Clone, Debug)]
pub struct PiecewiseAffine {
    pub weights: AnnotatedNode,
    pub biases: Option<AnnotatedNode>,
    pub input: AnnotatedNode,
    pub indices: AnnotatedNode,
}

impl<B: BackendMarker> GraphIROperationBase<B> for PiecewiseAffine {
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

        let out = Shape::new(self.weights.shape.cols() / 12, 1);
        check &= self.biases.is_none() || self.biases.unwrap().shape == out;

        check.then_some(out).ok_or(GraphIRError::Op(GraphIROperationError::InvalidInputShape(self.input.shape)))
    }

    fn shorthand(&self) -> String {
        "PiecewiseAffine".to_string()
    }
}

impl<B: BackendMarker> GraphIROperationCompilable<B> for PiecewiseAffine
where
    B::Backend: PiecewiseAffineImpl,
{
    fn forward_pass(&self, graph: &Graph<B::Backend>, output_node: NodeId) -> DeviceFunction<B::Backend> {
        let indices = graph.get_ref(self.indices.idx, GraphNodeIdTy::Values);
        let output = graph.get_ref(output_node, GraphNodeIdTy::Values);

        let mut func = DeviceFunction::default();

        func.push(function::MaybeUpdateBatchSize { input: indices.clone(), output: output.clone() });

        // The forward kernel accumulates into the output, so it must be initialised
        // (to the bias, if present) beforehand.
        if let Some(b) = self.biases {
            let input = graph.get_ref(b.idx, GraphNodeIdTy::Values);
            let init = function::LinearCombination {
                input: input.clone(),
                output: output.clone(),
                input_mul: 1.0,
                output_mul: 0.0,
            };

            if input.borrow().batch_size().is_some() || output.borrow().batch_size().is_none() {
                func.push(init);
            } else {
                func.push(function::LinearCombinationSplat {
                    input,
                    output: output.clone(),
                    input_mul: 1.0,
                    output_mul: 0.0,
                });
            }
        } else {
            func.push(function::Set { id: output.clone(), val: 0.0 });
        }

        let op = function::PiecewiseAffine {
            weights: graph.get_ref(self.weights.idx, GraphNodeIdTy::Values),
            weights_shape: self.weights.shape,
            input: graph.get_ref(self.input.idx, GraphNodeIdTy::Values),
            input_shape: self.input.shape,
            indices,
            output,
        };

        func.push(<B::Backend as PiecewiseAffineImpl>::fwd(op));

        func
    }

    fn backward_pass(&self, graph: &Graph<B::Backend>, output_node: NodeId) -> DeviceFunction<B::Backend> {
        let mut func = DeviceFunction::default();

        if let Some(weights_grads) = graph.maybe_get_ref(self.weights.idx, GraphNodeIdTy::Gradients) {
            let op = function::BackpropPiecewiseAffineWeights {
                weights_grads,
                weights_shape: self.weights.shape,
                input: graph.get_ref(self.input.idx, GraphNodeIdTy::Values),
                indices: graph.get_ref(self.indices.idx, GraphNodeIdTy::Values),
                output_grads: graph.get_ref(output_node, GraphNodeIdTy::Gradients),
            };

            func.push(<B::Backend as PiecewiseAffineImpl>::bwd_weights(op));
        }

        if let Some(biases) = self.biases
            && let Some(biases_grads) = graph.maybe_get_ref(biases.idx, GraphNodeIdTy::Gradients)
        {
            let values = graph.get_ref(biases.idx, GraphNodeIdTy::Values);
            let input = graph.get_ref(output_node, GraphNodeIdTy::Gradients);

            func.push(function::MaybeUpdateBatchSize { input: values.clone(), output: biases_grads.clone() });

            func.push(function::ReduceAcrossBatch {
                input,
                output: biases_grads,
                input_mul: 1.0,
                output_mul: 1.0,
                reduction: Reduce::Sum,
            });
        }

        if let Some(input_grads) = graph.maybe_get_ref(self.input.idx, GraphNodeIdTy::Gradients) {
            let input = graph.get_ref(self.input.idx, GraphNodeIdTy::Values);

            func.push(function::MaybeUpdateBatchSize { input: input.clone(), output: input_grads.clone() });

            let op = function::BackpropPiecewiseAffineInput {
                weights: graph.get_ref(self.weights.idx, GraphNodeIdTy::Values),
                weights_shape: self.weights.shape,
                input_grads,
                indices: graph.get_ref(self.indices.idx, GraphNodeIdTy::Values),
                output_grads: graph.get_ref(output_node, GraphNodeIdTy::Gradients),
            };

            func.push(<B::Backend as PiecewiseAffineImpl>::bwd_input(op));
        }

        func
    }
}
