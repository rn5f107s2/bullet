use crate::device::{
    Device,
    tensor::{Shape, TensorRef},
};

#[derive(Clone)]
pub struct PiecewiseAffineBlocked<D: Device> {
    pub weights: TensorRef<D>,
    pub weights_shape: Shape,
    pub biases: Option<TensorRef<D>>,
    pub input: TensorRef<D>,
    pub input_shape: Shape,
    pub indices: TensorRef<D>,
    pub output: TensorRef<D>,
}

#[derive(Clone)]
pub struct BackpropPiecewiseAffineBlockedWeights<D: Device> {
    pub weights_grads: TensorRef<D>,
    pub weights_shape: Shape,
    pub biases_grads: Option<TensorRef<D>>,
    pub input: TensorRef<D>,
    pub indices: TensorRef<D>,
    pub output_grads: TensorRef<D>,
}

#[derive(Clone)]
pub struct BackpropPiecewiseAffineBlockedInput<D: Device> {
    pub weights: TensorRef<D>,
    pub weights_shape: Shape,
    pub input_grads: TensorRef<D>,
    pub indices: TensorRef<D>,
    pub output_grads: TensorRef<D>,
}
