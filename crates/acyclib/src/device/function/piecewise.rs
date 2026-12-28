use crate::device::{
    Device,
    tensor::{Shape, TensorRef},
};

#[derive(Clone)]
pub struct PiecewiseAffine<D: Device> {
    pub weights: TensorRef<D>,
    pub weights_shape: Shape,
    pub biases: Option<TensorRef<D>>,
    pub input: TensorRef<D>,
    pub input_shape: Shape,
    pub indices: TensorRef<D>,
    pub output: TensorRef<D>,
}

#[derive(Clone)]
pub struct BackpropPiecewiseAffineWeights<D: Device> {
    pub weights_grads: TensorRef<D>,
    pub weights_shape: Shape,
    pub table: TensorRef<D>,
    pub input: TensorRef<D>,
    pub output_grads: TensorRef<D>,
}

#[derive(Clone)]
pub struct BackpropPiecewiseAffineInput<D: Device> {
    pub weights: TensorRef<D>,
    pub weights_shape: Shape,
    pub table: TensorRef<D>,
    pub input_grads: TensorRef<D>,
    pub output_grads: TensorRef<D>,
}

#[derive(Clone)]
pub struct PiecewiseAffineBuildTable<D: Device> {
    pub indices: TensorRef<D>,
    pub table: TensorRef<D>,
}
