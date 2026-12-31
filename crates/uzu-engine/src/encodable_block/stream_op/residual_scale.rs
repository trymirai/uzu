use num_traits::AsPrimitive;

use crate::{
    backends::common::{
        Backend,
        kernel::{Kernels, TensorAddScaleKernel},
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        residual::{AdditiveResidualStream, ResidualStream},
        stream_op::{StreamOp, StreamOpEncodeError, StreamOpNewError, StreamOpState},
    },
    safetensors::ParameterTree,
    utils::dispatch_dtype::dispatch_dtype,
};

pub struct ResidualScale<B: Backend> {
    scale_kernel: <B::Kernels as Kernels<B>>::TensorAddScaleKernel,
    scale: f32,
    model_dim: u32,
}

impl<B: Backend> ResidualScale<B> {
    pub async fn new(
        model_dim: u32,
        data_type: DataType,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, StreamOpNewError<B>> {
        let scale: f32 =
            dispatch_dtype!(|(T: data_type)| parameter_tree.read_slice::<T>("scale", &[1]).await?[0].as_());
        let scale_kernel = <B::Kernels as Kernels<B>>::TensorAddScaleKernel::new(context, data_type, true, false)
            .map_err(StreamOpNewError::Backend)?;

        Ok(Self {
            scale_kernel,
            scale,
            model_dim,
        })
    }
}

impl<B: Backend> StreamOp<B> for ResidualScale<B> {
    fn encode(
        &self,
        stream: &mut dyn ResidualStream<B>,
        batch_dim: &BatchTopology<B>,
        _per_layer_inputs: Option<&B::ScratchBuffer>,
        _state: Option<&mut dyn StreamOpState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), StreamOpEncodeError<B>> {
        let stream = &mut stream.downcast_mut::<AdditiveResidualStream<B>>().hidden;
        let elements = batch_dim.size() * self.model_dim;
        self.scale_kernel.encode(
            None::<&B::ScratchBuffer>,
            None::<&B::ScratchBuffer>,
            stream,
            self.model_dim,
            elements,
            self.scale,
            command_buffer,
        );
        Ok(())
    }
}
