use thiserror::Error;

use crate::{
    backends::common::{
        Backend, CommandBufferEncoding, Encoder,
        gpu_types::activation_type::ActivationType,
        kernel::{GatedActMul, GatedActMulSettings},
    },
    data_type::DataType,
    safetensors::{ParameterLoaderError, ParameterTree},
};

#[derive(Debug, Error)]
pub enum LayerScaleNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loading error: {0}")]
    Parameter(#[from] ParameterLoaderError<B>),
}

/// Multiplies every row of a layer branch by a learned vector of `model_dim` channel scales
pub struct LayerScale<B: Backend> {
    scales: B::GlobalGpuBuffer,
    multiply: GatedActMul<B>,
    model_dim: u32,
    data_type: DataType,
}

impl<B: Backend> LayerScale<B> {
    pub async fn new(
        data_type: DataType,
        name: &str,
        model_dim: u32,
        tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, LayerScaleNewError<B>> {
        let multiply = GatedActMul::full_precision(
            context,
            data_type,
            false,
            None,
            ActivationType::IDENTITY,
            GatedActMulSettings::default(),
        )
        .map_err(LayerScaleNewError::Backend)?;
        Ok(Self {
            scales: tree.read_buffer(name, &[model_dim], data_type).await?,
            multiply,
            model_dim,
            data_type,
        })
    }

    pub fn encode(
        &self,
        branch: &B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut Encoder<B>,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let mut scaled = command_buffer.allocate_scratch_for_shape(&[row_count, self.model_dim], self.data_type)?;
        self.multiply.encode_fp(
            branch,
            Some(&self.scales),
            &mut scaled,
            None::<&B::GlobalGpuBuffer>,
            self.model_dim,
            row_count,
            0,
            // Every row reads the same scales
            0,
            command_buffer,
        );
        Ok(scaled)
    }
}
