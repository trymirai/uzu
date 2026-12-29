use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::{
        Backend,
        common::{
            CommandBufferEncoding, Kernels, gpu_types::activation_type::ActivationType, kernel::ActivationKernel,
        },
    },
    config::{activation::AnyActivation, vision::encoder::VisionProjectionConfig},
    data_type::DataType,
    encodable_block::{
        linear::{Linear, LinearBlockError, LinearEncodeError},
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
    },
    safetensors::ParameterTree,
};

#[derive(Debug, Error)]
pub enum VisionProjectionNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
}

#[derive(Debug, Error)]
pub enum VisionProjectionEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
}

pub struct VisionProjection<B: Backend> {
    activation: <B::Kernels as Kernels<B>>::ActivationKernel,
    linear: Box<dyn Linear<B>>,
    normalization: Normalization<B>,
    input_dim: u32,
    activation_type: ActivationType,
    activation_alpha: f32,
}

impl<B: Backend> VisionProjection<B> {
    pub async fn new(
        data_type: DataType,
        config: &VisionProjectionConfig,
        activation_config: &AnyActivation,
        parameter_tree: &ParameterTree<'_, B>,
        output_dim: u32,
        context: &B::Context,
    ) -> Result<Self, VisionProjectionNewError<B>> {
        let activation = <B::Kernels as Kernels<B>>::ActivationKernel::new(context, data_type, true)
            .map_err(VisionProjectionNewError::Backend)?;

        let linear = <dyn Linear<B>>::new(
            config.input_dim,
            output_dim,
            data_type,
            false,
            &parameter_tree.subtree("linear"),
            context,
        )
        .await?;

        let normalization = Normalization::new(
            output_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.normalization_config,
            &parameter_tree.subtree("normalization"),
            context,
        )
        .await?;

        Ok(Self {
            activation,
            linear,
            normalization,
            input_dim: config.input_dim,
            activation_type: activation_config.act_type(),
            activation_alpha: activation_config.alpha(),
        })
    }

    pub fn encode(
        &self,
        mut input: B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, VisionProjectionEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("vision projection");

        self.activation.encode(
            None::<&B::ScratchBuffer>,
            &mut input,
            batch_dim * self.input_dim,
            self.activation_type,
            self.activation_alpha,
            command_buffer,
        );

        let projected = self.linear.encode(input, batch_dim, command_buffer)?;
        self.normalization
            .encode(&projected, 0, batch_dim, None, None, command_buffer)
            .map_err(VisionProjectionEncodeError::Backend)
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/vision/projection_test.rs"]
mod tests;
