mod dense;
mod gate_act_mul;
mod latent_moe;
mod moe;
mod plain;
mod ungated;

use derive_more::Debug;
use thiserror::Error;
pub use ungated::{UngatedMlp, UngatedMlpNewError};

use crate::{
    backends::common::Backend,
    config::mlp::AnyMLPConfig,
    data_type::DataType,
    encodable_block::{
        linear::{InputRhtParameters, LinearBlockError, LinearEncodeError},
        mlp::{
            dense::{DenseMlp, DenseMlpNewError},
            latent_moe::{LatentMoeMlp, LatentMoeMlpNewError},
            moe::{MoeMlp, MoeMlpNewError},
            plain::PlainMlp,
        },
        residual::ResidualStream,
    },
    safetensors::ParameterTree,
};

#[derive(Debug, Error)]
pub enum MlpEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
}

pub trait Mlp<B: Backend>: Send + Sync {
    /// Reads the residual as it was before the layer's mixer, for MLPs that need it. Runs before the MLP's own read.
    fn encode_shortcut(
        &self,
        _stream: &mut ResidualStream<B>,
        _batch_dim: u32,
        _command_buffer: &mut B::Encoder,
    ) -> Result<Option<B::ScratchBuffer>, MlpEncodeError<B>> {
        Ok(None)
    }

    fn encode(
        &self,
        input: B::ScratchBuffer,
        shortcut: Option<B::ScratchBuffer>,
        batch_dim: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>>;
}

#[derive(Debug, Error)]
pub enum MlpBlockNewError<B: Backend> {
    #[error("Dense MLP error: {0}")]
    Dense(#[from] DenseMlpNewError<B>),
    #[error("Moe MLP error: {0}")]
    Moe(#[from] MoeMlpNewError<B>),
    #[error("Latent MoE MLP error: {0}")]
    LatentMoe(#[from] LatentMoeMlpNewError<B>),
    #[error("Plain MLP error: {0}")]
    Plain(#[from] LinearBlockError<B>),
}

impl<B: Backend> dyn Mlp<B> {
    pub async fn new(
        model_dimension: u32,
        hidden_dimension: u32,
        data_type: DataType,
        config: &AnyMLPConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Box<dyn Mlp<B>>, Option<InputRhtParameters<B>>), MlpBlockNewError<B>> {
        match config {
            AnyMLPConfig::DenseMLPConfig(config) => {
                let (dense, input_hadamard_factors) =
                    DenseMlp::new(model_dimension, hidden_dimension, data_type, config, parameter_tree, context)
                        .await?;

                Ok((Box::new(dense), input_hadamard_factors))
            },
            AnyMLPConfig::MixtureOfExpertsConfig(config) => {
                assert_eq!(data_type, DataType::BF16);

                let (moe, input_hadamard_factors) =
                    MoeMlp::new(model_dimension, config, parameter_tree, context).await?;

                Ok((Box::new(moe), input_hadamard_factors))
            },
            AnyMLPConfig::PlainMLPConfig(config) => {
                let plain = PlainMlp::new(
                    model_dimension,
                    hidden_dimension,
                    data_type,
                    &config.activation,
                    parameter_tree,
                    context,
                )
                .await?;
                Ok((Box::new(plain), None))
            },
            AnyMLPConfig::LatentMixtureOfExpertsConfig(config) => {
                let moe = LatentMoeMlp::new(model_dimension, data_type, config, parameter_tree, context).await?;
                Ok((Box::new(moe), None))
            },
        }
    }
}
