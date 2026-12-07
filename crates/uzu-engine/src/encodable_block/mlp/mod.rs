mod dense;
mod gate_act_mul;
mod moe;
mod ungated;

use derive_more::Debug;
use thiserror::Error;
pub use ungated::{UngatedMlp, UngatedMlpNewError};

use crate::{
    backends::common::{Backend, CommandBuffer},
    config::mlp::AnyMLPConfig,
    data_type::DataType,
    encodable_block::{
        linear::{InputRhtParameters, LinearEncodeError},
        mlp::{
            dense::{DenseMlp, DenseMlpNewError},
            moe::{MoeMlp, MoeMlpNewError},
        },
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
    fn encode(
        &self,
        input: B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>>;

    fn encode_prefill(
        &self,
        input: B::ScratchBuffer,
        batch_dim: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, MlpEncodeError<B>> {
        self.encode(input, batch_dim, command_buffer)
    }
}

#[derive(Debug, Error)]
pub enum MlpBlockNewError<B: Backend> {
    #[error("Dense MLP error: {0}")]
    Dense(#[from] DenseMlpNewError<B>),
    #[error("Moe MLP error: {0}")]
    Moe(#[from] MoeMlpNewError<B>),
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
        }
    }
}
