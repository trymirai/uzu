use std::any::Any;

use thiserror::Error;

#[cfg(not(target_arch = "wasm32"))]
use crate::encodable_block::stream_op::ngram_injection::{NGramInjection, NGramInjectionState};
use crate::{
    backends::common::Backend,
    config::{residual::AnyResidualConfig, stream_op::AnyStreamOpConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::{LinearBlockError, LinearEncodeError},
        normalization::NormalizationNewError,
        residual::ResidualStream,
        stream_op::{per_layer_embedding_injection::PerLayerEmbeddingInjection, residual_scale::ResidualScale},
    },
    safetensors::{ParameterLoaderError, ParameterTree},
};

#[cfg(not(target_arch = "wasm32"))]
pub mod ngram_injection;
pub mod per_layer_embedding_injection;
pub mod residual_scale;

#[derive(Debug, Error)]
pub enum StreamOpNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Parameter loader error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[cfg(not(target_arch = "wasm32"))]
    #[error("N-gram injection requires a gated residual")]
    NGramInjectionRequiresGatedResidual,
    #[error("{0} requires an additive residual")]
    RequiresAdditiveResidual(&'static str),
    #[error("Unsupported configuration: {0}")]
    UnsupportedConfiguration(String),
}

#[derive(Debug, Error)]
pub enum StreamOpEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear encoding error: {0}")]
    LinearEncode(#[from] LinearEncodeError<B>),
    #[error("Per-layer embedding injection requires per-layer inputs")]
    MissingPerLayerInputs,
    #[error("Stateful stream op requires state")]
    MissingState,
}

pub trait StreamOpState<B: Backend>: Any + Send {
    fn encode_accept(
        &mut self,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error>;
}

impl<B: Backend> StreamOpState<B> for () {
    fn encode_accept(
        &mut self,
        _accepted_indices: &[u32],
        _command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        Ok(())
    }
}

pub trait StreamOp<B: Backend>: Send + Sync {
    type Stream: ResidualStream<B>;
    type State: StreamOpState<B>;

    #[cfg(not(target_arch = "wasm32"))]
    fn ngram_injection<'a>(
        &self,
        _state: &'a mut Self::State,
    ) -> Option<(&NGramInjection<B>, &'a mut NGramInjectionState<B>)> {
        None
    }

    fn create_empty_state(
        &self,
        _context: &B::Context,
    ) -> Result<Option<Self::State>, B::Error> {
        Ok(None)
    }

    fn encode(
        &self,
        stream: &mut Self::Stream,
        batch_dim: &BatchTopology<B>,
        per_layer_inputs: Option<&B::ScratchBuffer>,
        state: Option<&mut Self::State>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), StreamOpEncodeError<B>>;
}

pub trait DynStreamOp<B: Backend>: Send + Sync {
    #[cfg(not(target_arch = "wasm32"))]
    fn ngram_injection<'a>(
        &self,
        state: &'a mut dyn StreamOpState<B>,
    ) -> Option<(&NGramInjection<B>, &'a mut NGramInjectionState<B>)>;

    fn create_empty_state(
        &self,
        context: &B::Context,
    ) -> Result<Option<Box<dyn StreamOpState<B>>>, B::Error>;

    fn encode(
        &self,
        stream: &mut dyn ResidualStream<B>,
        batch_dim: &BatchTopology<B>,
        per_layer_inputs: Option<&B::ScratchBuffer>,
        state: Option<&mut dyn StreamOpState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), StreamOpEncodeError<B>>;
}

impl<B: Backend> dyn StreamOpState<B> {
    fn downcast_mut<T: StreamOpState<B>>(&mut self) -> &mut T {
        (self as &mut dyn Any).downcast_mut().expect("stream op state type mismatch")
    }
}

impl<B: Backend, O: StreamOp<B>> DynStreamOp<B> for O {
    fn create_empty_state(
        &self,
        context: &B::Context,
    ) -> Result<Option<Box<dyn StreamOpState<B>>>, B::Error> {
        Ok(O::create_empty_state(self, context)?.map(|state| Box::new(state) as Box<dyn StreamOpState<B>>))
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn ngram_injection<'a>(
        &self,
        state: &'a mut dyn StreamOpState<B>,
    ) -> Option<(&NGramInjection<B>, &'a mut NGramInjectionState<B>)> {
        O::ngram_injection(self, state.downcast_mut())
    }

    fn encode(
        &self,
        stream: &mut dyn ResidualStream<B>,
        batch_dim: &BatchTopology<B>,
        per_layer_inputs: Option<&B::ScratchBuffer>,
        state: Option<&mut dyn StreamOpState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), StreamOpEncodeError<B>> {
        O::encode(
            self,
            stream.downcast_mut(),
            batch_dim,
            per_layer_inputs,
            state.map(|s| s.downcast_mut()),
            command_buffer,
        )
    }
}

impl<B: Backend> dyn DynStreamOp<B> {
    pub async fn new(
        model_dim: u32,
        layer_index: u32,
        num_layers: u32,
        data_type: DataType,
        config: &AnyStreamOpConfig,
        residual_config: &AnyResidualConfig,
        parameter_tree: ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Box<dyn DynStreamOp<B>>, StreamOpNewError<B>> {
        match config {
            #[cfg(not(target_arch = "wasm32"))]
            AnyStreamOpConfig::NGramInjectionConfig(config) => {
                let AnyResidualConfig::GatedResidualConfig(residual_config) = residual_config else {
                    return Err(StreamOpNewError::NGramInjectionRequiresGatedResidual);
                };
                Ok(Box::new(
                    NGramInjection::new(model_dim, data_type, config, residual_config, &parameter_tree, context)
                        .await?,
                ))
            },
            #[cfg(target_arch = "wasm32")]
            AnyStreamOpConfig::NGramInjectionConfig(_) => {
                Err(StreamOpNewError::UnsupportedConfiguration("n-gram injection is not supported on wasm32".into()))
            },
            AnyStreamOpConfig::PerLayerEmbeddingInjectionConfig(_) | AnyStreamOpConfig::ResidualScaleConfig(_)
                if !matches!(residual_config, AnyResidualConfig::AdditiveResidualConfig(_)) =>
            {
                Err(StreamOpNewError::RequiresAdditiveResidual(match config {
                    AnyStreamOpConfig::PerLayerEmbeddingInjectionConfig(_) => "Per-layer embedding injection",
                    _ => "Residual scale",
                }))
            },
            AnyStreamOpConfig::PerLayerEmbeddingInjectionConfig(config) => Ok(Box::new(
                PerLayerEmbeddingInjection::new(
                    model_dim,
                    layer_index,
                    num_layers,
                    data_type,
                    config,
                    &parameter_tree,
                    context,
                )
                .await?,
            )),
            AnyStreamOpConfig::ResidualScaleConfig(_) => {
                Ok(Box::new(ResidualScale::new(model_dim, data_type, &parameter_tree, context).await?))
            },
        }
    }
}
