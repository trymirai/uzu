use std::any::Any;

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::Backend,
    config::{rope::AnyRoPEConfig, token_mixer::AnyTokenMixerConfig},
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        linear::{InputRhtParameters, LinearEncodeError},
        mixer::{
            attention::{Attention, AttentionEncodeError, AttentionNewError},
            delta_net::{DeltaNet, DeltaNetNewError},
            short_conv::{ShortConv, ShortConvNewError},
        },
        residual::SublayerInput,
    },
    safetensors::ParameterTree,
    utils::maybe_mut::MaybeMut,
};

pub mod attention;
pub mod delta_net;
pub mod short_conv;

pub trait MixerState<B: Backend>: Any + Send {
    fn prepare(
        &mut self,
        context_length: u32,
        suffix_length: u32,
    ) -> Result<(), B::Error>;

    fn encode_accept(
        &mut self,
        batch_dim: &BatchTopology<B>,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error>;
}

#[derive(Debug, Error)]
pub enum MixerEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("Attention error: {0}")]
    Attention(#[from] AttentionEncodeError<B>),
}

pub trait Mixer<B: Backend>: Any + Send + Sync {
    type State: MixerState<B>;

    fn max_context_length(&self) -> Option<u32>;

    fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Self::State, B::Error>;

    fn encode(
        &self,
        // TODO(arch): We should have another trait (i.e., `SeparableMixer`) that takes
        // the separated inputs for the mixer that supports it. And then model everything
        // properly with traits, generics, and enum dispatch.
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<Self::State>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>>;
}

pub trait DynMixer<B: Backend>: Any + Send + Sync {
    fn max_context_length(&self) -> Option<u32>;

    fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error>;

    fn encode(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>>;
}

impl<'a, B: Backend> MaybeMut<'a, dyn MixerState<B>> {
    fn downcast<T: MixerState<B>>(self) -> Option<MaybeMut<'a, T>> {
        match self {
            MaybeMut::Const(value) => (value as &dyn Any).downcast_ref::<T>().map(MaybeMut::Const),
            MaybeMut::Mut(value) => (value as &mut dyn Any).downcast_mut::<T>().map(MaybeMut::Mut),
        }
    }
}

impl<B: Backend, M: Mixer<B>> DynMixer<B> for M {
    fn max_context_length(&self) -> Option<u32> {
        M::max_context_length(self)
    }

    fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error> {
        Ok(Box::new(M::create_empty_state(self, max_context_length, context)?))
    }

    fn encode(
        &self,
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>> {
        let state = state.map(|state| state.downcast::<M::State>().expect("mixer state type mismatch"));
        M::encode(self, hidden, batch_dim, state, command_buffer)
    }
}

#[derive(Debug, Error)]
pub enum MixerNewError<B: Backend> {
    #[error("Attention mixer error: {0}")]
    Attention(#[from] AttentionNewError<B>),
    #[error("Delta net mixer error: {0}")]
    DeltaNet(#[from] DeltaNetNewError<B>),
    #[error("Short conv mixer error: {0}")]
    ShortConv(#[from] ShortConvNewError<B>),
}

impl<B: Backend> dyn DynMixer<B> {
    pub fn downcast_with_state<'s, M: Mixer<B>>(
        &self,
        state: &'s mut dyn MixerState<B>,
    ) -> Option<(&M, &'s mut M::State)> {
        let mixer = (self as &dyn Any).downcast_ref::<M>()?;
        let state = (state as &mut dyn Any).downcast_mut::<M::State>()?;
        Some((mixer, state))
    }

    pub async fn new(
        hidden_dim: u32,
        data_type: DataType,
        rope_config: Option<&AnyRoPEConfig>, // TODO: this shouldn't exist
        config: &AnyTokenMixerConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Box<dyn DynMixer<B>>, Option<InputRhtParameters<B>>), MixerNewError<B>> {
        match config {
            AnyTokenMixerConfig::AttentionConfig(config) => {
                let (attention, in_projection_input_hadamard_factors) =
                    Attention::new(hidden_dim, data_type, rope_config, config, None, parameter_tree, context).await?;

                Ok((Box::new(attention), in_projection_input_hadamard_factors))
            },
            AnyTokenMixerConfig::DeltaNetConfig(config) => {
                assert!(rope_config.is_none(), "unexpected rope for delta net mixer");

                let (delta_net, in_projection_input_hadamard_factors) =
                    DeltaNet::new(hidden_dim, data_type, config, parameter_tree, context).await?;

                Ok((Box::new(delta_net), in_projection_input_hadamard_factors))
            },
            AnyTokenMixerConfig::ShortConvConfig(config) => {
                assert!(rope_config.is_none(), "unexpected rope for short conv mixer");

                let (short_conv, in_projection_input_hadamard_factors) =
                    ShortConv::new(hidden_dim, data_type, config, parameter_tree, context).await?;

                Ok((Box::new(short_conv), in_projection_input_hadamard_factors))
            },
            AnyTokenMixerConfig::SparseAttentionConfig(config) => {
                let (attention, input_rht) = Attention::new(
                    hidden_dim,
                    data_type,
                    rope_config,
                    &config.attention_config,
                    Some(&config.indexer_config),
                    parameter_tree,
                    context,
                )
                .await?;
                Ok((Box::new(attention), input_rht))
            },
        }
    }
}
