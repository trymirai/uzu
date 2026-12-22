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
            gated_delta_product::{GatedDeltaProduct, GatedDeltaProductNewError},
            short_conv::{ShortConv, ShortConvNewError},
        },
        residual::SublayerInput,
    },
    safetensors::ParameterTree,
    utils::maybe_mut::MaybeMut,
};

pub mod attention;
pub mod delta_net;
pub mod gated_delta_product;
pub mod short_conv;

// TODO(arch): This should be associated types on `Mixer`.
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

impl<'a, B: Backend> MaybeMut<'a, dyn MixerState<B>> {
    pub fn downcast<T: MixerState<B>>(self) -> Option<MaybeMut<'a, T>> {
        match self {
            MaybeMut::Const(value) => (value as &dyn Any).downcast_ref::<T>().map(MaybeMut::Const),
            MaybeMut::Mut(value) => (value as &mut dyn Any).downcast_mut::<T>().map(MaybeMut::Mut),
        }
    }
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
    fn speculation_supported(&self) -> bool;

    fn max_context_length(&self) -> Option<u32>;

    fn create_empty_state(
        &self,
        max_context_length: Option<u32>,
        context: &B::Context,
    ) -> Result<Box<dyn MixerState<B>>, B::Error>;

    fn encode(
        &self,
        // TODO(arch): We should have another trait (i.e., `SeparableMixer`) that takes
        // the separated inputs for the mixer that supports it. And then model everything
        // properly with traits, generics, and enum dispatch.
        hidden: SublayerInput<B>,
        batch_dim: &BatchTopology<B>,
        state: Option<MaybeMut<dyn MixerState<B>>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, MixerEncodeError<B>>;
}

#[derive(Debug, Error)]
pub enum MixerNewError<B: Backend> {
    #[error("Attention mixer error: {0}")]
    Attention(#[from] AttentionNewError<B>),
    #[error("Delta net mixer error: {0}")]
    DeltaNet(#[from] DeltaNetNewError<B>),
    #[error("Gated delta product mixer error: {0}")]
    GatedDeltaProduct(#[from] GatedDeltaProductNewError<B>),
    #[error("Short conv mixer error: {0}")]
    ShortConv(#[from] ShortConvNewError<B>),
}

impl<B: Backend> dyn Mixer<B> {
    pub async fn new(
        hidden_dim: u32,
        data_type: DataType,
        rope_config: Option<&AnyRoPEConfig>, // TODO: this shouldn't exist
        config: &AnyTokenMixerConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<(Box<dyn Mixer<B>>, Option<InputRhtParameters<B>>), MixerNewError<B>> {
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
            AnyTokenMixerConfig::GatedDeltaProductConfig(config) => {
                assert!(rope_config.is_none(), "unexpected rope for gated delta product mixer");

                let mixer = GatedDeltaProduct::new(hidden_dim, data_type, config, parameter_tree, context).await?;

                Ok((Box::new(mixer), None))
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
