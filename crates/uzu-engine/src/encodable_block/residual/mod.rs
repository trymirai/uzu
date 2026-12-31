mod additive;
mod block_attention;
mod gated;

use std::any::Any;

use thiserror::Error;

pub use crate::encodable_block::residual::additive::AdditiveResidualStream;
#[cfg(not(target_arch = "wasm32"))]
pub use crate::encodable_block::residual::gated::GatedResidualStream;
use crate::{
    backends::common::{Backend, Buffer, CommandBufferEncoding, gpu_types::attention_residual::ATTN_RES_MAX_SOURCES},
    config::residual::{AnyConnectionConfig, AnyResidualConfig},
    data_type::DataType,
    encodable_block::{
        linear::{InputRhtParameters, LinearBlockError, LinearEncodeError},
        normalization::{Normalization, NormalizationNewError},
        residual::{
            additive::{AdditiveResidualConnection, AdditiveResidualHead},
            block_attention::{BlockAttnResConnection, BlockAttnResHead},
            gated::{GatedResidualConnection, GatedResidualHead},
        },
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::maybe_owned::MaybeOwned,
};

pub trait ResidualStream<B: Backend>: Any + Send {}

impl<B: Backend> dyn ResidualStream<B> {
    pub fn downcast<T: ResidualStream<B>>(self: Box<Self>) -> Box<T> {
        (self as Box<dyn Any>).downcast::<T>().expect("residual stream type mismatch")
    }

    pub fn downcast_mut<T: ResidualStream<B>>(&mut self) -> &mut T {
        (self as &mut dyn Any).downcast_mut::<T>().expect("residual stream type mismatch")
    }
}

#[derive(Debug, Error)]
pub enum ResidualNewError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("Connection config doesn't match the residual type")]
    MismatchedConnectionConfig,
    #[error("Parameter loading error: {0}")]
    ParameterLoader(#[from] ParameterLoaderError<B>),
    #[error("Block attention holds up to {capacity} sources, but at most {} are supported", ATTN_RES_MAX_SOURCES)]
    TooManyBlockAttentionSources {
        capacity: u32,
    },
    #[error("{residual} only supports bf16, got {data_type:?}")]
    UnsupportedDataType {
        residual: &'static str,
        data_type: DataType,
    },
}

#[derive(Debug, Error)]
pub enum ResidualEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear encoding error: {0}")]
    LinearEncode(#[from] LinearEncodeError<B>),
}

pub enum SublayerInput<B: Backend> {
    Single(B::ScratchBuffer),
    StackedQkv(B::ScratchBuffer),
}

pub trait ResidualConnection<B: Backend>: Send + Sync {
    type Stream: ResidualStream<B>;

    fn read(
        &self,
        stream: &mut Self::Stream,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<SublayerInput<B>, ResidualEncodeError<B>>;

    fn write(
        &self,
        stream: Box<Self::Stream>,
        update: B::ScratchBuffer,
        row_count: u32,
        post_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<Self::Stream>, ResidualEncodeError<B>>;
}

pub trait DynResidualConnection<B: Backend>: Send + Sync {
    fn read(
        &self,
        stream: &mut dyn ResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<SublayerInput<B>, ResidualEncodeError<B>>;

    fn write(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        update: B::ScratchBuffer,
        row_count: u32,
        post_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, ResidualEncodeError<B>>;
}

impl<B: Backend, T: ResidualConnection<B>> DynResidualConnection<B> for T {
    fn read(
        &self,
        stream: &mut dyn ResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<SublayerInput<B>, ResidualEncodeError<B>> {
        T::read(self, stream.downcast_mut(), row_count, pre_norm, command_buffer)
    }

    fn write(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        update: B::ScratchBuffer,
        row_count: u32,
        post_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, ResidualEncodeError<B>> {
        Ok(T::write(self, stream.downcast(), update, row_count, post_norm, command_buffer)?)
    }
}

impl<B: Backend> dyn DynResidualConnection<B> {
    pub async fn new(
        config: &AnyResidualConfig,
        connection_config: Option<&AnyConnectionConfig>,
        model_dim: u32,
        data_type: DataType,
        input_rht: Option<InputRhtParameters<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Box<dyn DynResidualConnection<B>>, ResidualNewError<B>> {
        Ok(match (config, connection_config, input_rht) {
            (AnyResidualConfig::AdditiveResidualConfig(_), None, None) => Box::new(
                AdditiveResidualConnection::new(model_dim, context, data_type).map_err(ResidualNewError::Backend)?,
            ),
            (AnyResidualConfig::GatedResidualConfig(config), None, input_rht) => {
                assert_eq!(data_type, DataType::BF16);
                Box::new(GatedResidualConnection::new(model_dim, config, input_rht, parameter_tree, context).await?)
            },
            (AnyResidualConfig::BlockAttnResConfig(config), Some(connection_config), None) => Box::new(
                BlockAttnResConnection::new(model_dim, data_type, config, connection_config, parameter_tree, context)
                    .await?,
            ),
            _ => return Err(ResidualNewError::MismatchedConnectionConfig),
        })
    }
}

fn encode_pre_norm<B: Backend>(
    pre_norm: Option<&Normalization<B>>,
    input: MaybeOwned<'_, B::ScratchBuffer>,
    row_count: u32,
    command_buffer: &mut B::Encoder,
) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
    match (pre_norm, input) {
        (Some(pre_norm), input) => {
            pre_norm.encode(&*input, 0, row_count, None, None, command_buffer).map_err(ResidualEncodeError::Backend)
        },
        (None, MaybeOwned::Owned(input)) => Ok(input),
        (None, MaybeOwned::Borrowed(input)) => {
            let mut copy = command_buffer.allocate_scratch(input.size()).map_err(ResidualEncodeError::Backend)?;
            command_buffer.encode_copy(input, &mut copy);
            Ok(copy)
        },
    }
}

fn encode_post_norm<B: Backend>(
    post_norm: Option<&Normalization<B>>,
    update: B::ScratchBuffer,
    row_count: u32,
    command_buffer: &mut B::Encoder,
) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
    match post_norm {
        Some(norm) => {
            norm.encode(&update, 0, row_count, None, None, command_buffer).map_err(ResidualEncodeError::Backend)
        },
        None => Ok(update),
    }
}

pub trait ResidualHead<B: Backend>: Send + Sync {
    type Stream: ResidualStream<B>;

    fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<Self::Stream>, B::Error>;

    fn start_loop(
        &self,
        _stream: &mut Self::Stream,
    ) {
        // Rejected in `LayerSchedule::new`.
        unreachable!();
    }

    fn restart_loop(
        &self,
        _stream: &mut Self::Stream,
        _command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        // Rejected in `LayerSchedule::new`.
        unreachable!();
    }

    /// Snapshots one feature row per token. Gated residuals average their streams.
    fn capture_hidden_feature(
        &self,
        stream: &mut Self::Stream,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error>;

    fn readout(
        &self,
        stream: Box<Self::Stream>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, u32), ResidualEncodeError<B>>;
}

pub trait DynResidualHead<B: Backend>: Send + Sync {
    fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, B::Error>;

    fn start_loop(
        &self,
        stream: &mut dyn ResidualStream<B>,
    );

    fn restart_loop(
        &self,
        stream: &mut dyn ResidualStream<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error>;

    fn capture_hidden_feature(
        &self,
        stream: &mut dyn ResidualStream<B>,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error>;

    fn readout(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, u32), ResidualEncodeError<B>>;
}

impl<B: Backend, T: ResidualHead<B>> DynResidualHead<B> for T {
    fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, B::Error> {
        Ok(T::expand(self, embeddings, row_count, command_buffer)?)
    }

    fn start_loop(
        &self,
        stream: &mut dyn ResidualStream<B>,
    ) {
        T::start_loop(self, stream.downcast_mut())
    }

    fn restart_loop(
        &self,
        stream: &mut dyn ResidualStream<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        T::restart_loop(self, stream.downcast_mut(), command_buffer)
    }

    fn capture_hidden_feature(
        &self,
        stream: &mut dyn ResidualStream<B>,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        T::capture_hidden_feature(self, stream.downcast_mut(), row_count, command_buffer)
    }

    fn readout(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, u32), ResidualEncodeError<B>> {
        T::readout(self, stream.downcast(), row_offset, row_count, command_buffer)
    }
}

impl<B: Backend> dyn DynResidualHead<B> {
    pub async fn new(
        config: &AnyResidualConfig,
        block_source_capacity: u32,
        model_dim: u32,
        data_type: DataType,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Box<dyn DynResidualHead<B>>, ResidualNewError<B>> {
        match config {
            AnyResidualConfig::AdditiveResidualConfig(_) => Ok(Box::new(AdditiveResidualHead)),
            AnyResidualConfig::GatedResidualConfig(config) => {
                assert_eq!(data_type, DataType::BF16);
                Ok(Box::new(GatedResidualHead::new(model_dim, config, parameter_tree, context).await?))
            },
            AnyResidualConfig::BlockAttnResConfig(config) => Ok(Box::new(
                BlockAttnResHead::new(model_dim, data_type, config, block_source_capacity, parameter_tree, context)
                    .await?,
            )),
        }
    }
}
