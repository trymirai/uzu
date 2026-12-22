mod additive;
mod block_attention;
mod gated;
mod wide;

use thiserror::Error;

pub use self::wide::WideResidualRead;
use self::{
    additive::AdditiveResidualConnection,
    block_attention::{BlockAttnResConnection, BlockAttnResHead},
    gated::{GatedResidualConnection, GatedResidualHead},
    wide::{PendingWideWrite, WideResidualConnection, WideResidualHead},
};
use crate::{
    backends::common::{Backend, Buffer, CommandBufferEncoding, gpu_types::attention_residual::ATTN_RES_MAX_SOURCES},
    config::residual::{AnyConnectionConfig, AnyResidualConfig},
    data_type::DataType,
    encodable_block::{
        linear::{InputRhtParameters, LinearBlockError, LinearEncodeError},
        normalization::{Normalization, NormalizationNewError},
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::maybe_owned::MaybeOwned,
};

pub struct PendingGatedWrite<B: Backend> {
    pub write_gates: B::ScratchBuffer,
    pub update: B::ScratchBuffer,
}

// TODO(arch): Residual should be a trait and these should be associated types.
pub enum ResidualStream<B: Backend> {
    /// One buffer holding the additive residual.
    Single(B::ScratchBuffer),
    /// Multi-stream gated residual with an optional deferred write fused into the next read.
    Gated {
        stream: B::ScratchBuffer,
        pending: Option<PendingGatedWrite<B>>,
    },
    /// Parallel f32 streams; the last sublayer's output is added by the next read.
    Wide {
        stream: B::ScratchBuffer,
        pending: Option<PendingWideWrite<B>>,
    },
    AttentionBlocks {
        blocks: B::ScratchBuffer,
        blocks_len: usize,
        previous_pass: Option<B::ScratchBuffer>,
        start_index: Option<usize>,
    },
}

impl<B: Backend> ResidualStream<B> {
    pub fn into_single(self) -> Option<B::ScratchBuffer> {
        match self {
            Self::Single(buf) => Some(buf),
            _ => None,
        }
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

enum ResidualConnectionInner<B: Backend> {
    Additive(AdditiveResidualConnection<B>),
    Gated(GatedResidualConnection<B>),
    BlockAttention(BlockAttnResConnection<B>),
    Wide(WideResidualConnection<B>),
}

pub struct ResidualConnection<B: Backend>(ResidualConnectionInner<B>);

impl<B: Backend> ResidualConnection<B> {
    pub async fn new(
        config: &AnyResidualConfig,
        connection_config: Option<&AnyConnectionConfig>,
        model_dim: u32,
        data_type: DataType,
        input_rht: Option<InputRhtParameters<B>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let inner = match (config, connection_config, input_rht) {
            (AnyResidualConfig::AdditiveResidualConfig(_), None, None) => ResidualConnectionInner::Additive(
                AdditiveResidualConnection::new(model_dim, context, data_type).map_err(ResidualNewError::Backend)?,
            ),
            (AnyResidualConfig::GatedResidualConfig(config), None, input_rht) => {
                assert_eq!(data_type, DataType::BF16);
                ResidualConnectionInner::Gated(
                    GatedResidualConnection::new(model_dim, config, input_rht, parameter_tree, context).await?,
                )
            },
            (AnyResidualConfig::BlockAttnResConfig(config), Some(connection_config), None) => {
                ResidualConnectionInner::BlockAttention(
                    BlockAttnResConnection::new(
                        model_dim,
                        data_type,
                        config,
                        connection_config,
                        parameter_tree,
                        context,
                    )
                    .await?,
                )
            },
            (AnyResidualConfig::WideResidualConfig(config), None, None) => {
                assert_eq!(data_type, DataType::BF16);
                ResidualConnectionInner::Wide(
                    WideResidualConnection::new(model_dim, config, parameter_tree, context).await?,
                )
            },
            _ => return Err(ResidualNewError::MismatchedConnectionConfig),
        };
        Ok(Self(inner))
    }

    pub fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: ResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
        body: impl FnOnce(SublayerInput<B>, &mut B::Encoder) -> Result<B::ScratchBuffer, E>,
    ) -> Result<ResidualStream<B>, E> {
        Ok(match &self.0 {
            ResidualConnectionInner::Additive(connection) => ResidualStream::Single(connection.encode(
                stream.into_single().unwrap(),
                row_count,
                pre_norm,
                command_buffer,
                body,
            )?),
            ResidualConnectionInner::Gated(connection) => {
                assert!(pre_norm.is_none());
                connection.encode(stream, row_count, body, command_buffer)?
            },
            ResidualConnectionInner::BlockAttention(connection) => {
                connection.encode(stream, row_count, pre_norm, command_buffer, body)?
            },
            ResidualConnectionInner::Wide(connection) => connection.encode(
                stream,
                row_count,
                pre_norm.expect("wide residual sublayers are pre-normalized"),
                command_buffer,
                body,
            )?,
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
        (Some(pre_norm), input) => pre_norm
            .encode(&*input, 0, row_count, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(ResidualEncodeError::Backend),
        (None, MaybeOwned::Owned(input)) => Ok(input),
        (None, MaybeOwned::Borrowed(input)) => {
            let mut copy = command_buffer.allocate_scratch(input.size()).map_err(ResidualEncodeError::Backend)?;
            command_buffer.encode_copy(input, &mut copy);
            Ok(copy)
        },
    }
}

pub enum SublayerInput<B: Backend> {
    Single(B::ScratchBuffer),
    // TODO(perf): These could be slices of one buffer, so the read and the pre-norm run once for all three.
    // Everything downstream takes an owned buffer per input though, so it'd need to take views instead
    // (`MatmulA::FullPrecision` already has an `offset`).
    Separate {
        key: B::ScratchBuffer,
        value: B::ScratchBuffer,
        query: B::ScratchBuffer,
    },
}

enum ResidualHeadInner<B: Backend> {
    Additive,
    Gated(GatedResidualHead<B>),
    BlockAttention(BlockAttnResHead<B>),
    Wide(WideResidualHead<B>),
}

pub struct ResidualHead<B: Backend>(ResidualHeadInner<B>);

impl<B: Backend> ResidualHead<B> {
    pub async fn new(
        config: &AnyResidualConfig,
        block_source_capacity: u32,
        model_dim: u32,
        data_type: DataType,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let inner = match config {
            AnyResidualConfig::AdditiveResidualConfig(_) => ResidualHeadInner::Additive,
            AnyResidualConfig::GatedResidualConfig(config) => {
                assert_eq!(data_type, DataType::BF16);
                ResidualHeadInner::Gated(GatedResidualHead::new(model_dim, config, parameter_tree, context).await?)
            },
            AnyResidualConfig::BlockAttnResConfig(config) => ResidualHeadInner::BlockAttention(
                BlockAttnResHead::new(model_dim, data_type, config, block_source_capacity, parameter_tree, context)
                    .await?,
            ),
            AnyResidualConfig::WideResidualConfig(config) => {
                assert_eq!(data_type, DataType::BF16);
                ResidualHeadInner::Wide(WideResidualHead::new(model_dim, config, parameter_tree, context).await?)
            },
        };
        Ok(Self(inner))
    }

    pub fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<ResidualStream<B>, B::Error> {
        match &self.0 {
            ResidualHeadInner::Additive => Ok(ResidualStream::Single(embeddings)),
            ResidualHeadInner::Gated(head) => head.expand(embeddings, row_count, command_buffer),
            ResidualHeadInner::BlockAttention(head) => head.expand(embeddings, row_count, command_buffer),
            ResidualHeadInner::Wide(head) => head.expand(embeddings, row_count, command_buffer),
        }
    }

    pub fn start_loop(
        &self,
        stream: &mut ResidualStream<B>,
    ) {
        match &self.0 {
            ResidualHeadInner::BlockAttention(head) => head.start_loop(stream),
            // Rejected in `LayerSchedule::new`
            ResidualHeadInner::Additive | ResidualHeadInner::Gated(_) | ResidualHeadInner::Wide(_) => unreachable!(),
        }
    }

    pub fn restart_loop(
        &self,
        stream: &mut ResidualStream<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        match &self.0 {
            ResidualHeadInner::BlockAttention(head) => head.restart_loop(stream, command_buffer),
            // Rejected in `LayerSchedule::new`
            ResidualHeadInner::Additive | ResidualHeadInner::Gated(_) | ResidualHeadInner::Wide(_) => unreachable!(),
        }
    }

    pub fn supports_hidden_features(&self) -> bool {
        matches!(self.0, ResidualHeadInner::Additive | ResidualHeadInner::Gated(_))
    }

    /// Snapshots one feature row per token. Gated residuals average their streams.
    pub fn capture_hidden_feature(
        &self,
        stream: &mut ResidualStream<B>,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        match (&self.0, stream) {
            (ResidualHeadInner::Additive, ResidualStream::Single(stream)) => {
                let mut copy = command_buffer.allocate_scratch(stream.size())?;
                command_buffer.encode_copy(&*stream, &mut copy);
                Ok(copy)
            },
            (
                ResidualHeadInner::Gated(head),
                stream @ ResidualStream::Gated {
                    ..
                },
            ) => head.average_residuals(stream, row_count, command_buffer),
            _ => unreachable!("hidden feature capture requires an additive or gated residual stream"),
        }
    }

    pub fn readout(
        &self,
        stream: ResidualStream<B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, u32), ResidualEncodeError<B>> {
        match &self.0 {
            ResidualHeadInner::Additive => Ok((stream.into_single().unwrap(), row_offset)),
            ResidualHeadInner::Gated(head) => Ok((head.readout(stream, row_offset, row_count, command_buffer)?, 0)),
            ResidualHeadInner::BlockAttention(head) => {
                Ok((head.readout(&stream, row_offset, row_count, command_buffer)?, 0))
            },
            ResidualHeadInner::Wide(head) => {
                let mixed = head
                    .readout(stream, row_offset + row_count, command_buffer)
                    .map_err(ResidualEncodeError::Backend)?;
                Ok((mixed, row_offset))
            },
        }
    }
}
