mod additive;
mod block_attention;
mod gated;

use thiserror::Error;

use self::{
    additive::AdditiveResidualConnection,
    block_attention::{BlockAttnResConnection, BlockAttnResHead},
    gated::{GatedResidualConnection, GatedResidualHead},
};
use crate::{
    backends::common::{
        Backend, Buffer, CommandBuffer, CommandBufferEncoding, gpu_types::attention_residual::ATTN_RES_MAX_SOURCES,
    },
    config::residual::{AnyConnectionConfig, AnyResidualConfig},
    data_type::DataType,
    encodable_block::{
        linear::{InputRhtParameters, LinearBlockError, LinearEncodeError},
        normalization::{Normalization, NormalizationNewError},
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::maybe_owned::MaybeOwned,
};

// TODO(arch): Residual should be a trait and these should be associated types.
pub enum ResidualStream<B: Backend> {
    /// One buffer holding the additive residual or all of the gated residual paths.
    Single(B::ScratchBuffer),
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

/// A gated residual update not yet added into its streams. The next connection's reader norm adds it; any other
/// consumer of the stream first calls [`ResidualConnection::materialize`].
pub struct PendingUpdate<B: Backend> {
    update: B::ScratchBuffer,
    /// The injection logits, or with `from_dots` the reader norm's partial injection dots that sum to them.
    injection_logits: B::ScratchBuffer,
    from_dots: bool,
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

pub enum ResidualConnection<B: Backend> {
    Additive(AdditiveResidualConnection<B>),
    Gated(GatedResidualConnection<B>),
    BlockAttention(BlockAttnResConnection<B>),
}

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
        Ok(match (config, connection_config, input_rht) {
            (AnyResidualConfig::AdditiveResidualConfig(_), None, None) => Self::Additive(
                AdditiveResidualConnection::new(model_dim, context, data_type).map_err(ResidualNewError::Backend)?,
            ),
            (AnyResidualConfig::GatedResidualConfig(config), None, input_rht) => Self::Gated(
                GatedResidualConnection::new(model_dim, data_type, config, input_rht, parameter_tree, context).await?,
            ),
            (AnyResidualConfig::BlockAttnResConfig(config), Some(connection_config), None) => Self::BlockAttention(
                BlockAttnResConnection::new(model_dim, data_type, config, connection_config, parameter_tree, context)
                    .await?,
            ),
            _ => return Err(ResidualNewError::MismatchedConnectionConfig),
        })
    }

    /// A gated connection adds `pending` into `stream` and leaves its own update in `pending`.
    pub fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: ResidualStream<B>,
        pending: &mut Option<PendingUpdate<B>>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        body: impl FnOnce(
            SublayerInput<B>,
            &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        ) -> Result<B::ScratchBuffer, E>,
    ) -> Result<ResidualStream<B>, E> {
        Ok(match self {
            Self::Additive(connection) => ResidualStream::Single(connection.encode(
                stream.into_single().unwrap(),
                row_count,
                pre_norm,
                command_buffer,
                body,
            )?),
            Self::Gated(connection) => ResidualStream::Single(connection.encode(
                stream.into_single().unwrap(),
                pending,
                row_count,
                pre_norm,
                command_buffer,
                body,
            )?),
            Self::BlockAttention(connection) => connection.encode(stream, row_count, pre_norm, command_buffer, body)?,
        })
    }

    pub fn materialize(
        &self,
        stream: ResidualStream<B>,
        pending: &mut Option<PendingUpdate<B>>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<ResidualStream<B>, B::Error> {
        Ok(match (self, pending.take()) {
            (_, None) => stream,
            (Self::Gated(connection), Some(pending)) => ResidualStream::Single(connection.materialize(
                stream.into_single().unwrap(),
                pending,
                row_count,
                command_buffer,
            )?),
            _ => unreachable!("only gated connections leave pending updates"),
        })
    }
}

fn encode_pre_norm<B: Backend>(
    pre_norm: Option<&Normalization<B>>,
    input: MaybeOwned<'_, B::ScratchBuffer>,
    row_count: u32,
    command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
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

pub enum ResidualHead<B: Backend> {
    Additive,
    Gated(GatedResidualHead<B>),
    BlockAttention(BlockAttnResHead<B>),
}

impl<B: Backend> ResidualHead<B> {
    pub async fn new(
        config: &AnyResidualConfig,
        block_source_capacity: u32,
        model_dim: u32,
        data_type: DataType,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        Ok(match config {
            AnyResidualConfig::AdditiveResidualConfig(_) => Self::Additive,
            AnyResidualConfig::GatedResidualConfig(config) => {
                Self::Gated(GatedResidualHead::new(model_dim, data_type, config, parameter_tree, context).await?)
            },
            AnyResidualConfig::BlockAttnResConfig(config) => Self::BlockAttention(
                BlockAttnResHead::new(model_dim, data_type, config, block_source_capacity, parameter_tree, context)
                    .await?,
            ),
        })
    }

    pub fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<ResidualStream<B>, B::Error> {
        match self {
            Self::Additive => Ok(ResidualStream::Single(embeddings)),
            Self::Gated(head) => head.expand(embeddings, row_count, command_buffer),
            Self::BlockAttention(head) => head.expand(embeddings, row_count, command_buffer),
        }
    }

    pub fn start_loop(
        &self,
        stream: &mut ResidualStream<B>,
    ) {
        match self {
            Self::BlockAttention(head) => head.start_loop(stream),
            // Rejected in `LayerSchedule::new`
            Self::Additive | Self::Gated(_) => unreachable!(),
        }
    }

    pub fn restart_loop(
        &self,
        stream: &mut ResidualStream<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        match self {
            Self::BlockAttention(head) => head.restart_loop(stream, command_buffer),
            // Rejected in `LayerSchedule::new`
            Self::Additive | Self::Gated(_) => unreachable!(),
        }
    }

    pub fn supports_hidden_features(&self) -> bool {
        matches!(self, Self::Additive | Self::Gated(_))
    }

    /// Snapshots one feature row per token. Gated residuals average their streams.
    pub fn capture_hidden_feature(
        &self,
        stream: &ResidualStream<B>,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        match (self, stream) {
            (Self::Additive, ResidualStream::Single(stream)) => {
                let mut copy = command_buffer.allocate_scratch(stream.size())?;
                command_buffer.encode_copy(stream, &mut copy);
                Ok(copy)
            },
            (Self::Gated(head), ResidualStream::Single(stream)) => {
                head.average_residuals(stream, row_count, command_buffer)
            },
            _ => unreachable!("hidden feature capture requires an additive or gated residual stream"),
        }
    }

    pub fn readout(
        &self,
        stream: &mut ResidualStream<B>,
        pending: Option<PendingUpdate<B>>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Option<B::ScratchBuffer>, ResidualEncodeError<B>> {
        match self {
            Self::Additive => Ok(None),
            Self::Gated(head) => head.readout(stream, pending, row_offset, row_count, command_buffer).map(Some),
            Self::BlockAttention(head) => head.readout(stream, row_offset, row_count, command_buffer).map(Some),
        }
    }
}
