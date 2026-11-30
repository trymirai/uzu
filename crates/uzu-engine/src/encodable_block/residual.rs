use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        kernel::{
            AttnResMessageGateKernel, AttnResReadKernel, GatedResidualExpandKernel,
            GatedResidualLowRankActivationKernel, GatedResidualMixKernel, GatedResidualUpdateKernel,
            TensorAddScaleKernel, attention_residual,
        },
    },
    config::{
        normalization::{NormalizationConfig, UpcastMode},
        residual::{
            AnyConnectionConfig, AnyResidualConfig,
            block_attention::{BlockAttnResConfig, MessageGateConfig, QKVReadMode},
            gated::GatedResidualConfig,
        },
    },
    data_type::DataType,
    encodable_block::{
        linear::{Linear, LinearBlockError, LinearEncodeError},
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
    },
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::maybe_owned::MaybeOwned,
};

// TODO(arch): Residual should be a trait and these should be associated types.
pub enum ResidualStream<B: Backend> {
    /// For additive and gated
    Single(B::ScratchBuffer),
    AttentionBlocks {
        blocks: B::ScratchBuffer,
        blocks_len: usize,
        previous_pass: Option<B::ScratchBuffer>,
        start_index: Option<usize>,
    },
}

impl<B: Backend> ResidualStream<B> {
    pub fn as_single(self) -> Option<B::ScratchBuffer> {
        match self {
            Self::Single(buf) => Some(buf),
            _ => None,
        }
    }

    pub fn as_single_ref(&self) -> Option<&B::ScratchBuffer> {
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
    #[error(
        "Block attention holds up to {capacity} sources, but at most {} are supported",
        attention_residual::MAX_SOURCES
    )]
    TooManyBlockAttentionSources {
        capacity: u32,
    },
}

#[derive(Debug, Error)]
pub enum ResidualEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear encoding error: {0}")]
    LinearEncode(#[from] LinearEncodeError<B>),
}

struct GatedStreamReader<B: Backend> {
    model_dim: u32,
    stream_count: u32,
    low_rank_dim: u32,
    norm: Normalization<B>,
    down_projection: Box<dyn Linear<B>>,
    up_projection: Box<dyn Linear<B>>,
    low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel,
    mix: <B::Kernels as Kernels>::GatedResidualMixKernel,
}

impl<B: Backend> GatedStreamReader<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let stream_dim = config.stream_count * model_dim;
        let norm = Normalization::new_mixture(
            Some(config.stream_count),
            model_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.norm_config,
            &parameter_tree.subtree("norm"),
            context,
        )
        .await?;
        let down_projection = <dyn Linear<B>>::new(
            stream_dim,
            config.low_rank_dim,
            data_type,
            false,
            &parameter_tree.subtree("down_projection"),
            context,
        )
        .await?;
        let up_projection = <dyn Linear<B>>::new(
            config.low_rank_dim,
            stream_dim,
            data_type,
            false,
            &parameter_tree.subtree("up_projection"),
            context,
        )
        .await?;

        Ok(Self {
            model_dim,
            stream_count: config.stream_count,
            low_rank_dim: config.low_rank_dim,
            norm,
            down_projection,
            up_projection,
            low_rank_activation: <B::Kernels as Kernels>::GatedResidualLowRankActivationKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
            mix: <B::Kernels as Kernels>::GatedResidualMixKernel::new(context, data_type)
                .map_err(ResidualNewError::Backend)?,
        })
    }

    /// Returns the normalized streams (`[row_count, stream_count, model_dim]`) and their mix (`[row_count, model_dim]`).
    fn encode(
        &self,
        stream: impl BufferRef<Backend = B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(B::ScratchBuffer, B::ScratchBuffer), ResidualEncodeError<B>> {
        let normalized = self
            .norm
            .encode(
                stream,
                row_offset * self.stream_count,
                row_count * self.stream_count,
                None::<&mut B::ScratchBuffer>,
                command_buffer,
            )
            .map_err(ResidualEncodeError::Backend)?;

        // TODO: We could avoid this copy if we make a method on `Linear` that
        // doesn't modify the input.
        let mut down_input =
            command_buffer.allocate_scratch(normalized.size()).map_err(ResidualEncodeError::Backend)?;
        command_buffer.encode_copy(&normalized, &mut down_input);
        let mut low_rank = self.down_projection.encode(down_input, row_count, command_buffer)?;

        self.low_rank_activation.encode(
            &mut low_rank,
            self.stream_count,
            row_count * self.low_rank_dim,
            command_buffer,
        );
        let mix_logits = self.up_projection.encode(low_rank, row_count, command_buffer)?;

        let mut mixed = command_buffer
            .allocate_scratch(normalized.size() / self.stream_count as usize)
            .map_err(ResidualEncodeError::Backend)?;
        self.mix.encode(
            &normalized,
            &mix_logits,
            &mut mixed,
            self.model_dim,
            self.stream_count,
            row_count * self.model_dim,
            command_buffer,
        );

        Ok((normalized, mixed))
    }
}

pub enum ResidualConnection<B: Backend> {
    Additive(AdditiveResidualConnection<B>),
    Gated(GatedResidualConnection<B>),
    BlockAttention(BlockAttnResConnection<B>),
}

pub struct AdditiveResidualConnection<B: Backend> {
    model_dim: u32,
    residual_add: <B::Kernels as Kernels>::TensorAddScaleKernel,
}

impl<B: Backend> AdditiveResidualConnection<B> {
    fn new(
        model_dim: u32,
        context: &B::Context,
        data_type: DataType,
    ) -> Result<Self, B::Error> {
        Ok(Self {
            model_dim,
            residual_add: <B::Kernels as Kernels>::TensorAddScaleKernel::new(context, data_type, false, true)?,
        })
    }

    fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: B::ScratchBuffer,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        sublayer_body: impl FnOnce(
            SublayerInput<B>,
            &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        ) -> Result<B::ScratchBuffer, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let input = encode_pre_norm(pre_norm, MaybeOwned::Borrowed(&stream), row_count, command_buffer)?;
        let update = sublayer_body(SublayerInput::Single(input), command_buffer)?;

        let mut output = command_buffer.allocate_scratch(stream.size()).map_err(ResidualEncodeError::Backend)?;

        // TODO(perf): we can defer this add to compute fused with the next layer's pre-norm.
        let elements = row_count * self.model_dim;
        self.residual_add.encode(Some(&stream), Some(&update), &mut output, elements, elements, 1.0, command_buffer);
        Ok(output)
    }
}

pub struct GatedResidualConnection<B: Backend> {
    reader: GatedStreamReader<B>,
    injection: Box<dyn Linear<B>>,
    update: <B::Kernels as Kernels>::GatedResidualUpdateKernel,
}

impl<B: Backend> GatedResidualConnection<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &GatedResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let reader =
            GatedStreamReader::new(model_dim, data_type, config, &parameter_tree.subtree("reader"), context).await?;
        let injection = <dyn Linear<B>>::new(
            config.stream_count * model_dim,
            config.stream_count,
            data_type,
            false,
            &parameter_tree.subtree("injection"),
            context,
        )
        .await?;
        let update = <B::Kernels as Kernels>::GatedResidualUpdateKernel::new(context, data_type)
            .map_err(ResidualNewError::Backend)?;

        Ok(Self {
            reader,
            injection,
            update,
        })
    }

    fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: B::ScratchBuffer,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        sublayer_body: impl FnOnce(
            SublayerInput<B>,
            &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        ) -> Result<B::ScratchBuffer, E>,
    ) -> Result<B::ScratchBuffer, E> {
        let (normalized, mixed) = self.reader.encode(&stream, 0, row_count, command_buffer)?;
        let injection_logits =
            self.injection.encode(normalized, row_count, command_buffer).map_err(ResidualEncodeError::LinearEncode)?;

        let input = encode_pre_norm(pre_norm, MaybeOwned::Owned(mixed), row_count, command_buffer)?;
        let update = sublayer_body(SublayerInput::Single(input), command_buffer)?;

        let mut output = command_buffer.allocate_scratch(stream.size()).map_err(ResidualEncodeError::Backend)?;
        let model_dim = self.reader.model_dim;
        let stream_count = self.reader.stream_count;
        self.update.encode(
            &stream,
            &injection_logits,
            &update,
            &mut output,
            model_dim,
            stream_count,
            row_count * stream_count * model_dim,
            command_buffer,
        );
        Ok(output)
    }
}

struct MessageGate<B: Backend> {
    scaled_query: B::GlobalGpuBuffer,
    message_projection: Box<dyn Linear<B>>,
    forget_gain: B::GlobalGpuBuffer,
}

struct MessageGates<B: Backend> {
    model_dim: u32,
    rank: u32,
    data_type: DataType,
    read_data_type: DataType,
    epsilon: f32,
    rms_norm: Normalization<B>,
    hidden_projections: Box<[Box<dyn Linear<B>>]>,
    gates: Box<[MessageGate<B>]>,
    read: <B::Kernels as Kernels>::AttnResReadKernel,
    gate: <B::Kernels as Kernels>::AttnResMessageGateKernel,
}

impl<B: Backend> MessageGates<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        read_data_type: DataType,
        epsilon: f32,
        config: &MessageGateConfig,
        gate_count: u32,
        shares_hidden_projection: bool,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let rank = config.rank;
        let rms_norm = Normalization::new(
            model_dim,
            read_data_type,
            data_type,
            None,
            ShortcutMode::None,
            &NormalizationConfig {
                epsilon,
                scale_offset: None,
                upcast_mode: UpcastMode::FullLayer,
                subtract_mean: false,
                has_scale: false,
                has_biases: false,
            },
            parameter_tree,
            context,
        )
        .await?;

        let projections_tree = parameter_tree.subtree("hidden_projections");
        let (projection_count, projection_rank) = if shares_hidden_projection {
            (1, gate_count * rank)
        } else {
            (gate_count, rank)
        };
        let mut hidden_projections = Vec::with_capacity(projection_count as usize);
        for index in 0..projection_count {
            let tree = projections_tree.subtree(&index.to_string());
            hidden_projections
                .push(<dyn Linear<B>>::new(model_dim, projection_rank, data_type, false, &tree, context).await?);
        }

        let gates_tree = parameter_tree.subtree("gates");
        let mut gates = Vec::with_capacity(gate_count as usize);
        for index in 0..gate_count {
            let tree = gates_tree.subtree(&index.to_string());
            gates.push(MessageGate {
                scaled_query: tree.read_buffer("scaled_query", &[model_dim], DataType::F32).await?,
                message_projection: <dyn Linear<B>>::new(
                    model_dim,
                    rank,
                    data_type,
                    false,
                    &tree.subtree("message_projection"),
                    context,
                )
                .await?,
                forget_gain: tree.read_buffer("forget_gain_weights", &[2, model_dim, rank], DataType::F32).await?,
            });
        }

        Ok(Self {
            model_dim,
            rank,
            data_type,
            read_data_type,
            epsilon,
            rms_norm,
            hidden_projections: hidden_projections.into_boxed_slice(),
            gates: gates.into_boxed_slice(),
            read: <B::Kernels as Kernels>::AttnResReadKernel::new(context, data_type, read_data_type, 1)
                .map_err(ResidualNewError::Backend)?,
            gate: <B::Kernels as Kernels>::AttnResMessageGateKernel::new(context, read_data_type, data_type)
                .map_err(ResidualNewError::Backend)?,
        })
    }

    /// `inputs` holds either one read per gate or a single read that every gate takes.
    fn encode(
        &self,
        inputs: &[B::ScratchBuffer],
        previous_pass: &B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Vec<B::ScratchBuffer>, ResidualEncodeError<B>> {
        let read_size = row_count as usize * self.model_dim as usize * self.read_data_type.size_in_bytes();
        let slot_size = row_count as usize * self.model_dim as usize * self.data_type.size_in_bytes();
        let previous_source_count = (previous_pass.size() / slot_size) as u32;

        let mut hidden_low_ranks = Vec::with_capacity(self.hidden_projections.len());
        for (projection, input) in self.hidden_projections.iter().zip(inputs) {
            let normalized = self
                .rms_norm
                .encode(input, 0, row_count, None::<&mut B::ScratchBuffer>, command_buffer)
                .map_err(ResidualEncodeError::Backend)?;
            hidden_low_ranks.push(projection.encode(normalized, row_count, command_buffer)?);
        }
        let low_rank_stride = if self.hidden_projections.len() == 1 {
            self.gates.len() as u32 * self.rank
        } else {
            self.rank
        };

        let mut outputs = Vec::with_capacity(self.gates.len());
        for (index, gate) in self.gates.iter().enumerate() {
            let input = &inputs[if inputs.len() == self.gates.len() {
                index
            } else {
                0
            }];
            let (hidden_low_rank, first_column) = if self.hidden_projections.len() == 1 {
                (&hidden_low_ranks[0], index as u32 * self.rank)
            } else {
                (&hidden_low_ranks[index], 0)
            };

            let mut message = command_buffer.allocate_scratch(read_size).map_err(ResidualEncodeError::Backend)?;
            self.read.encode(
                previous_pass,
                &gate.scaled_query,
                &mut message,
                row_count,
                0,
                row_count,
                previous_source_count,
                self.model_dim,
                self.epsilon,
                command_buffer,
            );
            let normalized_message = self
                .rms_norm
                .encode(&message, 0, row_count, None::<&mut B::ScratchBuffer>, command_buffer)
                .map_err(ResidualEncodeError::Backend)?;
            let message_low_rank = gate.message_projection.encode(normalized_message, row_count, command_buffer)?;

            let mut output = command_buffer.allocate_scratch(slot_size).map_err(ResidualEncodeError::Backend)?;
            self.gate.encode(
                input,
                &message,
                hidden_low_rank.subrange(first_column as usize * self.data_type.size_in_bytes()..),
                &message_low_rank,
                &gate.forget_gain,
                &mut output,
                row_count,
                self.model_dim,
                self.rank,
                low_rank_stride,
                command_buffer,
            );
            outputs.push(output);
        }

        Ok(outputs)
    }
}

enum BlockAttnResReads<B: Backend> {
    RunningSum,
    Queries {
        queries: B::GlobalGpuBuffer,
        count: u32,
    },
}

pub struct BlockAttnResConnection<B: Backend> {
    model_dim: u32,
    data_type: DataType,
    epsilon: f32,
    reads: BlockAttnResReads<B>,
    starts_block: bool,
    message_gates: Option<MessageGates<B>>,
    read: <B::Kernels as Kernels>::AttnResReadKernel,
    add: <B::Kernels as Kernels>::TensorAddScaleKernel,
}

impl<B: Backend> BlockAttnResConnection<B> {
    async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &BlockAttnResConfig,
        connection_config: &AnyConnectionConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        let (reads, starts_block, message_gate_config, gate_count, shares_hidden_projection) = match connection_config {
            AnyConnectionConfig::AttnResReadConfig(read_config) => (
                BlockAttnResReads::Queries {
                    queries: parameter_tree.read_buffer("scaled_query", &[model_dim], DataType::F32).await?,
                    count: 1,
                },
                false,
                read_config.message_gate_config.as_ref(),
                1,
                true,
            ),
            AnyConnectionConfig::AttnResQKVReadConfig(read_config) => {
                let query_count = match read_config.read_mode {
                    QKVReadMode::Partial => 0,
                    QKVReadMode::Shared => 1,
                    QKVReadMode::Separate => 3,
                };
                let reads = if query_count == 0 {
                    BlockAttnResReads::RunningSum
                } else {
                    BlockAttnResReads::Queries {
                        queries: parameter_tree
                            .read_buffer("scaled_queries", &[query_count, model_dim], DataType::F32)
                            .await?,
                        count: query_count,
                    }
                };
                // Gating gives the query, key and value inputs one gate each, even when they share a read.
                (
                    reads,
                    read_config.starts_block,
                    read_config.message_gate_config.as_ref(),
                    3,
                    !matches!(read_config.read_mode, QKVReadMode::Separate),
                )
            },
        };

        let read_data_type = match reads {
            BlockAttnResReads::RunningSum => data_type,
            BlockAttnResReads::Queries {
                ..
            } => DataType::F32,
        };
        let message_gates = match message_gate_config {
            Some(message_gate_config) => Some(
                MessageGates::new(
                    model_dim,
                    data_type,
                    read_data_type,
                    config.epsilon,
                    message_gate_config,
                    gate_count,
                    shares_hidden_projection,
                    &parameter_tree.subtree("message_gates"),
                    context,
                )
                .await?,
            ),
            None => None,
        };

        Ok(Self {
            model_dim,
            data_type,
            epsilon: config.epsilon,
            reads,
            starts_block,
            message_gates,
            read: <B::Kernels as Kernels>::AttnResReadKernel::new(context, data_type, data_type, 1)
                .map_err(ResidualNewError::Backend)?,
            add: <B::Kernels as Kernels>::TensorAddScaleKernel::new(context, data_type, true, true)
                .map_err(ResidualNewError::Backend)?,
        })
    }

    fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: ResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        sublayer_body: impl FnOnce(
            SublayerInput<B>,
            &mut <B::CommandBuffer as CommandBuffer>::Encoding,
        ) -> Result<B::ScratchBuffer, E>,
    ) -> Result<ResidualStream<B>, E> {
        let ResidualStream::AttentionBlocks {
            mut blocks,
            mut blocks_len,
            previous_pass,
            start_index,
        } = stream
        else {
            unreachable!();
        };

        let slot_size = row_count as usize * self.model_dim as usize * self.data_type.size_in_bytes();
        let source_count = blocks_len + 1;
        // Gates only blend once a previous pass exists, and layers after a loop have none to blend with.
        let gates = self.message_gates.as_ref().zip(previous_pass.as_ref());

        let mut reads = Vec::new();
        match &self.reads {
            BlockAttnResReads::RunningSum => {
                let mut running_sum =
                    command_buffer.allocate_scratch(slot_size).map_err(ResidualEncodeError::Backend)?;
                command_buffer.encode_copy(
                    (&blocks).subrange(blocks_len * slot_size..source_count * slot_size),
                    &mut running_sum,
                );
                reads.push(running_sum);
            },
            BlockAttnResReads::Queries {
                queries,
                count,
            } => {
                let (read, read_data_type) = match gates {
                    Some((gates, _)) => (&gates.read, gates.read_data_type),
                    None => (&self.read, self.data_type),
                };
                let query_size = self.model_dim as usize * DataType::F32.size_in_bytes();
                for index in 0..*count as usize {
                    let mut output = command_buffer
                        .allocate_scratch(row_count as usize * self.model_dim as usize * read_data_type.size_in_bytes())
                        .map_err(ResidualEncodeError::Backend)?;
                    read.encode(
                        (&blocks).subrange(..source_count * slot_size),
                        queries.subrange(index * query_size..(index + 1) * query_size),
                        &mut output,
                        row_count,
                        0,
                        row_count,
                        source_count as u32,
                        self.model_dim,
                        self.epsilon,
                        command_buffer,
                    );
                    reads.push(output);
                }
            },
        }

        let inputs = match gates {
            Some((gates, previous_pass)) => gates.encode(&reads, previous_pass, row_count, command_buffer)?,
            None => reads,
        };
        let mut inputs = inputs
            .into_iter()
            .map(|input| encode_pre_norm(pre_norm, MaybeOwned::Owned(input), row_count, command_buffer))
            .collect::<Result<Vec<_>, _>>()?;
        let input = match inputs.len() {
            1 => SublayerInput::Single(inputs.pop().unwrap()),
            3 => {
                let value = inputs.pop().unwrap();
                let key = inputs.pop().unwrap();
                let query = inputs.pop().unwrap();
                SublayerInput::Separate {
                    key,
                    value,
                    query,
                }
            },
            count => unreachable!("expected 1 or 3 inputs, got {count}"),
        };

        let update = sublayer_body(input, command_buffer)?;

        if self.starts_block {
            blocks_len += 1;
            command_buffer.encode_copy(
                (&update).subrange(..slot_size),
                (&mut blocks).subrange_mut(blocks_len * slot_size..(blocks_len + 1) * slot_size),
            );
        } else {
            let elements = row_count * self.model_dim;
            self.add.encode(
                None::<&B::ScratchBuffer>,
                Some(&update),
                (&mut blocks).subrange_mut(blocks_len * slot_size..(blocks_len + 1) * slot_size),
                elements,
                elements,
                1.0,
                command_buffer,
            );
        }

        Ok(ResidualStream::AttentionBlocks {
            blocks,
            blocks_len,
            previous_pass,
            start_index,
        })
    }
}

impl<B: Backend> ResidualConnection<B> {
    pub async fn new(
        config: &AnyResidualConfig,
        connection_config: Option<&AnyConnectionConfig>,
        model_dim: u32,
        data_type: DataType,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        Ok(match (config, connection_config) {
            (AnyResidualConfig::AdditiveResidualConfig(_), None) => Self::Additive(
                AdditiveResidualConnection::new(model_dim, context, data_type).map_err(ResidualNewError::Backend)?,
            ),
            (AnyResidualConfig::GatedResidualConfig(config), None) => {
                Self::Gated(GatedResidualConnection::new(model_dim, data_type, config, parameter_tree, context).await?)
            },
            (AnyResidualConfig::BlockAttnResConfig(config), Some(connection_config)) => Self::BlockAttention(
                BlockAttnResConnection::new(model_dim, data_type, config, connection_config, parameter_tree, context)
                    .await?,
            ),
            _ => return Err(ResidualNewError::MismatchedConnectionConfig),
        })
    }

    pub fn encode<E: From<ResidualEncodeError<B>>>(
        &self,
        stream: ResidualStream<B>,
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
                stream.as_single().unwrap(),
                row_count,
                pre_norm,
                command_buffer,
                body,
            )?),
            Self::Gated(connection) => ResidualStream::Single(connection.encode(
                stream.as_single().unwrap(),
                row_count,
                pre_norm,
                command_buffer,
                body,
            )?),
            Self::BlockAttention(connection) => connection.encode(stream, row_count, pre_norm, command_buffer, body)?,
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

pub struct BlockAttnResHead<B: Backend> {
    model_dim: u32,
    data_type: DataType,
    epsilon: f32,
    /// How many sources the stream's buffer has room for.
    source_capacity: u32,
    /// `[model_dim]`, already scaled.
    scaled_output_query: B::GlobalGpuBuffer,
    read: <B::Kernels as Kernels>::AttnResReadKernel,
}

pub struct GatedResidualHead<B: Backend> {
    reader: GatedStreamReader<B>,
    expand: <B::Kernels as Kernels>::GatedResidualExpandKernel,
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
            AnyResidualConfig::GatedResidualConfig(config) => Self::Gated(GatedResidualHead {
                reader: GatedStreamReader::new(
                    model_dim,
                    data_type,
                    config,
                    &parameter_tree.subtree("reader"),
                    context,
                )
                .await?,
                expand: <B::Kernels as Kernels>::GatedResidualExpandKernel::new(context, data_type)
                    .map_err(ResidualNewError::Backend)?,
            }),
            AnyResidualConfig::BlockAttnResConfig(config) => {
                if block_source_capacity > attention_residual::MAX_SOURCES {
                    return Err(ResidualNewError::TooManyBlockAttentionSources {
                        capacity: block_source_capacity,
                    });
                }
                Self::BlockAttention(BlockAttnResHead {
                    model_dim,
                    data_type,
                    epsilon: config.epsilon,
                    source_capacity: block_source_capacity,
                    scaled_output_query: parameter_tree
                        .read_buffer("scaled_output_query", &[model_dim], DataType::F32)
                        .await?,
                    read: <B::Kernels as Kernels>::AttnResReadKernel::new(context, data_type, data_type, 1)
                        .map_err(ResidualNewError::Backend)?,
                })
            },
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
            Self::Gated(head) => {
                let model_dim = head.reader.model_dim;
                let stream_count = head.reader.stream_count;
                let mut stream = command_buffer.allocate_scratch(embeddings.size() * stream_count as usize)?;
                head.expand.encode(
                    &embeddings,
                    &mut stream,
                    model_dim,
                    stream_count,
                    row_count * stream_count * model_dim,
                    command_buffer,
                );
                Ok(ResidualStream::Single(stream))
            },
            Self::BlockAttention(head) => {
                // `[source_capacity, row_count, model_dim]`, starting with the embeddings as the running sum.
                let slot_size = row_count as usize * head.model_dim as usize * head.data_type.size_in_bytes();
                let mut blocks = command_buffer.allocate_scratch(head.source_capacity as usize * slot_size)?;
                command_buffer
                    .encode_copy((&embeddings).subrange(..slot_size), (&mut blocks).subrange_mut(..slot_size));
                Ok(ResidualStream::AttentionBlocks {
                    blocks,
                    blocks_len: 0,
                    previous_pass: None,
                    start_index: None,
                })
            },
        }
    }

    pub fn readout(
        &self,
        stream: &ResidualStream<B>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Option<B::ScratchBuffer>, ResidualEncodeError<B>> {
        match self {
            Self::Additive => Ok(None),
            Self::Gated(head) => {
                let stream = stream.as_single_ref().unwrap();
                let (_, mixed) = head.reader.encode(stream, row_offset, row_count, command_buffer)?;
                Ok(Some(mixed))
            },
            Self::BlockAttention(head) => {
                let ResidualStream::AttentionBlocks {
                    blocks,
                    blocks_len,
                    ..
                } = stream
                else {
                    unreachable!("block attention heads only read block attention streams");
                };
                let row_size = head.model_dim as usize * head.data_type.size_in_bytes();
                // Scratch buffers are exactly the size requested, so this recovers the row count `expand` sized for.
                let stream_row_count = blocks.size() / (head.source_capacity as usize * row_size);
                let source_count = blocks_len + 1;

                let mut output = command_buffer
                    .allocate_scratch(row_count as usize * row_size)
                    .map_err(ResidualEncodeError::Backend)?;
                head.read.encode(
                    blocks.subrange(..source_count * stream_row_count * row_size),
                    &head.scaled_output_query,
                    &mut output,
                    stream_row_count as u32,
                    row_offset,
                    row_count,
                    source_count as u32,
                    head.model_dim,
                    head.epsilon,
                    command_buffer,
                );
                Ok(Some(output))
            },
        }
    }
}
