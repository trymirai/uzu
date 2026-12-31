use super::{
    ResidualConnection, ResidualEncodeError, ResidualHead, ResidualNewError, ResidualStream, SublayerInput,
    encode_post_norm, encode_pre_norm,
};
use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBufferEncoding, Kernels,
        gpu_types::attention_residual::ATTN_RES_MAX_SOURCES,
        kernel::{AttnResMessageGateKernel, AttnResReadKernel, TensorAddScaleKernel},
    },
    config::{
        normalization::{NormalizationConfig, UpcastMode},
        residual::{
            AnyConnectionConfig,
            block_attention::{BlockAttnResConfig, MessageGateConfig, QKVReadMode},
        },
    },
    data_type::DataType,
    encodable_block::{
        linear::Linear,
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterTree,
    utils::maybe_owned::MaybeOwned,
};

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
    read: <B::Kernels as Kernels<B>>::AttnResReadKernel,
    message_read: <B::Kernels as Kernels<B>>::AttnResReadKernel,
    gate: <B::Kernels as Kernels<B>>::AttnResMessageGateKernel,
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
        query_count: u32,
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
            read: <B::Kernels as Kernels<B>>::AttnResReadKernel::new(context, data_type, read_data_type, query_count)
                .map_err(ResidualNewError::Backend)?,
            message_read: <B::Kernels as Kernels<B>>::AttnResReadKernel::new(context, data_type, read_data_type, 1)
                .map_err(ResidualNewError::Backend)?,
            gate: <B::Kernels as Kernels<B>>::AttnResMessageGateKernel::new(context, read_data_type, data_type)
                .map_err(ResidualNewError::Backend)?,
        })
    }

    fn encode(
        &self,
        inputs: &B::ScratchBuffer,
        input_count: u32,
        previous_pass: &B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, ResidualEncodeError<B>> {
        let read_size = row_count as usize * self.model_dim as usize * self.read_data_type.size_in_bytes();
        let slot_size = row_count as usize * self.model_dim as usize * self.data_type.size_in_bytes();
        let previous_source_count = (previous_pass.size() / slot_size) as u32;

        let mut hidden_low_ranks = Vec::with_capacity(self.hidden_projections.len());
        for (index, projection) in self.hidden_projections.iter().enumerate() {
            let normalized = self
                .rms_norm
                .encode(inputs, index as u32 * row_count, row_count, None, None, command_buffer)
                .map_err(ResidualEncodeError::Backend)?;
            hidden_low_ranks.push(projection.encode(normalized, row_count, command_buffer)?);
        }
        let low_rank_stride = if self.hidden_projections.len() == 1 {
            self.gates.len() as u32 * self.rank
        } else {
            self.rank
        };

        let mut outputs =
            command_buffer.allocate_scratch(self.gates.len() * slot_size).map_err(ResidualEncodeError::Backend)?;
        for (index, gate) in self.gates.iter().enumerate() {
            let input_index = if input_count as usize == self.gates.len() {
                index
            } else {
                0
            };
            let input = inputs.subrange(input_index * read_size..(input_index + 1) * read_size);
            let (hidden_low_rank, first_column) = if self.hidden_projections.len() == 1 {
                (&hidden_low_ranks[0], index as u32 * self.rank)
            } else {
                (&hidden_low_ranks[index], 0)
            };

            let mut message = command_buffer.allocate_scratch(read_size).map_err(ResidualEncodeError::Backend)?;
            self.message_read.encode(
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
                .encode(&message, 0, row_count, None, None, command_buffer)
                .map_err(ResidualEncodeError::Backend)?;
            let message_low_rank = gate.message_projection.encode(normalized_message, row_count, command_buffer)?;

            self.gate.encode(
                input,
                &message,
                hidden_low_rank.subrange(first_column as usize * self.data_type.size_in_bytes()..),
                &message_low_rank,
                &gate.forget_gain,
                (&mut outputs).subrange_mut(index * slot_size..(index + 1) * slot_size),
                row_count,
                self.model_dim,
                self.rank,
                low_rank_stride,
                command_buffer,
            );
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

struct BlockAttnResStream<B: Backend> {
    blocks: B::ScratchBuffer,
    blocks_len: usize,
    previous_pass: Option<B::ScratchBuffer>,
    start_index: Option<usize>,
}

impl<B: Backend> ResidualStream<B> for BlockAttnResStream<B> {}

pub struct BlockAttnResConnection<B: Backend> {
    model_dim: u32,
    data_type: DataType,
    epsilon: f32,
    reads: BlockAttnResReads<B>,
    starts_block: bool,
    message_gates: Option<MessageGates<B>>,
    read: <B::Kernels as Kernels<B>>::AttnResReadKernel,
    add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel,
}

impl<B: Backend> BlockAttnResConnection<B> {
    pub(super) async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &BlockAttnResConfig,
        connection_config: &AnyConnectionConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        if data_type != DataType::BF16 {
            return Err(ResidualNewError::UnsupportedDataType {
                residual: "Block attention",
                data_type,
            });
        }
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
            AnyConnectionConfig::HyperConnectionConfig(_) => return Err(ResidualNewError::MismatchedConnectionConfig),
        };

        let (read_data_type, query_count) = match &reads {
            BlockAttnResReads::RunningSum => (data_type, 1),
            BlockAttnResReads::Queries {
                count,
                ..
            } => (DataType::F32, *count),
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
                    query_count,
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
            read: <B::Kernels as Kernels<B>>::AttnResReadKernel::new(context, data_type, data_type, query_count)
                .map_err(ResidualNewError::Backend)?,
            add: <B::Kernels as Kernels<B>>::TensorAddScaleKernel::new(context, data_type, true, true)
                .map_err(ResidualNewError::Backend)?,
        })
    }
}

impl<B: Backend> ResidualConnection<B> for BlockAttnResConnection<B> {
    fn read(
        &self,
        stream: &mut dyn ResidualStream<B>,
        row_count: u32,
        pre_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<SublayerInput<B>, ResidualEncodeError<B>> {
        let BlockAttnResStream {
            blocks,
            blocks_len,
            previous_pass,
            ..
        } = stream.downcast_ref::<BlockAttnResStream<B>>();

        let slot_size = row_count as usize * self.model_dim as usize * self.data_type.size_in_bytes();
        let source_count = blocks_len + 1;
        // Gates only blend once a previous pass exists, and layers after a loop have none to blend with.
        let gates = self.message_gates.as_ref().zip(previous_pass.as_ref());

        let (reads, read_count) = match &self.reads {
            BlockAttnResReads::RunningSum => {
                let mut running_sum =
                    command_buffer.allocate_scratch(slot_size).map_err(ResidualEncodeError::Backend)?;
                command_buffer
                    .encode_copy(blocks.subrange(blocks_len * slot_size..source_count * slot_size), &mut running_sum);
                (running_sum, 1)
            },
            BlockAttnResReads::Queries {
                queries,
                count,
            } => {
                let (read, read_data_type) = match gates {
                    Some((gates, _)) => (&gates.read, gates.read_data_type),
                    None => (&self.read, self.data_type),
                };
                let mut output = command_buffer
                    .allocate_scratch(
                        *count as usize * row_count as usize * self.model_dim as usize * read_data_type.size_in_bytes(),
                    )
                    .map_err(ResidualEncodeError::Backend)?;
                read.encode(
                    blocks.subrange(..source_count * slot_size),
                    queries,
                    &mut output,
                    row_count,
                    0,
                    row_count,
                    source_count as u32,
                    self.model_dim,
                    self.epsilon,
                    command_buffer,
                );
                (output, *count)
            },
        };

        let (inputs, input_count) = match gates {
            Some((gates, previous_pass)) => {
                (gates.encode(&reads, read_count, previous_pass, row_count, command_buffer)?, gates.gates.len() as u32)
            },
            None => (reads, read_count),
        };
        let inputs = encode_pre_norm(pre_norm, MaybeOwned::Owned(inputs), input_count * row_count, command_buffer)?;
        Ok(match input_count {
            1 => SublayerInput::Single(inputs),
            3 => SublayerInput::StackedQkv(inputs),
            count => unreachable!("expected 1 or 3 inputs, got {count}"),
        })
    }

    fn write(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        update: B::ScratchBuffer,
        row_count: u32,
        post_norm: Option<&Normalization<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, ResidualEncodeError<B>> {
        let mut stream = stream.downcast::<BlockAttnResStream<B>>();
        let update = encode_post_norm(post_norm, update, row_count, command_buffer)?;
        let slot_size = row_count as usize * self.model_dim as usize * self.data_type.size_in_bytes();

        if self.starts_block {
            stream.blocks_len += 1;
            let dst = stream.blocks_len * slot_size..(stream.blocks_len + 1) * slot_size;
            command_buffer.encode_copy((&update).subrange(..slot_size), (&mut stream.blocks).subrange_mut(dst));
        } else {
            let elements = row_count * self.model_dim;
            let dst = stream.blocks_len * slot_size..(stream.blocks_len + 1) * slot_size;
            self.add.encode(
                None::<&B::ScratchBuffer>,
                Some(&update),
                (&mut stream.blocks).subrange_mut(dst),
                elements,
                elements,
                1.0,
                command_buffer,
            );
        }

        Ok(stream)
    }
}

pub struct BlockAttnResHead<B: Backend> {
    model_dim: u32,
    data_type: DataType,
    epsilon: f32,
    /// How many sources the stream's buffer has room for.
    source_capacity: u32,
    /// `[model_dim]`, already scaled.
    scaled_output_query: B::GlobalGpuBuffer,
    read: <B::Kernels as Kernels<B>>::AttnResReadKernel,
}

impl<B: Backend> BlockAttnResHead<B> {
    pub(super) async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &BlockAttnResConfig,
        block_source_capacity: u32,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, ResidualNewError<B>> {
        if data_type != DataType::BF16 {
            return Err(ResidualNewError::UnsupportedDataType {
                residual: "Block attention",
                data_type,
            });
        }
        if block_source_capacity > ATTN_RES_MAX_SOURCES {
            return Err(ResidualNewError::TooManyBlockAttentionSources {
                capacity: block_source_capacity,
            });
        }
        Ok(Self {
            model_dim,
            data_type,
            epsilon: config.epsilon,
            source_capacity: block_source_capacity,
            scaled_output_query: parameter_tree.read_buffer("scaled_output_query", &[model_dim], DataType::F32).await?,
            read: <B::Kernels as Kernels<B>>::AttnResReadKernel::new(context, data_type, data_type, 1)
                .map_err(ResidualNewError::Backend)?,
        })
    }
}

impl<B: Backend> ResidualHead<B> for BlockAttnResHead<B> {
    fn expand(
        &self,
        embeddings: B::ScratchBuffer,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<Box<dyn ResidualStream<B>>, B::Error> {
        // `[source_capacity, row_count, model_dim]`, starting with the embeddings as the running sum.
        let slot_size = row_count as usize * self.model_dim as usize * self.data_type.size_in_bytes();
        let mut blocks = command_buffer.allocate_scratch(self.source_capacity as usize * slot_size)?;
        command_buffer.encode_copy((&embeddings).subrange(..slot_size), (&mut blocks).subrange_mut(..slot_size));
        Ok(Box::new(BlockAttnResStream {
            blocks,
            blocks_len: 0,
            previous_pass: None,
            start_index: None,
        }))
    }

    fn start_loop(
        &self,
        stream: &mut dyn ResidualStream<B>,
    ) {
        let BlockAttnResStream {
            blocks_len,
            start_index,
            ..
        } = stream.downcast_mut::<BlockAttnResStream<B>>();
        assert!(start_index.is_none());
        *start_index = Some(*blocks_len + 1);
    }

    fn restart_loop(
        &self,
        stream: &mut dyn ResidualStream<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        let BlockAttnResStream {
            blocks,
            blocks_len,
            previous_pass,
            start_index,
        } = stream.downcast_mut::<BlockAttnResStream<B>>();
        let start_index = start_index.unwrap();
        let slot_size = blocks.size() / self.source_capacity as usize;
        let pass_range = start_index * slot_size..(*blocks_len + 1) * slot_size;

        let mut pass = command_buffer.allocate_scratch(pass_range.len())?;
        command_buffer.encode_copy((&*blocks).subrange(pass_range), &mut pass);
        *previous_pass = Some(pass);
        *blocks_len = start_index - 1;
        Ok(())
    }

    fn capture_hidden_feature(
        &self,
        stream: &mut dyn ResidualStream<B>,
        _row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let BlockAttnResStream {
            blocks,
            blocks_len,
            ..
        } = stream.downcast_ref::<BlockAttnResStream<B>>();
        let slot_size = blocks.size() / self.source_capacity as usize;
        let mut partial = command_buffer.allocate_scratch(slot_size)?;
        command_buffer.encode_copy(blocks.subrange(blocks_len * slot_size..(blocks_len + 1) * slot_size), &mut partial);
        Ok(partial)
    }

    fn readout(
        &self,
        stream: Box<dyn ResidualStream<B>>,
        row_offset: u32,
        row_count: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<(B::ScratchBuffer, u32), ResidualEncodeError<B>> {
        let BlockAttnResStream {
            blocks,
            blocks_len,
            ..
        } = *stream.downcast::<BlockAttnResStream<B>>();
        let row_size = self.model_dim as usize * self.data_type.size_in_bytes();
        // Scratch buffers are exactly the size requested, so this recovers the row count `expand` sized for.
        let stream_row_count = blocks.size() / (self.source_capacity as usize * row_size);
        let source_count = blocks_len + 1;

        let mut output =
            command_buffer.allocate_scratch(row_count as usize * row_size).map_err(ResidualEncodeError::Backend)?;
        self.read.encode(
            blocks.subrange(..source_count * stream_row_count * row_size),
            &self.scaled_output_query,
            &mut output,
            stream_row_count as u32,
            row_offset,
            row_count,
            source_count as u32,
            self.model_dim,
            self.epsilon,
            command_buffer,
        );
        Ok((output, 0))
    }
}
