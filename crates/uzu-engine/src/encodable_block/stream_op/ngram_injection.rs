use std::{any::Any, mem};

use crate::{
    backends::common::{
        Backend, Buffer, BufferRef, CommandBufferEncoding, Context, CpuBuffer, Kernels,
        gpu_types::{
            embedding::EmbeddingTableKind, quantization::QuantizationMode, quantization_method::QuantizationMethod,
        },
        kernel::{
            GatedResidualWriteKernel, InputEmbeddingLookupKernel, NGramConvInjectKernel, NGramConvInjectTrieKernel,
            NGramGateKernel,
            matmul::{QuantParams, QuantParamsLayout},
        },
    },
    config::{
        normalization::NormalizationConfig,
        residual::gated::GatedResidualConfig,
        stream_op::ngram_injection::{NGramHashConfig, NGramInjectionConfig},
        weight_matrix::{
            AnyWeightMatrixSpec, Layout,
            hybrid_spec::{AnyIncoherenceProcessorSpec, HadamardSpec, HybridSpec, IncoherenceProcessingMode},
            int_spec::IntSpec,
            interleaved_rows_spec::InterleavedRowsSpec,
            mlx_spec::MLXSpec,
        },
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        embedding_table_disk::{EmbeddingTableDisk, PendingLookup},
        linear::Linear,
        residual::{GatedResidualStream, ResidualStream},
        signs::load_legacy_signs,
        stream_op::{StreamOp, StreamOpEncodeError, StreamOpNewError, StreamOpState},
    },
    model_state::{StateError, StateTransfer},
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

// TODO(arch): this is essentially ctrl+c ctrl+v `ShortConvStateSuffixStatus`.
// We should probably merge both.
enum NGramSuffixStatus<B: Backend> {
    Flat {
        suffix_length: u32,
    },
    Trie {
        conv_states: B::ScratchBuffer,
    },
}

pub struct NGramInjectionState<B: Backend> {
    /// Up to the last `ngram_size - 1` accepted token ids, most recent last.
    history: Vec<u32>,
    history_length: usize,
    /// Token ids of the batch whose rows were filled and not yet accepted.
    pending_tokens: Vec<u32>,
    /// Rows that arrived before `encode`, until encoded.
    pending_rows: Option<Vec<u8>>,
    /// Buffers `encode` left for `fill_rows`, each with its bytes per row.
    row_buffers: Vec<(B::ConstantBuffer, usize)>,
    conv_state: B::GlobalGpuBuffer,
    pending_conv_state: B::GlobalGpuBuffer,
    suffix_status: Option<NGramSuffixStatus<B>>,
    is_empty: bool,
}

impl<B: Backend> StreamOpState<B> for NGramInjectionState<B> {
    fn transfer(
        &mut self,
        transfer: &mut StateTransfer<B>,
    ) -> Result<(), StateError<B>> {
        transfer.metadata(&mut self.history)?;
        if self.history.len() > self.history_length {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid n-gram history length").into());
        }
        transfer.recurrent(&mut self.is_empty, [&mut self.conv_state])
    }

    fn encode_accept(
        &mut self,
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), B::Error> {
        let pending_tokens = mem::take(&mut self.pending_tokens);
        self.pending_rows = None;
        self.row_buffers.clear();
        if !pending_tokens.is_empty() {
            self.history.extend(accepted_indices.iter().map(|&index| pending_tokens[index as usize]));
            let excess = self.history.len().saturating_sub(self.history_length);
            self.history.drain(..excess);
        }

        let Some(suffix_status) = self.suffix_status.take() else {
            return Ok(());
        };
        let accepted_index = *accepted_indices.last().expect("n-gram injection state attempted to accept zero indices");

        match suffix_status {
            NGramSuffixStatus::Flat {
                suffix_length,
            } => {
                assert!(accepted_index == suffix_length - 1, "attempted a partial flat n-gram injection accept");
                mem::swap(&mut self.conv_state, &mut self.pending_conv_state);
            },
            NGramSuffixStatus::Trie {
                conv_states,
            } => {
                let slot_size = self.conv_state.size();
                let slot_offset = accepted_index as usize * slot_size;
                command_buffer
                    .encode_copy(conv_states.subrange(slot_offset..slot_offset + slot_size), &mut self.conv_state);
            },
        }
        self.is_empty = false;
        Ok(())
    }
}

struct QuantizedRecords<B: Backend> {
    /// This is reused from the in-memory embedding table, and here is just to
    /// dequantize, not really to look up anything per-se.
    lookup_kernel: <B::Kernels as Kernels<B>>::InputEmbeddingLookupKernel,
    /// Present if the table has an output Hadamard.
    output_signs: Option<B::GlobalGpuBuffer>,
    method: QuantizationMethod,
    code_bytes: usize,
    scale_bytes: usize,
    correction_bytes: usize,
}

pub struct NGramInjection<B: Backend> {
    ngram_embedding: EmbeddingTableDisk,
    /// `None` if the records hold the rows' values.
    quantized_records: Option<QuantizedRecords<B>>,
    /// `embedding_dim -> stream_count * model_dim`
    key_projection: Box<dyn Linear<B>>,
    /// `embedding_dim -> model_dim`
    value_projection: Box<dyn Linear<B>>,
    /// `[stream_count, model_dim]`, `f32`
    key_scales: B::GlobalGpuBuffer,
    /// `[stream_count, model_dim]`, `f32`
    query_scales: B::GlobalGpuBuffer,
    /// `[stream_count, model_dim]`, `f32`
    conv_scales: B::GlobalGpuBuffer,
    /// `[stream_count * model_dim, conv_kernel_size]`, `f32`
    conv_weights: B::GlobalGpuBuffer,
    hash_config: NGramHashConfig,
    gate_kernel: <B::Kernels as Kernels<B>>::NGramGateKernel,
    conv_kernel: <B::Kernels as Kernels<B>>::NGramConvInjectKernel,
    conv_trie_kernel: <B::Kernels as Kernels<B>>::NGramConvInjectTrieKernel,
    flush_write: <B::Kernels as Kernels<B>>::GatedResidualWriteKernel,
    model_dim: u32,
    stream_count: u32,
    embedding_dim: u32,
    conv_kernel_size: u32,
    norm_epsilon: f32,
    norm_scale_offset: f32,
    data_type: DataType,
}

impl<B: Backend> NGramInjection<B> {
    pub async fn new(
        model_dim: u32,
        data_type: DataType,
        config: &NGramInjectionConfig,
        residual_config: &GatedResidualConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, StreamOpNewError<B>> {
        let hash_config = &config.hash_config;
        let stream_count = residual_config.stream_count;
        let num_heads = (hash_config.ngram_size - 1) * hash_config.heads_per_ngram;
        let unsupported = |reason: String| Err(StreamOpNewError::UnsupportedConfiguration(reason));

        if hash_config.ngram_size < 2 || hash_config.multipliers.len() != hash_config.ngram_size as usize {
            return unsupported(format!(
                "ngram_size {} with {} multipliers",
                hash_config.ngram_size,
                hash_config.multipliers.len()
            ));
        }
        if hash_config.head_vocab_sizes.len() != num_heads as usize {
            return unsupported(format!(
                "expected {num_heads} head vocabulary sizes, got {}",
                hash_config.head_vocab_sizes.len()
            ));
        }
        if !config.embedding_dim.is_multiple_of(num_heads) {
            return unsupported(format!(
                "embedding_dim {} is not divisible by {num_heads} heads",
                config.embedding_dim
            ));
        }
        if config.conv_kernel_size < 2 || config.conv_config.has_biases {
            return unsupported(format!(
                "conv with kernel size {} and has_biases = {}",
                config.conv_kernel_size, config.conv_config.has_biases
            ));
        }
        let NormalizationConfig {
            epsilon,
            scale_offset,
            subtract_mean: false,
            has_scale: true,
            has_biases: false,
            ..
        } = config.norm_config
        else {
            return unsupported(format!("normalization {:?}", config.norm_config));
        };

        let num_rows = hash_config.head_vocab_sizes.iter().sum::<u32>();

        let row_dim = config.embedding_dim / num_heads;
        let ngram_tree = parameter_tree.subtree("ngram_embedding");
        let hybrid_quantized_tree = ngram_tree.subtree("quantized");
        let (
            records_tree,
            InterleavedRowsSpec {
                quantization_spec,
                float_dtype,
                ..
            },
            hadamard_size,
        ) = match ngram_tree.metadata::<AnyWeightMatrixSpec>("spec")? {
            AnyWeightMatrixSpec::InterleavedRowsSpec(spec) => (&ngram_tree, spec, 0),
            AnyWeightMatrixSpec::HybridSpec(HybridSpec {
                quantization_spec,
                adapter_spec: None,
                incoherence_spec,
                ..
            }) => {
                let hadamard_size = match incoherence_spec {
                    None => 0,
                    Some(AnyIncoherenceProcessorSpec::HadamardSpec(HadamardSpec {
                        block_size,
                        processing_mode: IncoherenceProcessingMode::Output,
                        ..
                    })) => block_size,
                    incoherence_spec => return unsupported(format!("n-gram table with {incoherence_spec:?}")),
                };
                match *quantization_spec {
                    AnyWeightMatrixSpec::InterleavedRowsSpec(
                        spec @ InterleavedRowsSpec {
                            quantization_spec: Some(_),
                            ..
                        },
                    ) => (&hybrid_quantized_tree, spec, hadamard_size),
                    spec => return unsupported(format!("hybrid n-gram table with {spec:?}")),
                }
            },
            spec => return unsupported(format!("n-gram table with {spec:?}")),
        };

        // The lookup kernel reads scales and biases as the model's type, and dense rows are copied as is.
        if DataType::from(float_dtype) != data_type {
            return unsupported(format!("n-gram table with {float_dtype:?} floats in a {data_type:?} model"));
        }

        let quantized_records = match quantization_spec.map(|spec| *spec) {
            None => None,
            Some(spec) => {
                let (bits, group_size, method) = match spec {
                    AnyWeightMatrixSpec::IntSpec(IntSpec {
                        bits,
                        group_size,
                        is_symmetric,
                        layout: Layout::InputOutput,
                        ..
                    }) => (
                        bits,
                        group_size,
                        if is_symmetric {
                            QuantizationMethod::ScaleSymmetric
                        } else {
                            QuantizationMethod::ScaleZeroPoint
                        },
                    ),
                    AnyWeightMatrixSpec::MLXSpec(MLXSpec {
                        bits,
                        group_size,
                        layout: Layout::InputOutput,
                        ..
                    }) => (bits, group_size, QuantizationMethod::ScaleBias),
                    spec => return unsupported(format!("n-gram records quantized with {spec:?}")),
                };
                let Some(mode) = QuantizationMode::from_unsigned_bits(bits) else {
                    return unsupported(format!("{bits}-bit n-gram records"));
                };
                let params = QuantParams::new(QuantParamsLayout::OutputGroup, 1, row_dim.div_ceil(group_size));
                let scale_bytes = size_for_shape(&params.scale_shape(), data_type);
                Some(QuantizedRecords {
                    lookup_kernel: <B::Kernels as Kernels<B>>::InputEmbeddingLookupKernel::new(
                        context,
                        data_type,
                        EmbeddingTableKind::Quantized,
                        Some(group_size),
                        Some(mode),
                        Some(method),
                        hadamard_size,
                        false,
                        true,
                    )
                    .map_err(StreamOpNewError::Backend)?,
                    output_signs: if hadamard_size != 0 {
                        Some(load_legacy_signs(&ngram_tree, "incoherence_signs.output_signs", row_dim, context).await?)
                    } else {
                        None
                    },
                    method,
                    code_bytes: size_for_shape(&[1, row_dim / mode.packing_divisor()], mode.storage_type()),
                    scale_bytes,
                    correction_bytes: match method {
                        QuantizationMethod::ScaleSymmetric => 0,
                        QuantizationMethod::ScaleBias => scale_bytes,
                        QuantizationMethod::ScaleZeroPoint => {
                            size_for_shape(&params.zero_point_shape(mode), mode.storage_type())
                        },
                    },
                })
            },
        };
        let record_bytes = match &quantized_records {
            None => size_for_shape(&[1, row_dim], data_type),
            Some(records) => records.code_bytes + records.scale_bytes + records.correction_bytes,
        };
        let ngram_embedding = EmbeddingTableDisk::load(num_rows, record_bytes, records_tree)?;
        let key_projection = <dyn Linear<B>>::new(
            config.embedding_dim,
            stream_count * model_dim,
            data_type,
            false,
            &parameter_tree.subtree("key_projection"),
            context,
        )
        .await?;
        let value_projection = <dyn Linear<B>>::new(
            config.embedding_dim,
            model_dim,
            data_type,
            false,
            &parameter_tree.subtree("value_projection"),
            context,
        )
        .await?;

        let read_stream_scales = async |name: &str| {
            parameter_tree.subtree(name).read_buffer("scales", &[stream_count, model_dim], DataType::F32).await
        };
        let key_scales = read_stream_scales("key_norm").await?;
        let query_scales = read_stream_scales("query_norm").await?;
        let conv_scales = read_stream_scales("conv_norm").await?;
        let conv_weights = parameter_tree
            .subtree("conv")
            .read_buffer("weights", &[stream_count * model_dim, config.conv_kernel_size], DataType::F32)
            .await?;

        let gate_kernel =
            <B::Kernels as Kernels<B>>::NGramGateKernel::new(context, data_type).map_err(StreamOpNewError::Backend)?;
        let conv_kernel = <B::Kernels as Kernels<B>>::NGramConvInjectKernel::new(context, data_type)
            .map_err(StreamOpNewError::Backend)?;
        let conv_trie_kernel = <B::Kernels as Kernels<B>>::NGramConvInjectTrieKernel::new(context, data_type)
            .map_err(StreamOpNewError::Backend)?;
        let flush_write = <B::Kernels as Kernels<B>>::GatedResidualWriteKernel::new(context, model_dim, stream_count)
            .map_err(StreamOpNewError::Backend)?;

        Ok(Self {
            ngram_embedding,
            quantized_records,
            key_projection,
            value_projection,
            key_scales,
            query_scales,
            conv_scales,
            conv_weights,
            hash_config: hash_config.clone(),
            gate_kernel,
            conv_kernel,
            conv_trie_kernel,
            flush_write,
            model_dim,
            stream_count,
            embedding_dim: config.embedding_dim,
            conv_kernel_size: config.conv_kernel_size,
            norm_epsilon: epsilon,
            norm_scale_offset: scale_offset.unwrap_or(0.0),
            data_type,
        })
    }

    fn num_heads(&self) -> u32 {
        num_heads(&self.hash_config)
    }

    fn channels(&self) -> u32 {
        self.stream_count * self.model_dim
    }

    pub fn start_read(
        &self,
        state: &NGramInjectionState<B>,
        token_ids: &[u32],
        parents: Option<&[i32]>,
        ahead: Option<PendingLookup>,
    ) -> PendingLookup {
        let mut ngram_ids = vec![0u32; token_ids.len() * self.num_heads() as usize];
        hash(&self.hash_config, &state.history, token_ids, parents, &mut ngram_ids);
        self.ngram_embedding.start_lookup(&ngram_ids, ahead)
    }

    /// Takes the batch's tokens and their rows, before or after [`Self::encode`] but before its command buffer
    /// encoding ends. A trie's rows may stop short of its padding nodes.
    // TODO(arch): use typestate?
    pub fn fill_rows(
        &self,
        state: &mut NGramInjectionState<B>,
        token_ids: &[u32],
        rows: Vec<u8>,
    ) {
        assert!(state.pending_tokens.is_empty(), "n-gram rows filled with unaccepted tokens");
        state.pending_tokens = token_ids.to_vec();
        if state.row_buffers.is_empty() {
            state.pending_rows = Some(rows);
        } else {
            Self::copy_rows(state, rows);
        }
    }

    fn copy_rows(
        state: &mut NGramInjectionState<B>,
        rows: Vec<u8>,
    ) {
        let mut buffers = mem::take(&mut state.row_buffers);
        let row_bytes = buffers.iter().map(|(_, bytes)| bytes).sum::<usize>();
        assert_eq!(rows.len() % row_bytes, 0, "wrong rows size");
        let looked_up = rows.len() / row_bytes;
        let mut slots =
            buffers.iter_mut().map(|(buffer, bytes)| (buffer.as_slice_mut::<u8>(), *bytes)).collect::<Vec<_>>();
        assert!(
            slots.iter().all(|(slot, bytes)| looked_up * bytes <= slot.len()),
            "n-gram rows were looked up for more nodes than the trie has"
        );
        for (index, record) in rows.chunks_exact(row_bytes).enumerate() {
            let mut rest = record;
            for (slot, bytes) in &mut slots {
                let (field, tail) = rest.split_at(*bytes);
                slot[index * *bytes..][..*bytes].copy_from_slice(field);
                rest = tail;
            }
        }
        for (slot, bytes) in slots {
            // Zero rows decode to zero embeddings, padding the trie.
            slot[looked_up * bytes..].fill(0);
        }
    }
}

impl<B: Backend> StreamOp<B> for NGramInjection<B> {
    fn create_empty_state(
        &self,
        context: &B::Context,
    ) -> Result<Option<Box<dyn StreamOpState<B>>>, B::Error> {
        let conv_state_size = size_for_shape(&[self.conv_kernel_size - 1, self.channels()], self.data_type);
        Ok(Some(Box::new(NGramInjectionState {
            history: Vec::new(),
            history_length: self.hash_config.ngram_size as usize - 1,
            pending_tokens: Vec::new(),
            pending_rows: None,
            row_buffers: Vec::new(),
            conv_state: context.create_buffer_gpu(conv_state_size)?,
            pending_conv_state: context.create_buffer_gpu(conv_state_size)?,
            suffix_status: None,
            is_empty: true,
        })))
    }

    // TODO(arch): use typestate with `Self::fill_rows`?
    fn encode(
        &self,
        stream: &mut dyn ResidualStream<B>,
        batch_dim: &BatchTopology<B>,
        _per_layer_inputs: Option<&B::ScratchBuffer>,
        state: Option<&mut dyn StreamOpState<B>>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), StreamOpEncodeError<B>> {
        let Some(state) = state.and_then(|state| (state as &mut dyn Any).downcast_mut::<NGramInjectionState<B>>())
        else {
            // technically, lalamo supports stateless ngram embeddings
            // by essentially throwing out its work each time
            return Err(StreamOpEncodeError::MissingState);
        };
        let stream = stream.downcast_mut::<GatedResidualStream<B>>();
        stream.flush(&self.flush_write, batch_dim.size(), command_buffer);
        let stream = &mut stream.stream;

        let command_buffer = &mut *command_buffer.debug_group("n-gram injection");

        assert!(state.suffix_status.is_none(), "n-gram injection called with state with unaccepted tokens");

        let num_tokens = batch_dim.size();
        if state.is_empty {
            command_buffer.encode_fill(&mut state.conv_state, 0);
        }

        let mut embeddings = command_buffer
            .allocate_scratch_for_shape(&[num_tokens, self.embedding_dim], self.data_type)
            .map_err(StreamOpEncodeError::Backend)?;
        // The rows come later, through `fill_rows`, which splits each record into these buffers in order.
        let mut row_buffers = Vec::new();
        if let Some(quantized) = &self.quantized_records {
            let (heads, rows) = (self.num_heads(), num_tokens as usize * self.num_heads() as usize);
            let ids = (0..num_tokens * heads).collect::<Vec<_>>();
            let backend = StreamOpEncodeError::Backend;
            let ids = command_buffer.allocate_constant_from_slice(&ids).map_err(backend)?;
            let codes = command_buffer.allocate_constant(rows * quantized.code_bytes).map_err(backend)?;
            let scales = command_buffer.allocate_constant(rows * quantized.scale_bytes).map_err(backend)?;
            let corrections = (quantized.correction_bytes > 0)
                .then(|| command_buffer.allocate_constant(rows * quantized.correction_bytes))
                .transpose()
                .map_err(backend)?;
            let corrections = corrections.filter(|_| quantized.method != QuantizationMethod::ScaleSymmetric);
            let zero_points = corrections.as_ref().filter(|_| quantized.method == QuantizationMethod::ScaleZeroPoint);
            let biases = corrections.as_ref().filter(|_| quantized.method == QuantizationMethod::ScaleBias);
            quantized.lookup_kernel.encode(
                &ids,
                None::<&B::GlobalGpuBuffer>,
                &codes,
                Some(&scales),
                zero_points,
                biases,
                quantized.output_signs.as_ref(),
                None::<&B::GlobalGpuBuffer>,
                None::<&B::GlobalGpuBuffer>,
                None::<&B::GlobalGpuBuffer>,
                &mut embeddings,
                num_tokens * heads,
                num_tokens * heads,
                0,
                0,
                self.embedding_dim / heads,
                1.0,
                command_buffer,
            );
            row_buffers.extend([(codes, quantized.code_bytes), (scales, quantized.scale_bytes)]);
            row_buffers.extend(corrections.map(|corrections| (corrections, quantized.correction_bytes)));
        } else {
            let row_size = size_for_shape(&[1, self.embedding_dim], self.data_type);
            let rows = command_buffer
                .allocate_constant(num_tokens as usize * row_size)
                .map_err(StreamOpEncodeError::Backend)?;
            command_buffer.encode_copy(&rows, &mut embeddings);
            row_buffers.push((rows, row_size));
        }
        state.row_buffers = row_buffers;
        if let Some(rows) = state.pending_rows.take() {
            Self::copy_rows(state, rows);
        }

        // TODO: this copy could be avoided if `Linear::encode` borrowed its
        // input (or if the key and value projections were fused into one linear
        // whose output is split afterwards).
        let mut key_input = command_buffer.allocate_scratch(embeddings.size()).map_err(StreamOpEncodeError::Backend)?;
        command_buffer.encode_copy(&embeddings, &mut key_input);
        let keys = self.key_projection.encode(key_input, num_tokens, command_buffer)?;
        let values = self.value_projection.encode(embeddings, num_tokens, command_buffer)?;

        let stream_shape = [num_tokens, self.stream_count, self.model_dim];
        let mut gated = command_buffer
            .allocate_scratch_for_shape(&stream_shape, self.data_type)
            .map_err(StreamOpEncodeError::Backend)?;
        let mut conv_input = command_buffer
            .allocate_scratch_for_shape(&stream_shape, self.data_type)
            .map_err(StreamOpEncodeError::Backend)?;
        self.gate_kernel.encode(
            &keys,
            &*stream,
            &values,
            &self.key_scales,
            &self.query_scales,
            &self.conv_scales,
            &mut gated,
            &mut conv_input,
            num_tokens,
            self.stream_count,
            self.model_dim,
            self.norm_epsilon,
            self.norm_scale_offset,
            command_buffer,
        );

        state.suffix_status = Some(if batch_dim.full_accept() {
            self.conv_kernel.encode(
                &conv_input,
                &state.conv_state,
                &self.conv_weights,
                &gated,
                &mut *stream,
                &mut state.pending_conv_state,
                num_tokens,
                self.channels(),
                self.conv_kernel_size,
                command_buffer,
            );
            NGramSuffixStatus::Flat {
                suffix_length: num_tokens,
            }
        } else {
            let nodes = batch_dim.nodes().expect("trie n-gram injection requires trie nodes");
            let mut conv_states = command_buffer
                .allocate_scratch_for_shape(&[num_tokens, self.conv_kernel_size - 1, self.channels()], self.data_type)
                .map_err(StreamOpEncodeError::Backend)?;
            self.conv_trie_kernel.encode(
                &conv_input,
                &state.conv_state,
                nodes,
                &self.conv_weights,
                &gated,
                &mut *stream,
                &mut conv_states,
                num_tokens,
                self.channels(),
                self.conv_kernel_size,
                command_buffer,
            );
            NGramSuffixStatus::Trie {
                conv_states,
            }
        });
        Ok(())
    }
}

fn num_heads(config: &NGramHashConfig) -> u32 {
    (config.ngram_size - 1) * config.heads_per_ngram
}

fn hash(
    config: &NGramHashConfig,
    history: &[u32],
    tokens: &[u32],
    parents: Option<&[i32]>,
    ngram_ids: &mut [u32],
) {
    let num_heads = num_heads(config) as usize;
    let eos_token_id = config.eos_token_id as u64;
    assert_eq!(ngram_ids.len(), tokens.len() * num_heads, "n-gram ids must have one row per token and head");
    if let Some(parents) = parents {
        assert_eq!(parents.len(), tokens.len(), "n-gram parents must have one entry per token");
    }

    let parent = |index: usize| -> Option<usize> {
        let parent = parents.map(|parents| parents[index]).unwrap_or(index as i32 - 1);
        usize::try_from(parent).ok()
    };

    enum Cursor {
        Batch(usize),
        History(usize),
    }

    // Tokens preceding the current one, nearest first.
    let mut context = vec![0u32; config.ngram_size as usize - 1];
    for (token_index, &token) in tokens.iter().enumerate() {
        let mut cursor = Cursor::Batch(token_index);
        for slot in &mut context {
            cursor = match cursor {
                Cursor::Batch(index) => parent(index).map(Cursor::Batch).unwrap_or(Cursor::History(1)),
                Cursor::History(steps_back) => Cursor::History(steps_back + 1),
            };
            *slot = match cursor {
                Cursor::Batch(index) => tokens[index],
                Cursor::History(steps_back) => {
                    history.len().checked_sub(steps_back).map(|index| history[index]).unwrap_or(config.eos_token_id)
                },
            };
        }

        let mut head_offset = 0u64;
        for head in 0..num_heads {
            let order = head / config.heads_per_ngram as usize + 2;
            let mut hash = (token as u64).wrapping_mul(config.multipliers[0]);
            // Everything before history start is EOS
            let mut crossed_eos = false;
            for shift in 1..order {
                let shifted_token = if crossed_eos {
                    eos_token_id
                } else {
                    context[shift - 1] as u64
                };
                crossed_eos |= shifted_token == eos_token_id;
                hash ^= shifted_token.wrapping_mul(config.multipliers[shift]);
            }
            let head_vocab_size = config.head_vocab_sizes[head] as u64;
            ngram_ids[token_index * num_heads + head] = (hash % head_vocab_size + head_offset) as u32;
            head_offset += head_vocab_size;
        }
    }
}

#[cfg(test)]
#[path = "../../../unit/encodable_block/stream_op/ngram_injection.rs"]
mod tests;
