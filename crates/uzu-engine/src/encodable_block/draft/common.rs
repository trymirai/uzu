use std::{any::Any, range::Range, sync::Arc};

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBufferEncoding, Kernels,
        gpu_types::embedding::EmbeddingTableKind, kernel::InputEmbeddingLookupKernel,
    },
    config::{
        dflash::DraftConfig,
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig},
        token_mixer::AnyTokenMixerConfig,
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        draft::{dflare::DFlare, dflash::DFlash},
        embedding::{Embedding, EmbeddingError},
        embedding_table_disk::SharedFiles,
        linear::{InputRhtParameters, LinearBlockError, LinearEncodeError},
        mixer::attention::{ATTENTION_SUFFIX_CAPACITY, Attention, AttentionNewError, AttentionState},
        mlp::MlpBlockNewError,
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        residual::ResidualStream,
        transformer_layer::{LayerState, TransformerLayer, TransformerLayerError},
    },
    model_state::{StateAllocationError, StateError, StateTransfer},
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

pub struct DraftState<B: Backend> {
    layer_states: Box<[LayerState<B>]>,
    context_length: u32,
    context_capacity: u32,
}

impl<B: Backend> DraftState<B> {
    pub(crate) fn transfer(
        &mut self,
        transfer: &mut StateTransfer<B>,
    ) -> Result<(), StateError<B>> {
        if !transfer.restoring() && self.context_length != transfer.end {
            return Err(StateError::Incomplete);
        }
        for state in &mut self.layer_states {
            state.transfer(transfer)?;
        }
        self.context_length = transfer.end;
        Ok(())
    }

    pub fn context_length(&self) -> u32 {
        self.context_length
    }
}

pub struct DraftOutput<B: Backend> {
    pub draft_hidden: B::ScratchBuffer,
    pub logits: B::ScratchBuffer,
}

#[derive(Debug, Error)]
pub enum DraftNewError<B: Backend> {
    #[error("Linear error: {0}")]
    Linear(#[from] LinearBlockError<B>),
    #[error("Normalization error: {0}")]
    Normalization(#[from] NormalizationNewError<B>),
    #[error("MLP error: {0}")]
    Mlp(#[from] MlpBlockNewError<B>),
    #[error("Attention error: {0}")]
    Attention(#[from] AttentionNewError<B>),
    #[error("Transformer layer error: {0}")]
    TransformerLayer(#[from] TransformerLayerError<B>),
    #[error("Parameter error: {0}")]
    Parameter(#[from] ParameterLoaderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Invalid draft config: {0}")]
    InvalidConfig(&'static str),
    #[error("draft layer {layer_index} has a stateful stream op, which draft models don't support")]
    StatefulStreamOp {
        layer_index: u32,
    },
}

#[derive(Debug, Error)]
pub enum DraftEncodeError<B: Backend> {
    #[error(transparent)]
    StateAllocation(#[from] StateAllocationError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("Transformer layer error: {0}")]
    TransformerLayer(#[from] TransformerLayerError<B>),
    #[error("Embedding error: {0}")]
    Embedding(#[from] EmbeddingError<B>),
}

pub enum DraftVariant<B: Backend> {
    DFlash(DFlash<B>),
    DFlare(DFlare<B>),
}

pub struct DraftModel<B: Backend> {
    variant: DraftVariant<B>,
    accepted_feature_lookup: <B::Kernels as Kernels<B>>::InputEmbeddingLookupKernel,
    layers: Box<[TransformerLayer<B>]>,
    attention_window: Option<u32>,
    output_norm: Normalization<B>,
    model_dim: u32,
    max_context_length: u32,
    block_size: u32,
    vocab_size: u32,
    tap_count: u32,
    data_type: DataType,
}

impl<B: Backend> DraftModel<B> {
    pub async fn new(
        variant: DraftVariant<B>,
        config: &impl DraftConfig,
        data_type: DataType,
        readout_input_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DraftNewError<B>> {
        assert!(config.block_size() <= ATTENTION_SUFFIX_CAPACITY, "draft block_size exceeds attention suffix capacity");
        let tap_count = config.target_layer_ids().len() as u32;
        if tap_count == 0 {
            return Err(DraftNewError::InvalidConfig("at least one target layer is required"));
        }
        if config.layer_configs().is_empty() {
            return Err(DraftNewError::InvalidConfig("at least one draft layer is required"));
        }
        for layer in config.layer_configs() {
            let AnyTokenMixerConfig::AttentionConfig(attention) = &layer.mixer.body_config else {
                return Err(DraftNewError::InvalidConfig("draft layers must use attention mixers"));
            };
            if attention.is_kv_sharing || layer.kv_source_layer_index.is_some() {
                return Err(DraftNewError::InvalidConfig("draft layers must own their KV caches"));
            }
            if layer.rope_config.as_ref() != Some(config.rope_config()) {
                return Err(DraftNewError::InvalidConfig("draft layers must use the draft RoPE config"));
            }
            if attention.stacked_projection_config.is_some()
                || layer.mixer.common.output_conv_config.is_some()
                || layer.mlp.common.output_conv_config.is_some()
            {
                return Err(DraftNewError::InvalidConfig("draft layers can't advance convolution state on drafts"));
            }
        }
        // A draft layer without a sliding window reads every row.
        let attention_window =
            config.layer_configs().iter().try_fold(0, |window, layer| match &layer.mixer.body_config {
                AnyTokenMixerConfig::AttentionConfig(attention) => {
                    attention.sliding_window_size.map(|size| window.max(size))
                },
                _ => None,
            });
        let layers_tree = parameter_tree.subtree("layers");
        let num_layers = config.layer_configs().len() as u32;
        // Draft models are hard-coded with an additive residual.
        let residual_config = AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default());
        let mut layers = Vec::with_capacity(num_layers as usize);
        let mut files = SharedFiles::default();
        for (layer_config, index) in config.layer_configs().iter().zip(0u32..) {
            let layer = TransformerLayer::new(
                config.model_dim(),
                config.hidden_dim(),
                num_layers,
                index,
                data_type,
                layer_config,
                &residual_config,
                &layers_tree.subtree(&index.to_string()),
                &mut files,
                context,
            )
            .await?;
            if layer.has_ngram_embeddings() {
                return Err(DraftNewError::StatefulStreamOp {
                    layer_index: index,
                });
            }
            layers.push(layer);
        }
        let output_norm = Normalization::new(
            config.model_dim(),
            data_type,
            data_type,
            readout_input_hadamard_factors.map(InputRhtParameters::h32),
            ShortcutMode::None,
            config.output_norm_config(),
            &parameter_tree.subtree("output_norm"),
            context,
        )
        .await?;

        let accepted_feature_lookup = <B::Kernels as Kernels<B>>::InputEmbeddingLookupKernel::new(
            context,
            data_type,
            EmbeddingTableKind::Dense,
            None,
            None,
            None,
            0,
            false,
            true,
        )
        .map_err(DraftNewError::Backend)?;

        Ok(Self {
            variant,
            accepted_feature_lookup,
            layers: layers.into_boxed_slice(),
            attention_window,
            output_norm,
            model_dim: config.model_dim(),
            max_context_length: *config.rope_config().max_sequence_length(),
            block_size: config.block_size(),
            vocab_size: config.vocab_size(),
            tap_count,
            data_type,
        })
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn vocab_size(&self) -> u32 {
        self.vocab_size
    }

    pub fn model_dim(&self) -> u32 {
        self.model_dim
    }

    pub fn max_context_length(&self) -> u32 {
        self.max_context_length
    }

    pub fn empty_state(
        &self,
        context_capacity: Option<u32>,
        context: &B::Context,
    ) -> Result<DraftState<B>, StateAllocationError<B>> {
        let context_capacity = context_capacity
            .ok_or(StateAllocationError::InvalidCapacity("draft model requires a finite context capacity"))?;
        if context_capacity > self.max_context_length {
            return Err(StateAllocationError::InvalidCapacity("context exceeds the draft RoPE limit"));
        }
        let layer_states = self
            .layers
            .iter()
            .map(|layer| layer.create_empty_state(Some(context_capacity), context))
            .collect::<Result<Box<[_]>, _>>()?;
        Ok(DraftState {
            layer_states,
            context_length: 0,
            context_capacity,
        })
    }

    /// `prefill_end` is the context length at the end of the prefill that these rows belong to, if any.
    pub fn encode_accept(
        &self,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        prefill_end: Option<u32>,
        state: &mut DraftState<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), DraftEncodeError<B>> {
        if accepted_indices.is_empty() {
            return Ok(());
        }

        let command_buffer = &mut *command_buffer.debug_group("draft accept");

        let num_tokens = accepted_indices.len() as u32;
        let context_length = state.context_length + num_tokens;
        assert!(context_length <= state.context_capacity, "draft state capacity exceeded");
        assert!(context_length <= self.max_context_length, "draft context exceeds configured RoPE capacity");

        // Prefill rows that end before the draft attention window of the prefill's end are never read.
        if prefill_end.zip(self.attention_window).is_some_and(|(end, window)| context_length + window <= end) {
            for layer_state in state.layer_states.iter_mut() {
                (layer_state.mixer.as_mut() as &mut dyn Any)
                    .downcast_mut::<AttentionState<B>>()
                    .expect("draft layer states must be attention states")
                    .skip(num_tokens);
            }
            state.context_length = context_length;
            return Ok(());
        }

        let packed_features = self
            .gather_accepted_features(target_features, accepted_indices, command_buffer)
            .map_err(DraftEncodeError::Backend)?;

        // Map every cache before advancing any layer's accepted prefix.
        for layer_state in state.layer_states.iter_mut() {
            layer_state.mixer.prepare(state.context_length, num_tokens)?;
        }
        let layers = self.layers.iter().zip(state.layer_states.iter_mut()).enumerate();
        match &self.variant {
            DraftVariant::DFlash(dflash) => {
                let projected_kv = dflash.encode_key_values(packed_features, num_tokens, command_buffer)?;
                let layer_kv_dim = dflash.layer_kv_dim;
                let layer_kv_bytes = size_for_shape(&[layer_kv_dim], self.data_type);
                let kv_row_stride = self.layers.len() as u32 * layer_kv_dim;
                for (layer_index, (layer, layer_state)) in layers {
                    Self::append_key_values(
                        layer,
                        layer_state,
                        (&projected_kv).subrange(layer_index * layer_kv_bytes..),
                        kv_row_stride,
                        num_tokens,
                        None,
                        command_buffer,
                    )?;
                }
            },
            DraftVariant::DFlare(dflare) => {
                for (layer_index, (layer, layer_state)) in layers {
                    let (key_value, key_value_dim, key_norm_scales) =
                        dflare.encode_key_values(layer_index, &packed_features, num_tokens, command_buffer)?;
                    Self::append_key_values(
                        layer,
                        layer_state,
                        &key_value,
                        key_value_dim,
                        num_tokens,
                        key_norm_scales,
                        command_buffer,
                    )?;
                }
            },
        }

        state.context_length = context_length;
        Ok(())
    }

    fn append_key_values(
        layer: &TransformerLayer<B>,
        layer_state: &mut LayerState<B>,
        key_value: impl BufferRef<B>,
        row_stride: u32,
        num_tokens: u32,
        key_norm_scales: Option<&B::GlobalGpuBuffer>,
        command_buffer: &mut B::Encoder,
    ) -> Result<(), DraftEncodeError<B>> {
        let attention = (layer.mixer.as_ref() as &dyn Any)
            .downcast_ref::<Attention<B>>()
            .expect("draft layers must use attention mixers");
        let attention_state = (layer_state.mixer.as_mut() as &mut dyn Any)
            .downcast_mut::<AttentionState<B>>()
            .expect("draft layer states must be attention states");
        attention
            .append_projected_kv(key_value, row_stride, num_tokens, key_norm_scales, attention_state, command_buffer)
            .map_err(DraftEncodeError::Backend)
    }

    fn gather_accepted_features(
        &self,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let layer_count = self.tap_count;
        assert_eq!(target_features.len(), layer_count as usize, "incorrect number of captured layers");
        let layer_bytes = target_features[0].size();
        let row_bytes = size_for_shape(&[self.model_dim], self.data_type);
        assert_eq!(layer_bytes % row_bytes, 0, "captured layer has a partial feature row");
        let rows_per_layer = (layer_bytes / row_bytes) as u32;

        // Treat the layer-major captures as a dense table and gather in [accepted token, layer] order.
        let mut stacked_features = command_buffer.allocate_scratch(target_features.len() * layer_bytes)?;
        for (layer_index, features) in target_features.iter().enumerate() {
            assert_eq!(features.size(), layer_bytes, "captured layers differ in row count");
            let start = layer_index * layer_bytes;
            command_buffer.encode_copy(features, stacked_features.subrange_mut(start..start + layer_bytes));
        }
        let gather_rows = accepted_indices.len() as u32 * layer_count;
        let mut row_ids = Vec::with_capacity(gather_rows as usize);
        for &row in accepted_indices {
            assert!(row < rows_per_layer, "accepted index out of feature bounds");
            row_ids.extend((0..layer_count).map(|layer| layer * rows_per_layer + row));
        }
        let row_ids = command_buffer.allocate_constant_from_slice(&row_ids)?;
        let mut packed_features =
            command_buffer.allocate_scratch_for_shape(&[gather_rows, self.model_dim], self.data_type)?;
        let no_buffer = None::<&B::GlobalGpuBuffer>;
        self.accepted_feature_lookup.encode(
            &row_ids,
            no_buffer,
            &stacked_features,
            no_buffer,
            no_buffer,
            no_buffer,
            no_buffer,
            no_buffer,
            no_buffer,
            no_buffer,
            &mut packed_features,
            gather_rows,
            layer_count * rows_per_layer,
            0,
            0,
            self.model_dim,
            1.0,
            command_buffer,
        );
        Ok(packed_features)
    }

    pub fn encode_draft(
        &self,
        target_embedding: &Embedding<B>,
        target_output_token: impl BufferRef<B>,
        batch_size: u32,
        state: &mut DraftState<B>,
        command_buffer: &mut B::Encoder,
    ) -> Result<DraftOutput<B>, DraftEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("draft");

        assert!(batch_size >= 2 && batch_size <= self.block_size, "batch size exceeds the draft block size");
        assert!(
            state.context_length + batch_size <= self.max_context_length,
            "draft block positions exceed configured RoPE capacity"
        );
        assert_eq!(
            target_output_token.size(),
            DataType::U32.size_in_bytes(),
            "target output token must be a single u32"
        );

        let block_embeddings = match &self.variant {
            DraftVariant::DFlash(dflash) => {
                dflash.encode_block_embeddings(target_embedding, target_output_token, batch_size, command_buffer)?
            },
            DraftVariant::DFlare(dflare) => {
                dflare.encode_block_embeddings(target_embedding, target_output_token, batch_size, command_buffer)?
            },
        };

        let batch_topology = BatchTopology::flat(batch_size);

        let mut stream = ResidualStream::Single(block_embeddings);
        for (layer_index, (layer, layer_state)) in self.layers.iter().zip(state.layer_states.iter_mut()).enumerate() {
            let command_buffer = &mut *command_buffer.debug_group(&format!("layer {layer_index}"));
            layer_state.mixer.prepare(state.context_length, batch_size)?;
            stream = layer.encode(
                stream,
                None::<&B::ScratchBuffer>,
                &batch_topology,
                Some((MaybeMut::Mut(layer_state), None)),
                command_buffer,
            )?;
        }

        let stream = stream.into_single().unwrap();

        let draft_hidden = self
            .output_norm
            .encode(&stream, 0, batch_size, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(DraftEncodeError::Backend)?;

        let row_bytes = size_for_shape(&[target_embedding.model_dim()], DataType::BF16);
        let lookahead_rows = Range::from(row_bytes..batch_size as usize * row_bytes);
        let mut lookahead_hidden =
            command_buffer.allocate_scratch(lookahead_rows.iter().len()).map_err(DraftEncodeError::Backend)?;
        command_buffer.encode_copy(draft_hidden.subrange(lookahead_rows), &mut lookahead_hidden);
        let logits = target_embedding.encode_readout(
            &lookahead_hidden,
            batch_size - 1,
            self.vocab_size,
            None::<&B::ScratchBuffer>,
            false,
            command_buffer,
        )?;

        Ok(DraftOutput {
            draft_hidden,
            logits,
        })
    }
}
