use std::{any::Any, range::Range, sync::Arc};

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, Buffer, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
        gpu_types::embedding::EmbeddingTableKind, kernel::InputEmbeddingLookupKernel,
    },
    config::{
        dflash::DFlashDraftConfig,
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig},
        token_mixer::AnyTokenMixerConfig,
    },
    data_type::DataType,
    encodable_block::{
        batch_topology::BatchTopology,
        embedding::{Embedding, EmbeddingError},
        embedding_table_disk::SharedFiles,
        linear::{InputRhtParameters, Linear, LinearBlockError, LinearEncodeError},
        mixer::attention::{ATTENTION_SUFFIX_CAPACITY, Attention, AttentionNewError, AttentionState},
        mlp::MlpBlockNewError,
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        residual::ResidualStream,
        transformer_layer::{TransformerLayer, TransformerLayerError},
    },
    safetensors::ParameterTree,
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

mod cache;

pub use cache::DFlashState;

pub struct DFlash<B: Backend> {
    target_feature_projection: Box<dyn Linear<B>>,
    accepted_feature_lookup: <B::Kernels as Kernels>::InputEmbeddingLookupKernel,
    projected_feature_norm: Normalization<B>,
    state_kv_projection: Box<dyn Linear<B>>,
    layer_kv_dim: u32,
    layers: Box<[TransformerLayer<B>]>,
    attention_window: Option<u32>,
    output_norm: Normalization<B>,
    model_dim: u32,
    max_context_length: u32,
    block_size: u32,
    mask_token_id: u32,
    vocab_size: u32,
    target_layer_count: u32,
    data_type: DataType,
}

pub struct DFlashOutput<B: Backend> {
    pub draft_hidden: B::ScratchBuffer,
    pub logits: B::ScratchBuffer,
}

#[derive(Debug, Error)]
pub enum DFlashNewError<B: Backend> {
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
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Invalid DFlash config: {0}")]
    InvalidConfig(&'static str),
    #[error("DFlash draft layer {layer_index} has a stateful stream op, which DFlash doesn't support")]
    StatefulStreamOp {
        layer_index: u32,
    },
}

#[derive(Debug, Error)]
pub enum DFlashEncodeError<B: Backend> {
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("Linear error: {0}")]
    Linear(#[from] LinearEncodeError<B>),
    #[error("Transformer layer error: {0}")]
    TransformerLayer(#[from] TransformerLayerError<B>),
    #[error("Embedding error: {0}")]
    Embedding(#[from] EmbeddingError<B>),
}

impl<B: Backend> DFlash<B> {
    pub async fn new(
        data_type: DataType,
        config: &DFlashDraftConfig,
        readout_input_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DFlashNewError<B>> {
        let mask_token_id = config.mask_token_id as u32;
        assert!(config.block_size <= ATTENTION_SUFFIX_CAPACITY, "DFlash block_size exceeds attention suffix capacity");
        let target_layer_count = config.target_layer_ids.len() as u32;
        if target_layer_count == 0 {
            return Err(DFlashNewError::InvalidConfig("at least one target layer is required"));
        }
        let layer_kv_dim = Self::draft_kv_width(config)?;
        // A draft layer without a sliding window reads every row.
        let attention_window =
            config.layer_configs.iter().try_fold(0, |window, layer| match &layer.mixer.body_config {
                AnyTokenMixerConfig::AttentionConfig(attention) => {
                    attention.sliding_window_size.map(|size| window.max(size))
                },
                _ => None,
            });
        let num_layers = config.layer_configs.len() as u32;
        let target_feature_projection = <dyn Linear<B>>::new(
            config.model_dim * target_layer_count,
            config.model_dim,
            data_type,
            false,
            &parameter_tree.subtree("context_projection"),
            context,
        )
        .await?;
        let projected_feature_norm = Normalization::new(
            config.model_dim,
            data_type,
            data_type,
            None,
            ShortcutMode::None,
            &config.context_norm_config,
            &parameter_tree.subtree("context_norm"),
            context,
        )
        .await?;
        let layers_tree = parameter_tree.subtree("layers");
        let state_kv_projection = <dyn Linear<B>>::new(
            config.model_dim,
            num_layers * layer_kv_dim,
            data_type,
            false,
            &parameter_tree.subtree("state_kv_projection"),
            context,
        )
        .await?;
        // DFlash draft models are hard-coded with an additive residual.
        let residual_config = AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default());
        let mut layers = Vec::with_capacity(num_layers as usize);
        let mut files = SharedFiles::default();
        for (layer_config, index) in config.layer_configs.iter().zip(0u32..) {
            let layer = TransformerLayer::new(
                config.model_dim,
                config.hidden_dim,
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
                return Err(DFlashNewError::StatefulStreamOp {
                    layer_index: index,
                });
            }
            layers.push(layer);
        }
        let output_norm = Normalization::new(
            config.model_dim,
            data_type,
            data_type,
            readout_input_hadamard_factors.map(InputRhtParameters::h32),
            ShortcutMode::None,
            &config.output_norm_config,
            &parameter_tree.subtree("output_norm"),
            context,
        )
        .await?;

        let accepted_feature_lookup = <B::Kernels as Kernels>::InputEmbeddingLookupKernel::new(
            context,
            data_type,
            EmbeddingTableKind::Dense,
            None,
            None,
            None,
            0,
        )
        .map_err(DFlashNewError::Backend)?;

        Ok(Self {
            target_feature_projection,
            accepted_feature_lookup,
            projected_feature_norm,
            state_kv_projection,
            layer_kv_dim,
            layers: layers.into_boxed_slice(),
            attention_window,
            output_norm,
            model_dim: config.model_dim,
            max_context_length: *config.rope_config.max_sequence_length(),
            block_size: config.block_size,
            mask_token_id,
            vocab_size: config.vocab_size,
            target_layer_count,
            data_type,
        })
    }

    fn draft_kv_width(config: &DFlashDraftConfig) -> Result<u32, DFlashNewError<B>> {
        let mut kv_width = None;
        for layer in &config.layer_configs {
            let AnyTokenMixerConfig::AttentionConfig(attention) = &layer.mixer.body_config else {
                return Err(DFlashNewError::InvalidConfig("draft layers must use attention mixers"));
            };
            let width = 2 * attention.num_groups * attention.head_dim;
            let expected_width = *kv_width.get_or_insert(width);
            if attention.is_kv_sharing || layer.kv_source_layer_index.is_some() || width != expected_width {
                return Err(DFlashNewError::InvalidConfig("draft layers must own KV caches of the same width"));
            }
            if layer.rope_config.as_ref() != Some(&config.rope_config) {
                return Err(DFlashNewError::InvalidConfig("draft layers must use the draft RoPE config"));
            }
        }
        kv_width.ok_or(DFlashNewError::InvalidConfig("at least one draft layer is required"))
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    fn encode_context_features(
        &self,
        target_features: &[B::ScratchBuffer],
        accepted_indices: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, DFlashEncodeError<B>> {
        let layer_count = self.target_layer_count;
        assert_eq!(target_features.len(), layer_count as usize, "incorrect number of captured layers");
        let layer_bytes = target_features[0].size();
        let row_bytes = size_for_shape(&[self.model_dim], self.data_type);
        assert_eq!(layer_bytes % row_bytes, 0, "captured layer has a partial feature row");
        let rows_per_layer = (layer_bytes / row_bytes) as u32;

        // Treat the layer-major captures as a dense table and gather in [accepted token, layer] order.
        let mut stacked_features =
            command_buffer.allocate_scratch(target_features.len() * layer_bytes).map_err(DFlashEncodeError::Backend)?;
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
        let row_ids = command_buffer.allocate_constant_from_slice(&row_ids).map_err(DFlashEncodeError::Backend)?;
        let mut packed_features = command_buffer
            .allocate_scratch_for_shape(&[gather_rows, self.model_dim], self.data_type)
            .map_err(DFlashEncodeError::Backend)?;
        let no_buffer = None::<&B::GlobalGpuBuffer>;
        self.accepted_feature_lookup.encode(
            &row_ids,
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
            self.model_dim,
            1.0,
            command_buffer,
        );
        let num_tokens = accepted_indices.len() as u32;
        let projected_features = self.target_feature_projection.encode(packed_features, num_tokens, command_buffer)?;
        self.projected_feature_norm
            .encode(&projected_features, 0, num_tokens, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(DFlashEncodeError::Backend)
    }

    fn attention_mixer(layer: &TransformerLayer<B>) -> &Attention<B> {
        let mixer = layer.mixer.as_ref() as &dyn Any;
        mixer.downcast_ref().expect("DFlash draft layers must use attention")
    }

    fn append_projected_context(
        &self,
        projected_kv: &B::ScratchBuffer,
        layer_states: &mut [AttentionState<B>],
        num_tokens: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), B::Error> {
        let layer_kv_bytes = size_for_shape(&[self.layer_kv_dim], self.data_type);
        let kv_row_stride = self.layers.len() as u32 * self.layer_kv_dim;
        self.layers.iter().zip(layer_states).enumerate().try_for_each(|(index, (layer, state))| {
            Self::attention_mixer(layer).append_projected_kv(
                projected_kv.subrange(index * layer_kv_bytes..),
                kv_row_stride,
                num_tokens,
                state,
                command_buffer,
            )
        })
    }

    pub fn encode_draft(
        &self,
        target_embedding: &Embedding<B>,
        target_output_token: impl BufferRef<Backend = B>,
        batch_size: u32,
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DFlashOutput<B>, DFlashEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("dflash draft");

        assert!(batch_size >= 2 && batch_size <= self.block_size, "batch size exceeds DFlash block size");
        assert!(state.can_draft(batch_size), "draft block exceeds RoPE limit");

        let word_bytes = DataType::U32.size_in_bytes();
        assert_eq!(target_output_token.size(), word_bytes, "target output token must be a single u32");
        let mut token_ids = command_buffer
            .allocate_constant_from_slice(&vec![self.mask_token_id; batch_size as usize])
            .map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(target_output_token, token_ids.subrange_mut(..word_bytes));

        let token_embeddings = target_embedding.encode_lookup(&token_ids, batch_size, command_buffer)?;

        let batch_topology = BatchTopology::flat(batch_size);

        let mut stream = ResidualStream::Single(token_embeddings);
        let layer_states = state.prepare_draft(batch_size).map_err(DFlashEncodeError::Backend)?;
        for (layer_index, (layer, layer_state)) in self.layers.iter().zip(layer_states).enumerate() {
            let command_buffer = &mut *command_buffer.debug_group(&format!("layer {layer_index}"));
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
            .map_err(DFlashEncodeError::Backend)?;

        let row_bytes = size_for_shape(&[target_embedding.model_dim()], DataType::BF16);
        let lookahead_rows = Range::from(row_bytes..batch_size as usize * row_bytes);
        let mut lookahead_hidden =
            command_buffer.allocate_scratch(lookahead_rows.iter().len()).map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(draft_hidden.subrange(lookahead_rows), &mut lookahead_hidden);
        let logits = target_embedding.encode_readout(
            &lookahead_hidden,
            batch_size - 1,
            self.vocab_size,
            None::<&B::ScratchBuffer>,
            false,
            command_buffer,
        )?;

        Ok(DFlashOutput {
            draft_hidden,
            logits,
        })
    }
}
