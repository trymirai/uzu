use std::{any::Any, range::Range, sync::Arc};

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels,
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
        mixer::{
            MixerState,
            attention::{ATTENTION_SUFFIX_CAPACITY, Attention, AttentionNewError, AttentionState},
        },
        mlp::MlpBlockNewError,
        normalization::{Normalization, NormalizationNewError, ShortcutMode},
        residual::ResidualStream,
        transformer_layer::{TransformerLayer, TransformerLayerError},
    },
    safetensors::ParameterTree,
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

pub struct DFlashState<B: Backend> {
    layer_states: Box<[Box<dyn MixerState<B>>]>,
    context_length: u32,
    context_capacity: u32,
}

impl<B: Backend> DFlashState<B> {
    pub fn context_length(&self) -> u32 {
        self.context_length
    }
}

pub struct DFlash<B: Backend> {
    target_feature_projection: Box<dyn Linear<B>>,
    feature_gather: <B::Kernels as Kernels>::InputEmbeddingLookupKernel,
    projected_feature_norm: Normalization<B>,
    state_kv_projection: Box<dyn Linear<B>>,
    layer_kv_dim: u32,
    layers: Box<[TransformerLayer<B>]>,
    output_norm: Normalization<B>,
    model_dim: u32,
    max_context_length: u32,
    block_size: u32,
    mask_token_id: u32,
    vocab_size: u32,
    target_feature_input_dim: u32,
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
    #[error("invalid DFlash attention config: {0}")]
    InvalidAttentionConfig(&'static str),
    #[error("DFlash requires at least one target layer")]
    NoTargetLayers,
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
        if config.target_layer_ids.is_empty() {
            return Err(DFlashNewError::NoTargetLayers);
        }
        let target_feature_input_dim = config.model_dim * config.target_layer_ids.len() as u32;
        let target_feature_projection = <dyn Linear<B>>::new(
            target_feature_input_dim,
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
        let first_layer_config = config
            .layer_configs
            .first()
            .ok_or(DFlashNewError::InvalidAttentionConfig("DFlash requires at least one draft layer"))?;
        let AnyTokenMixerConfig::AttentionConfig(attention_config) = &first_layer_config.mixer.body_config else {
            return Err(DFlashNewError::InvalidAttentionConfig("DFlash layers must use attention mixers"));
        };
        let layer_kv_dim = 2 * attention_config.num_groups * attention_config.head_dim;
        let num_layers = config.layer_configs.len() as u32;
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
            let AnyTokenMixerConfig::AttentionConfig(attention_config) = &layer_config.mixer.body_config else {
                return Err(DFlashNewError::InvalidAttentionConfig("DFlash layers must use attention mixers"));
            };
            if attention_config.is_kv_sharing || layer_config.kv_source_layer_index.is_some() {
                return Err(DFlashNewError::InvalidAttentionConfig("DFlash layers must own their KV caches"));
            }
            if 2 * attention_config.num_groups * attention_config.head_dim != layer_kv_dim {
                return Err(DFlashNewError::InvalidAttentionConfig("DFlash layers must have the same KV width"));
            }
            if layer_config.rope_config.as_ref() != Some(&config.rope_config) {
                return Err(DFlashNewError::InvalidAttentionConfig("DFlash layers must use the draft RoPE config"));
            }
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

        let feature_gather = <B::Kernels as Kernels>::InputEmbeddingLookupKernel::new(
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
            feature_gather,
            projected_feature_norm,
            state_kv_projection,
            layer_kv_dim,
            layers: layers.into_boxed_slice(),
            output_norm,
            model_dim: config.model_dim,
            max_context_length: *config.rope_config.max_sequence_length(),
            block_size: config.block_size,
            mask_token_id,
            vocab_size: config.vocab_size,
            target_feature_input_dim,
            data_type,
        })
    }

    pub fn block_size(&self) -> u32 {
        self.block_size
    }

    pub fn empty_state(
        &self,
        context_capacity: u32,
        context: &B::Context,
    ) -> Result<DFlashState<B>, B::Error> {
        assert!(context_capacity <= self.max_context_length, "DFlash state capacity exceeds configured RoPE capacity");
        let layer_states = self
            .layers
            .iter()
            .map(|layer| layer.mixer.create_empty_state(Some(context_capacity), context))
            .collect::<Result<Box<[_]>, B::Error>>()?;
        Ok(DFlashState {
            layer_states,
            context_length: 0,
            context_capacity,
        })
    }

    pub fn encode_accept(
        &self,
        target_features: impl ExactSizeIterator<Item = impl BufferRef<Backend = B>>,
        accepted_indices: &[u32],
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<(), DFlashEncodeError<B>> {
        if accepted_indices.is_empty() {
            return Ok(());
        }

        let command_buffer = &mut *command_buffer.debug_group("dflash accept");

        let num_tokens = accepted_indices.len() as u32;
        let context_length = state.context_length + num_tokens;
        assert!(context_length <= state.context_capacity, "DFlash state capacity exceeded");
        assert!(context_length <= self.max_context_length, "DFlash context exceeds configured RoPE capacity");

        let packed_features = self
            .pack_target_features(target_features, accepted_indices, command_buffer)
            .map_err(DFlashEncodeError::Backend)?;
        let projected_features = self.target_feature_projection.encode(packed_features, num_tokens, command_buffer)?;
        let normalized_features = self
            .projected_feature_norm
            .encode(&projected_features, 0, num_tokens, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(DFlashEncodeError::Backend)?;
        let projected_kv = self.state_kv_projection.encode(normalized_features, num_tokens, command_buffer)?;

        // Map every cache before advancing any layer's accepted prefix.
        for mixer_state in state.layer_states.iter_mut() {
            mixer_state.prepare(state.context_length, num_tokens).map_err(DFlashEncodeError::Backend)?;
        }
        let layer_kv_bytes = size_for_shape(&[self.layer_kv_dim], self.data_type);
        let kv_row_stride = self.layers.len() as u32 * self.layer_kv_dim;
        for (layer_index, (layer, mixer_state)) in self.layers.iter().zip(state.layer_states.iter_mut()).enumerate() {
            let attention = (layer.mixer.as_ref() as &dyn Any)
                .downcast_ref::<Attention<B>>()
                .expect("DFlash draft layers must use attention mixers");
            let attention_state = (mixer_state.as_mut() as &mut dyn Any)
                .downcast_mut::<AttentionState<B>>()
                .expect("DFlash draft layer states must be attention states");
            attention
                .append_projected_kv(
                    (&projected_kv).subrange(layer_index * layer_kv_bytes..),
                    kv_row_stride,
                    num_tokens,
                    attention_state,
                    command_buffer,
                )
                .map_err(DFlashEncodeError::Backend)?;
        }

        state.context_length = context_length;
        Ok(())
    }

    fn pack_target_features(
        &self,
        target_features: impl ExactSizeIterator<Item = impl BufferRef<Backend = B>>,
        accepted_indices: &[u32],
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, B::Error> {
        let layer_count = self.target_feature_input_dim / self.model_dim;
        assert_eq!(target_features.len(), layer_count as usize, "incorrect number of captured layers");
        let mut target_features = target_features.peekable();
        let layer_bytes = target_features.peek().expect("DFlash requires captured features").size();
        let row_bytes = size_for_shape(&[self.model_dim], self.data_type);
        assert_eq!(layer_bytes % row_bytes, 0, "captured layer has a partial feature row");
        let rows_per_layer = (layer_bytes / row_bytes) as u32;

        // Stack the captured layers as [layer, row, feature], then gather in accepted token order.
        let mut stacked_features = command_buffer.allocate_scratch(target_features.len() * layer_bytes)?;
        for (layer_index, features) in target_features.enumerate() {
            assert_eq!(features.size(), layer_bytes, "captured layers differ in row count");
            command_buffer.encode_copy(
                features,
                stacked_features.subrange_mut(layer_index * layer_bytes..(layer_index + 1) * layer_bytes),
            );
        }
        let feature_ids = accepted_indices
            .iter()
            .flat_map(|&row| {
                assert!(row < rows_per_layer, "accepted index out of feature bounds");
                (0..layer_count).map(move |layer| layer * rows_per_layer + row)
            })
            .collect::<Box<[u32]>>();
        let gather_rows = feature_ids.len() as u32;
        let feature_ids = command_buffer.allocate_constant_from_slice(&feature_ids)?;
        let mut packed_features =
            command_buffer.allocate_scratch_for_shape(&[gather_rows, self.model_dim], self.data_type)?;
        self.feature_gather.encode(
            &feature_ids,
            &stacked_features,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            None::<&B::GlobalGpuBuffer>,
            &mut packed_features,
            gather_rows,
            layer_count * rows_per_layer,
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
        target_output_token: impl BufferRef<Backend = B>,
        batch_size: u32,
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DFlashOutput<B>, DFlashEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("dflash draft");

        assert!(batch_size >= 2 && batch_size <= self.block_size, "batch size exceeds DFlash block size");
        assert!(
            state.context_length + batch_size <= self.max_context_length,
            "DFlash block positions exceed configured RoPE capacity"
        );

        let word_bytes = DataType::U32.size_in_bytes();
        assert_eq!(target_output_token.size(), word_bytes, "target output token must be a single u32");
        let mut token_ids = command_buffer
            .allocate_constant_from_slice(&vec![self.mask_token_id; batch_size as usize])
            .map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(target_output_token, token_ids.subrange_mut(..word_bytes));

        let token_embeddings = target_embedding.encode_lookup(&token_ids, batch_size, command_buffer)?;

        let batch_topology = BatchTopology::flat(batch_size);

        let mut stream = ResidualStream::Single(token_embeddings);
        for (layer_index, (layer, mixer_state)) in self.layers.iter().zip(state.layer_states.iter_mut()).enumerate() {
            let command_buffer = &mut *command_buffer.debug_group(&format!("layer {layer_index}"));
            mixer_state.prepare(state.context_length, batch_size).map_err(DFlashEncodeError::Backend)?;
            stream = layer.encode(
                stream,
                None::<&B::ScratchBuffer>,
                &batch_topology,
                Some((MaybeMut::Mut(mixer_state.as_mut()), None)),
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
