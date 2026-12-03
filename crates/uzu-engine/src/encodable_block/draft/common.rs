use std::{any::Any, range::Range, sync::Arc};

use derive_more::Debug;
use thiserror::Error;

use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding},
    config::{
        dflash::DraftConfig,
        residual::{AnyResidualConfig, additive::AdditiveResidualConfig},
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
    safetensors::{ParameterLoaderError, ParameterTree},
    utils::{maybe_mut::MaybeMut, size_for_shape::size_for_shape},
};

pub struct DFlashState<B: Backend> {
    layer_states: Box<[LayerState<B>]>,
    context_length: u32,
    context_capacity: u32,
}

impl<B: Backend> DFlashState<B> {
    pub fn context_length(&self) -> u32 {
        self.context_length
    }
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
    #[error("Parameter error: {0}")]
    Parameter(#[from] ParameterLoaderError<B>),
    #[error("Backend error: {0}")]
    Backend(#[source] B::Error),
    #[error("invalid DFlash attention config: {0}")]
    InvalidAttentionConfig(&'static str),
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

pub enum DraftVariant<B: Backend> {
    DFlash(DFlash<B>),
    DFlare(DFlare<B>),
}

pub struct DraftModel<B: Backend> {
    variant: DraftVariant<B>,
    layers: Box<[TransformerLayer<B>]>,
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
    ) -> Result<Self, DFlashNewError<B>> {
        assert!(
            config.block_size() <= ATTENTION_SUFFIX_CAPACITY,
            "DFlash block_size exceeds attention suffix capacity"
        );
        let layers_tree = parameter_tree.subtree("layers");
        let num_layers = config.layer_configs().len() as u32;
        // DFlash draft models are hard-coded with an additive residual.
        let residual_config = AnyResidualConfig::AdditiveResidualConfig(AdditiveResidualConfig::default());
        let mut layers = Vec::with_capacity(num_layers as usize);
        let mut files = SharedFiles::default();
        for (layer_config, index) in config.layer_configs().iter().zip(0u32..) {
            if layer_config.rope_config.as_ref() != Some(config.rope_config()) {
                return Err(DFlashNewError::InvalidAttentionConfig("DFlash layers must use the draft RoPE config"));
            }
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
                return Err(DFlashNewError::StatefulStreamOp {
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

        Ok(Self {
            variant,
            layers: layers.into_boxed_slice(),
            output_norm,
            model_dim: config.model_dim(),
            max_context_length: *config.rope_config().max_sequence_length(),
            block_size: config.block_size(),
            vocab_size: config.vocab_size(),
            tap_count: config.target_layer_ids().len() as u32,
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

    pub fn empty_state(
        &self,
        context_capacity: u32,
        context: &B::Context,
    ) -> Result<DFlashState<B>, B::Error> {
        assert!(context_capacity <= self.max_context_length, "DFlash state capacity exceeds configured RoPE capacity");
        let layer_states = self
            .layers
            .iter()
            .map(|layer| layer.create_empty_state(Some(context_capacity), context))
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

        let command_buffer = &mut *command_buffer.debug_group("draft accept");

        let num_tokens = accepted_indices.len() as u32;
        assert_eq!(target_features.len() as u32, self.tap_count);
        let layer_feature_bytes = size_for_shape(&[self.model_dim], self.data_type);
        let context_length = state.context_length + num_tokens;
        assert!(context_length <= state.context_capacity, "DFlash state capacity exceeded");
        assert!(context_length <= self.max_context_length, "DFlash context exceeds configured RoPE capacity");

        let mut packed_target_features = command_buffer
            .allocate_scratch_for_shape(&[num_tokens, self.tap_count, self.model_dim], self.data_type)
            .map_err(DFlashEncodeError::Backend)?;
        for (tap_index, features) in target_features.enumerate() {
            assert!(features.size() % layer_feature_bytes == 0);
            for (token_index, &accepted_index) in accepted_indices.iter().enumerate() {
                let source_start = accepted_index as usize * layer_feature_bytes;
                assert!(source_start + layer_feature_bytes <= features.size(), "accepted index out of feature bounds");
                let destination_start = (token_index * self.tap_count as usize + tap_index) * layer_feature_bytes;
                command_buffer.encode_copy(
                    features.subrange(source_start..source_start + layer_feature_bytes),
                    packed_target_features.subrange_mut(destination_start..destination_start + layer_feature_bytes),
                );
            }
        }

        let layer_key_values = match &self.variant {
            DraftVariant::DFlash(dflash) => {
                dflash.encode_layer_key_values(packed_target_features, num_tokens, command_buffer)?
            },
            DraftVariant::DFlare(dflare) => {
                dflare.encode_layer_key_values(packed_target_features, num_tokens, command_buffer)?
            },
        };
        for ((layer, layer_state), (key_value, key_norm_scales)) in
            self.layers.iter().zip(state.layer_states.iter_mut()).zip(layer_key_values)
        {
            layer_state.prepare(state.context_length, num_tokens).map_err(DFlashEncodeError::Backend)?;
            let attention = (layer.mixer.as_ref() as &dyn Any)
                .downcast_ref::<Attention<B>>()
                .expect("DFlash draft layers must use attention mixers");
            let attention_state = (layer_state.mixer_mut() as &mut dyn Any)
                .downcast_mut::<AttentionState<B>>()
                .expect("DFlash draft layer states must be attention states");
            attention
                .append_projected_kv(&key_value, num_tokens, key_norm_scales, attention_state, command_buffer)
                .map_err(DFlashEncodeError::Backend)?;
        }
        state.context_length = context_length;
        Ok(())
    }

    pub fn encode_draft(
        &self,
        target_embedding: &Embedding<B>,
        target_output_token: impl BufferRef<Backend = B>,
        batch_size: u32,
        state: &mut DFlashState<B>,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<DFlashOutput<B>, DFlashEncodeError<B>> {
        let command_buffer = &mut *command_buffer.debug_group("draft");

        assert!(batch_size >= 2 && batch_size <= self.block_size, "batch size exceeds DFlash block size");
        assert!(
            state.context_length + batch_size <= self.max_context_length,
            "DFlash block positions exceed configured RoPE capacity"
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
            layer_state.prepare(state.context_length, batch_size).map_err(DFlashEncodeError::Backend)?;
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
