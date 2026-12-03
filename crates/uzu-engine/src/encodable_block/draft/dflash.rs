use std::{range::Range, sync::Arc};

use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding},
    config::{dflash::DFlashDraftConfig, token_mixer::AnyTokenMixerConfig},
    data_type::DataType,
    encodable_block::{
        draft::common::{DFlashEncodeError, DFlashNewError, DFlashOutput, DFlashState, DraftModel},
        embedding::Embedding,
        linear::Linear,
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

pub struct DFlash<B: Backend> {
    model: DraftModel<B>,
    target_feature_projection: Box<dyn Linear<B>>,
    projected_feature_norm: Normalization<B>,
    state_kv_projection: Box<dyn Linear<B>>,
    layer_kv_dim: u32,
    mask_token_id: u32,
}

impl<B: Backend> DFlash<B> {
    pub async fn new(
        data_type: DataType,
        config: &DFlashDraftConfig,
        readout_input_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DFlashNewError<B>> {
        let tap_count = config.target_layer_ids.len() as u32;
        let target_feature_projection = <dyn Linear<B>>::new(
            config.model_dim * tap_count,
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
        let first_layer_config = config.layer_configs.first().expect("DFlash draft model must have at least one layer");
        let AnyTokenMixerConfig::AttentionConfig(attention_config) = &first_layer_config.mixer.body_config else {
            return Err(DFlashNewError::InvalidAttentionConfig("DFlash layers must use attention mixers"));
        };
        let layer_kv_dim = 2 * attention_config.num_groups * attention_config.head_dim;
        let state_kv_projection = <dyn Linear<B>>::new(
            config.model_dim,
            config.layer_configs.len() as u32 * layer_kv_dim,
            data_type,
            false,
            &parameter_tree.subtree("state_kv_projection"),
            context,
        )
        .await?;
        let model = DraftModel::new(
            data_type,
            config.model_dim,
            config.hidden_dim,
            config.block_size,
            tap_count,
            config.vocab_size,
            &config.rope_config,
            &config.layer_configs,
            &config.output_norm_config,
            readout_input_hadamard_factors,
            parameter_tree,
            context,
        )
        .await?;

        Ok(Self {
            model,
            target_feature_projection,
            projected_feature_norm,
            state_kv_projection,
            layer_kv_dim,
            mask_token_id: config.mask_token_id as u32,
        })
    }

    pub fn model(&self) -> &DraftModel<B> {
        &self.model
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
        let packed_target_features =
            self.model.encode_packed_taps(target_features, accepted_indices, state, command_buffer)?;
        let projected_features =
            self.target_feature_projection.encode(packed_target_features, num_tokens, command_buffer)?;
        let normalized_features = self
            .projected_feature_norm
            .encode(&projected_features, 0, num_tokens, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(DFlashEncodeError::Backend)?;

        let projected_kv = self.state_kv_projection.encode(normalized_features, num_tokens, command_buffer)?;
        let num_layers = self.model.num_layers();
        let layer_kv_bytes = size_for_shape(&[self.layer_kv_dim], self.model.data_type());
        let kv_chunk =
            |chunk_index: usize| Range::from(chunk_index * layer_kv_bytes..(chunk_index + 1) * layer_kv_bytes);
        let mut layer_key_values = Vec::with_capacity(num_layers);
        for layer_index in 0..num_layers {
            let mut key_value = command_buffer
                .allocate_scratch(num_tokens as usize * layer_kv_bytes)
                .map_err(DFlashEncodeError::Backend)?;
            for token_index in 0..num_tokens as usize {
                command_buffer.encode_copy(
                    projected_kv.subrange(kv_chunk(token_index * num_layers + layer_index)),
                    key_value.subrange_mut(kv_chunk(token_index)),
                );
            }
            layer_key_values.push((key_value, None));
        }
        self.model.encode_append_key_values(layer_key_values.into_iter(), num_tokens, state, command_buffer)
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

        let word_bytes = DataType::U32.size_in_bytes();
        assert_eq!(target_output_token.size(), word_bytes, "target output token must be a single u32");
        let mut token_ids = command_buffer
            .allocate_constant_from_slice(&vec![self.mask_token_id; batch_size as usize])
            .map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(target_output_token, token_ids.subrange_mut(..word_bytes));

        let token_embeddings = target_embedding.encode_lookup(&token_ids, batch_size, command_buffer)?;
        self.model.encode_draft(token_embeddings, target_embedding, batch_size, state, command_buffer)
    }
}
