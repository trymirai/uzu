use std::range::Range;

use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding},
    config::{dflash::DFlashDraftConfig, token_mixer::AnyTokenMixerConfig},
    data_type::DataType,
    encodable_block::{
        draft::common::{DFlashEncodeError, DFlashNewError},
        embedding::Embedding,
        linear::Linear,
        normalization::{Normalization, ShortcutMode},
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

pub struct DFlash<B: Backend> {
    target_feature_projection: Box<dyn Linear<B>>,
    projected_feature_norm: Normalization<B>,
    state_kv_projection: Box<dyn Linear<B>>,
    layer_kv_bytes: usize,
    num_layers: usize,
    mask_token_id: u32,
}

impl<B: Backend> DFlash<B> {
    pub async fn new(
        data_type: DataType,
        config: &DFlashDraftConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DFlashNewError<B>> {
        let target_feature_projection = <dyn Linear<B>>::new(
            config.model_dim * config.target_layer_ids.len() as u32,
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
        let num_layers = config.layer_configs.len();
        let state_kv_projection = <dyn Linear<B>>::new(
            config.model_dim,
            num_layers as u32 * layer_kv_dim,
            data_type,
            false,
            &parameter_tree.subtree("state_kv_projection"),
            context,
        )
        .await?;

        Ok(Self {
            target_feature_projection,
            projected_feature_norm,
            state_kv_projection,
            layer_kv_bytes: size_for_shape(&[layer_kv_dim], data_type),
            num_layers,
            mask_token_id: config.mask_token_id as u32,
        })
    }

    pub fn encode_layer_key_values(
        &self,
        packed_target_features: B::ScratchBuffer,
        num_tokens: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<Vec<(B::ScratchBuffer, Option<&B::GlobalGpuBuffer>)>, DFlashEncodeError<B>> {
        let projected_features =
            self.target_feature_projection.encode(packed_target_features, num_tokens, command_buffer)?;
        let normalized_features = self
            .projected_feature_norm
            .encode(&projected_features, 0, num_tokens, None::<&mut B::ScratchBuffer>, command_buffer)
            .map_err(DFlashEncodeError::Backend)?;
        let projected_kv = self.state_kv_projection.encode(normalized_features, num_tokens, command_buffer)?;
        let kv_chunk = |chunk_index: usize| {
            Range::from(chunk_index * self.layer_kv_bytes..(chunk_index + 1) * self.layer_kv_bytes)
        };
        (0..self.num_layers)
            .map(|layer_index| {
                let mut key_value = command_buffer
                    .allocate_scratch(num_tokens as usize * self.layer_kv_bytes)
                    .map_err(DFlashEncodeError::Backend)?;
                for token_index in 0..num_tokens as usize {
                    command_buffer.encode_copy(
                        projected_kv.subrange(kv_chunk(token_index * self.num_layers + layer_index)),
                        key_value.subrange_mut(kv_chunk(token_index)),
                    );
                }
                Ok((key_value, None))
            })
            .collect()
    }

    pub fn encode_block_embeddings(
        &self,
        target_embedding: &Embedding<B>,
        target_output_token: impl BufferRef<Backend = B>,
        batch_size: u32,
        command_buffer: &mut <B::CommandBuffer as CommandBuffer>::Encoding,
    ) -> Result<B::ScratchBuffer, DFlashEncodeError<B>> {
        let mut token_ids = command_buffer
            .allocate_constant_from_slice(&vec![self.mask_token_id; batch_size as usize])
            .map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(target_output_token, token_ids.subrange_mut(..DataType::U32.size_in_bytes()));
        Ok(target_embedding.encode_lookup(&token_ids, batch_size, command_buffer)?)
    }
}
