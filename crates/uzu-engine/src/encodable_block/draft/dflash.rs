use crate::{
    backends::common::{Backend, BufferMut, BufferRef, CommandBufferEncoding, Subbuffer},
    config::{dflash::DFlashDraftConfig, token_mixer::AnyTokenMixerConfig},
    data_type::DataType,
    encodable_block::{
        draft::common::{DraftEncodeError, DraftNewError, DraftVariant, attention_layers},
        embedding::Embedding,
        linear::Linear,
        normalization::{Normalization, ShortcutMode},
        transformer_layer::{LayerState, TransformerLayer},
    },
    safetensors::ParameterTree,
};

pub struct DFlash<B: Backend> {
    target_feature_projection: Box<dyn Linear<B>>,
    projected_feature_norm: Normalization<B>,
    state_kv_projection: Box<dyn Linear<B>>,
    layer_kv_dim: u32,
    layer_kv_bytes: usize,
    mask_token_id: u32,
}

impl<B: Backend> DFlash<B> {
    pub async fn new(
        data_type: DataType,
        config: &DFlashDraftConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DraftNewError<B>> {
        let mut layer_kv_dims = config.layer_configs.iter().map(|layer| match &layer.mixer.body_config {
            AnyTokenMixerConfig::AttentionConfig(attention) => Ok(2 * attention.num_groups * attention.head_dim),
            _ => Err(DraftNewError::InvalidConfig("draft layers must use attention mixers")),
        });
        let layer_kv_dim =
            layer_kv_dims.next().ok_or(DraftNewError::InvalidConfig("at least one draft layer is required"))??;
        for dim in layer_kv_dims {
            if dim? != layer_kv_dim {
                return Err(DraftNewError::InvalidConfig("DFlash draft layers must have KV caches of the same width"));
            }
        }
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
        let state_kv_projection = <dyn Linear<B>>::new(
            config.model_dim,
            config.layer_configs.len() as u32 * layer_kv_dim,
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
            layer_kv_dim,
            layer_kv_bytes: layer_kv_dim as usize * data_type.size_in_bytes(),
            mask_token_id: config.mask_token_id as u32,
        })
    }
}

impl<B: Backend> DraftVariant<B> for DFlash<B> {
    fn append_key_values(
        &self,
        packed_target_features: B::ScratchBuffer,
        num_tokens: u32,
        layers: &[TransformerLayer<B>],
        states: &mut [LayerState<B>],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), DraftEncodeError<B>> {
        let projected_features =
            self.target_feature_projection.encode(packed_target_features, num_tokens, command_buffer)?;
        let normalized_features = self
            .projected_feature_norm
            .encode(&projected_features, 0, num_tokens, None, None, command_buffer)
            .map_err(DraftEncodeError::Backend)?;
        let projected_kv = self.state_kv_projection.encode(normalized_features, num_tokens, command_buffer)?;
        let stride = layers.len() as u32 * self.layer_kv_dim;
        for (index, (attention, state)) in attention_layers(layers, states).enumerate() {
            attention
                .append_projected_kv(
                    (&projected_kv).subrange(index * self.layer_kv_bytes..),
                    stride,
                    num_tokens,
                    None,
                    state,
                    command_buffer,
                )
                .map_err(DraftEncodeError::Backend)?;
        }
        Ok(())
    }

    fn encode_block_embeddings(
        &self,
        target_embedding: &Embedding<B>,
        target_output_token: Subbuffer<'_, B::GlobalGpuBuffer, false>,
        batch_size: u32,
        command_buffer: &mut B::Encoder,
    ) -> Result<B::ScratchBuffer, DraftEncodeError<B>> {
        let mut token_ids = command_buffer
            .allocate_constant_from_slice(&vec![self.mask_token_id; batch_size as usize])
            .map_err(DraftEncodeError::Backend)?;
        command_buffer.encode_copy(target_output_token, token_ids.subrange_mut(..DataType::U32.size_in_bytes()));
        Ok(target_embedding.encode_lookup(&token_ids, batch_size, command_buffer)?)
    }
}
