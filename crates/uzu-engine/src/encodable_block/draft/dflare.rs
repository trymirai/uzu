use std::sync::Arc;

use crate::{
    backends::common::{
        Backend, BufferMut, BufferRef, CommandBuffer, CommandBufferEncoding, Kernels, kernel::TapMixKernel,
    },
    config::{
        dflare::DFlareDraftConfig,
        token_mixer::{AnyTokenMixerConfig, attention::HeadNormConfig},
    },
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

struct LayerContext<B: Backend> {
    tap_weights: B::GlobalGpuBuffer,
    norm: Normalization<B>,
    key_value_projection: Box<dyn Linear<B>>,
    key_norm_scales: Option<B::GlobalGpuBuffer>,
}

pub struct DFlare<B: Backend> {
    model: DraftModel<B>,
    layer_contexts: Box<[LayerContext<B>]>,
    tap_mix: <B::Kernels as Kernels>::TapMixKernel,
    mask_embedding: B::GlobalGpuBuffer,
}

impl<B: Backend> DFlare<B> {
    pub async fn new(
        data_type: DataType,
        config: &DFlareDraftConfig,
        readout_input_hadamard_factors: Option<Arc<B::GlobalGpuBuffer>>,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DFlashNewError<B>> {
        let tap_count = config.target_layer_ids.len() as u32;
        let contexts_tree = parameter_tree.subtree("contexts");
        let mut layer_contexts = Vec::with_capacity(config.layer_configs.len());
        for (layer_config, index) in config.layer_configs.iter().zip(0u32..) {
            let AnyTokenMixerConfig::AttentionConfig(attention_config) = &layer_config.mixer.body_config else {
                return Err(DFlashNewError::InvalidAttentionConfig("DFlare layers must use attention mixers"));
            };
            if attention_config.key_norm_config
                != Some(HeadNormConfig::Normalization(config.context_norm_config.clone()))
            {
                return Err(DFlashNewError::InvalidAttentionConfig(
                    "DFlare layer key norms must match the context norm, which normalizes the context keys",
                ));
            }
            let context_tree = contexts_tree.subtree(&index.to_string());
            layer_contexts.push(LayerContext {
                tap_weights: context_tree
                    .read_buffer("tap_weights", &[tap_count, config.model_dim], DataType::F32)
                    .await?,
                norm: Normalization::new(
                    config.model_dim,
                    DataType::F32,
                    data_type,
                    None,
                    ShortcutMode::None,
                    &config.context_norm_config,
                    &context_tree.subtree("norm"),
                    context,
                )
                .await?,
                key_value_projection: <dyn Linear<B>>::new(
                    config.model_dim,
                    2 * attention_config.num_groups * attention_config.head_dim,
                    data_type,
                    false,
                    &context_tree.subtree("key_value_projection"),
                    context,
                )
                .await?,
                key_norm_scales: if config.context_norm_config.has_scale {
                    Some(
                        context_tree
                            .subtree("key_norm")
                            .read_buffer("scales", &[attention_config.head_dim], DataType::F32)
                            .await?,
                    )
                } else {
                    None
                },
            });
        }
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
            layer_contexts: layer_contexts.into_boxed_slice(),
            tap_mix: <B::Kernels as Kernels>::TapMixKernel::new(context, data_type).map_err(DFlashNewError::Backend)?,
            mask_embedding: parameter_tree.read_buffer("mask_embedding", &[config.model_dim], data_type).await?,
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

        let command_buffer = &mut *command_buffer.debug_group("dflare accept");

        let num_tokens = accepted_indices.len() as u32;
        let model_dim = self.model.model_dim();
        let packed_target_features =
            self.model.encode_packed_taps(target_features, accepted_indices, state, command_buffer)?;
        let mut layer_key_values = Vec::with_capacity(self.layer_contexts.len());
        for layer_context in &self.layer_contexts {
            let mut mixed = command_buffer
                .allocate_scratch_for_shape(&[num_tokens, model_dim], DataType::F32)
                .map_err(DFlashEncodeError::Backend)?;
            self.tap_mix.encode(
                &packed_target_features,
                &layer_context.tap_weights,
                &mut mixed,
                self.model.tap_count(),
                model_dim,
                num_tokens * model_dim,
                command_buffer,
            );
            let normalized = layer_context
                .norm
                .encode(&mixed, 0, num_tokens, None::<&mut B::ScratchBuffer>, command_buffer)
                .map_err(DFlashEncodeError::Backend)?;
            let key_value = layer_context.key_value_projection.encode(normalized, num_tokens, command_buffer)?;
            layer_key_values.push((key_value, layer_context.key_norm_scales.as_ref()));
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
        let command_buffer = &mut *command_buffer.debug_group("dflare draft");

        let model_dim = self.model.model_dim();
        let data_type = self.model.data_type();
        let row_bytes = size_for_shape(&[model_dim], data_type);
        let root_embedding = target_embedding.encode_lookup(target_output_token, 1, command_buffer)?;
        let mut block = command_buffer
            .allocate_scratch_for_shape(&[batch_size, model_dim], data_type)
            .map_err(DFlashEncodeError::Backend)?;
        command_buffer.encode_copy(&root_embedding, block.subrange_mut(..row_bytes));
        for row in 1..batch_size as usize {
            command_buffer
                .encode_copy(&self.mask_embedding, block.subrange_mut(row * row_bytes..(row + 1) * row_bytes));
        }
        self.model.encode_draft(block, target_embedding, batch_size, state, command_buffer)
    }
}
