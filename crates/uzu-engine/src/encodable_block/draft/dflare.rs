use half::bf16;

use crate::{
    backends::common::{
        Backend, BufferMut, CommandBufferEncoding, Context, CpuBuffer, GlobalBufferCpuGpu, Kernels, Subbuffer,
        kernel::TapMixKernel,
    },
    config::{
        dflare::DFlareDraftConfig,
        token_mixer::{AnyTokenMixerConfig, attention::HeadNormConfig},
    },
    data_type::DataType,
    encodable_block::{
        draft::common::{DraftEncodeError, DraftNewError, DraftVariant, attention_layers},
        embedding::Embedding,
        linear::Linear,
        normalization::{Normalization, ShortcutMode},
        transformer_layer::{LayerState, TransformerLayer},
    },
    safetensors::ParameterTree,
    utils::size_for_shape::size_for_shape,
};

struct LayerContext<B: Backend> {
    tap_weights: B::GlobalGpuBuffer,
    norm: Normalization<B>,
    key_value_projection: Box<dyn Linear<B>>,
    key_value_dim: u32,
    key_norm_scales: Option<B::GlobalGpuBuffer>,
}

pub struct DFlare<B: Backend> {
    layer_contexts: Box<[LayerContext<B>]>,
    tap_mix: <B::Kernels as Kernels<B>>::TapMixKernel,
    mask_embedding: B::GlobalGpuBuffer,
    model_dim: u32,
    tap_count: u32,
    data_type: DataType,
}

impl<B: Backend> DFlare<B> {
    pub async fn new(
        data_type: DataType,
        config: &DFlareDraftConfig,
        parameter_tree: &ParameterTree<'_, B>,
        context: &B::Context,
    ) -> Result<Self, DraftNewError<B>> {
        if !config.model_dim.is_multiple_of(4) {
            return Err(DraftNewError::InvalidConfig("DFlare model_dim must be a multiple of 4 for TapMix"));
        }
        let tap_count = config.target_layer_ids.len() as u32;
        let contexts_tree = parameter_tree.subtree("contexts");
        let mut layer_contexts = Vec::with_capacity(config.layer_configs.len());
        for (layer_config, index) in config.layer_configs.iter().zip(0u32..) {
            let AnyTokenMixerConfig::AttentionConfig(attention_config) = &layer_config.mixer.body_config else {
                return Err(DraftNewError::InvalidConfig("draft layers must use attention mixers"));
            };
            if !matches!(
                &attention_config.key_norm_config,
                Some(HeadNormConfig::Normalization(key_norm_config)) if *key_norm_config == config.context_norm_config
            ) {
                return Err(DraftNewError::InvalidConfig(
                    "DFlare layer key norms must match the context norm, which normalizes the context keys",
                ));
            }
            let context_tree = contexts_tree.subtree(&index.to_string());
            let key_value_dim = 2 * attention_config.num_groups * attention_config.head_dim;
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
                    key_value_dim,
                    data_type,
                    false,
                    &context_tree.subtree("key_value_projection"),
                    context,
                )
                .await?,
                key_value_dim,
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

        let mask_embedding = parameter_tree.read_slice::<f32>("mask_embedding", &[config.model_dim]).await?;
        let mut mask_embedding_buffer = context
            .create_buffer_cpu_gpu(size_for_shape(&[config.model_dim], data_type))
            .map_err(DraftNewError::Backend)?;
        mask_embedding_buffer.copyin(&mask_embedding.iter().copied().map(bf16::from_f32).collect::<Box<[_]>>());

        Ok(Self {
            layer_contexts: layer_contexts.into_boxed_slice(),
            tap_mix: <B::Kernels as Kernels<B>>::TapMixKernel::new(context, data_type)
                .map_err(DraftNewError::Backend)?,
            mask_embedding: mask_embedding_buffer.handoff().map_err(DraftNewError::Backend)?,
            model_dim: config.model_dim,
            tap_count,
            data_type,
        })
    }
}

impl<B: Backend> DraftVariant<B> for DFlare<B> {
    fn append_key_values(
        &self,
        packed_target_features: B::ScratchBuffer,
        num_tokens: u32,
        layers: &[TransformerLayer<B>],
        states: &mut [LayerState<B>],
        command_buffer: &mut B::Encoder,
    ) -> Result<(), DraftEncodeError<B>> {
        for ((attention, state), layer_context) in attention_layers(layers, states).zip(&self.layer_contexts) {
            let mut mixed = command_buffer
                .allocate_scratch_for_shape(&[num_tokens, self.model_dim], DataType::F32)
                .map_err(DraftEncodeError::Backend)?;
            self.tap_mix.encode(
                &packed_target_features,
                &layer_context.tap_weights,
                &mut mixed,
                self.tap_count,
                self.model_dim,
                num_tokens,
                command_buffer,
            );
            let normalized = layer_context
                .norm
                .encode(&mixed, 0, num_tokens, None, None, command_buffer)
                .map_err(DraftEncodeError::Backend)?;
            let key_value = layer_context.key_value_projection.encode(normalized, num_tokens, command_buffer)?;
            attention
                .append_projected_kv(
                    &key_value,
                    layer_context.key_value_dim,
                    num_tokens,
                    layer_context.key_norm_scales.as_ref(),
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
        let row_bytes = size_for_shape(&[self.model_dim], self.data_type);
        let root_embedding = target_embedding.encode_lookup(target_output_token, 1, command_buffer)?;
        let mut block = command_buffer
            .allocate_scratch_for_shape(&[batch_size, self.model_dim], self.data_type)
            .map_err(DraftEncodeError::Backend)?;
        command_buffer.encode_copy(&root_embedding, block.subrange_mut(..row_bytes));
        for row in 1..batch_size as usize {
            command_buffer
                .encode_copy(&self.mask_embedding, block.subrange_mut(row * row_bytes..(row + 1) * row_bytes));
        }
        Ok(block)
    }
}
