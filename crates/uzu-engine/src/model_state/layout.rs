//! Layout of the serialized buffers. The state version fixes their element encodings and KV row order.

use crate::config::{
    dflash::DraftConfig,
    residual::AnyResidualConfig,
    rope::AnyRoPEConfig,
    stream_op::AnyStreamOpConfig,
    token_mixer::{AnyTokenMixerConfig, attention::AttentionConfig},
    transformer::TransformerConfig,
    transformer_layer::TransformerLayerConfig,
};

struct LayoutHash(blake3::Hasher);

impl LayoutHash {
    fn record(
        &mut self,
        kind: &[u8],
        dimensions: &[u32],
    ) {
        self.0.update(kind);
        self.0.update(&[0]);
        for dimension in dimensions {
            self.0.update(&dimension.to_le_bytes());
        }
    }

    fn attention(
        &mut self,
        config: &AttentionConfig,
    ) {
        self.record(b"kv", &[config.num_groups, config.head_dim]);
        if let Some(window) = config.sliding_window_size {
            self.record(b"window", &[window]);
        }
        if let Some(stacked) = &config.stacked_projection_config {
            self.record(b"kv-conv", &[config.num_groups * config.head_dim, stacked.key_value_conv_config.kernel_size]);
        }
    }

    fn output_convs(
        &mut self,
        layer: &TransformerLayerConfig,
        model_dim: u32,
    ) {
        if let Some(conv) = &layer.mixer.common.output_conv_config {
            self.record(b"mixer-output-conv", &[model_dim, conv.kernel_size]);
        }
        if let Some(conv) = &layer.mlp.common.output_conv_config {
            self.record(b"mlp-output-conv", &[model_dim, conv.kernel_size]);
        }
    }

    fn mixer(
        &mut self,
        config: &AnyTokenMixerConfig,
        model_dim: u32,
    ) {
        match config {
            AnyTokenMixerConfig::AttentionConfig(config) => self.attention(config),
            AnyTokenMixerConfig::SparseAttentionConfig(config) => {
                self.attention(&config.attention_config);
                self.record(b"indexer", &[config.indexer_config.head_dim, config.indexer_config.compression_ratio]);
            },
            AnyTokenMixerConfig::ShortConvConfig(config) => {
                self.record(b"short-conv", &[model_dim, config.kernel_size])
            },
            AnyTokenMixerConfig::DeltaNetConfig(config) => self.record(
                b"delta-net",
                &[config.num_groups, config.head_dim, config.num_heads, config.value_head_dim, config.kernel_size],
            ),
        }
    }

    fn stream_ops(
        &mut self,
        ops: &[AnyStreamOpConfig],
        model_dim: u32,
        streams: u32,
    ) {
        for op in ops {
            match op {
                AnyStreamOpConfig::NGramInjectionConfig(config) => {
                    self.record(b"ngram", &[config.hash_config.ngram_size, config.conv_kernel_size, streams, model_dim])
                },
                AnyStreamOpConfig::PerLayerEmbeddingInjectionConfig(_) | AnyStreamOpConfig::ResidualScaleConfig(_) => {
                },
            }
        }
    }
}

pub(crate) fn key(
    decoder: &TransformerConfig,
    draft: Option<&dyn DraftConfig>,
) -> [u8; 32] {
    let mut layout = LayoutHash(blake3::Hasher::new());
    let streams = match &decoder.residual_config {
        AnyResidualConfig::GatedResidualConfig(config) => config.stream_count,
        AnyResidualConfig::AdditiveResidualConfig(_) | AnyResidualConfig::BlockAttnResConfig(_) => 1,
    };
    if let Some(order) = &decoder.layer_order {
        layout.record(b"layer-order", order);
    }
    for layer in &decoder.layer_configs {
        match layer.kv_source_layer_index {
            Some(source) => layout.record(b"shared-kv", &[source]),
            None => {
                layout.mixer(&layer.mixer.body_config, decoder.model_dim);
                if matches!(layer.mixer.body_config, AnyTokenMixerConfig::SparseAttentionConfig(_))
                    && matches!(layer.rope_config, Some(AnyRoPEConfig::MultimodalRoPEConfig(_)))
                {
                    layout.record(b"indexer-grid", &[]);
                }
                layout.output_convs(layer, decoder.model_dim);
            },
        }
        layout.stream_ops(&layer.prologue_configs, decoder.model_dim, streams);
        layout.record(b"epilogue", &[]);
        layout.stream_ops(&layer.epilogue_configs, decoder.model_dim, streams);
    }
    if let Some(draft) = draft {
        layout.record(b"draft", &[]);
        for layer in draft.layer_configs() {
            layout.mixer(&layer.mixer.body_config, draft.model_dim());
        }
    }
    layout.0.finalize().into()
}
