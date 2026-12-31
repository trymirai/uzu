use uzu_engine_macros::uzu_config;

use crate::config::{
    linear::LinearConfig,
    mlp::AnyMLPConfig,
    normalization::NormalizationConfig,
    residual::AnyConnectionConfig,
    rope::AnyRoPEConfig,
    stream_op::AnyStreamOpConfig,
    token_mixer::{AnyTokenMixerConfig, convolutions::SeparableCausalConvConfig},
};

#[uzu_config]
pub struct TransformerLayerConvConfig {
    pub conv_config: SeparableCausalConvConfig,
    pub kernel_projection_config: LinearConfig,
    pub conv_kernel_size: u32,
    pub conv_group_size: u32,
}

#[uzu_config]
pub struct OutputConvConfig {
    pub conv_config: SeparableCausalConvConfig,
    pub kernel_size: u32,
}

#[uzu_config]
pub struct SublayerConfigCommon {
    pub pre_norm_config: Option<NormalizationConfig>,
    pub conv_config: Option<TransformerLayerConvConfig>,
    pub post_norm_config: Option<NormalizationConfig>,
    pub connection_config: Option<AnyConnectionConfig>,
    pub output_conv_config: Option<OutputConvConfig>,
}

#[uzu_config]
pub struct MixerSublayerConfig {
    #[serde(flatten)]
    pub common: SublayerConfigCommon,
    pub body_config: AnyTokenMixerConfig,
}

#[uzu_config]
pub struct MlpSublayerConfig {
    #[serde(flatten)]
    pub common: SublayerConfigCommon,
    pub body_config: AnyMLPConfig,
}

#[uzu_config]
pub struct TransformerLayerConfig {
    pub prologue_configs: Box<[AnyStreamOpConfig]>,
    pub mixer: MixerSublayerConfig,
    pub mlp: MlpSublayerConfig,
    pub epilogue_configs: Box<[AnyStreamOpConfig]>,
    pub hidden_dim: Option<u32>,
    pub kv_source_layer_index: Option<u32>,
    pub rope_config: Option<AnyRoPEConfig>,
}

impl TransformerLayerConfig {
    pub fn has_ngram_embeddings(&self) -> bool {
        self.prologue_configs
            .iter()
            .chain(&self.epilogue_configs)
            .any(|op| matches!(op, AnyStreamOpConfig::NGramInjectionConfig(_)))
    }

    pub fn starts_attention_block(&self) -> bool {
        matches!(
            &self.mixer.common.connection_config,
            Some(AnyConnectionConfig::AttnResQKVReadConfig(config)) if config.starts_block
        )
    }

    pub fn leaves_streams_open(&self) -> bool {
        matches!(
            &self.mlp.common.connection_config,
            Some(AnyConnectionConfig::HyperConnectionConfig(config)) if !config.closes_streams
        )
    }
}
