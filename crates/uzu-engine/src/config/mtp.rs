use uzu_engine_macros::uzu_config;

use crate::config::{
    normalization::NormalizationConfig, rope::AnyRoPEConfig, transformer_layer::TransformerLayerConfig,
};

#[uzu_config]
pub struct MtpDraftConfig {
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub block_size: u32,
    pub vocab_size: u32,
    pub target_layer_ids: Box<[u32]>,
    pub input_norm_config: NormalizationConfig,
    pub rope_config: AnyRoPEConfig,
    pub layer_configs: Box<[TransformerLayerConfig]>,
    pub output_norm_config: NormalizationConfig,
}
