use uzu_engine_macros::uzu_config;

use crate::config::{
    dflare::DFlareDraftConfig, linear::LinearConfig, mtp::MtpDraftConfig, normalization::NormalizationConfig,
    rope::AnyRoPEConfig, transformer_layer::TransformerLayerConfig,
};

#[uzu_config]
#[derive(Copy)]
#[serde(rename_all = "snake_case")]
pub enum DFlashTargetFeatureSource {
    LayerOutput,
    GrRead,
}

#[uzu_config]
pub struct DFlashDraftConfig {
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub block_size: u32,
    pub mask_token_id: u64,
    pub target_feature_source: DFlashTargetFeatureSource,
    pub target_layer_ids: Box<[u32]>,
    pub num_target_layers: u32,
    pub vocab_size: u32,
    pub context_projection_config: LinearConfig,
    pub context_norm_config: NormalizationConfig,
    pub rope_config: AnyRoPEConfig,
    pub layer_configs: Box<[TransformerLayerConfig]>,
    pub output_norm_config: NormalizationConfig,
}

pub trait DraftConfig {
    fn model_dim(&self) -> u32;
    fn hidden_dim(&self) -> u32;
    fn block_size(&self) -> u32;
    fn vocab_size(&self) -> u32;
    fn target_layer_ids(&self) -> &[u32];
    fn rope_config(&self) -> &AnyRoPEConfig;
    fn layer_configs(&self) -> &[TransformerLayerConfig];
    fn output_norm_config(&self) -> &NormalizationConfig;
}

macro_rules! impl_draft_config {
    ($($config:ty),*) => {$(
        impl DraftConfig for $config {
            fn model_dim(&self) -> u32 {
                self.model_dim
            }

            fn hidden_dim(&self) -> u32 {
                self.hidden_dim
            }

            fn block_size(&self) -> u32 {
                self.block_size
            }

            fn vocab_size(&self) -> u32 {
                self.vocab_size
            }

            fn target_layer_ids(&self) -> &[u32] {
                &self.target_layer_ids
            }

            fn rope_config(&self) -> &AnyRoPEConfig {
                &self.rope_config
            }

            fn layer_configs(&self) -> &[TransformerLayerConfig] {
                &self.layer_configs
            }

            fn output_norm_config(&self) -> &NormalizationConfig {
                &self.output_norm_config
            }
        }
    )*};
}

impl_draft_config!(DFlashDraftConfig, DFlareDraftConfig, MtpDraftConfig);
