use uzu_engine_macros::uzu_config;

use crate::config::{
    linear::LinearConfig, mlp::ungated_mlp::UngatedMLPConfig, normalization::NormalizationConfig,
    token_mixer::attention::AttentionConfig,
};

#[uzu_config]
#[derive(Copy, Default)]
#[serde(rename_all = "snake_case")]
pub enum VisionPositionEmbeddingPadding {
    #[default]
    Nearest,
    Constant,
}

#[uzu_config]
#[derive(Copy, Default)]
#[serde(rename_all = "snake_case")]
pub enum VisionPositionEmbeddingGridOrder {
    #[default]
    HeightWidth,
    WidthHeight,
}

#[uzu_config]
pub struct VisionPositionEmbeddingConfig {
    pub num_positions: u32,
    pub align_corners: bool,
    #[serde(default)]
    pub padding: VisionPositionEmbeddingPadding,
    #[serde(default)]
    pub grid_order: VisionPositionEmbeddingGridOrder,
}

#[uzu_config]
pub struct VisionRoPEConfig {
    #[serde(rename = "type")]
    ty: monostate::MustBe!("VisionRoPEConfig"),
    pub base: f32,
    pub head_dim: u32,
    pub position_offset: u32,
}

#[uzu_config]
pub struct VisionLayerConfig {
    pub pre_attention_norm_config: NormalizationConfig,
    pub attention_config: AttentionConfig,
    pub pre_mlp_norm_config: NormalizationConfig,
    pub mlp_config: UngatedMLPConfig,
}

#[uzu_config]
pub struct VisionWindowConfig {
    pub size_in_patches: u32,
    pub layer_indices: Box<[u32]>,
}

#[uzu_config]
pub struct VisionProjectionConfig {
    pub input_dim: u32,
    pub normalization_config: NormalizationConfig,
}

#[uzu_config]
pub struct VisionEncoderConfig {
    pub patch_embedding_config: LinearConfig,
    pub has_patch_embedding_biases: bool,
    pub has_class_token: bool,
    pub pre_encoder_norm_config: Option<NormalizationConfig>,
    pub position_embedding_config: VisionPositionEmbeddingConfig,
    pub rope_config: VisionRoPEConfig,
    pub layer_configs: Box<[VisionLayerConfig]>,
    pub merger_norm_config: Option<NormalizationConfig>,
    pub merger_mlp_config: UngatedMLPConfig,
    pub in_channels: u32,
    pub temporal_patch_size: u32,
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub output_dim: u32,
    #[serde(default)]
    pub window_config: Option<VisionWindowConfig>,
    #[serde(default)]
    pub projection_config: Option<VisionProjectionConfig>,
}
