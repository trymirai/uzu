use uzu_engine_macros::{uzu_config, uzu_config_abstract};

use crate::{
    backends::common::gpu_types::vision::ENCODER_IMAGE_CHANNELS,
    config::{
        linear::LinearConfig, mlp::ungated_mlp::UngatedMLPConfig, normalization::NormalizationConfig,
        token_mixer::attention::AttentionConfig,
    },
};

#[uzu_config]
pub enum AxisOrder {
    HeightWidth,
    WidthHeight,
}

#[uzu_config]
pub struct RgbColor {
    pub red: u32,
    pub green: u32,
    pub blue: u32,
}

#[uzu_config]
pub struct InterpolatedPositionEmbeddingConfig {
    pub num_positions: u32,
    pub align_corners: bool,
}

#[uzu_config]
pub struct VisionRoPEConfig {
    #[serde(rename = "type")]
    ty: monostate::MustBe!("VisionRoPEConfig"),
    pub base: f32,
    pub head_dim: u32,
    pub axis_order: AxisOrder,
    pub interleaved: bool,
    pub position_offset: u32,
}

#[uzu_config]
pub struct VisionLayerConfig {
    pub pre_attention_norm_config: NormalizationConfig,
    pub attention_config: AttentionConfig,
    pub pre_mlp_norm_config: NormalizationConfig,
    pub mlp_config: UngatedMLPConfig,
    pub has_layer_scale: bool,
}

#[uzu_config]
pub struct VisionEncoderConfig {
    pub patch_embedding_config: LinearConfig,
    pub has_patch_embedding_biases: bool,
    pub has_class_token: bool,
    pub pre_encoder_norm_config: Option<NormalizationConfig>,
    pub position_embedding_config: InterpolatedPositionEmbeddingConfig,
    pub rope_config: VisionRoPEConfig,
    pub layer_configs: Box<[VisionLayerConfig]>,
    pub merger_norm_config: Option<NormalizationConfig>,
    pub merger_hidden_dim: u32,
    pub merger_mlp_config: UngatedMLPConfig,
    pub in_channels: u32,
    pub temporal_patch_size: u32,
    pub patch_size: u32,
    pub spatial_merge_size: u32,
    pub model_dim: u32,
    pub hidden_dim: u32,
    pub output_dim: u32,
}

#[uzu_config_abstract(ImageResizeConfig, ImageResizePaddingConfig)]
pub struct ImageSizeConfig;

#[uzu_config(self::ImageSizeConfig)]
pub struct ImageResizeConfig {
    pub min_pixels: u32,
    pub max_pixels: u32,
}

#[uzu_config(self::ImageSizeConfig)]
pub struct ImageResizePaddingConfig {
    pub padding_value: f32,
}

#[uzu_config_abstract(ImageSolidBackgroundConfig, ImageCheckerboardBackgroundConfig)]
pub struct ImageAlphaBackgroundConfig;

#[uzu_config(self::ImageAlphaBackgroundConfig)]
pub struct ImageSolidBackgroundConfig {
    pub color: RgbColor,
}

#[uzu_config(self::ImageAlphaBackgroundConfig)]
pub struct ImageCheckerboardBackgroundConfig {
    pub cell_size: u32,
    pub light: RgbColor,
    pub dark: RgbColor,
}

#[uzu_config]
pub struct ImagePreprocessingConfig {
    pub image_size_config: AnyImageSizeConfig,
    pub alpha_background_config: AnyImageAlphaBackgroundConfig,
    pub image_mean: [f32; ENCODER_IMAGE_CHANNELS as usize],
    pub image_std: [f32; ENCODER_IMAGE_CHANNELS as usize],
}

#[uzu_config]
pub struct VisionConfig {
    pub encoder_config: VisionEncoderConfig,
    pub preprocessing_config: ImagePreprocessingConfig,
}
