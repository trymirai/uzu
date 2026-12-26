use uzu_engine_macros::{uzu_config, uzu_config_abstract};

use crate::backends::common::gpu_types::vision::ENCODER_IMAGE_CHANNELS;

#[uzu_config_abstract(ImageResizeConfig, ImageResizePaddingConfig, ImageResizeToTokenBudgetConfig)]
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

#[uzu_config(self::ImageSizeConfig)]
pub struct ImageResizeToTokenBudgetConfig {
    pub max_tokens: u32,
}

#[uzu_config]
pub struct RgbColor {
    pub red: u32,
    pub green: u32,
    pub blue: u32,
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
