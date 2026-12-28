pub mod encoder;
pub mod preprocessing;

use uzu_engine_macros::uzu_config;

use crate::config::vision::{encoder::VisionEncoderConfig, preprocessing::ImagePreprocessingConfig};

#[uzu_config]
pub struct VisionConfig {
    pub encoder_config: VisionEncoderConfig,
    pub preprocessing_config: ImagePreprocessingConfig,
}
